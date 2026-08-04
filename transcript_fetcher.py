"""
transcript_fetcher.py
----------------------
Production-ready transcript-fetching layer for youtube-transcript-api.

WHY THIS EXISTS
The original code built a brand-new YouTubeTranscriptApi() instance on every
single call, re-fetched every video from scratch even if it had already been
fetched seconds earlier, and had no concept of pacing requests. Combined,
this is exactly the pattern that gets an IP flagged by YouTube: repeated,
un-cached, un-paced requests to the same endpoint.

This module fixes that with four independent techniques, each solving a
different part of the problem:

  1. CLIENT REUSE     - one YouTubeTranscriptApi instance for the process
                         lifetime, instead of one per call.
  2. DISK CACHE        - a transcript fetched once is never re-fetched;
                         re-running analysis on the same video costs zero
                         additional requests.
  3. RATE LIMITING     - a hard floor on how close together two real network
                         requests can happen, regardless of how fast the
                         calling code fires them.
  4. BACKOFF + JITTER  - transient blocks (RequestBlocked / IpBlocked) are
                         retried with exponentially increasing waits plus
                         random jitter, so retries don't all collide on the
                         same schedule and don't hammer YouTube immediately
                         after a block.

Errors are split into two buckets so we don't waste retries/requests on
failures no retry could ever fix:

  - RETRYABLE:  RequestBlocked, IpBlocked, and the generic
                CouldNotRetrieveTranscript (covers transient/parsing
                failures) - a later attempt may succeed.
  - TERMINAL:   TranscriptsDisabled, NoTranscriptFound, VideoUnavailable -
                retrying changes nothing, so we fail immediately.

  Caveat worth knowing: TranscriptsDisabled can occasionally be YouTube's
  way of masking an IP block rather than a genuinely caption-less video
  (the response looks identical either way). We still treat it as terminal
  by default since that's true in the overwhelming majority of cases and
  retrying it burns your request budget; if you find it firing incorrectly
  for videos you know have captions, that's the signal your IP is blocked
  more broadly - see IpBlocked handling for the actual fix (proxy).
"""

import json
import os
import random
import threading
import time
from pathlib import Path

from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import (
    RequestBlocked,
    IpBlocked,
    TranscriptsDisabled,
    NoTranscriptFound,
    VideoUnavailable,
    CouldNotRetrieveTranscript,
)
from youtube_transcript_api.proxies import GenericProxyConfig, WebshareProxyConfig


# Transient - a later attempt has a real chance of succeeding.
RETRYABLE_ERRORS = (RequestBlocked, IpBlocked)

# Permanent - the video itself has no fetchable transcript. Never retry.
TERMINAL_ERRORS = (TranscriptsDisabled, NoTranscriptFound, VideoUnavailable)


class TranscriptFetchError(Exception):
    """
    Raised when a transcript could not be obtained, either because the
    video has none (terminal) or all retries were exhausted (transient).
    `reason` holds a human-readable explanation for logging/UI display.
    """
    def __init__(self, video_id: str, reason: str):
        self.video_id = video_id
        self.reason = reason
        super().__init__(f"[{video_id}] {reason}")


# ---------------------------------------------------------------------------
# 1. DISK CACHE
# Keyed by video_id. A hit means zero network requests for that video, ever
# again (until the cache file is deleted). This is the single biggest lever
# for reducing request volume if you ever re-run analysis on the same video.
# ---------------------------------------------------------------------------
class TranscriptCache:
    def __init__(self, cache_dir: str = "./.transcript_cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _path(self, video_id: str) -> Path:
        return self.cache_dir / f"{video_id}.json"

    def get(self, video_id: str):
        path = self._path(video_id)
        if not path.exists():
            return None
        try:
            with self._lock, open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            # Corrupt/partial cache file - treat as a miss rather than crash.
            return None

    def set(self, video_id: str, segments: list):
        path = self._path(video_id)
        try:
            with self._lock, open(path, "w", encoding="utf-8") as f:
                json.dump(segments, f)
        except OSError:
            # Caching is a best-effort optimization. A disk write failure
            # here must never take down an otherwise-successful fetch.
            pass

    def clear(self, video_id: str = None):
        """Delete one cached entry, or all of them if video_id is None."""
        if video_id:
            self._path(video_id).unlink(missing_ok=True)
        else:
            for f in self.cache_dir.glob("*.json"):
                f.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# 2. RATE LIMITER
# A hard floor between real outgoing requests. This runs even on cache hits'
# neighbors - i.e. it only throttles actual network calls, not cached reads.
# Thread-safe since the GUI fires requests from a background thread.
# ---------------------------------------------------------------------------
class RateLimiter:
    def __init__(self, min_interval_seconds: float = 3.0):
        self.min_interval = min_interval_seconds
        self._lock = threading.Lock()
        self._last_call = 0.0

    def wait(self):
        with self._lock:
            elapsed = time.monotonic() - self._last_call
            remaining = self.min_interval - elapsed
            if remaining > 0:
                time.sleep(remaining)
            self._last_call = time.monotonic()


def _build_proxy_config():
    webshare_user = os.environ.get("WEBSHARE_USERNAME")
    webshare_pass = os.environ.get("WEBSHARE_PASSWORD")
    if webshare_user and webshare_pass:
        return WebshareProxyConfig(proxy_username=webshare_user, proxy_password=webshare_pass)
    proxy_url = os.environ.get("PROXY_URL")
    if proxy_url:
        return GenericProxyConfig(http_url=proxy_url, https_url=proxy_url)
    return None


# ---------------------------------------------------------------------------
# 3 & 4. REUSABLE CLIENT + BACKOFF/JITTER RETRIES
# ---------------------------------------------------------------------------
class TranscriptFetcher:
    """
    Thread-safe, reusable transcript fetcher. Construct one instance per
    process (see the module-level singleton below) and call .fetch() for
    every video - it handles caching, pacing, and retries internally.
    """

    def __init__(
        self,
        cache: TranscriptCache = None,
        rate_limiter: RateLimiter = None,
        max_retries: int = 4,
        base_delay: float = 5.0,
        max_delay: float = 90.0,
    ):
        self._client_lock = threading.Lock()
        self._client = None  # built lazily on first real request, then reused
        self.cache = cache or TranscriptCache()
        self.rate_limiter = rate_limiter or RateLimiter()
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.max_delay = max_delay

    def _get_client(self) -> YouTubeTranscriptApi:
        # Lazy singleton, double-checked under lock: built once for the
        # entire process lifetime instead of once per call. Avoids
        # redundant setup/proxy-resolution work on every single request.
        if self._client is None:
            with self._client_lock:
                if self._client is None:
                    self._client = YouTubeTranscriptApi(proxy_config=_build_proxy_config())
        return self._client

    def _backoff_delay(self, attempt: int) -> float:
        # Exponential backoff: base * 2^(attempt-1), capped at max_delay.
        # e.g. with base=5: 5s, 10s, 20s, 40s, ... capped at 90s.
        # Jitter (up to 30% extra, randomized) prevents synchronized retry
        # storms if this is ever called concurrently for multiple videos.
        delay = min(self.base_delay * (2 ** (attempt - 1)), self.max_delay)
        jitter = random.uniform(0, delay * 0.3)
        return delay + jitter

    def fetch(
        self,
        video_id: str,
        use_cache: bool = True,
        log=print,
        max_retries: int = None,
    ) -> list:
        """
        Returns a list of {"start": float, "text": str} dicts.
        Raises TranscriptFetchError if the transcript cannot be obtained.
        """
        if use_cache:
            cached = self.cache.get(video_id)
            if cached is not None:
                log(f"[{video_id}] Using cached transcript ({len(cached)} segments) - no request made.")
                return cached

        retries = max_retries if max_retries is not None else self.max_retries
        last_error = None

        for attempt in range(1, retries + 1):
            self.rate_limiter.wait()  # enforced before every real network call

            try:
                client = self._get_client()
                fetched = client.fetch(video_id)
                segments = [{"start": s.start, "text": s.text} for s in fetched]
                self.cache.set(video_id, segments)
                return segments

            except TERMINAL_ERRORS as e:
                # Retrying wastes a request for a result that cannot change.
                raise TranscriptFetchError(
                    video_id, f"No transcript available ({type(e).__name__})."
                ) from e

            except RETRYABLE_ERRORS as e:
                last_error = e
                if attempt == retries:
                    break
                delay = self._backoff_delay(attempt)
                log(f"[{video_id}] Blocked by YouTube (attempt {attempt}/{retries}, "
                    f"{type(e).__name__}). Retrying in {delay:.1f}s...")
                time.sleep(delay)

            except CouldNotRetrieveTranscript as e:
                # Base class for other library-level failures not covered
                # above (e.g. malformed response). Treated as transient
                # since these are typically caused by flaky responses.
                last_error = e
                if attempt == retries:
                    break
                delay = self._backoff_delay(attempt)
                log(f"[{video_id}] Transient fetch error (attempt {attempt}/{retries}): "
                    f"{e}. Retrying in {delay:.1f}s...")
                time.sleep(delay)

        raise TranscriptFetchError(
            video_id,
            f"Failed after {retries} attempts. Last error: {last_error}"
        ) from last_error


# Module-level singleton: the whole application shares one fetcher, so the
# reused client, on-disk cache, and rate-limiter clock are all consistent
# across every call site (CLI script, GUI, batch jobs, etc.) rather than
# each caller accidentally getting its own isolated (and less effective)
# instance.
_fetcher = TranscriptFetcher()


def fetch_transcript_segments(
    video_id: str,
    use_cache: bool = True,
    log=print,
    max_retries: int = None,
) -> list:
    """Public entry point. Returns list of {"start": float, "text": str} dicts."""
    return _fetcher.fetch(video_id, use_cache=use_cache, log=log, max_retries=max_retries)


def clear_cache(video_id: str = None):
    """Utility to force a re-fetch: clears one cached video, or all of them."""
    _fetcher.cache.clear(video_id)

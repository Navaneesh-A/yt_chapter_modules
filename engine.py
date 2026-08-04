"""
Core engine for the YouTube-learning AI agent (Ollama + Gemini).
Used by both the CLI script and the desktop GUI (gui.py).

Requirements:
  pip install ollama chromadb youtube-transcript-api google-genai pywebview --break-system-packages
  ollama pull llama3.1
  ollama pull nomic-embed-text
"""

import re
import json
import os
import time
import ollama
from google import genai
import chromadb

# --- Transcript fetching is now handled by a dedicated, reusable layer ---
# (client reuse, disk caching, rate limiting, backoff+jitter, robust error
# handling). See transcript_fetcher.py for the implementation details.
from transcript_fetcher import fetch_transcript_segments, TranscriptFetchError

CHAT_MODEL = "llama3.1"
EMBED_MODEL = "nomic-embed-text"
GEMINI_MODEL = "gemini-3.6-flash"  # check aistudio.google.com/models if this changes again
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

_gemini_client = None


def get_gemini_client():
    global _gemini_client
    if _gemini_client is None:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY environment variable not set.")
        _gemini_client = genai.Client(api_key=api_key)
    return _gemini_client


def call_gemini(prompt: str) -> str:
    client = get_gemini_client()
    response = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
    return response.text


chroma_client = chromadb.PersistentClient(path="./yt_knowledge_base")
collection = chroma_client.get_or_create_collection("youtube_videos")


def get_video_id(url_or_id: str) -> str:
    match = re.search(r"(?:v=|youtu\.be/)([A-Za-z0-9_-]{11})", url_or_id)
    return match.group(1) if match else url_or_id


def format_timestamp(seconds: float) -> str:
    total = int(seconds)
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02}:{m:02}:{s:02}" if h else f"{m:02}:{s:02}"


def timestamp_to_seconds(ts: str) -> int:
    parts = [int(p) for p in ts.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    h, m, s = parts
    return h * 3600 + m * 60 + s


def fetch_transcript(video_id: str, log=print) -> str:
    """
    Public API unchanged: still returns the full transcript as one string.
    Internally now goes through the shared, cached, rate-limited fetcher
    instead of building a fresh client and hitting the network every time.
    """
    try:
        segments = fetch_transcript_segments(video_id, log=log)
    except TranscriptFetchError as e:
        log(str(e))
        raise
    return " ".join(s["text"] for s in segments)


def fetch_transcript_with_timestamps(video_id: str, max_retries: int = 3, retry_delay: int = 20, log=print):
    """
    Public API unchanged (same name, same params, same return shape:
    list of {"start": float, "text": str} dicts).

    NOTE: `retry_delay` is accepted for backward compatibility but is no
    longer used directly - the shared fetcher now computes its own
    exponential-backoff-with-jitter delay per attempt (see
    transcript_fetcher.TranscriptFetcher._backoff_delay). `max_retries` IS
    still honored and passed through.
    """
    try:
        return fetch_transcript_segments(video_id, log=log, max_retries=max_retries)
    except TranscriptFetchError as e:
        log(str(e))
        raise


def save_concepts_to_markdown(video_id: str, title: str, concepts: list, output_dir: str = ".") -> str:
    safe_title = re.sub(r'[\\/*?:"<>|]', "", title or video_id).strip()
    filename = f"{output_dir}/{safe_title}.md"

    lines = [f"# {title or video_id}", "", f"Source: https://youtu.be/{video_id}", ""]
    for c in concepts:
        seconds = timestamp_to_seconds(c["start"])
        link = f"https://youtu.be/{video_id}?t={seconds}"
        lines += [
            f"## [{c['start']} - {c['end']}] {c['title']}",
            f"{c['summary']}",
            "",
            f"[Watch this part]({link})",
            "",
            "---",
            "",
        ]

    with open(filename, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return filename


def segment_into_concepts(url_or_id: str, title: str = None, chunk_minutes: int = 25, log=print):
    """
    Splits a video's transcript into learnable concepts with exact timestamps.
    `log` is a callable(str) used for progress messages — defaults to print(),
    but the GUI passes in a function that streams messages to the browser window.
    """
    video_id = get_video_id(url_or_id)
    segments = fetch_transcript_with_timestamps(video_id, log=log)
    if not segments:
        log("No transcript found for this video.")
        return [], None

    video_duration = segments[-1]["start"]
    window_seconds = chunk_minutes * 60
    all_concepts = []
    total_windows = int(video_duration // window_seconds) + 1

    log(f"Video length: ~{format_timestamp(video_duration)}")
    log(f"Processing in {total_windows} window(s) of {chunk_minutes} min each...")

    window_start = 0.0
    window_num = 0
    while window_start <= video_duration:
        window_num += 1
        window_end = window_start + window_seconds
        window_segments = [s for s in segments if window_start <= s["start"] < window_end]
        if not window_segments:
            window_start = window_end
            continue

        log(f"[{window_num}/{total_windows}] Analyzing {format_timestamp(window_start)} - "
            f"{format_timestamp(min(window_end, video_duration))} ...")

        lines = [f"[{format_timestamp(s['start'])}] {s['text']}" for s in window_segments]
        transcript_block = "\n".join(lines)

        prompt = f"""You are analyzing a segment of a video transcript (timestamps in mm:ss or hh:mm:ss).
Break it into distinct learnable CONCEPTS. For each concept, give:
- "start": the timestamp (as text, e.g. "04:32") where it begins
- "end": the timestamp where it ends
- "title": a short concept title (5-8 words)
- "summary": one sentence summary

Respond with ONLY a JSON array, no other text. Example:
[{{"start":"00:00","end":"03:15","title":"...","summary":"..."}}]

Transcript:
{transcript_block}"""

        log("    calling Gemini...")
        raw = call_gemini(prompt)
        raw = raw.strip()
        raw = re.sub(r"^```json|```$", "", raw, flags=re.MULTILINE).strip()

        try:
            concepts = json.loads(raw)
            all_concepts.extend(concepts)
            log(f"    -> found {len(concepts)} concept(s)")
        except json.JSONDecodeError:
            log("    -> WARNING: couldn't parse model output for this window, skipping")

        window_start = window_end

    log(f"Done. {len(all_concepts)} total concepts found.")

    saved_path = None
    if all_concepts:
        saved_path = save_concepts_to_markdown(video_id, title, all_concepts)
        log(f"Saved notes to: {saved_path}")

    return all_concepts, saved_path


def chunk_text(text: str, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


def embed(text: str):
    return ollama.embeddings(model=EMBED_MODEL, prompt=text)["embedding"]


def index_video(url_or_id: str, title: str = None, log=print):
    video_id = get_video_id(url_or_id)
    log(f"Fetching transcript for {video_id}...")
    transcript = fetch_transcript(video_id)
    chunks = chunk_text(transcript)

    log(f"Embedding {len(chunks)} chunks...")
    for i, chunk in enumerate(chunks):
        collection.add(
            ids=[f"{video_id}-{i}"],
            embeddings=[embed(chunk)],
            documents=[chunk],
            metadatas=[{"video_id": video_id, "title": title or video_id}],
        )
    log(f"Indexed video {video_id} ({len(chunks)} chunks).")


def ask(question: str, n_results: int = 5) -> str:
    q_embedding = embed(question)
    results = collection.query(query_embeddings=[q_embedding], n_results=n_results)
    context = "\n\n---\n\n".join(results["documents"][0])

    prompt = f"""Answer the question using ONLY the context below, which comes
from YouTube video transcripts. If the answer isn't in the context, say so.

Context:
{context}

Question: {question}
Answer:"""

    response = ollama.chat(model=CHAT_MODEL, messages=[{"role": "user", "content": prompt}])
    return response["message"]["content"]

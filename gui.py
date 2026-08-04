"""
Desktop GUI for the YouTube-learning agent, built with pywebview.

Requirements:
  pip install pywebview --break-system-packages
  (plus everything engine.py needs — see engine.py's docstring)

Run:
  python gui.py
"""

import json
import threading
import webbrowser
import webview
import engine

# for storing
import os
import glob

class Api:
    def __init__(self):
        self.window = None

    # def _log(self, message: str):
    #     """Sends a log line to the browser window's console panel."""
    #     safe = json.dumps(str(message))
    #     if self.window:
    #         self.window.evaluate_js(f"appendLog({safe})")
    def _log(self, message: str):
        safe = json.dumps(str(message))
        if self.window:
            self.window.evaluate_js(f"appendLog({safe})")

    def run_segmentation(self, url: str, title: str):
        """Called from JS. Kicks off the (slow) work in a background thread
        so the UI stays responsive and can keep receiving log updates."""
        threading.Thread(target=self._run_segmentation, args=(url, title), daemon=True).start()
        return {"status": "started"}

    def _run_segmentation(self, url: str, title: str):
        try:
            concepts, saved_path = engine.segment_into_concepts(url, title=title or None, log=self._log)
            payload = json.dumps({
                "concepts": concepts,
                "video_id": engine.get_video_id(url),
                "saved_path": saved_path,
            })
            self.window.evaluate_js(f"showResults({payload})")
        except Exception as e:
            self._log(f"ERROR: {e}")
            self.window.evaluate_js("showError()")

    def open_link(self, url: str):
        webbrowser.open(url)

    def list_notes(self):
        import glob
        files = glob.glob("*.md")
        return [{"filename": f, "path": os.path.abspath(f)} for f in files]

    def read_note(self, filename: str):
        safe_name = os.path.basename(filename)
        if os.path.exists(safe_name):
            for enc in ["utf-8", "utf-16", "utf-8-sig", "latin-1"]:
                try:
                    with open(safe_name, "r", encoding=enc) as f:
                        return f.read()
                except (UnicodeDecodeError, UnicodeError):
                    continue
        return "File not found."

    
def main():
    api = Api()
    window = webview.create_window(
        "YouTube Concept Learner",
        "index.html",
        js_api=api,
        width=900,
        height=720,
        min_size=(600, 500),
    )
    api.window = window
    webview.start(gui="edgechromium", debug=False)


if __name__ == "__main__":
    main()

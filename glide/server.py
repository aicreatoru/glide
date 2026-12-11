"""Glide's local web app: a small HTTP server on 127.0.0.1 that serves the page and runs jobs.

Videos never leave the computer: uploads go to a temporary folder that is deleted on exit.
One clip is processed at a time; others wait in order.
"""

from __future__ import annotations

import json
import os
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote

from . import __version__
from .output import FORMATS, QUALITY

WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
MAX_UPLOAD_BYTES = int(os.environ.get("GLIDE_MAX_UPLOAD_MB", "4096")) * 1024 * 1024
CHUNK = 1024 * 1024
JOB_ID = re.compile(r"^[a-f0-9]{32}$")
SMOOTH_SHARE = 0.9  # share of the progress bar used by smoothing; the rest makes the comparison video
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi"}


def friendly_error(exc: Exception) -> str:
    """A message a person can act on; the technical detail goes to the console."""
    if isinstance(exc, subprocess.CalledProcessError):
        return "That file couldn't be read as a video. It may be damaged, incomplete or in an unusual format."
    text = str(exc).lower()
    if "no video stream" in text or "video stream" in text:
        return "That file doesn't contain a video track."
    if isinstance(exc, MemoryError):
        return "This video is too large for this computer's memory. Try a shorter or lower-resolution clip."
    if isinstance(exc, OSError) and "space" in text:
        return "The computer ran out of disk space while processing this video."
    return "Something went wrong while processing this video. Try another clip, or check the Glide window for details."


class Jobs:
    def __init__(self, root: str):
        self.root = root
        self.jobs: dict[str, dict] = {}
        self.lock = threading.Lock()
        self.pending: queue.Queue[str] = queue.Queue()
        self.busy = False
        threading.Thread(target=self._worker, daemon=True).start()

    def create(self, name: str, quality: str = "standard", fmt: str = "h264") -> tuple[str, str]:
        jid = uuid.uuid4().hex
        folder = os.path.join(self.root, jid)
        os.makedirs(folder)
        ext = os.path.splitext(name)[1].lower()
        src = os.path.join(folder, "original" + (ext if ext in VIDEO_EXT else ".mp4"))
        with self.lock:
            self.jobs[jid] = {"id": jid, "name": name, "quality": quality, "format": fmt,
                              "state": "uploading", "progress": 0.0,
                              "detail": "Uploading", "folder": folder, "source": src,
                              "output": os.path.join(folder, "glide.mp4"),
                              "comparison": os.path.join(folder, "compare.mp4"), "result": None, "error": None}
        return jid, src

    def get(self, jid: str) -> dict | None:
        with self.lock:
            job = self.jobs.get(jid)
            return dict(job) if job else None

    def update(self, jid: str, **fields):
        with self.lock:
            if jid in self.jobs:
                self.jobs[jid].update(fields)

    def submit(self, jid: str):
        ahead = self.pending.qsize() + (1 if self.busy else 0)
        self.update(jid, state="queued", detail="Waiting for the previous clip" if ahead else "Starting")
        self.pending.put(jid)

    def _worker(self):
        while True:
            jid = self.pending.get()
            job = self.get(jid)
            if not job:
                continue
            self.busy = True
            try:
                from .pipeline import smooth_file

                from .compare import make_comparison

                def progress(stage: str, frac: float, detail: str):
                    self.update(jid, state=stage if stage != "done" else "finishing", progress=SMOOTH_SHARE * frac,
                                detail=detail)

                result = smooth_file(job["source"], job["output"], crf=QUALITY[job["quality"]],
                                     encoder=FORMATS[job["format"]], on_progress=progress)
                result["comparison"] = False
                if result["status"] == "smoothed":
                    self.update(jid, state="comparing", progress=SMOOTH_SHARE, detail="Making your before/after video")
                    try:
                        make_comparison(job["source"], job["output"], job["comparison"],
                                        on_progress=lambda f: self.update(
                                            jid, progress=SMOOTH_SHARE + (1 - SMOOTH_SHARE) * f))
                        result["comparison"] = True
                    except Exception as exc:  # noqa: BLE001 - the smoothed video is still delivered
                        print(f"[glide] job {jid[:8]}: comparison video failed: {exc}")
                self.update(jid, state="done" if result["status"] == "smoothed" else "even",
                            progress=1.0, detail="Done", result=result)
            except Exception as exc:  # noqa: BLE001 - surface any failure to the page
                self.update(jid, state="error", detail="Failed", error=friendly_error(exc))
                print(f"[glide] job {jid[:8]} failed: {exc!r}")
            finally:
                self.busy = False


def make_handler(jobs: Jobs, health: dict):
    class Handler(BaseHTTPRequestHandler):
        server_version = f"Glide/{__version__}"

        def log_message(self, fmt, *args):  # quiet: only errors are printed
            pass

        # ---- helpers -------------------------------------------------------------------------
        def _json(self, obj, status=HTTPStatus.OK):
            body = json.dumps(obj).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _error(self, status, message):
            self._json({"error": message}, status)

        def _file(self, path, content_type, download_name=None):
            if not os.path.isfile(path):
                return self._error(HTTPStatus.NOT_FOUND, "Not found")
            size = os.path.getsize(path)
            start, end = 0, size - 1
            rng = self.headers.get("Range")
            m = re.match(r"bytes=(\d*)-(\d*)$", rng or "")
            if m and (m.group(1) or m.group(2)):
                if m.group(1):
                    start = int(m.group(1))
                    end = int(m.group(2)) if m.group(2) else size - 1
                else:
                    start = max(0, size - int(m.group(2)))
                end = min(end, size - 1)
                if start > end:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
                self.send_response(HTTPStatus.PARTIAL_CONTENT)
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            else:
                self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            if download_name:
                safe = re.sub(r'[^A-Za-z0-9._ -]', "_", download_name)
                self.send_header("Content-Disposition", f'attachment; filename="{safe}"')
            self.end_headers()
            try:
                with open(path, "rb") as f:
                    f.seek(start)
                    left = end - start + 1
                    while left > 0:
                        chunk = f.read(min(CHUNK, left))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        left -= len(chunk)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass  # the browser stopped reading (seek / closed tab)

        def _job(self, jid):
            return jobs.get(jid) if JOB_ID.match(jid or "") else None

        # ---- routes --------------------------------------------------------------------------
        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                return self._file(os.path.join(WEB_DIR, "index.html"), "text/html; charset=utf-8")
            if path == "/api/health":
                return self._json(health)
            if path == "/aicreatoru-logo.png":
                return self._file(os.path.join(WEB_DIR, "aicreatoru-logo.png"), "image/png")
            m = re.match(r"^/api/jobs/([^/]+)(?:/(original|result|download|compare|compare-download))?$", path)
            if not m:
                return self._error(HTTPStatus.NOT_FOUND, "Not found")
            job = self._job(m.group(1))
            if not job:
                return self._error(HTTPStatus.NOT_FOUND, "No such job")
            what = m.group(2)
            if what is None:
                public = {k: job[k] for k in ("id", "name", "quality", "format", "state", "progress", "detail",
                                              "result", "error")}
                return self._json(public)
            if what == "original":
                return self._file(job["source"], "video/mp4")
            if job["state"] != "done":
                return self._error(HTTPStatus.CONFLICT, "Not ready")
            stem = os.path.splitext(os.path.basename(job["name"]))[0] or "video"
            if what == "result":
                return self._file(job["output"], "video/mp4")
            if what == "compare":
                return self._file(job["comparison"], "video/mp4")
            if what == "compare-download":
                return self._file(job["comparison"], "video/mp4", download_name=f"{stem}_glide_before_after.mp4")
            return self._file(job["output"], "video/mp4", download_name=f"{stem}_glide.mp4")

        def do_POST(self):
            if self.path.split("?", 1)[0] != "/api/jobs":
                return self._error(HTTPStatus.NOT_FOUND, "Not found")
            if not health["ok"]:
                return self._error(HTTPStatus.SERVICE_UNAVAILABLE, health["error"])
            try:
                length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                return self._error(HTTPStatus.LENGTH_REQUIRED, "Missing file size")
            if length <= 0:
                return self._error(HTTPStatus.BAD_REQUEST, "Empty file")
            if length > MAX_UPLOAD_BYTES:
                return self._error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "That file is too large")
            name = os.path.basename(unquote(self.headers.get("X-Filename", "video.mp4")))[:200] or "video.mp4"
            if os.path.splitext(name)[1].lower() not in VIDEO_EXT:
                return self._error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "Choose an MP4, MOV, MKV, WebM or AVI video")
            quality = (self.headers.get("X-Quality") or "standard").lower()
            fmt = (self.headers.get("X-Format") or "h264").lower()
            if quality not in QUALITY:
                return self._error(HTTPStatus.BAD_REQUEST, "Unknown quality setting")
            if fmt not in FORMATS:
                return self._error(HTTPStatus.BAD_REQUEST, "Unknown format setting")
            if fmt not in health.get("formats", ()):
                return self._error(HTTPStatus.BAD_REQUEST, "This computer's FFmpeg can't make " + fmt.upper()
                                   + " files. Choose H.264, or install a full FFmpeg build.")
            jid, dest = jobs.create(name, quality, fmt)
            try:
                left = length
                with open(dest, "wb") as f:
                    while left > 0:
                        chunk = self.rfile.read(min(CHUNK, left))
                        if not chunk:
                            raise ConnectionError("upload interrupted")
                        f.write(chunk)
                        left -= len(chunk)
            except Exception:  # noqa: BLE001
                jobs.update(jid, state="error", error="The upload was interrupted")
                return self._error(HTTPStatus.BAD_REQUEST, "The upload was interrupted")
            jobs.submit(jid)
            return self._json({"id": jid}, HTTPStatus.CREATED)

    return Handler


def check_tools() -> dict:
    try:
        from . import video  # noqa: F401  (resolves ffmpeg / ffprobe)
        import cv2  # noqa: F401
        import numpy  # noqa: F401
        from .pipeline import available_encoders
        have = available_encoders()
        formats = [f for f, enc in FORMATS.items() if enc in have]
        return {"ok": True, "error": None, "version": __version__, "formats": formats}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc), "version": __version__, "formats": []}


def serve(port: int = 0, open_browser: bool = True) -> int:
    health = check_tools()
    root = tempfile.mkdtemp(prefix="glide-")
    jobs = Jobs(root)
    httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler(jobs, health))
    httpd.daemon_threads = True
    url = f"http://127.0.0.1:{httpd.server_address[1]}/"
    print(f"Glide {__version__} is running at {url}")
    if not health["ok"]:
        print(f"  Warning: {health['error']}")
    print("  Keep this window open while you use Glide. Press Ctrl+C to quit.")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nGlide stopped.")
    finally:
        httpd.server_close()
        time.sleep(0.2)
        shutil.rmtree(root, ignore_errors=True)
    return 0

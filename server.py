"""StemStretch web page: add songs, tweak per-stem stretch settings, listen, export.

    python server.py [--port 8790] [--open]

Serves only to this computer (localhost). One background worker does the GPU work, so
songs and renders queue up and run one at a time.
"""

import argparse
import collections
import http.server
import json
import mimetypes
import re
import threading
import time
import traceback
import urllib.parse
import webbrowser
from pathlib import Path

import pipeline

ROOT = Path(__file__).resolve().parent
UPLOADS = pipeline.WORK / "_uploads"
AUDIO_EXT = {".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a", ".aiff", ".aif"}


class Worker:
    def __init__(self):
        self.queue = collections.deque()
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.current = None
        self.errors = {}
        self.cancelled = False
        threading.Thread(target=self.run, daemon=True).start()

    def add(self, kind, slug, **args):
        with self.lock:
            # A newer render request for the same stems replaces a queued one.
            if kind == "render":
                for job in list(self.queue):
                    if job["kind"] == "render" and job["slug"] == slug:
                        args["stems"] = sorted(set(args["stems"]) | set(job["stems"]))
                        self.queue.remove(job)
            self.queue.append(dict(kind=kind, slug=slug, **args))
            self.errors.pop(slug, None)
        self.wake.set()

    def cancel(self):
        with self.lock:
            self.queue.clear()
            self.cancelled = True

    def state(self):
        with self.lock:
            return {"current": dict(self.current) if self.current else None,
                    "queue": [{"kind": j["kind"], "slug": j["slug"]} for j in self.queue],
                    "errors": dict(self.errors)}

    def run(self):
        while True:
            self.wake.wait()
            with self.lock:
                if not self.queue:
                    self.wake.clear()
                    continue
                job = self.queue.popleft()
                self.cancelled = False
                self.current = {"kind": job["kind"], "slug": job["slug"], "message": "Starting", "fraction": 0.0,
                                "started": time.time()}

            def progress(msg, frac):
                with self.lock:
                    self.current.update(message=msg, fraction=float(frac))

            cancel = lambda: self.cancelled
            try:
                if job["kind"] == "process":
                    pipeline.process(job["slug"], progress, cancel)
                elif job["kind"] == "render":
                    for stem in job["stems"]:
                        pipeline.render_stem(job["slug"], stem, progress, cancel)
                elif job["kind"] == "export":
                    pipeline.export_mix(job["slug"], job["format"], progress)
                elif job["kind"] == "export_fmod":
                    pipeline.export_fmod(job["slug"], progress)
            except Exception as e:
                traceback.print_exc()
                with self.lock:
                    self.errors[job["slug"]] = "Cancelled" if self.cancelled else f"{type(e).__name__}: {e}"
                if job["kind"] == "process":
                    pipeline.update_info(job["slug"], state="failed")
            finally:
                with self.lock:
                    self.current = None


WORKER = None


class Handler(http.server.BaseHTTPRequestHandler):
    server_version = "StemStretch"

    def log_message(self, fmt, *args):
        pass

    def _local(self):
        host = (self.headers.get("Host") or "").split(":")[0]
        return host in ("localhost", "127.0.0.1")

    def _json(self, data, code=200):
        body = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(n) if n else b""

    def do_GET(self):
        if not self._local():
            return self.send_error(403)
        url = urllib.parse.urlparse(self.path)
        path = url.path
        try:
            if path == "/":
                return self._file(ROOT / "index.html", "text/html; charset=utf-8")
            if path == "/api/state":
                return self._json({"songs": pipeline.list_songs(), "worker": WORKER.state()})
            m = re.fullmatch(r"/api/song/([\w-]+)", path)
            if m:
                return self._json(pipeline.song_summary(m.group(1)))
            m = re.fullmatch(r"/files/([\w-]+)/(stems|render|export)/([\w.\- ]+)", path)
            if m:
                f = pipeline.song_dir(m.group(1)) / m.group(2) / m.group(3)
                types = {".ogg": "audio/ogg", ".flac": "audio/flac", ".wav": "audio/wav"}
                return self._file(f, types.get(f.suffix.lower()) or mimetypes.guess_type(f.name)[0]
                                  or "application/octet-stream", ranges=True)
        except ValueError as e:
            return self._json({"error": str(e)}, 400)
        self.send_error(404)

    def do_POST(self):
        if not self._local() or self.headers.get("Origin", f"http://{self.headers.get('Host')}") != f"http://{self.headers.get('Host')}":
            return self.send_error(403)
        url = urllib.parse.urlparse(self.path)
        path = url.path
        try:
            if path == "/api/add":
                src = Path(json.loads(self._body())["path"].strip().strip('"'))
                if not src.is_file() or src.suffix.lower() not in AUDIO_EXT:
                    return self._json({"error": "Not an audio file I can read: " + str(src)}, 400)
                slug = pipeline.create_song(src)
                WORKER.add("process", slug)
                return self._json({"slug": slug})
            if path == "/api/upload":
                name = Path(urllib.parse.parse_qs(url.query).get("name", ["song.wav"])[0]).name
                if Path(name).suffix.lower() not in AUDIO_EXT:
                    return self._json({"error": "Not an audio file: " + name}, 400)
                UPLOADS.mkdir(parents=True, exist_ok=True)
                dest = UPLOADS / name
                n = int(self.headers.get("Content-Length") or 0)
                with open(dest, "wb") as f:
                    while n > 0:
                        chunk = self.rfile.read(min(n, 1 << 20))
                        if not chunk:
                            break
                        f.write(chunk)
                        n -= len(chunk)
                slug = pipeline.create_song(dest)
                WORKER.add("process", slug)
                return self._json({"slug": slug})
            if path == "/api/cancel":
                WORKER.cancel()
                return self._json({"ok": True})
            m = re.fullmatch(r"/api/song/([\w-]+)/(settings|render|export|reprocess)", path)
            if m:
                slug, action = m.groups()
                pipeline.song_dir(slug)
                data = json.loads(self._body() or b"{}")
                if action == "settings":
                    pipeline.save_settings(slug, data)
                    return self._json(pipeline.song_summary(slug))
                if action == "render":
                    stems = [s for s in data.get("stems", []) if s in pipeline.STEMS + ["classic"]]
                    if stems:
                        WORKER.add("render", slug, stems=stems)
                    return self._json({"ok": True})
                if action == "export" and data.get("format") == "fmod":
                    WORKER.add("export_fmod", slug)
                    return self._json({"ok": True})
                if action == "export":
                    WORKER.add("export", slug, format="flac" if data.get("format") == "flac" else "ogg")
                    return self._json({"ok": True})
                if action == "reprocess":
                    WORKER.add("process", slug)
                    return self._json({"ok": True})
        except (ValueError, KeyError) as e:
            return self._json({"error": str(e)}, 400)
        self.send_error(404)

    def _file(self, f, ctype, ranges=False):
        if not f.is_file():
            return self.send_error(404)
        size = f.stat().st_size
        start, end = 0, size - 1
        rng = self.headers.get("Range") if ranges else None
        m = re.fullmatch(r"bytes=(\d*)-(\d*)", rng or "")
        if m and (m.group(1) or m.group(2)):
            if m.group(1):
                start = int(m.group(1))
                end = int(m.group(2)) if m.group(2) else size - 1
            else:
                start = max(0, size - int(m.group(2)))
            end = min(end, size - 1)
            if start > end:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(end - start + 1))
        if ranges:
            self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        try:
            with open(f, "rb") as fh:
                fh.seek(start)
                left = end - start + 1
                while left > 0:
                    chunk = fh.read(min(left, 1 << 20))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
        except (ConnectionResetError, BrokenPipeError, ConnectionAbortedError):
            pass


def main():
    global WORKER
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--open", action="store_true")
    args = ap.parse_args()
    WORKER = Worker()
    # Songs left mid-way by a previous run carry on.
    for song in pipeline.list_songs():
        if song["state"] not in ("ready", "failed"):
            WORKER.add("process", song["slug"])
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    srv.daemon_threads = True
    url = f"http://localhost:{args.port}/"
    print(f"StemStretch running at {url}  (close this window to stop)")
    if args.open:
        webbrowser.open(url)
    srv.serve_forever()


if __name__ == "__main__":
    main()

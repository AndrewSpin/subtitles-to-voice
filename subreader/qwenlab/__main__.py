"""Qwen3-TTS sandbox: all voice settings, cloning, voice picks into voice_picks.yaml.

    python -m subreader.qwenlab [--config config.yaml] [--port N] [--server-port N] [--no-browser]

Its own CrispASR server on --server-port (the program's server on 8091 is left alone). Takes are stored
in %LOCALAPPDATA%/sub-reader/qwenlab/takes, cloning samples in .../qwenlab/voices.
"""

import argparse
import atexit
import json
import re
import subprocess
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from subreader.localguard import check_request

from .config import QwenLabConfig
from .lab import Lab, _no_window

PAGE = Path(__file__).with_name("page.html")
ROOT = Path(__file__).resolve().parent.parent.parent


def stop_port_owner(port: int) -> str:
    """Close the process that listens on the port (the program's server on 8091 occupies video memory)."""
    out = subprocess.run(["netstat", "-ano", "-p", "TCP"], capture_output=True, **_no_window()).stdout.decode(
        "cp866", "replace")
    pids = {m.group(1) for m in re.finditer(rf"127\.0\.0\.1:{port}\s+\S+\s+LISTENING\s+(\d+)", out)}
    if not pids:
        return f"на порту {port} никто не слушает"
    for pid in pids:
        subprocess.run(["taskkill", "/PID", pid, "/F"], capture_output=True, **_no_window())
    return f"закрыт процесс {', '.join(pids)}"


def make_handler(lab: Lab):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8")

        def _guard(self, fn):
            try:
                fn()
            except Exception as e:  # noqa: BLE001 — show the error on the page
                self._json({"error": f"{type(e).__name__}: {e}"}, 500)

        def _refuse(self, post: bool) -> bool:
            """403 for requests not from our own page (CSRF, DNS rebinding); True - the request was rejected."""
            why = check_request(self.headers, self.server.server_address[1], post)
            if why:
                self._send(403, why.encode("utf-8"), "text/plain; charset=utf-8")
            return bool(why)

        def do_GET(self):
            if self._refuse(False):
                return
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            if u.path == "/":
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif u.path == "/api/state":
                self._guard(lambda: self._json(lab.state()))
            elif u.path == "/api/history":
                self._guard(lambda: self._json(lab.history()))
            elif u.path == "/api/take":
                self._guard(lambda: self._send(200, lab.take_audio(q.get("id", ""), q.get("kind", "out")),
                                               "audio/wav"))
            elif u.path == "/api/voice":
                self._guard(lambda: self._send(200, lab.voice_audio(q.get("name", "")), "audio/wav"))
            else:
                self._send(404, b"", "text/plain")

        def do_POST(self):
            if self._refuse(True):
                return
            b = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            ok = lambda: self._json({"ok": True})  # noqa: E731
            routes = {
                "/api/synth": lambda: self._json(lab.synth(b)),
                "/api/restart": lambda: (lab.restart(b), ok()),
                "/api/stop": lambda: (lab.server.stop(), ok()),
                "/api/stop_app_server": lambda: self._json({"message": stop_port_owner(lab.cfg.app_server_port)}),
                "/api/pick": lambda: (lab.pick(b["id"], b.get("name", ""), b.get("note", "")), ok()),
                "/api/unpick": lambda: (lab.unpick(b["id"]), ok()),
                "/api/delete_take": lambda: (lab.delete_take(b["id"]), ok()),
                "/api/clear_history": lambda: (lab.clear_history(), ok()),
                "/api/voice/save": lambda: (lab.save_voice(b["name"], b.get("text", ""), b.get("audio"),
                                                           b.get("take"), float(b.get("start") or 0),
                                                           float(b.get("end") or 0)), ok()),
                "/api/voice/delete": lambda: (lab.delete_voice(b["name"]), ok()),
                "/api/voice/transcribe": lambda: self._json({"text": lab.transcribe(b["name"])}),
            }
            fn = routes.get(urlparse(self.path).path)
            if fn is None:
                self._send(404, b"", "text/plain")
            else:
                self._guard(fn)

    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--port", type=int, help="порт страницы (по умолчанию qwenlab.port из config.yaml)")
    ap.add_argument("--server-port", type=int, help="порт сервера песочницы (по умолчанию qwenlab.server_port)")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    cfg = QwenLabConfig.from_yaml(a.config)
    a.port = a.port or cfg.port
    a.server_port = a.server_port or cfg.server_port
    url = f"http://127.0.0.1:{a.port}"
    ThreadingHTTPServer.allow_reuse_address = False  # see voicelab: a second instance on the same port
    try:
        httpd = ThreadingHTTPServer(("127.0.0.1", a.port), None)
    except OSError:
        print(f"Порт {a.port} занят — песочница, видимо, уже запущена: {url}", flush=True)
        if not a.no_browser:
            webbrowser.open(url)
        return
    lab = Lab(ROOT, Path(cfg.data_dir), a.server_port, cfg)
    httpd.RequestHandlerClass = make_handler(lab)
    atexit.register(lab.server.stop)
    try:
        lab.restart({"model": "cv06"})
    except Exception as e:  # noqa: BLE001 — can be started from the page
        print(f"Сервер не запущен: {e}", flush=True)
    print(f"Песочница Qwen: {url}  (Ctrl+C — выход, сервер песочницы закроется). "
          f"Выбранное: {lab.picks_file}", flush=True)
    if not a.no_browser:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        lab.server.stop()


if __name__ == "__main__":
    main()

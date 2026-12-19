"""Voices page: listen to Qwen voices, assign characters a voice and a speech manner.

    python -m subreader.voicelab [config.yaml] [--port N]

Opens the browser at http://127.0.0.1:<voicelab.port, 8092>. Characters are saved to characters.yaml
(next to config.yaml); the application picks them up at startup. Voice samples are cached
in %LOCALAPPDATA%/sub-reader/voice_samples.
"""

import argparse
import hashlib
import io
import json
import os
import threading
import wave
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from subreader.localguard import check_request
from subreader.speech import characters
from subreader.speech.config import SpeechConfig
from subreader.speech.qwen import FEMALE_VOICES, MALE_VOICES, QWEN_RATE, QwenTts, split_voice, voice_gender
from subreader.voicelab.config import VoicelabConfig

SAMPLE_TEXT = "Ты правда думаешь, что я тебе поверю? Ладно. Встретимся у ворот через десять минут."
PAGE = Path(__file__).with_name("page.html")


def to_wav(audio: np.ndarray, rate: int) -> bytes:
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


class Lab:
    def __init__(self, config_path: Path):
        self.config_path = config_path
        self.cfg = SpeechConfig.from_yaml(config_path)
        self.lab_cfg = VoicelabConfig.from_yaml(config_path)
        self.samples = Path(self.lab_cfg.samples_dir)
        self.chars_path = self.cfg.characters_path(config_path.parent) or config_path.parent / "characters.yaml"
        self.tts = QwenTts(self.cfg.qwen, sample_rate=QWEN_RATE, log=lambda m: print(m, flush=True))
        self.lock = threading.Lock()  # the CrispASR server takes one request at a time

    def voice_names(self) -> list[str]:
        """Server voices: clone samples from voice_dir (m_* / f_*) or the 9 built-in ones."""
        q = self.cfg.qwen
        if q.voice_dir:
            d = Path(os.path.expandvars(q.voice_dir))
            names = {f.stem for f in d.glob("*.wav") if voice_gender(f.stem)} if d.is_dir() else set()
            names |= {split_voice(v)[0] for v in (*q.male, *q.female)}
            return sorted(names)
        return [*MALE_VOICES, *FEMALE_VOICES]

    def say(self, text: str, voice: str, style: str | None, pitch: float = 0.0, speed: float = 1.0,
            instructions: str | None = None, temperature: float | None = None) -> bytes:
        if split_voice(voice)[0] not in self.voice_names():
            raise ValueError(f"нет такого голоса: {voice}")
        with self.lock:
            audio = self.tts.synth(text, voice, self.cfg.qwen.rate_normal, style=style or None,
                                   pitch=float(pitch or 0), speed=float(speed or 1),
                                   instructions=instructions or None,
                                   temperature=None if temperature in (None, "") else float(temperature))
        return to_wav(audio, QWEN_RATE)

    def sample(self, voice: str) -> bytes:
        # the name holds a hash of the general style: change the style and the samples are synthesized again
        tag = hashlib.md5(f"{self.cfg.qwen.instructions}|{self.cfg.qwen.server_args}".encode()).hexdigest()[:6]
        f = self.samples / f"{voice}_{tag}.wav"
        if f.is_file():
            return f.read_bytes()
        data = self.say(SAMPLE_TEXT, voice, None)
        self.samples.mkdir(parents=True, exist_ok=True)
        f.write_bytes(data)
        return data

    def prepare_samples(self) -> None:
        """As soon as Qwen is ready - synthesize the missing samples of all voices in advance."""
        if not self.tts.wait_ready(self.cfg.qwen.startup_timeout_sec):
            return
        for v in (*self.cfg.qwen.male[:1], *self.cfg.qwen.female[:1], *self.voice_names()):
            try:
                self.sample(v)
            except Exception as e:  # noqa: BLE001 — the sample is synthesized on demand on click
                print(f"образец {v}: {type(e).__name__}: {e}", flush=True)

    def seen_names(self) -> list[str]:
        """Names from previous runs (voice assignments), so that they need not be recalled."""
        names = set()
        af = self.cfg.assignments_file
        if af is not None:
            for f in af.parent.glob(af.stem + "*" + af.suffix):
                try:
                    names |= set(json.loads(f.read_text(encoding="utf-8")))
                except (OSError, ValueError):
                    pass
        known = {n.casefold() for n in characters.load(self.chars_path)}
        return sorted(n[:1].upper() + n[1:] for n in names if n not in known)

    def state(self) -> dict:
        main = {*self.cfg.qwen.male[:1], *self.cfg.qwen.female[:1]}
        voices = [{"name": v, "gender": voice_gender(v) or "male", "main": v in main}
                  for v in self.voice_names()]
        voices.sort(key=lambda v: (v["gender"] != "male", v["name"]))
        chars = [{"name": n, **e} for n, e in characters.load(self.chars_path).items()]
        return {"ready": self.tts.ready, "voices": voices, "characters": chars, "seen": self.seen_names(),
                "default_style": self.cfg.qwen.instructions, "sample_text": SAMPLE_TEXT,
                "file": str(self.chars_path)}

    def save(self, rows: list[dict]) -> None:
        # the page does not show instructions and temperature - keep them from the file
        old = characters.load(self.chars_path)
        out = {}
        for r in rows:
            prev = old.get(str(r.get("name", "")).strip(), {})
            out[r.get("name", "")] = {**{k: prev[k] for k in ("instructions", "temperature") if k in prev}, **r}
        characters.save(self.chars_path, out)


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
            if u.path == "/":
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif u.path == "/api/state":
                self._guard(lambda: self._json(lab.state()))
            elif u.path == "/api/sample":
                voice = parse_qs(u.query).get("voice", [""])[0]
                self._guard(lambda: self._send(200, lab.sample(voice), "audio/wav"))
            else:
                self._send(404, b"", "text/plain")

        def do_POST(self):
            if self._refuse(True):
                return
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            if self.path == "/api/say":
                self._guard(lambda: self._send(
                    200, lab.say(body.get("text") or SAMPLE_TEXT, body.get("voice", ""), body.get("style"),
                                 body.get("pitch") or 0, body.get("speed") or 1),
                    "audio/wav"))
            elif self.path == "/api/characters":
                def save():
                    lab.save(body.get("characters") or [])
                    self._json({"ok": True})
                self._guard(save)
            else:
                self._send(404, b"", "text/plain")

    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="?", default="config.yaml")
    ap.add_argument("--port", type=int, help="порт страницы (по умолчанию voicelab.port из config.yaml)")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    lab = Lab(Path(a.config).resolve())
    port = a.port or lab.lab_cfg.port
    lab.tts.start_async()
    threading.Thread(target=lab.prepare_samples, name="samples", daemon=True).start()
    # without address reuse: on Windows it lets a second instance
    # take the same port, and requests go sometimes to one, sometimes to the other
    ThreadingHTTPServer.allow_reuse_address = False
    try:
        httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler(lab))
    except OSError:
        url = f"http://127.0.0.1:{port}"
        print(f"Порт {port} занят — страница голосов, видимо, уже запущена: {url}", flush=True)
        if not a.no_browser:
            webbrowser.open(url)
        return
    url = f"http://127.0.0.1:{port}"
    print(f"Страница голосов: {url}  (Ctrl+C — выход). Персонажи: {lab.chars_path}", flush=True)
    if not a.no_browser:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

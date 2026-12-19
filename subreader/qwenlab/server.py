"""The sandbox's own CrispASR server: any Qwen3-TTS model, restart with different settings.

Runs on its own port (8093) so as not to touch the program's server (8091): the program connects
to 8091 and must not get, say, a cloning model instead of its own.
"""

import os
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path

from subreader.speech.qwen import FEMALE_VOICES, MALE_VOICES, QwenConfig

# kind: preset - 9 built-in voices, instructions = manner; clone - a voice from a sample (wav + text);
# design - a voice from a description (instructions = voice description), the voice field is not needed
MODELS = {
    "cv06": {"backend": "qwen3-tts-customvoice", "kind": "preset", "title": "0.6B CustomVoice — 9 голосов (как в программе)"},
    "cv17": {"backend": "qwen3-tts-1.7b-customvoice", "kind": "preset", "title": "1.7B CustomVoice — 9 голосов, крупнее"},
    "base06": {"backend": "qwen3-tts", "kind": "clone", "title": "0.6B Base — клонирование по образцу"},
    "base17": {"backend": "qwen3-tts-1.7b-base", "kind": "clone", "title": "1.7B Base — клонирование по образцу"},
    "vd17": {"backend": "qwen3-tts-1.7b-voicedesign", "kind": "design", "title": "1.7B VoiceDesign — голос по описанию"},
}
PRESET_VOICES = [*MALE_VOICES, *FEMALE_VOICES]


@dataclass
class ServerOptions:
    """Settings that require a server restart."""

    model: str = "cv06"
    greedy: bool = False            # CRISPASR_QWEN3_TTS_GREEDY=1 - temperature 0 (it loops, see plan)
    # QWEN3_TTS_MAX_FRAMES - limit of phrase length in frames (12.5 per s), so that looping does not load
    # the GPU for minutes; 0 - the server's own limit (no limit)
    max_frames: int = 250
    codec_cpu: bool = False         # QWEN3_TTS_CODEC_CPU=1 - audio decoder on the CPU (less VRAM)
    no_spoken_disclaimer: bool = False  # for clones: without the spoken "this is AI" at the start (the user's decision)
    extra_args: str = ""            # any crispasr arguments beyond these

    @classmethod
    def from_dict(cls, d: dict) -> "ServerOptions":
        o = cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
        if o.model not in MODELS:
            raise ValueError(f"нет модели {o.model}")
        o.max_frames = int(o.max_frames or 0)
        return o

    def args(self, exe: str, port: int, voice_dir: Path) -> list[str]:
        m = MODELS[self.model]
        a = [exe, "--backend", m["backend"], "-m", "auto", "--auto-download", "-l", "ru",
             "--speaker-identity", "synthetic", "--server", "--port", str(port)]
        if m["kind"] == "clone":
            a += ["--voice-dir", str(voice_dir)]
        if self.no_spoken_disclaimer:
            a += ["--no-spoken-disclaimer", "--accept-marking-responsibility"]
        a += self.extra_args.split()
        return a

    def env(self) -> dict:
        e = {}
        if self.greedy:
            e["CRISPASR_QWEN3_TTS_GREEDY"] = "1"
        if self.max_frames > 0:
            e["QWEN3_TTS_MAX_FRAMES"] = str(self.max_frames)
        if self.codec_cpu:
            e["QWEN3_TTS_CODEC_CPU"] = "1"
        return e


@dataclass
class CrispServer:
    port: int
    voice_dir: Path
    log_file: Path
    exe: str = field(default_factory=lambda: os.path.expandvars(QwenConfig().exe))
    options: ServerOptions = field(default_factory=ServerOptions)
    state: str = "stopped"          # stopped | loading | ready | error
    error: str = ""
    start_timeout_sec: float = 1800.0  # how long to wait for readiness (including model download)

    def __post_init__(self):
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._tail: deque[str] = deque(maxlen=40)
        self._gen = 0  # run number: a thread of an old run does not touch the state of the new one

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def alive(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.url}/v1/models", timeout=2):
                return True
        except (OSError, urllib.error.URLError):
            return False

    def status(self) -> dict:
        return {"state": self.state, "error": self.error, "options": asdict(self.options),
                "model": MODELS[self.options.model], "log": list(self._tail)[-12:]}

    def start(self, options: ServerOptions) -> None:
        """Stop its own server (if any) and start it with new settings; waits in the background."""
        with self._lock:
            self._stop_locked()
            if self.alive():
                raise RuntimeError(f"порт {self.port} занят чужим процессом — закройте его окно")
            exe = Path(self.exe)
            if not exe.is_file():
                raise FileNotFoundError(exe)
            self.options, self.state, self.error = options, "loading", ""
            self._gen += 1
            self.voice_dir.mkdir(parents=True, exist_ok=True)
            self.log_file.parent.mkdir(parents=True, exist_ok=True)
            kw = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
            self._proc = subprocess.Popen(
                options.args(str(exe), self.port, self.voice_dir), cwd=str(exe.parent),
                env={**os.environ, **options.env()}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, **kw)
            self._tail.clear()
            gen, proc = self._gen, self._proc
        threading.Thread(target=self._read_log, args=(proc,), daemon=True).start()
        threading.Thread(target=self._wait_ready, args=(gen, proc), daemon=True).start()

    def stop(self) -> None:
        with self._lock:
            self._stop_locked()

    def _stop_locked(self) -> None:
        self._gen += 1
        p, self._proc = self._proc, None
        if p is not None and p.poll() is None:
            p.kill()
            p.wait(10)
            t0 = time.monotonic()  # the port is not released immediately
            while self.alive() and time.monotonic() - t0 < 10:
                time.sleep(0.2)
        self.state, self.error = "stopped", ""

    def _read_log(self, proc: subprocess.Popen) -> None:
        with open(self.log_file, "ab") as f:
            for line in proc.stdout:
                f.write(line)
                f.flush()
                text = line.decode("utf-8", "replace").rstrip()
                if text:
                    self._tail.append(text)

    def _wait_ready(self, gen: int, proc: subprocess.Popen) -> None:
        t0 = time.monotonic()
        while gen == self._gen:
            if proc.poll() is not None:
                if gen == self._gen:
                    self.state, self.error = "error", f"сервер завершился с кодом {proc.returncode}"
                return
            if self.alive():
                if gen == self._gen:
                    self.state = "ready"
                return
            if time.monotonic() - t0 > self.start_timeout_sec:
                self.state, self.error = "error", f"сервер не поднялся за {self.start_timeout_sec / 60:.0f} мин"
                return
            time.sleep(1)

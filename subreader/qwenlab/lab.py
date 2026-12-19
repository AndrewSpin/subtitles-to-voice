"""Qwen3-TTS sandbox: takes with all settings, cloning samples, picked variants."""

import base64
import hashlib
import io
import json
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
import wave
from dataclasses import asdict
from pathlib import Path

import numpy as np
import yaml

from subreader.qwenlab.config import QwenLabConfig
from subreader.speech.qwen import QWEN_RATE
from subreader.speech.tempo import PauseTrimmer, TempoStream

from .server import MODELS, CrispServer, ServerOptions

NAME_RE = re.compile(r"^[A-Za-z0-9_\-]{1,40}$")
# take settings that are sent to the server (checked 15.12.2026: the other fields - top_k, top_p,
# min_p, repetition_penalty, frequency_penalty, do_sample - are ignored by Qwen in CrispASR 0.8.59)
REQUEST_KEYS = ("voice", "instructions", "seed", "temperature", "max_new_tokens", "server_speed")
POST_KEYS = ("tempo", "pitch", "max_pause_sec", "lead_silence_sec")


def wav_bytes(pcm16: np.ndarray, rate: int = QWEN_RATE) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(np.asarray(pcm16, dtype="<i2").tobytes())
    return buf.getvalue()


def decode_audio(data: bytes) -> np.ndarray:
    """Any audio file -> int16 mono 24 kHz (PyAV)."""
    import av

    out = []
    with av.open(io.BytesIO(data)) as f:
        rs = av.AudioResampler(format="s16", layout="mono", rate=QWEN_RATE)
        for frame in f.decode(audio=0):
            for r in rs.resample(frame):
                out.append(r.to_ndarray().reshape(-1))
        for r in rs.resample(None):
            out.append(r.to_ndarray().reshape(-1))
    return np.concatenate(out).astype(np.int16) if out else np.zeros(0, np.int16)


def postprocess(pcm16: np.ndarray, tempo: float = 1.0, pitch: float = 0.0,
                max_pause_sec: float = 0.0, lead_silence_sec: float = 0.0) -> np.ndarray:
    """As in the program: pause trimming -> pitch -> tempo without changing pitch. Output is int16."""
    x = np.asarray(pcm16, dtype=np.int16)
    if max_pause_sec > 0 or lead_silence_sec > 0:
        t = PauseTrimmer(QWEN_RATE, max_pause_sec if max_pause_sec > 0 else 1e9,
                         lead_silence_sec if lead_silence_sec > 0 else 1e9)
        x = np.concatenate([t.feed(x), t.flush()])
    if abs(tempo - 1.0) > 1e-3 or abs(pitch) > 1e-3:
        ts = TempoStream(QWEN_RATE, QWEN_RATE, tempo, pitch)
        y = np.concatenate([ts.feed(x), ts.flush()])
        x = (np.clip(y, -1, 1) * 32767).astype(np.int16)
    return x


def max_len_sec(text: str) -> float:
    """A phrase is never longer than this (with margin, plus the ~3 s "this is AI" warning of clones)."""
    return 8.0 + 0.25 * len(text)


SILENCE_RMS = 60        # quieter than this is silence (in silence after a failure rms ~3, in speech hundreds)
SILENCE_CUT_SEC = 3.0   # this much continuous silence after speech started - the model "went quiet", cut it


class SilenceWatch:
    """Watches the PCM stream: True when SILENCE_CUT_SEC of continuous silence follows speech."""

    def __init__(self, rate: int = QWEN_RATE, block_sec: float = 0.1):
        self.block = int(rate * block_sec) * 2
        self.need = int(SILENCE_CUT_SEC / block_sec)
        self.buf = b""
        self.spoke = False
        self.quiet = 0

    def feed(self, data: bytes) -> bool:
        self.buf += data
        while len(self.buf) >= self.block:
            x = np.frombuffer(self.buf[:self.block], dtype="<i2").astype(np.float32)
            self.buf = self.buf[self.block:]
            if np.sqrt(np.mean(x * x)) >= SILENCE_RMS:
                self.spoke, self.quiet = True, 0
            elif self.spoke:
                self.quiet += 1
                if self.quiet >= self.need:
                    return True
        return False


def request_body(p: dict, kind: str) -> dict:
    """Body of POST /v1/audio/speech from the take settings."""
    body = {"model": "qwen3-tts", "input": p["text"], "language": "ru", "stream": True,
            "response_format": "pcm"}
    if kind != "design" and p.get("voice"):
        body["voice"] = p["voice"]
    if p.get("instructions"):
        body["instructions"] = p["instructions"]
    for k in ("seed", "max_new_tokens"):
        if p.get(k):
            body[k] = int(p[k])
    if p.get("temperature") not in (None, ""):
        body["temperature"] = float(p["temperature"])
    if p.get("server_speed") not in (None, "") and abs(float(p["server_speed"]) - 1.0) > 1e-6:
        body["speed"] = float(p["server_speed"])
    if kind == "clone" and p.get("consent"):
        body["consent_attestation"] = str(p["consent"])
    if kind == "clone" and p.get("no_spoken_disclaimer"):
        # the server flag has no effect on clones (CrispASR 0.8.59) - only the request field
        body["spoken_disclaimer"] = False
    return body


class Lab:
    def __init__(self, root: Path, data_dir: Path, port: int = 8093, cfg: QwenLabConfig | None = None):
        self.cfg = cfg or QwenLabConfig()
        self.root = root                      # project root: voice_picks.yaml, data/voices
        self.dir = data_dir                   # %LOCALAPPDATA%/sub-reader/qwenlab
        self.takes = data_dir / "takes"
        self.voices = data_dir / "voices"     # cloning samples: <name>.wav + <name>.txt
        self.picks_file = root / "voice_picks.yaml"
        self.server = CrispServer(port, self.voices, data_dir / "server.log",
                                  start_timeout_sec=self.cfg.server_start_timeout_sec)
        self.lock = threading.Lock()          # the server takes one request at a time
        self.takes.mkdir(parents=True, exist_ok=True)
        self.import_bundled_voices()

    # --- cloning samples ---

    def import_bundled_voices(self) -> None:
        """Samples from data/voices (with text, if present) - into the samples folder, if they are not there yet."""
        self.voices.mkdir(parents=True, exist_ok=True)
        for wav in sorted((self.root / "data" / "voices").glob("*.wav")):
            dst = self.voices / wav.name
            if not dst.exists():
                shutil.copyfile(wav, dst)
            txt = wav.with_suffix(".txt")
            if txt.is_file() and not dst.with_suffix(".txt").exists():
                shutil.copyfile(txt, dst.with_suffix(".txt"))

    def clone_voices(self) -> list[dict]:
        out = []
        for wav in sorted(self.voices.glob("*.wav")):
            txt = wav.with_suffix(".txt")
            with wave.open(str(wav)) as w:
                dur = w.getnframes() / w.getframerate()
            out.append({"name": wav.stem, "sec": round(dur, 1),
                        "text": txt.read_text(encoding="utf-8").strip() if txt.is_file() else ""})
        return out

    def _voice_path(self, name: str) -> Path:
        if not NAME_RE.match(name or ""):
            raise ValueError("имя образца: латиница, цифры, _ и -, до 40 знаков")
        return self.voices / f"{name}.wav"

    def save_voice(self, name: str, text: str, audio_b64: str | None = None, take: str | None = None,
                   start: float = 0.0, end: float = 0.0) -> None:
        """A new sample: from a file (audio_b64) or from a take (take); without them - text only."""
        p = self._voice_path(name)
        pcm = None
        if audio_b64:
            pcm = decode_audio(base64.b64decode(audio_b64.split(",")[-1]))
        elif take:
            pcm = self._read_wav(self._take_file(take, "raw"))
        if pcm is not None:
            if end > start >= 0 and end > 0:
                pcm = pcm[int(start * QWEN_RATE):int(end * QWEN_RATE)]
            if len(pcm) < QWEN_RATE:
                raise ValueError("образец короче 1 с")
            p.write_bytes(wav_bytes(pcm))
        elif not p.is_file():
            raise ValueError("нет звука для образца")
        p.with_suffix(".txt").write_text(text.strip() + "\n", encoding="utf-8")

    def delete_voice(self, name: str) -> None:
        p = self._voice_path(name)
        p.unlink(missing_ok=True)
        p.with_suffix(".txt").unlink(missing_ok=True)

    def voice_audio(self, name: str) -> bytes:
        return self._voice_path(name).read_bytes()

    def transcribe(self, name: str) -> str:
        """Sample text via CrispASR recognition (Qwen3-ASR, downloads the model on first run)."""
        p = self._voice_path(name)
        exe = Path(self.server.exe)
        r = subprocess.run([str(exe), "--backend", "qwen3", "-m", "auto", "--auto-download", "-l", "ru",
                            "-nt", "-np", "-f", str(p)], cwd=str(exe.parent), capture_output=True,
                           timeout=self.cfg.transcribe_timeout_sec, **_no_window())
        text = " ".join(line.strip() for line in r.stdout.decode("utf-8", "replace").splitlines()
                        if line.strip())
        if r.returncode != 0 or not text:
            err = r.stderr.decode("utf-8", "replace").strip().splitlines()[-3:]
            raise RuntimeError(f"распознавание не удалось (код {r.returncode}): {' / '.join(err)}")
        return text

    # --- takes ---

    def _take_file(self, take_id: str, kind: str) -> Path:
        if not re.match(r"^[0-9a-z\-]+$", take_id or ""):
            raise ValueError("плохой номер дубля")
        return self.takes / f"{take_id}.{kind}.wav" if kind != "json" else self.takes / f"{take_id}.json"

    @staticmethod
    def _read_wav(path: Path) -> np.ndarray:
        with wave.open(str(path)) as w:
            return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").copy()

    def synth(self, p: dict) -> dict:
        """One take: a request to the server, processing as in the program, saving the wav and settings."""
        if self.server.state != "ready":
            raise RuntimeError("сервер песочницы не готов")
        text = (p.get("text") or "").strip()
        if not text:
            raise ValueError("пустой текст")
        opts = self.server.options
        kind = MODELS[opts.model]["kind"]
        if kind == "clone":
            self._voice_path(p.get("voice", ""))
            if not p.get("consent"):
                raise ValueError("для клонирования отметьте галочку «Клонирование: подтверждаю…» под полем «Голос» в разделе 2")
        body = request_body({**p, "text": text, "no_spoken_disclaimer": opts.no_spoken_disclaimer}, kind)
        req = urllib.request.Request(f"{self.server.url}/v1/audio/speech", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with self.lock:
            t0 = time.perf_counter()
            first, parts, got, cut, hush = None, [], 0, False, False
            # looping (happens at temperature 0): we do not wait past the limit, the connection is cut
            limit = int(max_len_sec(text) * QWEN_RATE * 2)
            # a different kind of failure: the model finished a piece and keeps generating silence up to the frame limit
            watch = SilenceWatch()
            try:
                with urllib.request.urlopen(req, timeout=self.cfg.request_timeout_sec) as r:
                    while b := r.read1(8192):
                        if first is None:
                            first = time.perf_counter() - t0
                        parts.append(b)
                        got += len(b)
                        if got >= limit:
                            cut = True
                            break
                        if watch.feed(b):
                            cut = hush = True
                            break
            except urllib.error.HTTPError as e:
                raise RuntimeError(f"сервер: HTTP {e.code} {e.read()[:300].decode('utf-8', 'replace')}")
            total = time.perf_counter() - t0
        data = b"".join(parts)
        raw = np.frombuffer(data[:len(data) // 2 * 2], dtype="<i2")
        post = {k: float(p.get(k) or d) for k, d in
                (("tempo", 1.0), ("pitch", 0.0), ("max_pause_sec", 0.0), ("lead_silence_sec", 0.0))}
        out = postprocess(raw, **post)
        raw_sec, sec = len(raw) / QWEN_RATE, len(out) / QWEN_RATE
        take_id = time.strftime("%Y%m%d-%H%M%S-") + hashlib.md5(data).hexdigest()[:6]
        meta = {
            "id": take_id, "time": time.strftime("%H:%M:%S"), "text": text,
            "model": opts.model, "server": asdict(opts),
            **{k: p.get(k) for k in REQUEST_KEYS}, **post,
            "label": (p.get("label") or "").strip(),
            "stats": {"sec": round(sec, 2), "raw_sec": round(raw_sec, 2),
                      "first_sec": round(first or total, 2), "synth_sec": round(total, 2),
                      "rtf": round(total / raw_sec, 2) if raw_sec else None,
                      "ms_per_char": round(1000 * raw_sec / len(text)),
                      "runaway": cut or raw_sec > max(4.0, 0.2 * len(text)), "cut": cut, "hush": hush,
                      "hash": hashlib.md5(data).hexdigest()[:8]},
        }
        self._take_file(take_id, "raw").write_bytes(wav_bytes(raw))
        self._take_file(take_id, "out").write_bytes(wav_bytes(out))
        self._take_file(take_id, "json").write_text(json.dumps(meta, ensure_ascii=False, indent=1),
                                                    encoding="utf-8")
        return meta

    def history(self, limit: int = 300) -> list[dict]:
        out = []
        for f in sorted(self.takes.glob("*.json"), reverse=True)[:limit]:
            try:
                out.append(json.loads(f.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                pass
        return out

    def take_audio(self, take_id: str, kind: str = "out") -> bytes:
        return self._take_file(take_id, "raw" if kind == "raw" else "out").read_bytes()

    def delete_take(self, take_id: str) -> None:
        for k in ("raw", "out", "json"):
            self._take_file(take_id, k).unlink(missing_ok=True)

    def clear_history(self) -> None:
        picked = {p.get("take") for p in self.picks()}
        for f in self.takes.glob("*.json"):
            if f.stem not in picked:
                self.delete_take(f.stem)

    # --- picks ---

    def picks(self) -> list[dict]:
        if not self.picks_file.is_file():
            return []
        return (yaml.safe_load(self.picks_file.read_text(encoding="utf-8")) or {}).get("picks") or []

    def _save_picks(self, picks: list[dict]) -> None:
        head = ("# Выбранные голоса из песочницы Qwen (playground.bat). Программа этот файл не читает:\n"
                "# по нему настройки переносятся в config.yaml и characters.yaml.\n")
        self.picks_file.write_text(head + yaml.safe_dump({"picks": picks}, allow_unicode=True, sort_keys=False),
                                   encoding="utf-8")

    def pick(self, take_id: str, name: str, note: str = "") -> None:
        m = json.loads(self._take_file(take_id, "json").read_text(encoding="utf-8"))
        entry = {"name": name.strip() or m.get("label") or take_id, "note": note.strip(),
                 "model": m["model"], "backend": MODELS[m["model"]]["backend"],
                 **{k: m.get(k) for k in REQUEST_KEYS if m.get(k) not in (None, "")},
                 **{k: m[k] for k in POST_KEYS},
                 "server": {k: v for k, v in m["server"].items() if k != "model" and v},
                 "text": m["text"], "take": take_id, "wav": str(self._take_file(take_id, "out"))}
        if MODELS[m["model"]]["kind"] == "clone":
            v = self.voices / f"{m.get('voice')}.wav"
            entry["clone_wav"] = str(v)
            t = v.with_suffix(".txt")
            if t.is_file():
                entry["clone_text"] = t.read_text(encoding="utf-8").strip()
        picks = [p for p in self.picks() if p.get("take") != take_id] + [entry]
        self._save_picks(picks)

    def unpick(self, take_id: str) -> None:
        self._save_picks([p for p in self.picks() if p.get("take") != take_id])

    def state(self) -> dict:
        return {"server": self.server.status(), "models": MODELS, "clone_voices": self.clone_voices(),
                "picks": self.picks(), "picks_file": str(self.picks_file), "vram": vram()}

    def restart(self, d: dict) -> None:
        self.server.start(ServerOptions.from_dict(d))


def _no_window() -> dict:
    import os
    return {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}


def vram() -> str:
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"],
                           capture_output=True, timeout=5, **_no_window())
        return r.stdout.decode().strip()
    except (OSError, subprocess.SubprocessError):
        return ""

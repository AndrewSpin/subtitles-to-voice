"""Звук игры со входа карты захвата -> колонки, с минимальной задержкой.

Без HDMI-разветвителя звук приставки приходит только в карту захвата (вход
«Digital Audio Interface (USB Digital Audio)»). Здесь он читается и сразу выводится:
WASAPI, 48 кГц, стерео, буфер ~30 мс. Вход и выход — разные устройства с разными
часами, поэтому буфер медленно растёт или пустеет: лишнее выбрасывается, при нехватке
звучит тишина, пока буфер снова не наполнится до нормы.
Выводится отдельным потоком, независимо от озвучки: Windows смешивает их сама.
"""

import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HOSTAPI = "Windows WASAPI"


@dataclass
class GameAudioConfig:
    enabled: bool = True
    device: str = "Digital Audio Interface"  # часть имени входа карты захвата
    output_device: str | None = None          # часть имени выхода; None — выход Windows по умолчанию
    volume: float = 1.0
    target_ms: float = 30.0   # сколько звука держать в запасе: меньше — меньше задержка, но чаще щелчки
    max_ms: float = 100.0     # накопилось больше — лишнее выбрасывается до target_ms
    sample_rate: int = 48000
    channels: int = 2

    @classmethod
    def from_dict(cls, d: dict | None) -> "GameAudioConfig":
        d = d or {}
        c = cls()
        for k, conv in (("enabled", bool), ("device", str), ("volume", float), ("target_ms", float),
                        ("max_ms", float), ("sample_rate", int), ("channels", int)):
            if k in d:
                setattr(c, k, conv(d[k]))
        if d.get("output_device") is not None:
            c.output_device = str(d["output_device"])
        return c

    @classmethod
    def from_yaml(cls, path: str | Path) -> "GameAudioConfig":
        p = Path(path)
        if not p.is_file():
            return cls()
        import yaml

        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        return cls.from_dict(data.get("game_audio"))


class Relay:
    """Буфер между входом и выходом (оба колбэка — из потоков звуковой карты)."""

    def __init__(self, channels: int, sample_rate: int, target_ms: float, max_ms: float,
                 volume: float = 1.0, capacity_sec: float = 1.0):
        self.target = int(sample_rate * target_ms / 1000)
        self.max = max(int(sample_rate * max_ms / 1000), self.target + 1)
        self.volume = np.float32(volume)
        self._buf = np.zeros((int(sample_rate * capacity_sec), channels), np.float32)
        self._start = 0
        self._len = 0
        self._primed = False
        self._lock = threading.Lock()
        self.underruns = 0
        self.dropped = 0  # сэмплов выброшено из-за расхождения часов

    @property
    def level(self) -> int:
        return self._len

    def write(self, data: np.ndarray) -> None:
        n = len(data)
        cap = len(self._buf)
        with self._lock:
            if n >= cap:
                data, n = data[-cap:], cap
            over = self._len + n - cap
            if over > 0:  # выход не забирает (завис) — держим только свежее
                self._skip(over)
            end = (self._start + self._len) % cap
            first = min(n, cap - end)
            self._buf[end:end + first] = data[:first]
            self._buf[:n - first] = data[first:]
            self._len += n

    def _skip(self, n: int) -> None:
        self._start = (self._start + n) % len(self._buf)
        self._len -= n
        self.dropped += n

    def read(self, out: np.ndarray) -> None:
        frames = len(out)
        cap = len(self._buf)
        with self._lock:
            if not self._primed:
                if self._len < self.target + frames:
                    out[:] = 0
                    return
                self._primed = True
            if self._len - frames > self.max:
                self._skip(self._len - frames - self.target)
            n = min(frames, self._len)
            first = min(n, cap - self._start)
            out[:first] = self._buf[self._start:self._start + first]
            out[first:n] = self._buf[:n - first]
            self._start = (self._start + n) % cap
            self._len -= n
            if n < frames:
                out[n:] = 0
                self._primed = False
                self.underruns += 1
        if self.volume != 1:
            out *= self.volume


def find_device(name: str | None, kind: str, devices=None, hostapis=None) -> int:
    """Номер устройства WASAPI: по части имени или выход/вход Windows по умолчанию (name=None)."""
    import sounddevice as sd

    devices = devices if devices is not None else sd.query_devices()
    hostapis = hostapis if hostapis is not None else sd.query_hostapis()
    api = next((i for i, h in enumerate(hostapis) if h["name"] == HOSTAPI), None)
    if api is None:
        raise RuntimeError(f"нет {HOSTAPI}")
    if name is None:
        idx = hostapis[api][f"default_{kind}_device"]
        if idx < 0:
            raise RuntimeError(f"в Windows не выбран {kind} по умолчанию")
        return idx
    key = f"max_{kind}_channels"
    for i, d in enumerate(devices):
        if d["hostapi"] == api and d[key] > 0 and name.lower() in d["name"].lower():
            return i
    raise RuntimeError(f"не найдено устройство ({kind}) «{name}» в {HOSTAPI}")


class GameAudio:
    def __init__(self, cfg: GameAudioConfig, log=print):
        self.cfg = cfg
        self.log = log
        self.relay = Relay(cfg.channels, cfg.sample_rate, cfg.target_ms, cfg.max_ms, cfg.volume)
        self._in = None
        self._out = None

    def start(self) -> None:
        import sounddevice as sd

        cfg = self.cfg
        i = find_device(cfg.device, "input")
        o = find_device(cfg.output_device, "output")
        wasapi = sd.WasapiSettings(auto_convert=True)  # выход на 44,1 кГц или наушники — Windows пересчитает
        self._in = sd.InputStream(samplerate=cfg.sample_rate, channels=cfg.channels, dtype="float32",
                                  device=i, latency="low", extra_settings=wasapi,
                                  callback=lambda data, frames, t, status: self.relay.write(data))
        self._out = sd.OutputStream(samplerate=cfg.sample_rate, channels=cfg.channels, dtype="float32",
                                    device=o, latency="low", extra_settings=wasapi,
                                    callback=lambda out, frames, t, status: self.relay.read(out))
        self._out.start()
        self._in.start()
        names = sd.query_devices()
        self.log(f"Звук игры: «{names[i]['name']}» -> «{names[o]['name']}», "
                 f"задержка ~{(self._in.latency + self._out.latency) * 1000 + cfg.target_ms:.0f} мс")

    def stop(self) -> None:
        for s in (self._in, self._out):
            if s is not None:
                try:
                    s.stop()
                    s.close()
                except Exception:
                    pass
        self._in = self._out = None

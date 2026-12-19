"""Phone camera via the IP Webcam app: MJPEG over Wi-Fi, with manual camera settings.

Unlike scrcpy, IP Webcam lets you fix focus, exposure and white
balance (HTTP /settings/<name>?set=<value>). Auto exposure darkened the plate in
bright scenes and autofocus hunted - with fixed settings the picture is stable.
List of settings and allowed values: <url>/status.json?show_avail=1
"""

import threading
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from subreader.vision.latest import LatestJpegSource


@dataclass
class IpCamConfig:
    url: str = "http://192.168.0.239:8080"
    # applied on every connection, in order (manual_sensor - before exposure_ns/iso)
    settings: dict = field(default_factory=dict)
    connect_timeout: float = 5.0
    silence_timeout_sec: float = 5.0   # the camera is silent (no frames) for longer - a drop, reconnect

    @classmethod
    def from_dict(cls, d: dict | None) -> "IpCamConfig":
        d = d or {}
        c = cls()
        if "url" in d:
            c.url = str(d["url"]).rstrip("/")
        if d.get("settings"):
            c.settings = dict(d["settings"])
        if "connect_timeout" in d:
            c.connect_timeout = float(d["connect_timeout"])
        if "silence_timeout_sec" in d:
            c.silence_timeout_sec = float(d["silence_timeout_sec"])
        return c

    @classmethod
    def from_yaml(cls, path: str | Path) -> "IpCamConfig":
        p = Path(path)
        if not p.is_file():
            return cls()
        import yaml

        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        return cls.from_dict(data.get("ipcam"))


class MjpegSplitter:
    """A multipart/x-mixed-replace stream in arbitrary chunks -> bytes of JPEG frames."""

    def __init__(self):
        self._buf = b""

    def feed(self, data: bytes) -> list[bytes]:
        self._buf += data
        out = []
        while True:
            a = self._buf.find(b"\xff\xd8")
            if a < 0:
                self._buf = self._buf[-1:]  # the tail may be the start of a marker
                return out
            b = self._buf.find(b"\xff\xd9", a + 2)
            if b < 0:
                self._buf = self._buf[a:]
                return out
            out.append(self._buf[a:b + 2])
            self._buf = self._buf[b + 2:]


def _fmt(value) -> str:
    if isinstance(value, bool):
        return "on" if value else "off"
    return str(value)


class IpCamSource(LatestJpegSource):
    """Frames from IP Webcam: (BGR frame, arrival time perf_counter). Only the
    fresh frame is decoded - if processing cannot keep up, old ones are skipped and latency does not build up."""

    name = "IP Webcam"

    def __init__(self, cfg: IpCamConfig, log=print, max_fps: float = 0.0, decoder=None):
        super().__init__(log=log, max_fps=max_fps, silence_timeout=cfg.silence_timeout_sec, decoder=decoder)
        self.cfg = cfg
        self._resp = None
        self._thread: threading.Thread | None = None
        self._stop = False

    def _get(self, path: str, timeout: float | None = None):
        return urllib.request.urlopen(self.cfg.url + path, timeout=timeout or self.cfg.connect_timeout)

    def apply_settings(self) -> None:
        for name, value in self.cfg.settings.items():
            q = urllib.parse.quote(_fmt(value), safe="")
            self._get(f"/settings/{name}?set={q}").read()

    def start(self) -> None:
        try:
            self.apply_settings()
            self._resp = self._get("/video")
        except OSError as e:
            raise RuntimeError(f"IP Webcam недоступен ({self.cfg.url}): {e}. "
                               "Запущен ли сервер в приложении?") from e
        self._thread = threading.Thread(target=self._run, name="ipcam-rx", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        sp = MjpegSplitter()
        try:
            while not self._stop:
                data = self._resp.read1(1 << 16)
                if not data:
                    break
                frames = sp.feed(data)
                if frames:
                    self._publish(frames[-1], time.perf_counter(), count=len(frames))
        except (OSError, ValueError):
            pass
        finally:
            self._finish()

    def stop(self) -> None:
        self._stop = True
        if self._resp is not None:
            try:
                self._resp.close()
            except OSError:
                pass
            self._resp = None

"""HDMI-карта захвата (USB, UVC) через DirectShow и PyAV.

Карта (MacroSilicon MS2109, «USB Video») отдаёт MJPEG 1920x1080 до 60 кадр/с; без сжатия
1080p — только 10 кадр/с, поэтому берём MJPEG. Каждый пакет — готовый JPEG: поток приёма
только забирает пакеты, распаковывается лишь самый свежий кадр (и только область субтитров — jpeg.py).
Без сигнала на HDMI карта продолжает слать чёрные кадры.
Media Foundation (cv2.CAP_MSMF) на этой карте зависал — не используется.
Список устройств: python -m subreader.app --list-devices
"""

import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from subreader.vision.latest import LatestJpegSource


@dataclass
class CaptureConfig:
    device: str = "USB Video"   # имя DirectShow-устройства (--list-devices)
    size: str = "1920x1080"
    fps: int = 60
    silence_timeout_sec: float = 5.0   # карта молчит (нет кадров) дольше — обрыв, переподключение

    @classmethod
    def from_dict(cls, d: dict | None) -> "CaptureConfig":
        d = d or {}
        c = cls()
        if "device" in d:
            c.device = str(d["device"])
        if "size" in d:
            c.size = str(d["size"])
        if "fps" in d:
            c.fps = int(d["fps"])
        if "silence_timeout_sec" in d:
            c.silence_timeout_sec = float(d["silence_timeout_sec"])
        return c

    @classmethod
    def from_yaml(cls, path: str | Path) -> "CaptureConfig":
        p = Path(path)
        if not p.is_file():
            return cls()
        import yaml

        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        return cls.from_dict(data.get("capture"))


def parse_device_list(messages: list[str]) -> list[tuple[str, str]]:
    """Журнал ffmpeg dshow list_devices -> [(имя, video|audio)]."""
    return re.findall(r'"([^"\n]+)"\s*\((video|audio)\)', "".join(messages))


def list_devices() -> list[tuple[str, str]]:
    import av

    av.logging.set_level(av.logging.INFO)
    with av.logging.Capture() as logs:
        try:
            av.open("dummy", format="dshow", options={"list_devices": "true"})
        except Exception:
            pass  # ffmpeg всегда завершает list_devices ошибкой
    return parse_device_list([m for _, name, m in logs if name == "dshow"])


class DshowReader:
    """Открытое DirectShow-устройство: итерация -> байты JPEG-пакетов."""

    def __init__(self, cfg: CaptureConfig):
        import av

        self._c = av.open(f"video={cfg.device}", format="dshow",
                          options={"video_size": cfg.size, "framerate": str(cfg.fps), "vcodec": "mjpeg"})
        self._stream = self._c.streams.video[0]

    def __iter__(self):
        for pkt in self._c.demux(self._stream):
            if pkt.size:
                yield bytes(pkt)

    def close(self) -> None:
        self._c.close()


class CaptureSource(LatestJpegSource):
    """Кадры с карты захвата: (кадр BGR, время приёма пакета perf_counter)."""

    name = "Карта захвата"

    def __init__(self, cfg: CaptureConfig, log=print, max_fps: float = 0.0, opener=DshowReader, decoder=None):
        super().__init__(log=log, max_fps=max_fps, silence_timeout=cfg.silence_timeout_sec, decoder=decoder)
        self.cfg = cfg
        self._opener = opener
        self._reader = None
        self._thread: threading.Thread | None = None
        self._stop = False

    def start(self) -> None:
        try:
            self._reader = self._opener(self.cfg)
        except Exception as e:  # av.error.* — не все наследуют OSError
            raise RuntimeError(f"Карта захвата «{self.cfg.device}» не открылась: {e}. "
                               "Подключена ли она? Список устройств: --list-devices") from e
        self._thread = threading.Thread(target=self._run, name="capture-rx", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            for data in self._reader:
                if self._stop:
                    break
                self._publish(data, time.perf_counter())
        except Exception as e:  # карту выдернули — reconnecting переподключит
            if not self._stop:
                self.log(f"Карта захвата: {e}")
        finally:
            try:
                self._reader.close()
            except Exception:
                pass
            self._finish()

    def stop(self) -> None:
        # поток сам закрывает устройство: закрывать его из другого потока посреди demux небезопасно;
        # пакеты идут 60/с и без сигнала, так что поток выйдет почти сразу
        self._stop = True
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=2.0)

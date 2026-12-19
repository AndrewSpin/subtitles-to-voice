"""Камера телефона через сервер scrcpy: сырой H.264 по USB (adb), без окна scrcpy.

Сервер scrcpy запускается на телефоне в режиме raw_stream и отдаёт голый H.264
в сокет (adb forward). Мы декодируем его PyAV и держим только самый свежий кадр:
если обработка не успевает, старые кадры пропускаются, задержка не копится.
См. https://github.com/Genymobile/scrcpy/blob/master/doc/develop.md#standalone-server
"""

import os
import socket
import subprocess
import threading
import time
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Iterator

import numpy as np

DEVICE_JAR = "/data/local/tmp/sub-reader-scrcpy.jar"
_DEFAULT_DIR = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "sub-reader" / "scrcpy" / "scrcpy-win64-v5.1"


@dataclass
class CameraConfig:
    scrcpy_dir: Path = _DEFAULT_DIR      # папка с adb.exe и scrcpy-server
    server_version: str = "5.1"          # должна совпадать с версией scrcpy-server
    camera_facing: str = "back"          # back | front | external (если camera_id не задан)
    camera_id: str | None = None         # id из `python -m subreader.app --list-cameras`
    camera_size: str = "1920x1080"
    camera_fps: int = 60
    video_bit_rate: int = 8_000_000
    port: int = 27183                    # локальный порт для adb forward
    adb_timeout_sec: float = 30.0        # предел одной команды adb
    connect_timeout_sec: float = 15.0    # сервер scrcpy должен прислать первый кадр за столько
    frame_timeout_sec: float = 5.0       # камера молчит дольше — обрыв, переподключение

    @property
    def adb(self) -> str:
        return str(Path(self.scrcpy_dir) / "adb.exe")

    @classmethod
    def from_dict(cls, d: dict | None) -> "CameraConfig":
        c = cls()
        for f in fields(cls):
            if d and f.name in d:
                value = d[f.name]
                if f.name == "scrcpy_dir":
                    value = Path(os.path.expandvars(str(value)))
                elif f.name == "camera_id" and value is not None:
                    value = str(value)
                setattr(c, f.name, value)
        return c

    @classmethod
    def from_yaml(cls, path: str | Path) -> "CameraConfig":
        p = Path(path)
        if not p.is_file():
            return cls()
        import yaml

        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        return cls.from_dict(data.get("camera"))


def server_command(cfg: CameraConfig) -> list[str]:
    """Команда для `adb shell`, запускающая сервер scrcpy с сырым H.264 камеры."""
    cmd = [f"CLASSPATH={DEVICE_JAR}", "app_process", "/", "com.genymobile.scrcpy.Server",
           cfg.server_version,
           "tunnel_forward=true", "audio=false", "control=false", "cleanup=true",
           "raw_stream=true", "video_source=camera", "video_codec=h264",
           f"video_bit_rate={cfg.video_bit_rate}",
           f"camera_size={cfg.camera_size}", f"camera_fps={cfg.camera_fps}"]
    if cfg.camera_id is not None:
        cmd.append(f"camera_id={cfg.camera_id}")
    else:
        cmd.append(f"camera_facing={cfg.camera_facing}")
    return cmd


class H264Decoder:
    """Поток H.264 (Annex B) произвольными кусками -> кадры BGR."""

    def __init__(self):
        import av

        self._ctx = av.CodecContext.create("h264", "r")
        self._ctx.thread_type = "NONE"  # многопоточное декодирование задерживает кадры

    def _decode(self, packets) -> list[np.ndarray]:
        out = []
        for packet in packets:
            for frame in self._ctx.decode(packet):
                out.append(frame.to_ndarray(format="bgr24"))
        return out

    def feed(self, data: bytes) -> list[np.ndarray]:
        return self._decode(self._ctx.parse(data))

    def flush(self) -> list[np.ndarray]:
        out = self._decode(self._ctx.parse(b""))
        for frame in self._ctx.decode(None):
            out.append(frame.to_ndarray(format="bgr24"))
        return out


class FrameReceiver:
    """Читает H.264 из сокета в фоновом потоке и хранит только последний кадр."""

    def __init__(self, sock: socket.socket):
        self._sock = sock
        self._decoder = H264Decoder()
        self._cond = threading.Condition()
        self._latest: tuple[np.ndarray, float] | None = None
        self._latest_idx = 0
        self._given_idx = 0
        self._stop = False
        self._thread: threading.Thread | None = None
        self.closed = False
        self.decoded = 0
        self.delivered = 0

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="camera-rx", daemon=True)
        self._thread.start()

    def _publish(self, frames: list[np.ndarray]) -> None:
        if not frames:
            return
        now = time.perf_counter()
        with self._cond:
            self.decoded += len(frames)
            self._latest = (frames[-1], now)
            self._latest_idx += len(frames)
            self._cond.notify_all()

    def _run(self) -> None:
        try:
            while not self._stop:
                data = self._sock.recv(1 << 16)
                if not data:
                    break
                self._publish(self._decoder.feed(data))
            self._publish(self._decoder.flush())
        except OSError:
            pass
        finally:
            with self._cond:
                self.closed = True
                self._cond.notify_all()

    def get(self, timeout: float = 5.0) -> tuple[np.ndarray, float] | None:
        """Свежий, ещё не отданный кадр и время его приёма (perf_counter). None — поток кончился или тайм-аут."""
        deadline = time.perf_counter() + timeout
        with self._cond:
            while self._latest_idx == self._given_idx and not self.closed:
                left = deadline - time.perf_counter()
                if left <= 0:
                    return None
                self._cond.wait(left)
            if self._latest_idx == self._given_idx:
                return None
            self._given_idx = self._latest_idx
            self.delivered += 1
            return self._latest

    def stop(self) -> None:
        self._stop = True
        try:
            self._sock.close()
        except OSError:
            pass
        if self._thread:
            self._thread.join(timeout=2)


class ScrcpyCameraSource:
    """Кадры с камеры телефона: (кадр BGR, время приёма perf_counter)."""

    live = True  # время кадров — уже perf_counter, а не время видео

    def __init__(self, cfg: CameraConfig, log=print):
        self.cfg = cfg
        self.log = log
        self._proc: subprocess.Popen | None = None
        self._rx: FrameReceiver | None = None

    def _adb(self, *args: str, check: bool = True) -> str:
        res = subprocess.run([self.cfg.adb, *args], capture_output=True, text=True, timeout=self.cfg.adb_timeout_sec)
        if check and res.returncode != 0:
            raise RuntimeError(f"adb {' '.join(args)}: {res.stderr.strip() or res.stdout.strip()}")
        return res.stdout.strip()

    def start(self) -> None:
        if not Path(self.cfg.adb).is_file():
            raise FileNotFoundError(f"Нет adb: {self.cfg.adb}. Проверьте camera.scrcpy_dir в config.yaml")
        state = self._adb("get-state", check=False)
        if state != "device":
            raise RuntimeError("Телефон не найден. Подключите кабель, включите отладку по USB "
                               "и разрешите её на телефоне (adb get-state: "
                               f"{state or 'нет устройства'})")
        self._adb("push", str(Path(self.cfg.scrcpy_dir) / "scrcpy-server"), DEVICE_JAR)
        self._adb("forward", f"tcp:{self.cfg.port}", "localabstract:scrcpy")
        self._proc = subprocess.Popen([self.cfg.adb, "shell", *server_command(self.cfg)],
                                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      text=True, encoding="utf-8", errors="replace")
        threading.Thread(target=self._pump_log, daemon=True).start()

    def _pump_log(self) -> None:
        for line in self._proc.stdout:
            line = line.strip()
            if line:
                self.log(f"[scrcpy] {line}")

    def _connect(self) -> tuple[np.ndarray, float]:
        """Сервер поднимается не сразу: adb forward принимает соединение и тут же рвёт его, пока сервер не готов."""
        deadline = time.perf_counter() + self.cfg.connect_timeout_sec
        while time.perf_counter() < deadline:
            if self._proc and self._proc.poll() is not None:
                raise RuntimeError("Сервер scrcpy на телефоне завершился, см. сообщения [scrcpy] выше")
            try:
                sock = socket.create_connection(("127.0.0.1", self.cfg.port), timeout=2)
                sock.settimeout(None)
            except OSError:
                time.sleep(0.3)
                continue
            rx = FrameReceiver(sock)
            rx.start()
            first = rx.get(timeout=3)
            if first is not None:
                self._rx = rx
                return first
            rx.stop()
            time.sleep(0.3)
        raise TimeoutError(f"Камера не прислала ни одного кадра за {self.cfg.connect_timeout_sec:g} с")

    def __iter__(self) -> Iterator[tuple[np.ndarray, float]]:
        self.start()
        try:
            yield self._connect()
            while True:
                item = self._rx.get(timeout=self.cfg.frame_timeout_sec)
                if item is None:
                    if self._rx.closed:
                        self.log("Поток с камеры оборвался")
                    else:
                        self.log(f"Камера молчит {self.cfg.frame_timeout_sec:g} с")
                    return
                yield item
        finally:
            self.stop()

    def stop(self) -> None:
        if self._rx:
            self._rx.stop()
            self._rx = None
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
        self._proc = None
        subprocess.run([self.cfg.adb, "forward", "--remove", f"tcp:{self.cfg.port}"],
                       capture_output=True, timeout=10)


def list_cameras(cfg: CameraConfig) -> str:
    """Список камер телефона и их разрешений (через scrcpy.exe)."""
    exe = Path(cfg.scrcpy_dir) / "scrcpy.exe"
    res = subprocess.run([str(exe), "--list-camera-sizes"], capture_output=True, text=True,
                         encoding="utf-8", errors="replace", timeout=60)
    return (res.stdout + res.stderr).strip()

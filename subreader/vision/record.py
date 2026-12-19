"""Records the JPEG frame stream as is (no re-encoding) into mkv: --record PATH.mkv.

MJPEG packets go into a Matroska container byte for byte; frame time is the receive moment
(perf_counter, ms from the first frame), so the frame rate is variable. Writing runs in its own
thread through a queue: the receiver thread and the main loop never wait for the disk; when the
queue is full the packet is dropped and counted. VideoFileSource reads such a file (time from pts).
"""

import queue
import struct
import threading
from fractions import Fraction
from pathlib import Path

TIME_BASE = Fraction(1, 1000)


def jpeg_size(data: bytes) -> tuple[int, int] | None:
    """(width, height) from the JPEG header (SOFn marker) or None."""
    i, n = 2, len(data)
    while i + 9 < n:
        if data[i] != 0xFF:
            i += 1
            continue
        m = data[i + 1]
        if m in (0xD8, 0x01) or 0xD0 <= m <= 0xD7 or m == 0xFF:
            i += 1 if m == 0xFF else 2
            continue
        if 0xC0 <= m <= 0xCF and m not in (0xC4, 0xC8, 0xCC):
            h, w = struct.unpack(">HH", data[i + 5:i + 9])
            return w, h
        i += 2 + struct.unpack(">H", data[i + 2:i + 4])[0]
    return None


class StreamRecorder:
    """write(jpeg, t): any thread, never blocks. close(): flush the queue and close the file."""

    def __init__(self, path: str | Path, max_minutes: float = 20.0, queue_size: int = 600, log=print):
        self.path = Path(path)
        self.max_sec = max_minutes * 60 if max_minutes and max_minutes > 0 else 0.0
        self.log = log
        self.written = 0
        self.dropped = 0
        self.bytes = 0
        self.stopped_by_limit = False
        self._q: queue.Queue = queue.Queue(maxsize=queue_size)
        self._t0: float | None = None
        self._last_pts = -1
        self._out = None
        self._stream = None
        self._thread = threading.Thread(target=self._run, name="record", daemon=True)
        self._thread.start()

    def write(self, data: bytes, t: float) -> None:
        if self.stopped_by_limit:
            return
        if self._t0 is None:
            self._t0 = t
        if self.max_sec and t - self._t0 > self.max_sec:
            self.stopped_by_limit = True
            try:
                self._q.put_nowait(None)
            except queue.Full:
                pass  # close() will finish it
            self.log(f"Запись остановлена: достигнут предел {self.max_sec / 60:g} мин (app.record_max_minutes). "
                     "Программа работает дальше.")
            return
        pts = max(int(round((t - self._t0) * 1000)), self._last_pts + 1)
        self._last_pts = pts
        try:
            self._q.put_nowait((data, pts))
        except queue.Full:
            self.dropped += 1

    def _open(self, data: bytes) -> None:
        import av

        size = jpeg_size(data)
        if size is None:
            raise ValueError("не разобрать размер JPEG")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._out = av.open(str(self.path), "w", format="matroska")
        s = self._out.add_stream("mjpeg")
        s.width, s.height = size
        s.pix_fmt = "yuvj420p"  # the codec will not open without it; packets themselves are not re-encoded
        s.time_base = TIME_BASE
        self._stream = s

    def _run(self) -> None:
        import av

        try:
            while True:
                item = self._q.get()
                if item is None:
                    break
                data, pts = item
                if self._out is None:
                    self._open(data)
                pkt = av.Packet(data)
                pkt.stream = self._stream
                pkt.time_base = TIME_BASE
                pkt.pts = pkt.dts = pts
                self._out.mux(pkt)
                self.written += 1
                self.bytes += len(data)
                if self.written == 120:  # two seconds at 60 fps: size estimate from real data
                    rate = self.bytes / max(pts, 1) * 1000
                    self.log(f"Запись: ~{rate / 1e6:.1f} МБ/с"
                             + (f", за {self.max_sec / 60:g} мин ≈ {rate * self.max_sec / 1e9:.1f} ГБ" if self.max_sec else ""))
        except Exception as e:  # noqa: BLE001 - disk or format error: recording stops, the program keeps running
            self.log(f"Запись остановлена из-за ошибки: {type(e).__name__}: {e}")
            self.dropped += self._q.qsize()
            while not self._q.empty():  # from now on just drop, do not accumulate memory
                self._q.get_nowait()
            self.stopped_by_limit = True
        finally:
            if self._out is not None:
                try:
                    self._out.close()
                except Exception:  # noqa: BLE001
                    pass

    def close(self) -> None:
        try:
            self._q.put(None, timeout=5)
        except queue.Full:
            pass
        self._thread.join(timeout=30)
        self.log(f"Запись {self.path}: записано кадров {self.written} ({self.bytes / 1e6:.0f} МБ), "
                 f"выброшено {self.dropped}")

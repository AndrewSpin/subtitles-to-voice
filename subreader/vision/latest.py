"""A live source of compressed JPEG frames: reception in a separate thread, only the fresh frame is decoded.

If processing cannot keep up, old frames are skipped undecoded - latency does not build up.
Subclasses start the receiving thread in start(), which calls _publish(jpeg, t) on every frame
and _finish() when the stream ends, and stop it in stop().
"""

import threading
import time
from typing import Iterator

import cv2
import numpy as np


class LatestJpegSource:
    live = True
    name = "Камера"  # for error messages

    def __init__(self, log=print, max_fps: float = 0.0, silence_timeout: float = 5.0, decoder=None):
        self.log = log
        # JPEG -> frame; FrameDecoder (jpeg.py) decodes only the subtitle region
        self.decoder = decoder
        self.min_interval = 1.0 / max_fps if max_fps and max_fps > 0 else 0.0
        self.silence_timeout = silence_timeout
        self._cond = threading.Condition()
        self._latest: tuple[bytes, float] | None = None
        self._idx = 0
        self._given = 0
        self._closed = False
        self.recorder = None  # StreamRecorder (--record): writes packets as is, from the receiver thread

    def start(self) -> None:
        raise NotImplementedError

    def stop(self) -> None:
        raise NotImplementedError

    def _publish(self, data: bytes, t: float, count: int = 1) -> None:
        if self.recorder is not None:
            self.recorder.write(data, t)
        with self._cond:
            self._latest = (data, t)
            self._idx += count
            self._cond.notify_all()

    def _finish(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    def _next(self, timeout: float) -> tuple[bytes, float] | None:
        deadline = time.perf_counter() + timeout
        with self._cond:
            while self._idx == self._given and not self._closed:
                left = deadline - time.perf_counter()
                if left <= 0:
                    return None
                self._cond.wait(left)
            if self._idx == self._given:
                return None
            self._given = self._idx
            return self._latest

    def __iter__(self) -> Iterator[tuple[np.ndarray, float]]:
        """(BGR frame, arrival time perf_counter)."""
        self.start()
        got = False
        last = None
        try:
            while True:
                if last is not None and self.min_interval:  # fps limit: we wait, old frames are not decoded
                    wait = last + self.min_interval - time.perf_counter()
                    if wait > 0:
                        time.sleep(wait)
                item = self._next(timeout=self.silence_timeout)
                if item is None:
                    if not self._closed:
                        raise TimeoutError(f"{self.name} молчит {self.silence_timeout:g} с")
                    if not got:
                        raise RuntimeError(f"{self.name} закрыл поток, не прислав ни одного кадра")
                    return
                if self.decoder is not None:
                    frame = self.decoder(item[0])
                else:
                    frame = cv2.imdecode(np.frombuffer(item[0], np.uint8), cv2.IMREAD_COLOR)
                if frame is not None:
                    got = True
                    last = time.perf_counter()
                    yield frame, item[1]
        finally:
            self.stop()

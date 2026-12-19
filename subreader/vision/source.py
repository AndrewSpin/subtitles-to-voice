"""Frame source: a video file, optionally at real-time pace (camera imitation)."""

import time
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


class VideoFileSource:
    def __init__(self, path: str, realtime: bool = False):
        self.path = str(path)
        self.realtime = realtime

    def _frames(self) -> Iterator[tuple[np.ndarray, float]]:
        """mkv (including --record files): frame time comes from pts, the frame rate is variable. Time starts at 0."""
        import av

        with av.open(self.path) as c:
            s = c.streams.video[0]
            t0 = None
            for frame in c.decode(s):
                if frame.pts is None:
                    continue
                t = float(frame.pts * s.time_base)
                t0 = t if t0 is None else t0
                yield frame.to_ndarray(format="bgr24"), t - t0

    def __iter__(self) -> Iterator[tuple[np.ndarray, float]]:
        if Path(self.path).suffix.lower() == ".mkv":
            start = time.perf_counter()
            for frame, t in self._frames():
                if self.realtime:
                    delay = start + t - time.perf_counter()
                    if delay > 0:
                        time.sleep(delay)
                yield frame, t
            return
        cap = cv2.VideoCapture(self.path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Не удалось открыть видео: {self.path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        start = time.perf_counter()
        n = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    return
                t = n / fps
                n += 1
                if self.realtime:
                    delay = start + t - time.perf_counter()
                    if delay > 0:
                        time.sleep(delay)
                yield frame, t
        finally:
            cap.release()

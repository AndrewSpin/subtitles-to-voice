"""Источник кадров: видеофайл, по желанию в реальном темпе (имитация камеры)."""

import time
from typing import Iterator

import cv2
import numpy as np


class VideoFileSource:
    def __init__(self, path: str, realtime: bool = False):
        self.path = str(path)
        self.realtime = realtime

    def __iter__(self) -> Iterator[tuple[np.ndarray, float]]:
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

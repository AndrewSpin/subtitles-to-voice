"""Кадр -> устоявшийся субтитр (сырой текст)."""

import time
from dataclasses import dataclass, replace

import numpy as np

from .box import Box
from .change import ChangeDetector, signature
from .config import VisionConfig
from .detect import TextDetector, crop_line
from .ocr import Recognizer
from .roi import roi_pixels


@dataclass(frozen=True)
class RawSubtitle:
    text: str          # строки текста через "\n", в порядке чтения
    t_changed: float   # t кадра, где впервые заметили изменение
    t_settled: float   # t кадра, где субтитр признан устоявшимся
    ocr_ms: float      # time of the last OCR
    ocr_attempts: int = 1  # how many times the lines were read for this subtitle (early OCR: may exceed 1)


class SubtitleReader:
    """Кадр -> строки текста детектором (без цвета) -> когда строки устоялись, OCR.

    Где искать: область roi (задаётся при запуске мышью, меняется set_roi) или кадр ниже search_from. Смена субтитра —
    по рамкам найденных строк и маске их текста (ChangeDetector)."""

    def __init__(self, cfg: VisionConfig, recognizer: Recognizer, detector: TextDetector | None = None):
        self.cfg = cfg
        self.recognizer = recognizer
        if detector is None:
            detector = TextDetector(cfg, getattr(recognizer, "engine", None))
        self.text_detector = detector
        self.detector = ChangeDetector(cfg)
        self.ocr_runs = 0  # all OCR runs (with early OCR, trial ones too)
        self._early_prev: list[str] | None = None  # stripped lines of the previous trial OCR of this change
        self._attempts = 0
        self._t_changed: float | None = None
        self.last_boxes: list[Box] = []  # рамки строк последнего кадра (для окна предпросмотра)

    def set_roi(self, roi: tuple[float, float, float, float] | None) -> None:
        """Новая область поиска (доли кадра) прямо во время работы; None — всё ниже search_from.
        Прочитанный субтитр забывается: в новой области его читаем заново."""
        self.cfg = replace(self.cfg, roi=tuple(roi) if roi else None)
        self.detector = ChangeDetector(self.cfg)
        self._t_changed = None
        self._early_prev, self._attempts = None, 0
        self.last_boxes = []

    def _region(self, frame: np.ndarray) -> tuple[np.ndarray, int, int]:
        if self.cfg.roi:
            ox, oy, x1, y1 = roi_pixels(frame.shape, self.cfg.roi)
            return frame[oy:y1, ox:x1], ox, oy
        oy = int(frame.shape[0] * self.cfg.search_from)
        return frame[oy:], 0, oy

    def process(self, frame: np.ndarray, t: float) -> RawSubtitle | None:
        """Обработать кадр; вернуть субтитр, когда он устоялся и распознан."""
        region, ox, oy = self._region(frame)
        lines = self.text_detector.detect(region)
        boxes = [ln.box for ln in lines]
        self.last_boxes = [Box(b.x0 + ox, b.y0 + oy, b.x1 + ox, b.y1 + oy) for b in boxes]
        event = self.detector.update(signature(region, boxes, self.cfg))
        if self.detector.changed:
            self._early_prev, self._attempts = None, 0
            if self._t_changed is None:
                self._t_changed = t
        if event == "cleared":
            self._t_changed = None
            self._early_prev, self._attempts = None, 0
            return None
        early = (self.cfg.early_ocr and event is None and self.detector.pending and lines
                 and self.detector.stable >= max(1, self.cfg.early_ocr_min_stable))
        if event != "settled" and not early:
            return None
        texts, ocr_ms = self._read(region, lines)
        same = [x.strip() for x in texts]
        if early and not (same and same == self._early_prev):
            self._early_prev = same  # wait for a match on the next frame (or settled)
            return None
        if early:
            self.detector.settle()
        attempts = self._attempts
        t_changed, self._t_changed = (self._t_changed if self._t_changed is not None else t), None
        self._early_prev, self._attempts = None, 0
        if not texts:
            return None
        return RawSubtitle("\n".join(texts), t_changed, t, ocr_ms, attempts)

    def _read(self, region: np.ndarray, lines) -> tuple[list[str], float]:
        self.ocr_runs += 1
        self._attempts += 1
        t0 = time.perf_counter()
        texts = [txt for txt, _ in self.recognizer.recognize([crop_line(region, ln.quad) for ln in lines])]
        return texts, (time.perf_counter() - t0) * 1000

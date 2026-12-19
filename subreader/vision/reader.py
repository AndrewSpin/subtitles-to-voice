"""Frame -> settled subtitle (raw text)."""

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
    text: str          # text lines joined by "\n", in reading order
    t_changed: float   # t of the frame where a change was first noticed
    t_settled: float   # t of the frame where the subtitle was considered settled
    ocr_ms: float      # time of the last OCR
    ocr_attempts: int = 1  # how many times the lines were read for this subtitle (early OCR: may exceed 1)


class SubtitleReader:
    """Frame -> text lines by the detector (without color) -> once the lines have settled, OCR.

    Where to look: the roi region (set at startup with the mouse, changed by set_roi) or the frame below search_from.
    A subtitle change - by the boxes of the found lines and the mask of their text (ChangeDetector)."""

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
        self.last_boxes: list[Box] = []  # line boxes of the last frame (for the preview window)

    def set_roi(self, roi: tuple[float, float, float, float] | None) -> None:
        """A new search region (fractions of the frame) while running; None - everything below search_from.
        The subtitle already read is forgotten: in the new region we read it again."""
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
        """Process a frame; return the subtitle when it has settled and been recognized."""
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

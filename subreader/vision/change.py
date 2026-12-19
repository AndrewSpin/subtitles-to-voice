"""Детектор смены субтитра: устойчив к дрожанию камеры."""

from typing import NamedTuple

import cv2
import numpy as np

from .box import Box
from .config import VisionConfig


def text_mask(box_crop: np.ndarray, cfg: VisionConfig | None = None) -> np.ndarray:
    """Булева маска текста: пиксели заметно ярче фона, любого оттенка
    (имя говорящего цветное, поэтому по цвету не отбираем)."""
    cfg = cfg or VisionConfig()
    v = cv2.cvtColor(box_crop, cv2.COLOR_BGR2HSV)[..., 2]
    # местный фон: «открытие» стирает тонкие яркие штрихи букв и оставляет фон
    # с его градиентом и пятнами (сквозь плашку на камере просвечивает сцена)
    k = cfg.text_bg_kernel
    background = cv2.morphologyEx(v, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    return (v.astype(np.int16) - background) > cfg.text_over_median


class Signature(NamedTuple):
    geoms: np.ndarray   # (n, 4): x0, y0, x1, y1 плашек в долях размера кадра
    masks: np.ndarray   # (n, h, w) bool: уменьшенная маска текста каждой плашки


def signature(frame: np.ndarray, boxes: list[Box], cfg: VisionConfig | None = None) -> Signature | None:
    """Грубый отпечаток кадра: геометрия плашек и маска текста (расширенная и уменьшенная).

    None — плашек нет."""
    if not boxes:
        return None
    cfg = cfg or VisionConfig()
    H, W = frame.shape[:2]
    kernel = np.ones((cfg.sig_dilate, cfg.sig_dilate), np.uint8)
    geoms, masks = [], []
    for b in boxes:
        m = text_mask(b.crop(frame), cfg).astype(np.uint8)
        m = cv2.dilate(m, kernel)
        small = cv2.resize(m, cfg.sig_size, interpolation=cv2.INTER_AREA) > 0
        geoms.append((b.x0 / W, b.y0 / H, b.x1 / W, b.y1 / H))
        masks.append(small)
    return Signature(np.array(geoms, dtype=float), np.array(masks))


class ChangeDetector:
    """update(signature) -> None | "settled" | "cleared".

    settled — отпечаток сменился и затем stable_frames кадров подряд не менялся;
    cleared — плашки исчезли. Атрибут `changed` — на последнем кадре замечено изменение."""

    def __init__(self, cfg: VisionConfig | None = None):
        self.cfg = cfg or VisionConfig()
        self._prev: Signature | None = None
        self._stable = 0
        self._pending = False
        self.changed = False

    @property
    def stable(self) -> int:
        """How many frames in a row the signature has not changed (since the last change)."""
        return self._stable

    @property
    def pending(self) -> bool:
        """A change was seen and "settled" has not been emitted yet."""
        return self._pending

    def settle(self) -> None:
        """Treat the change as handled early (early OCR): no "settled" will follow for it."""
        self._pending = False

    def _differs(self, a: Signature, b: Signature) -> bool:
        if len(a.geoms) != len(b.geoms):
            return True
        if np.abs(a.geoms - b.geoms).max() > self.cfg.geometry_tolerance:
            return True
        union = np.count_nonzero(a.masks | b.masks)
        if union == 0:
            return False
        return np.count_nonzero(a.masks ^ b.masks) / union > self.cfg.change_threshold

    def update(self, sig: Signature | None) -> str | None:
        prev, self._prev = self._prev, sig
        self.changed = False
        if sig is None:
            self._pending = False
            self._stable = 0
            return "cleared" if prev is not None else None
        if prev is None or self._differs(prev, sig):
            self.changed = True
            self._stable = 0
            self._pending = True
            return None
        self._stable += 1
        if self._pending and self._stable >= self.cfg.stable_frames:
            self._pending = False
            return "settled"
        return None

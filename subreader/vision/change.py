"""Subtitle change detector: robust to camera shake."""

from typing import NamedTuple

import cv2
import numpy as np

from .box import Box
from .config import VisionConfig


def text_mask(box_crop: np.ndarray, cfg: VisionConfig | None = None) -> np.ndarray:
    """A boolean text mask: pixels noticeably brighter than the background, of any hue
    (the speaker name is colored, so we do not select by color)."""
    cfg = cfg or VisionConfig()
    v = cv2.cvtColor(box_crop, cv2.COLOR_BGR2HSV)[..., 2]
    # local background: "opening" erases thin bright letter strokes and leaves the background
    # with its gradient and spots (the scene shows through the plate on the camera)
    k = cfg.text_bg_kernel
    background = cv2.morphologyEx(v, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    return (v.astype(np.int16) - background) > cfg.text_over_median


class Signature(NamedTuple):
    geoms: np.ndarray   # (n, 4): x0, y0, x1, y1 of the plates as fractions of the frame size
    masks: np.ndarray   # (n, h, w) bool: the downscaled text mask of each plate


def signature(frame: np.ndarray, boxes: list[Box], cfg: VisionConfig | None = None) -> Signature | None:
    """A coarse frame fingerprint: the plate geometry and the text mask (dilated and downscaled).

    None - no plates."""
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

    settled - the fingerprint changed and then did not change for stable_frames frames in a row;
    cleared - the plates disappeared. The `changed` attribute - a change was noticed on the last frame."""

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

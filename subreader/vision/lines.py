"""Текст внутри плашки: маска ярких пикселей и нарезка на строки."""

import cv2
import numpy as np

from .box import runs
from .config import VisionConfig


def text_mask(box_crop: np.ndarray, cfg: VisionConfig | None = None) -> np.ndarray:
    """Булева маска текста: пиксели заметно ярче фона плашки, любого оттенка
    (имя говорящего цветное, поэтому по цвету не отбираем)."""
    cfg = cfg or VisionConfig()
    v = cv2.cvtColor(box_crop, cv2.COLOR_BGR2HSV)[..., 2]
    # местный фон: «открытие» стирает тонкие яркие штрихи букв и оставляет фон
    # плашки с его градиентом и пятнами (сквозь плашку на камере просвечивает сцена)
    k = cfg.text_bg_kernel
    background = cv2.morphologyEx(v, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    return (v.astype(np.int16) - background) > cfg.text_over_median


def split_lines(box_crop: np.ndarray, cfg: VisionConfig | None = None) -> list[np.ndarray]:
    """Вырезки строк текста (с отступом), сверху вниз."""
    cfg = cfg or VisionConfig()
    m = text_mask(box_crop, cfg).astype(np.uint8)
    out = []
    for a, b in runs(m.sum(1) > cfg.line_min_pixels, cfg.line_min_height, cfg.line_max_gap):
        xs = np.flatnonzero(m[a:b].sum(0) > 0)
        if len(xs) == 0:
            continue
        pad = int((b - a) * cfg.line_pad)
        out.append(box_crop[max(0, a - pad):min(len(box_crop), b + pad),
                            max(0, xs[0] - pad):min(box_crop.shape[1], xs[-1] + pad)])
    return out

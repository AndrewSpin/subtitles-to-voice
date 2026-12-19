"""Выравнивание наклона камеры: телефон на штативе редко стоит идеально ровно.

Даже 0,5–1° наклона на широкой плашке дают перекос 15–30 px: щель между двумя
плашками и промежутки между строками текста идут наискосок, и проекции по
строкам их не видят. Угол оцениваем по нижнему краю плашки и поворачиваем кадр.
"""

import cv2
import numpy as np

from .config import VisionConfig


def estimate_tilt(frame: np.ndarray, cfg: VisionConfig) -> float | None:
    """Наклон плашки в градусах (минус — правый край выше) или None, если плашки нет."""
    s = cfg.analysis_scale
    small = frame if s == 1 else cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    H, W = small.shape[:2]
    y0 = int(H * cfg.search_from)
    hsv = cv2.cvtColor(small[y0:], cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, np.array(cfg.box_hsv_low), np.array(cfg.box_hsv_high)) > 0
    cols = np.flatnonzero(m.mean(0) > 0.08)
    if len(cols) < W * cfg.col_min_width:
        return None
    sub = m[:, cols]
    bottom = sub.shape[0] - 1 - np.argmax(sub[::-1], axis=0)  # нижний пиксель плашки в столбце
    x, y = cols.astype(float), bottom.astype(float)
    for _ in range(3):  # отбросить столбцы, где снизу торчит что-то постороннее
        k, b = np.polyfit(x, y, 1)
        r = np.abs(y - (k * x + b))
        keep = r < max(2.0, float(np.median(r)) * 2.5)
        if keep.sum() < W * cfg.col_min_width:
            return None
        x, y = x[keep], y[keep]
    k, _ = np.polyfit(x, y, 1)
    return float(np.degrees(np.arctan(k)))


def rotate(frame: np.ndarray, angle_deg: float) -> np.ndarray:
    """Повернуть кадр вокруг центра (положительный угол — по часовой стрелке на экране)."""
    if angle_deg == 0:
        return frame
    h, w = frame.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), -angle_deg, 1.0)
    return cv2.warpAffine(frame, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


class TiltTracker:
    """Сглаженный угол наклона: камера почти не двигается, а единичные оценки шумят."""

    def __init__(self, alpha: float = 0.2, max_jump: float = 1.0, accept_after: int = 10):
        self.alpha = alpha
        self.max_jump = max_jump          # оценка дальше этого от текущей — выброс
        self.accept_after = accept_after  # ...но столько выбросов подряд — камеру повернули
        self.angle = 0.0
        self._have = False
        self._outliers = 0

    def update(self, est: float | None) -> float:
        if est is None:
            return self.angle
        if not self._have:
            self.angle, self._have = est, True
        elif abs(est - self.angle) > self.max_jump:
            self._outliers += 1
            if self._outliers >= self.accept_after:
                self.angle, self._outliers = est, 0
        else:
            self._outliers = 0
            self.angle += self.alpha * (est - self.angle)
        return self.angle

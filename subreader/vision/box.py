"""Поиск плашек субтитров по цвету."""

from dataclasses import dataclass

import cv2
import numpy as np

from .config import VisionConfig


@dataclass(frozen=True)
class Box:
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    def crop(self, frame: np.ndarray) -> np.ndarray:
        return frame[self.y0:self.y1, self.x0:self.x1]


def runs(flags, min_len: int, max_gap: int = 0) -> list[tuple[int, int]]:
    """Отрезки [a, b) подряд идущих True; разрывы до max_gap склеиваются."""
    out, start, gap, end = [], None, 0, 0
    for i, f in enumerate(list(flags) + [False] * (max_gap + 1)):
        if f:
            if start is None:
                start = i
            gap = 0
            end = i
        elif start is not None:
            gap += 1
            if gap > max_gap:
                if end - start + 1 >= min_len:
                    out.append((start, end + 1))
                start = None
    return out


def _grow(soft: np.ndarray, a: int, b: int, c0: int, c1: int, cfg: VisionConfig) -> tuple[int, int, int, int]:
    """Дотянуть левый и правый края плашки по мягкой маске (только вбок: по высоте
    плашки друг под другом, и растягивание вверх склеило бы соседние)."""
    W = soft.shape[1]
    cols = soft[a:b].mean(0) > cfg.col_fill
    for g0, g1 in runs(cols, 1, int(W * cfg.col_max_gap)):
        if g0 <= c1 and g1 >= c0:  # отрезок, перекрывающий найденную плашку
            c0, c1 = min(c0, g0), max(c1, g1)
    return a, b, c0, c1


def find_boxes(frame: np.ndarray, cfg: VisionConfig | None = None) -> list[Box]:
    """Плашки субтитров в координатах полного кадра, сверху вниз.

    Плашку находим по строгому цвету в нижней части кадра, затем дотягиваем
    её края по мягкому цвету (только вдоль найденной плашки, чтобы синеватый
    фон рядом не становился отдельной плашкой).
    """
    cfg = cfg or VisionConfig()
    s = cfg.analysis_scale
    small = frame if s == 1 else cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    H, W = small.shape[:2]
    y0 = int(H * cfg.search_from)
    top = max(0, y0 - H // 10)  # запас сверху для дотягивания
    hsv = cv2.cvtColor(small[top:], cv2.COLOR_BGR2HSV)
    soft = cv2.inRange(hsv, np.array(cfg.box_grow_low), np.array(cfg.box_grow_high)) > 0
    m = cv2.inRange(hsv[y0 - top:], np.array(cfg.box_hsv_low), np.array(cfg.box_hsv_high)) > 0
    boxes = []
    counts = m.sum(1)
    # для поиска щели между плашками буквы считаем частью плашки: горизонтальное
    # «закрытие» заливает буквы (узкие промежутки между пикселями плашки), а в щели
    # пиксели плашки редкие и не сливаются
    k = max(3, int(W * cfg.letter_fill))
    filled = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((1, k), np.uint8)).sum(1)
    for a0, b0 in runs(counts > W * cfg.row_fill, cfg.row_min_height, cfg.row_max_gap):
        # две плашки друг под другом разделены тонкой щелью: строки, где цвета
        # плашки намного меньше, чем в среднем по полосе, режут полосу
        part = filled[a0:b0].astype(float)
        w = cfg.row_min_height
        n = len(part)
        # строка-щель: заметно беднее цветом плашки, чем и строки выше, и строки ниже
        # (сравнение с соседями, а не с максимумом полосы: узкая плашка над широкой
        # иначе целиком ушла бы ниже порога)
        padded = np.concatenate([np.zeros(w), part, np.zeros(w)])
        win = np.lib.stride_tricks.sliding_window_view(padded, w + 1).max(1)  # max по окну [i-w+w, i+w]
        above, below = win[:n], win[w:w + n]
        solid = part >= cfg.row_split_ratio * np.minimum(above, below)
        for da, db in runs(solid, cfg.row_min_height, 0):
            a, b = a0 + da + y0 - top, a0 + db + y0 - top
            cols = m[a - (y0 - top):b - (y0 - top)].mean(0) > cfg.col_fill
            for c0, c1 in runs(cols, int(W * cfg.col_min_width), int(W * cfg.col_max_gap)):
                if b - a > H * cfg.max_box_height:
                    continue  # панель меню, а не субтитр
                ga, gb, gc0, gc1 = _grow(soft, a, b, c0, c1, cfg)
                boxes.append(Box(round(gc0 / s), round((top + ga) / s), round(gc1 / s), round((top + gb) / s)))
    return _merge(boxes)


def _merge(boxes: list[Box]) -> list[Box]:
    """После дотягивания соседние куски одной плашки могут перекрыться — склеить."""
    out: list[Box] = []
    for bx in boxes:
        for i, o in enumerate(out):
            if bx.x0 < o.x1 and o.x0 < bx.x1 and bx.y0 < o.y1 and o.y0 < bx.y1:
                out[i] = Box(min(o.x0, bx.x0), min(o.y0, bx.y0), max(o.x1, bx.x1), max(o.y1, bx.y1))
                break
        else:
            out.append(bx)
    return sorted(out, key=lambda b: (b.y0, b.x0))

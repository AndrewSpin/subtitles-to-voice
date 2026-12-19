"""Ручная область поиска субтитров: вне неё ничего не ищем. Задаётся при каждом запуске
(мышью или --roi), в config.yaml не хранится."""

def roi_pixels(shape: tuple[int, ...], roi: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
    """Доли кадра (x0, y0, x1, y1) -> пиксели, упорядочено и в пределах кадра."""
    h, w = shape[:2]
    x0, x1 = sorted((min(max(roi[0], 0.0), 1.0), min(max(roi[2], 0.0), 1.0)))
    y0, y1 = sorted((min(max(roi[1], 0.0), 1.0), min(max(roi[3], 0.0), 1.0)))
    return round(x0 * w), round(y0 * h), round(x1 * w), round(y1 * h)


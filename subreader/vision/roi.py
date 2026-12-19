"""A manual subtitle search region: nothing is searched outside it. Set on every run
(with the mouse or --roi), not stored in config.yaml."""

def roi_pixels(shape: tuple[int, ...], roi: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
    """Fractions of the frame (x0, y0, x1, y1) -> pixels, ordered and within the frame."""
    h, w = shape[:2]
    x0, x1 = sorted((min(max(roi[0], 0.0), 1.0), min(max(roi[2], 0.0), 1.0)))
    y0, y1 = sorted((min(max(roi[1], 0.0), 1.0), min(max(roi[3], 0.0), 1.0)))
    return round(x0 * w), round(y0 * h), round(x1 * w), round(y1 * h)


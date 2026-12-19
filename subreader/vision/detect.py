"""Text lines in a frame by a neural detector (RapidOCR, DBNet) - without relying on color.

The plate color on a camera depends on room lighting, exposure and what
shows through the semi-transparent plate, so the lines are found by a detector
trained to find text on any background. Camera tilt is not straightened separately:
the detector returns a rotated quadrilateral of the line, crop_line straightens it.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from .box import Box
from .config import VisionConfig


@dataclass(eq=False)
class TextLine:
    quad: np.ndarray  # (4, 2) float32: top-left, top-right, bottom-right, bottom-left
    box: Box          # bounding rectangle

    @property
    def height(self) -> float:
        q = self.quad
        return float(np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2


def order_lines(lines: list[TextLine]) -> list[TextLine]:
    """Top to bottom; lines at the same height (centers closer than half the height) - left to right."""
    rows: list[list[TextLine]] = []
    for ln in sorted(lines, key=lambda l: (l.box.y0 + l.box.y1) / 2):
        cy = (ln.box.y0 + ln.box.y1) / 2
        if rows:
            last = rows[-1][0]
            if abs(cy - (last.box.y0 + last.box.y1) / 2) < 0.5 * min(ln.height, last.height):
                rows[-1].append(ln)
                continue
        rows.append([ln])
    return [ln for row in rows for ln in sorted(row, key=lambda l: l.box.x0)]


def crop_line(img: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Cut a line out by the quadrilateral and straighten it (removes camera tilt)."""
    q = np.asarray(quad, np.float32)
    w = int(round(max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3]))))
    h = int(round(max(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1]))))
    w, h = max(w, 1), max(h, 1)
    dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    m = cv2.getPerspectiveTransform(q, dst)
    return cv2.warpPerspective(img, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


class TextDetector:
    def __init__(self, cfg: VisionConfig | None = None, engine=None):
        self.cfg = cfg or VisionConfig()
        if engine is None:
            from .ocr import make_engine

            engine = make_engine(self.cfg)
        self.engine = engine

    def detect(self, img: np.ndarray) -> list[TextLine]:
        """Text lines in an image (in its coordinates), in reading order."""
        r = self.engine(img, use_det=True, use_cls=False, use_rec=False)
        if r.boxes is None or len(r.boxes) == 0:
            return []
        H, W = img.shape[:2]
        lines = []
        for q in r.boxes:
            q = np.asarray(q, np.float32)
            x0, y0 = np.floor(q.min(0)).astype(int)
            x1, y1 = np.ceil(q.max(0)).astype(int)
            ln = TextLine(q, Box(max(0, x0), max(0, y0), min(W, x1), min(H, y1)))
            if ln.height >= self.cfg.line_min_height:
                lines.append(ln)
        return order_lines(lines)

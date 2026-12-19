from pathlib import Path

import cv2
import numpy as np
import pytest

from subreader.vision.config import VisionConfig
from subreader.vision.reader import SubtitleReader
from subreader.vision.roi import roi_pixels

FRAMES = Path(__file__).parent.parent / "fixtures" / "frames"


class NoOcr:
    def recognize(self, lines):
        return [("текст", 0.99)] if lines else []


def test_roi_from_config_list():
    assert VisionConfig.from_dict({"roi": [0.1, 0.5, 0.9, 0.9]}).roi == (0.1, 0.5, 0.9, 0.9)
    assert VisionConfig().roi is None


def test_roi_pixels_clamped_and_ordered():
    assert roi_pixels((1080, 1920), (0.1, 0.5, 0.9, 1.2)) == (192, 540, 1728, 1080)
    assert roi_pixels((1080, 1920), (0.9, 0.9, 0.1, 0.5)) == (192, 540, 1728, 972)


def test_box_outside_roi_ignored():
    # the t52.75 subtitle at y~724-886; the region is the upper half of the frame
    cfg = VisionConfig.from_dict({"roi": [0.0, 0.0, 1.0, 0.5]})
    r = SubtitleReader(cfg, NoOcr())
    frame = cv2.imread(str(FRAMES / "t52.75.jpg"))
    for i in range(6):
        assert r.process(frame, i / 30) is None
    assert r.last_boxes == []


def test_box_inside_roi_found_in_full_frame_coordinates():
    cfg = VisionConfig.from_dict({"roi": [0.05, 0.6, 0.95, 0.9]})
    r = SubtitleReader(cfg, NoOcr())
    frame = cv2.imread(str(FRAMES / "t52.75.jpg"))
    out = [r.process(frame, i / 30) for i in range(6)]
    assert any(o is not None for o in out)
    # text line boxes (not plates) in full-frame coordinates; plate t52.75: (230, 722, 1692, 886)
    assert len(r.last_boxes) == 2
    b = r.last_boxes[0]
    assert 230 <= b.x0 < 500 and 722 <= b.y0 < 800


def test_roi_ignores_search_from():
    # the region is entirely above search_from (0.5): the search covers the whole region
    cfg = VisionConfig.from_dict({"roi": [0.0, 0.62, 1.0, 0.9], "search_from": 0.9})
    r = SubtitleReader(cfg, NoOcr())
    r.process(cv2.imread(str(FRAMES / "t52.75.jpg")), 0.0)
    assert len(r.last_boxes) == 2  # two subtitle lines



class ShapeDetector:
    """Remembers the size of the region in which lines were searched."""

    def __init__(self):
        self.shapes = []

    def detect(self, region):
        self.shapes.append(region.shape[:2])
        return []


def test_set_roi_changes_search_region_on_the_fly():
    det = ShapeDetector()
    r = SubtitleReader(VisionConfig.from_dict({"search_from": 0.5}), NoOcr(), det)
    frame = np.zeros((1080, 1920, 3), np.uint8)
    r.process(frame, 0.0)
    r.set_roi((0.1, 0.2, 0.6, 0.7))
    r.process(frame, 0.1)
    r.set_roi(None)  # without a region - everything below search_from again
    r.process(frame, 0.2)
    assert det.shapes == [(540, 1920), (540, 960), (540, 1920)]
    assert r.cfg.roi is None


def test_set_roi_forgets_previous_subtitle():
    # after the region changes the same text is recognized again (otherwise it would count as "already read")
    r = SubtitleReader(VisionConfig.from_dict({"search_from": 0.5}), NoOcr())
    frame = cv2.imread(str(FRAMES / "t52.75.jpg"))
    assert len([o for o in (r.process(frame, i / 30) for i in range(6)) if o]) == 1
    r.set_roi((0.05, 0.6, 0.95, 0.9))
    assert len([o for o in (r.process(frame, 1 + i / 30) for i in range(6)) if o]) == 1

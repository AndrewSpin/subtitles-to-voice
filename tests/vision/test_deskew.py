from pathlib import Path

import cv2
import numpy as np
import pytest

from subreader.vision.config import VisionConfig
from subreader.vision.deskew import TiltTracker, estimate_tilt, rotate

FRAMES = Path(__file__).parent.parent / "fixtures" / "frames"
CFG = VisionConfig.from_dict({"search_from": 0.35})


def synthetic(angle_deg: float) -> np.ndarray:
    """Чёрный кадр с плашкой цвета субтитров, повёрнутый на angle_deg."""
    img = np.zeros((1080, 1920, 3), np.uint8)
    box = np.uint8([[[118, 100, 130]]])  # HSV плашки
    img[600:690, 300:1600] = cv2.cvtColor(box, cv2.COLOR_HSV2BGR)[0, 0]
    return rotate(img, angle_deg)


@pytest.mark.parametrize("angle", [-1.0, -0.5, 0.0, 0.7])
def test_estimate_recovers_synthetic_angle(angle):
    est = estimate_tilt(synthetic(angle), CFG)
    assert est == pytest.approx(angle, abs=0.15)


def test_rotate_back_levels_the_box():
    img = synthetic(-0.8)
    est = estimate_tilt(img, CFG)
    assert abs(estimate_tilt(rotate(img, -est), CFG)) < 0.1


def test_no_box_no_estimate():
    assert estimate_tilt(np.zeros((1080, 1920, 3), np.uint8), CFG) is None


@pytest.mark.parametrize("name", ["live_026", "live_two_boxes", "live_three_boxes", "t52.75"])
def test_real_frames_tilted_about_half_degree(name):
    est = estimate_tilt(cv2.imread(str(FRAMES / f"{name}.jpg")), CFG)
    assert -0.8 < est < -0.4


def test_tracker_smooths_and_keeps_last_angle():
    t = TiltTracker(alpha=0.5)
    assert t.angle == 0.0
    t.update(-1.0)
    assert t.angle == pytest.approx(-1.0)  # первое измерение принимается сразу
    t.update(0.0)
    assert t.angle == pytest.approx(-0.5)
    t.update(None)  # нет плашки — угол не меняется
    assert t.angle == pytest.approx(-0.5)


def test_tracker_ignores_outliers():
    t = TiltTracker(alpha=0.5, max_jump=1.0)
    t.update(-0.6)
    t.update(4.0)  # мусор: край чего-то наклонного в кадре
    assert t.angle == pytest.approx(-0.6)


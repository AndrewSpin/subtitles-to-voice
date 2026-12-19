"""Subtitle lines by a neural text detector - without the plate color.

Frames: a game recording (t*), a live camera via scrcpy with auto exposure (live_*),
IP Webcam with fixed exposure (ipcam_*) - different scenes and lighting.
"""

import difflib
from pathlib import Path

import cv2
import numpy as np
import pytest

from subreader.text.processor import SubtitleProcessor, _is_caps_line, _is_foreign_line
from subreader.vision.config import VisionConfig
from subreader.vision.detect import TextDetector, TextLine, crop_line, order_lines
from subreader.vision.box import Box
from subreader.vision.ocr import Recognizer, make_engine

FRAMES = Path(__file__).parent.parent / "fixtures" / "frames"
CFG = VisionConfig()


def load(name):
    img = cv2.imread(str(FRAMES / f"{name}.jpg"))
    assert img is not None, name
    return img


def norm(s):
    return "".join(s.split()).casefold()


def similar(a, b):
    return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()


@pytest.fixture(scope="module")
def engine():
    return make_engine(CFG)


@pytest.fixture(scope="module")
def read(engine):
    det, rec = TextDetector(CFG, engine), Recognizer(CFG, engine)

    def _read(name):
        img = load(name)
        # a recording: subtitles in the lower half; a camera: the TV in the upper part of the frame
        top = int(img.shape[0] * (0.5 if name.startswith("t") else 0.3))
        region = img[top:]
        return [t for t, _ in rec.recognize([crop_line(region, ln.quad) for ln in det.detect(region)])]
    return _read


def speakable(lines):
    """Lines that passed the menu hint filters (capitals) and the non-Russian text filter."""
    return [ln for ln in lines if not _is_caps_line(ln) and not _is_foreign_line(ln)]


def subtitle_lines(lines):
    """What reaches speech (the menu hint and non-Russian text filters)."""
    return [u.text for u in SubtitleProcessor().process("\n".join(lines))]


# --- pure functions ---

def quad(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)


def test_order_lines_top_to_bottom_then_left_to_right():
    a = TextLine(quad(500, 100, 900, 140), Box(500, 100, 900, 140))
    b = TextLine(quad(100, 104, 400, 142), Box(100, 104, 400, 142))   # the same line, further left
    c = TextLine(quad(200, 160, 800, 200), Box(200, 160, 800, 200))
    assert order_lines([c, a, b]) == [b, a, c]


def test_crop_line_straightens_tilted_line():
    img = np.zeros((300, 600, 3), np.uint8)
    pts = cv2.boxPoints(((300, 150), (400, 40), 5.0))  # a 400x40 line, tilt 5 degrees
    cv2.fillPoly(img, [pts.astype(np.int32)], (255, 255, 255))
    # vertex order as in the detector: top-left, clockwise
    s = pts.sum(1); d = np.diff(pts, axis=1).ravel()
    q = np.array([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]], np.float32)
    out = crop_line(img, q)
    assert abs(out.shape[1] - 400) <= 3 and abs(out.shape[0] - 40) <= 3
    assert out.mean() > 240  # exactly the line is cut out, without black background in the corners


# --- real frames ---

@pytest.mark.parametrize("name, expected", [
    ("t24.74", ["Джейсон: Успокоишь подружку?", "Работники: Прекращай, лошара!"]),
    ("t08.31", ["Работники: Погоди... Что такое?"]),
    ("t23.68", ["Работники: [По-испански] Эй, отвечай!"]),
    ("live_two_boxes", ["Работники: Твою мать...", "Лусия: Как у него вена вздулась."]),
    ("live_027", ["Лусия: Хорошо. Боже."]),
    ("live_dark_box", ["Местные жительницы: Э-э-э... Тебе чем-то помочь?"]),
    ("ipcam_dark_scene", ["Местные жительницы: Чем же тебя жизнь обидела,", "что ты такое себе позволяешь?"]),
    ("ipcam_two_lines", ["Местные жительницы: Ты чего лезешь?", "Я трахнула твоего папашу, что ли?"]),
    ("ipcam_wide", ["Местные жительницы: Думаешь,", "достаточно каждый день мыться и приятно пахнуть,"]),
])
def test_reads_subtitle_lines_in_order(read, name, expected):
    got = speakable(read(name))  # the frame may also hold answer choices (ПРИГРОЗИТЬ) - the filters drop them
    assert len(got) == len(expected), got
    for g, e in zip(got, expected):
        assert similar(g, e) > 0.9, (g, e)


def test_three_stacked_boxes(read):
    got = speakable(read("live_three_boxes"))
    assert similar(got[0], "Работники: Твою мать...") > 0.9
    assert similar(got[1], "Лусия: Как у него вена вздулась.") > 0.9
    assert similar(" ".join(got[2:]), "Работники: Как тебе такое? Ты мне портишь настроение, а я буду тебе.") > 0.9


def test_three_line_box(read):
    assert similar(" ".join(speakable(read("live_three_lines"))),
                   "Работники: Какие мы крутые! Знаешь, кто еще из себя крутых строил? "
                   "Клуб «Малибу», а я их уничтожил, блядь!") > 0.9


# t03.45, t27.50 are not here: the game's SMS notification in the corner ("Звонок завершен") is Russian text;
# the manual search region (vision.roi) drops it, see test_roi_excludes_corner_notification
@pytest.mark.parametrize("name", ["t05.50", "live_menu", "ipcam_menu"])
def test_nothing_spoken_without_subtitles(read, name):
    # text may be in the frame (menus, hints, signs), but it does not reach speech
    assert subtitle_lines(read(name)) == []


# --- SubtitleReader on the detector ---

def test_reader_reads_tilted_camera_frame_without_colour(engine):
    # a camera at an angle, the plate in shadow and in bright sun - without color settings
    from subreader.vision.reader import SubtitleReader

    reader = SubtitleReader(VisionConfig.from_dict({"search_from": 0.3}), Recognizer(CFG, engine),
                            TextDetector(CFG, engine))
    img = load("ipcam_dark_scene")
    got = [r for r in (reader.process(img, i / 30) for i in range(6)) if r]
    assert len(got) == 1
    assert got[0].text == "Местные жительницы: Чем же тебя жизнь обидела,\nчто ты такое себе позволяешь?"
    assert len(reader.last_boxes) == 2 and all(b.y0 > 1080 * 0.3 for b in reader.last_boxes)


def test_reader_ignores_detector_jitter(engine):
    # the same subtitle, the frame shifted by a couple of pixels (camera shake) - no repeated OCR
    from subreader.vision.reader import SubtitleReader

    reader = SubtitleReader(VisionConfig.from_dict({"search_from": 0.3}), Recognizer(CFG, engine),
                            TextDetector(CFG, engine))
    img = load("ipcam_two_lines")
    shifted = np.roll(img, (2, 3), axis=(0, 1))
    for i in range(12):
        reader.process(img if i % 2 else shifted, i / 30)
    assert reader.ocr_runs == 1


def test_roi_excludes_corner_notification(engine):
    # a region around the subtitle position (selected with the mouse: --select-roi); the notification at bottom right is outside it
    from subreader.vision.reader import SubtitleReader

    cfg = VisionConfig.from_dict({"roi": [0.1, 0.55, 0.75, 0.95]})
    reader = SubtitleReader(cfg, Recognizer(CFG, engine), TextDetector(CFG, engine))
    img = load("t03.45")
    assert [r for r in (reader.process(img, i / 30) for i in range(6)) if r] == []
    assert reader.last_boxes == []

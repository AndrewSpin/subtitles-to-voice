"""Tests of the subtitle reader and the video source on frames from tests/fixtures/frames."""

from pathlib import Path

import cv2
import pytest

from subreader.vision.config import VisionConfig
from subreader.vision.ocr import Recognizer

FRAMES = Path(__file__).parent.parent / "fixtures" / "frames"
CFG = VisionConfig()


def load(name):
    img = cv2.imread(str(FRAMES / f"{name}.jpg"))
    assert img is not None, name
    return img


@pytest.fixture(scope="module")
def rec():
    return Recognizer(CFG)


def test_reader_settles_once_on_static_frame(rec):
    from subreader.vision.reader import SubtitleReader

    reader = SubtitleReader(CFG, rec)
    img = load("t52.75")
    results = [reader.process(img, i / 30) for i in range(10)]
    got = [r for r in results if r]
    assert len(got) == 1 and reader.ocr_runs == 1
    assert got[0].text.startswith("Лусия: Я видела") and "\n" in got[0].text
    assert got[0].t_changed == 0 and got[0].t_settled == pytest.approx(3 / 30)
    # the plate disappeared - no new run needed; then it appeared again - once more
    empty = load("t03.45")
    assert reader.process(empty, 1.0) is None
    results = [reader.process(img, 2 + i / 30) for i in range(10)]
    assert len([r for r in results if r]) == 1


def test_video_source_reads_frames(tmp_path):
    import numpy as np

    from subreader.vision.source import VideoFileSource

    p = str(tmp_path / "c.avi")
    w = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    for _ in range(5):
        w.write(np.zeros((48, 64, 3), np.uint8))
    w.release()
    frames = list(VideoFileSource(p, realtime=False))
    assert len(frames) == 5 and frames[1][1] == pytest.approx(0.1)


# --- early OCR ---

def reader_with(rec, **kw):
    from subreader.vision.reader import SubtitleReader

    return SubtitleReader(VisionConfig.from_dict(kw), rec)


def first_result(reader, frames):
    for i, fr in enumerate(frames):
        r = reader.process(fr, i / 30)
        if r:
            return i, r
    return None, None


def test_early_ocr_off_is_as_before(rec):
    r = reader_with(rec)
    i, got = first_result(r, [load("t52.75")] * 10)
    assert i == 3 and r.ocr_runs == 1 and got.ocr_attempts == 1


@pytest.mark.parametrize("min_stable", [1, 2])
def test_early_ocr_returns_on_min_stable_plus_one(rec, min_stable):
    r = reader_with(rec, early_ocr=True, early_ocr_min_stable=min_stable)
    i, got = first_result(r, [load("t52.75")] * 10)
    assert i == min_stable + 1  # earlier than stable_frames (3)
    assert got.text.startswith("Лусия: Я видела") and got.t_changed == 0
    assert got.ocr_attempts == 2 and r.ocr_runs == 2
    # the same subtitle is not returned again
    assert [x for x in (r.process(load("t52.75"), 1 + k / 30) for k in range(8)) if x] == []


def test_early_ocr_same_text_as_normal(rec):
    off = first_result(reader_with(rec), [load("t52.75")] * 6)[1]
    on = first_result(reader_with(rec, early_ocr=True), [load("t52.75")] * 6)[1]
    assert on.text == off.text


def test_early_ocr_changing_text_not_returned_before_match(rec):
    a, b = load("t52.75"), load("t08.31")
    r = reader_with(rec, early_ocr=True)

    def run(frames):
        return [i for i, fr in enumerate(frames) if r.process(fr, i / 30)]

    # the subtitle changed before repeating on two frames in a row: the first one is never returned
    assert run([a, a, b, b, b, b]) == [4]
    r2 = reader_with(rec, early_ocr=True)
    got = [i for i, fr in enumerate([a, a, a, b, b, b, b]) if r2.process(fr, i / 30)]
    assert got == [2, 5]  # each one on the second identical OCR after its change

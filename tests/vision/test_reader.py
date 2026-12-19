"""Тесты читателя субтитров и источника видео на кадрах из tests/fixtures/frames."""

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
    # плашка исчезла — новый запуск не нужен; потом снова появилась — снова один раз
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

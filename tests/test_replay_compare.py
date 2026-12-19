"""tools/replay_compare.py on a synthetic video made of fixture frames (three different subtitles, the first repeated inside the duplicate window)."""

import importlib.util
from pathlib import Path

import cv2
import pytest

from subreader.vision.config import VisionConfig
from subreader.vision.ocr import Recognizer
from subreader.vision.record import StreamRecorder

ROOT = Path(__file__).parent.parent
FRAMES = ROOT / "tests" / "fixtures" / "frames"


@pytest.fixture(scope="module")
def tool():
    spec = importlib.util.spec_from_file_location("replay_compare", ROOT / "tools" / "replay_compare.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    path = tmp_path_factory.mktemp("rec") / "clip.mkv"
    r = StreamRecorder(path, log=lambda m: None)
    t = 0.0
    for name, sec in [("t03.45", 1.0), ("t52.75", 1.5), ("t03.45", 1.0), ("t08.31", 1.5), ("t03.45", 0.5)]:
        data = cv2.imencode(".jpg", cv2.imread(str(FRAMES / f"{name}.jpg")))[1].tobytes()
        for _ in range(int(sec * 30)):
            r.write(data, 100.0 + t)
            t += 1 / 30
    r.close()
    return str(path)


@pytest.fixture(scope="module")
def rec():
    return Recognizer(VisionConfig())


def test_parse_variant(tool):
    name, cfg = tool.parse_variant("fast:early_ocr=true,stable_frames=2", VisionConfig())
    assert name == "fast" and cfg.early_ocr is True and cfg.stable_frames == 2
    assert tool.parse_variant("base", VisionConfig())[0] == "base"
    with pytest.raises(SystemExit):
        tool.parse_variant("x:нет_такой=1", VisionConfig())


def test_identical_variants_give_same_replies(tool, video, rec):
    cfg = VisionConfig()
    a = tool.run_variant("a", video, cfg, rec)
    b = tool.run_variant("b", video, cfg, rec)
    assert len(a.replies) == 3 and a.frames == 165
    assert tool.match_replies(a.replies, b.replies) == ([], [])
    lines = tool.report([a, b])
    assert "реплики те же" in lines[-1] and "реплик 3" in lines[0]


def test_early_variant_settles_sooner_same_texts(tool, video, rec):
    base = VisionConfig()
    a = tool.run_variant("base", video, base, rec)
    e = tool.run_variant("early", video, VisionConfig(early_ocr=True), rec)
    assert tool.match_replies(a.replies, e.replies) == ([], [])
    assert max(x.settle_ms for x in e.replies) < min(x.settle_ms for x in a.replies)


def test_differences_listed(tool):
    R = tool.Reply
    only_a, only_b = tool.match_replies([R(1.0, 100, "Привет"), R(5.0, 100, "Пока")],
                                        [R(1.2, 90, "привет"), R(9.0, 90, "Пока")])
    assert [r.text for r in only_a] == ["Пока"] and [r.text for r in only_b] == ["Пока"]

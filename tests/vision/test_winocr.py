import difflib
from pathlib import Path

import cv2
import pytest

from subreader.vision.config import VisionConfig
from subreader.vision.ocr import Recognizer, make_recognizer

FRAMES = Path(__file__).parent.parent / "fixtures" / "frames"


def windows_recognizer():
    try:
        from subreader.vision.winocr import WindowsRecognizer

        return WindowsRecognizer("ru")
    except Exception:
        return None


WIN = windows_recognizer()
needs_win = pytest.mark.skipif(WIN is None, reason="нет Windows OCR (winrt-* или языка ru)")


def similar(a, b):
    n = lambda s: "".join(s.split()).casefold()  # noqa: E731
    return difflib.SequenceMatcher(None, n(a), n(b)).ratio()


def test_rapid_by_config():
    cfg = VisionConfig.from_dict({"ocr_engine": "rapid"})
    assert isinstance(make_recognizer(cfg, engine=object()), Recognizer)


def test_unknown_engine_falls_back_to_rapid():
    logs = []
    cfg = VisionConfig.from_dict({"ocr_engine": "tesseract"})
    assert isinstance(make_recognizer(cfg, engine=object(), log=logs.append), Recognizer)
    assert logs


def test_windows_unavailable_falls_back_to_rapid(monkeypatch):
    import subreader.vision.winocr as w

    def boom(lang):
        raise RuntimeError("нет языка")

    monkeypatch.setattr(w, "WindowsRecognizer", boom)
    logs = []
    rec = make_recognizer(VisionConfig(), engine=object(), log=logs.append)
    assert isinstance(rec, Recognizer)
    assert "Windows OCR недоступен" in logs[0]


@needs_win
def test_windows_is_default():
    assert type(make_recognizer(VisionConfig(), engine=object())).__name__ == "WindowsRecognizer"


@needs_win
def test_reads_subtitle_lines():
    from subreader.vision.detect import TextDetector, crop_line
    from subreader.vision.ocr import make_engine

    img = cv2.imread(str(FRAMES / "t52.75.jpg"))
    region = img[img.shape[0] // 2:]
    lines = TextDetector(VisionConfig(), make_engine(VisionConfig())).detect(region)
    got = WIN.recognize([crop_line(region, ln.quad) for ln in lines])
    texts = [t for t, _ in got]
    assert all(s == 1.0 for _, s in got)
    assert similar(texts[0], "Лусия: Я видела, как копы ждали в тачке у банкомата,") >= 0.9
    assert similar(texts[1], "пока парень снимет для них бабки.") >= 0.9


@needs_win
def test_blank_line_gives_nothing():
    import numpy as np

    assert WIN.recognize([np.full((40, 300, 3), 30, np.uint8), np.zeros((1, 1, 3), np.uint8)]) == []

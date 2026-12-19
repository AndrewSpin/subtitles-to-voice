"""Тесты на кадрах из tests/fixtures/frames (без самой видеозаписи)."""

import difflib
from pathlib import Path

import cv2
import pytest

from subreader.vision.box import find_boxes
from subreader.vision.config import VisionConfig
from subreader.vision.lines import split_lines
from subreader.vision.ocr import Recognizer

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
def rec():
    return Recognizer(CFG)


def read_boxes(rec, name):
    img = load(name)
    boxes = find_boxes(img, CFG)
    texts = []
    for b in boxes:
        lines = split_lines(b.crop(img), CFG)
        texts.append([t for t, _ in rec.recognize(lines)])
    return boxes, texts


@pytest.mark.parametrize("name", ["t03.45", "t05.50", "t27.50"])
def test_no_box_on_frames_without_subtitles(name):
    assert find_boxes(load(name), CFG) == []


def test_boxes_in_full_frame_coordinates_sorted():
    img = load("t24.74")
    boxes = find_boxes(img, CFG)
    assert len(boxes) == 2
    assert boxes[0].y1 <= boxes[1].y0 + 5
    assert boxes[0].width != boxes[1].width
    for b in boxes:
        assert 0 <= b.x0 < b.x1 <= img.shape[1] and 0 <= b.y0 < b.y1 <= img.shape[0]


def test_yellow_name_not_cut(rec):
    boxes, texts = read_boxes(rec, "t23.68")
    assert len(boxes) == 1 and len(texts[0]) == 1
    assert texts[0][0].startswith("Работники")
    assert similar(texts[0][0], "Работники: [По-испански] Эй, отвечай!") >= 0.9


def test_two_boxes_two_speakers(rec):
    boxes, texts = read_boxes(rec, "t24.74")
    assert len(boxes) == 2
    assert similar(" ".join(texts[0]), "Джейсон: Успокоишь подружку?") >= 0.9
    assert similar(" ".join(texts[1]), "Работники: Прекращай, лошара!") >= 0.9


def test_one_box_two_lines(rec):
    boxes, texts = read_boxes(rec, "t52.75")
    assert len(boxes) == 1 and len(texts[0]) == 2
    assert texts[0][0].startswith("Лусия: Я видела")


def test_name_not_lost_on_t66(rec):
    boxes, texts = read_boxes(rec, "t66.82")
    joined = " ".join(sum(texts, []))
    assert joined.startswith("Лусия")
    assert similar(joined, "Лусия: Да, я знаю, я просто ушла.") >= 0.9


def test_t08(rec):
    boxes, texts = read_boxes(rec, "t08.31")
    assert similar(" ".join(sum(texts, [])), "Работники: Погоди... Что такое?") >= 0.9


def test_t61_two_lines(rec):
    boxes, texts = read_boxes(rec, "t61.26")
    assert len(boxes) == 1 and len(texts[0]) == 2
    assert texts[0][0].startswith("Джейсон:")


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


# --- кадры с живой камеры (телефон на штативе, телевизор под углом, другой оттенок краёв плашки) ---

def test_live_box_edges_not_cut(rec):
    # правый край плашки камера видит оттенком 106-111 (строгий диапазон от 112),
    # верх плашки выше половины кадра
    boxes, texts = read_live(rec, "live_021")
    assert len(boxes) == 1
    assert boxes[0].x1 >= 1740
    assert boxes[0].y0 < 540  # граница поиска — половина кадра, верх плашки выше
    assert texts[0][0].rstrip().endswith("да?")
    assert texts[0][0].startswith("Джейсон")


@pytest.mark.parametrize("name, text", [("live_026", "Джейсон: Нам внимания хватает."),
                                        ("live_027", "Лусия: Хорошо. Боже.")])
def test_live_short_line_single_box(rec, name, text):
    # синеватая дорога в тени слева не должна стать отдельной плашкой
    boxes, texts = read_boxes(rec, name)
    assert len(boxes) == 1
    assert texts == [[text]]


def test_grow_does_not_add_boxes_on_recorded_frames():
    expected = {"t08.31": 1, "t23.68": 1, "t24.74": 2, "t25.73": 1, "t52.75": 1, "t61.26": 1, "t66.82": 1,
                "t03.45": 0, "t05.50": 0, "t27.50": 0}
    for name, n in expected.items():
        assert len(find_boxes(load(name), CFG)) == n, name


# Живая камера, настройки как в config.yaml: телевизор в верхней части кадра, поиск с 30 % высоты
LIVE = VisionConfig.from_dict({"search_from": 0.3})


def read_live(rec, name):
    from subreader.vision.deskew import estimate_tilt, rotate

    img = load(name)
    img = rotate(img, -estimate_tilt(img, LIVE))
    boxes = find_boxes(img, LIVE)
    return boxes, [[t for t, _ in rec.recognize(split_lines(b.crop(img), LIVE))] for b in boxes]


def test_live_two_stacked_boxes(rec):
    boxes, texts = read_live(rec, "live_two_boxes")
    flat = [t for ts in texts for t in ts]
    assert len(boxes) == 2 and len(flat) == 2
    assert similar(flat[0], "Работники: Твою мать...") > 0.9
    assert similar(flat[1], "Лусия: Как у него вена вздулась.") > 0.9


def test_live_three_stacked_boxes_not_merged(rec):
    # широкая новая плашка снизу не должна поглощать узкие над ней
    boxes, texts = read_live(rec, "live_three_boxes")
    assert len(boxes) == 3
    flat = [t for ts in texts for t in ts]
    assert similar(flat[0], "Работники: Твою мать...") > 0.9
    assert similar(flat[1], "Лусия: Как у него вена вздулась.") > 0.9
    assert similar(" ".join(flat[2:]), "Работники: Как тебе такое? Ты мне портишь настроение, а я буду тебе.") > 0.9


def test_live_three_line_box(rec):
    boxes, texts = read_live(rec, "live_three_lines")
    assert len(boxes) == 1
    assert similar(" ".join(texts[0]), "Работники: Какие мы крутые! Знаешь, кто еще из себя крутых строил? "
                                       "Клуб «Малибу», а я их уничтожил, блядь!") > 0.9


def test_live_menu_panel_is_not_a_box():
    assert find_boxes(load("live_menu"), LIVE) == []


@pytest.mark.xfail(reason="автоэкспозиция камеры затемняет плашку; второй цветовой диапазон склеивает "
                          "стопку плашек — решаем фиксацией экспозиции камеры", strict=True)
def test_live_dark_box_in_bright_scene(rec):
    # яркое солнце: камера снизила экспозицию, плашка темнее обычного (яркость 50–90)
    boxes, texts = read_live(rec, "live_dark_box")
    assert len(boxes) == 1
    assert similar(" ".join(texts[0]), "Местные жительницы: Э-э-э... Тебе чем-то помочь?") > 0.9


# IP Webcam с фиксированной экспозицией: плашка тёмно-синяя (V 40–80), настройки как в config.yaml
IPCAM = VisionConfig.from_dict({"search_from": 0.3, "box_hsv_low": [110, 90, 35], "box_hsv_high": [124, 170, 95],
                                "box_grow_low": [104, 75, 30], "box_grow_high": [128, 180, 110]})


def read_ipcam(rec, name):
    from subreader.vision.deskew import estimate_tilt, rotate

    img = load(name)
    img = rotate(img, -(estimate_tilt(img, IPCAM) or 0))
    boxes = find_boxes(img, IPCAM)
    return boxes, [t for b in boxes for t, _ in rec.recognize(split_lines(b.crop(img), IPCAM))]


@pytest.mark.parametrize("name, lines", [
    ("ipcam_two_lines", ["Местные жительницы: Ты чего лезешь?", "Я трахнула твоего папашу, что ли?"]),
    ("ipcam_wide", ["Местные жительницы: Думаешь,", "достаточно каждый день мыться и приятно пахнуть,"]),
])
def test_ipcam_subtitles(rec, name, lines):
    boxes, texts = read_ipcam(rec, name)
    assert len(boxes) == 1
    assert len(texts) == 2
    assert all(similar(a, b) > 0.9 for a, b in zip(texts, lines))


def test_ipcam_menu_no_box():
    assert find_boxes(load("ipcam_menu"), IPCAM) == []


import numpy as np

from subreader.vision.box import Box
from subreader.vision.change import ChangeDetector, Signature, signature
from subreader.vision.config import VisionConfig

CFG = VisionConfig(stable_frames=3)
W, H = 1920, 1080


def sig(mask, geom=((0.3, 0.7, 0.7, 0.8),)):
    return Signature(np.array(geom, dtype=float), np.array([mask]))


def text_mask(seed, density=0.2):
    rng = np.random.default_rng(seed)
    return rng.random((CFG.sig_size[1], CFG.sig_size[0])) < density


def feed(det, signatures):
    return [det.update(s) for s in signatures]


def test_nothing_on_empty_stream():
    det = ChangeDetector(CFG)
    assert feed(det, [None] * 10) == [None] * 10


def test_real_change_then_stable_gives_one_settled():
    det = ChangeDetector(CFG)
    a = sig(text_mask(1))
    out = feed(det, [None, a, a, a, a, a, a, a])
    assert out.count("settled") == 1
    assert out.index("settled") == 4  # a change on frame 1, then 3 stable ones
    assert "cleared" not in out


def test_small_noise_does_not_trigger():
    det = ChangeDetector(CFG)
    base = text_mask(1)
    rng = np.random.default_rng(5)
    frames = []
    for _ in range(30):
        m = base.copy()
        flip = rng.random(m.shape) < 0.01
        frames.append(sig(m ^ flip, ((0.3 + rng.normal(0, 0.001), 0.7, 0.7, 0.8),)))
    out = feed(det, frames)
    assert out.count("settled") == 1  # only the first appearance


def test_text_change_triggers_second_settled():
    det = ChangeDetector(CFG)
    a, b = sig(text_mask(1)), sig(text_mask(2))
    out = feed(det, [a] * 6 + [b] * 6)
    assert out.count("settled") == 2


def test_instability_delays_settled():
    det = ChangeDetector(CFG)
    a, b = sig(text_mask(1)), sig(text_mask(2))
    out = feed(det, [a, b, a, b, a, b, b, b, b, b])
    assert out.count("settled") == 1
    assert out.index("settled") >= 8


def test_box_geometry_change_triggers():
    det = ChangeDetector(CFG)
    m = text_mask(1)
    feed(det, [sig(m)] * 6)
    out = feed(det, [sig(m, ((0.2, 0.7, 0.7, 0.8),))] * 6)
    assert out.count("settled") == 1


def test_box_count_change_triggers():
    det = ChangeDetector(CFG)
    m = text_mask(1)
    two = Signature(np.array([(0.3, 0.7, 0.7, 0.75), (0.3, 0.76, 0.7, 0.8)]), np.array([m, m]))
    out = feed(det, [sig(m)] * 5 + [two] * 6)
    assert out.count("settled") == 2


def test_boxes_disappearing_gives_cleared_once():
    det = ChangeDetector(CFG)
    a = sig(text_mask(1))
    out = feed(det, [a] * 5 + [None] * 5 + [a] * 5)
    assert out.count("cleared") == 1
    assert out.index("cleared") == 5
    assert out.count("settled") == 2


def test_signature_from_frame_is_shift_tolerant():
    frame = np.full((H, W, 3), (150, 90, 90), np.uint8)
    frame[780:840, 500:1400] = (255, 255, 255)
    boxes = [Box(480, 760, 1420, 860)]
    s1 = signature(frame, boxes, CFG)
    shifted = np.roll(frame, 3, axis=1)
    s2 = signature(shifted, [Box(483, 760, 1423, 860)], CFG)
    det = ChangeDetector(CFG)
    out = feed(det, [s1] * 4 + [s2] * 4)
    assert out.count("settled") == 1
    assert signature(frame, [], CFG) is None

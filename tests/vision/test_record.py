"""Запись потока JPEG в mkv и чтение обратно: время кадров — из pts."""

import cv2
import numpy as np
import pytest

from subreader.vision.record import StreamRecorder, jpeg_size
from subreader.vision.source import VideoFileSource


def jpeg(value: int, w=96, h=54) -> bytes:
    return cv2.imencode(".jpg", np.full((h, w, 3), value, np.uint8))[1].tobytes()


def test_jpeg_size():
    assert jpeg_size(jpeg(10, 96, 54)) == (96, 54)
    assert jpeg_size(b"not a jpeg") is None


# переменная частота: паузы разной длины, время приёма — «чужие» perf_counter
TIMES = [1000.0, 1000.017, 1000.050, 1000.300, 1000.317, 1001.000]


def record(path, **kw):
    msgs = []
    r = StreamRecorder(path, log=msgs.append, **kw)
    for i, t in enumerate(TIMES):
        r.write(jpeg(40 * i), t)
    r.close()
    return r, msgs


def test_roundtrip_times_from_pts(tmp_path):
    p = tmp_path / "rec.mkv"
    r, msgs = record(p)
    assert r.written == len(TIMES) and r.dropped == 0, msgs
    assert any("записано кадров 6" in m for m in msgs)
    got = list(VideoFileSource(str(p), realtime=False))
    assert len(got) == len(TIMES)
    for (frame, t), want in zip(got, TIMES):
        assert t == pytest.approx(want - TIMES[0], abs=0.002)
    assert [int(f[:, :, 0].mean()) // 40 for f, _ in got] == list(range(len(TIMES)))  # кадры в своём порядке


def test_realtime_waits_for_pts(tmp_path):
    import time

    p = tmp_path / "rec.mkv"
    record(p)
    t0 = time.perf_counter()
    list(VideoFileSource(str(p), realtime=True))
    assert time.perf_counter() - t0 >= 0.95  # последний кадр на 1,0 с


def test_duration_limit_stops_recording(tmp_path):
    msgs = []
    r = StreamRecorder(tmp_path / "r.mkv", max_minutes=0.5 / 60, log=msgs.append)  # 0,5 с
    for i, t in enumerate([0.0, 0.2, 0.4, 0.6, 0.8]):
        r.write(jpeg(i), t)
    r.close()
    assert r.written == 3 and r.stopped_by_limit
    assert any("предел" in m for m in msgs)


def test_full_queue_drops_and_counts(tmp_path):
    import threading

    r = StreamRecorder(tmp_path / "r.mkv", queue_size=1, log=lambda m: None)
    gate = threading.Event()
    orig = r._open

    def slow_open(data):
        gate.wait(5)
        orig(data)

    r._open = slow_open
    for i in range(20):
        r.write(jpeg(i), float(i))
    dropped_before_release = r.dropped
    gate.set()
    r.close()
    assert dropped_before_release >= 17 and r.written + r.dropped == 20

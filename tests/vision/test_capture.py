import time

import cv2
import numpy as np
import pytest

from subreader.vision.capture import CaptureConfig, CaptureSource, parse_device_list


def jpeg(value: int) -> bytes:
    img = np.full((54, 96, 3), value, np.uint8)
    return cv2.imencode(".jpg", img)[1].tobytes()


class FakeReader:
    instances: list = []

    def __init__(self, cfg, packets=None, delay=0.005, fail_after=None):
        self.cfg = cfg
        self.packets = packets if packets is not None else [jpeg(v) for v in range(0, 250, 10)]
        self.delay = delay
        self.fail_after = fail_after
        self.closed = False
        FakeReader.instances.append(self)

    def __iter__(self):
        for i, p in enumerate(self.packets):
            if self.fail_after is not None and i == self.fail_after:
                raise OSError("устройство отключено")
            time.sleep(self.delay)
            yield p

    def close(self):
        self.closed = True


def test_config_from_dict():
    c = CaptureConfig.from_dict({"device": "Cam Link", "size": "1280x720", "fps": 30})
    assert (c.device, c.size, c.fps) == ("Cam Link", "1280x720", 30)
    assert CaptureConfig().device == "USB Video" and CaptureConfig().fps == 60


def test_parse_device_list():
    logs = ['"USB Video"', ' (video', ')', '\n',
            '  Alternative name "@device_pnp_\\\\?\\usb#vid_345f&pid_2109#{65e8}\\global"\n',
            '"Digital Audio Interface (USB Digital Audio)"', ' (audio', ')', '\n']
    assert parse_device_list(logs) == [("USB Video", "video"),
                                       ("Digital Audio Interface (USB Digital Audio)", "audio")]


def test_source_streams_frames_and_closes_device():
    FakeReader.instances = []
    src = CaptureSource(CaptureConfig(), log=lambda m: None, opener=FakeReader)
    frames = [f for f, _ in src]
    assert frames and frames[0].shape == (54, 96, 3)
    assert src.live
    assert FakeReader.instances[0].closed


def test_slow_consumer_gets_latest_frame_not_backlog():
    src = CaptureSource(CaptureConfig(), log=lambda m: None,
                        opener=lambda cfg: FakeReader(cfg, delay=0.002))
    it = iter(src)
    next(it)
    time.sleep(0.2)  # processing is "slow": all the frames arrived in the meantime
    frame, _ = next(it)
    assert int(frame.mean()) >= 230  # the last frame, not the next in order
    it.close()


def test_open_failure_is_runtime_error():
    def bad(cfg):
        raise ValueError("Could not find video device")

    with pytest.raises(RuntimeError, match="--list-devices"):
        next(iter(CaptureSource(CaptureConfig(), log=lambda m: None, opener=bad)))


def test_device_lost_mid_stream_ends_iteration_and_logs():
    logs = []
    src = CaptureSource(CaptureConfig(), log=logs.append,
                        opener=lambda cfg: FakeReader(cfg, fail_after=3))
    frames = list(src)
    assert 1 <= len(frames) <= 3
    assert any("отключено" in m for m in logs)


def test_no_frames_at_all_is_an_error():
    src = CaptureSource(CaptureConfig(), log=lambda m: None, opener=lambda cfg: FakeReader(cfg, packets=[]))
    with pytest.raises(RuntimeError):
        list(src)


def test_stop_early_closes_device():
    FakeReader.instances = []
    src = CaptureSource(CaptureConfig(), log=lambda m: None,
                        opener=lambda cfg: FakeReader(cfg, packets=[jpeg(1)] * 1000))
    it = iter(src)
    next(it)
    it.close()  # Ctrl+C / exit: the generator is closed -> stop()
    assert FakeReader.instances[-1].closed

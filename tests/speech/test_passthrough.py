import numpy as np
import pytest

from subreader.speech.passthrough import GameAudioConfig, Relay, find_device

SR = 1000  # 1 sample = 1 ms, convenient for counting


def block(start, n, ch=2):
    return np.repeat(np.arange(start, start + n, dtype=np.float32)[:, None], ch, axis=1)


def test_config_from_dict():
    c = GameAudioConfig.from_dict({"enabled": False, "volume": 0.7, "output_device": "Arctis"})
    assert (c.enabled, c.volume, c.output_device) == (False, 0.7, "Arctis")
    assert GameAudioConfig().enabled and GameAudioConfig().output_device is None


def test_silence_until_target_buffered_then_in_order():
    r = Relay(2, SR, target_ms=30, max_ms=100)
    out = np.ones((10, 2), np.float32)
    r.write(block(0, 20))
    r.read(out)
    assert not out.any()  # less than target + block - still accumulating
    r.write(block(20, 20))
    r.read(out)
    assert out[:, 0].tolist() == list(range(10))
    r.read(out)
    assert out[:, 0].tolist() == list(range(10, 20))


def test_wraps_around_ring():
    r = Relay(2, SR, target_ms=0, max_ms=10_000, capacity_sec=0.05)  # 50 samples
    out = np.zeros((30, 2), np.float32)
    got = []
    for k in range(5):
        r.write(block(k * 30, 30))
        r.read(out)
        got += out[:, 0].tolist()
    assert got == list(range(150))


def test_underrun_gives_silence_and_reprimes():
    r = Relay(2, SR, target_ms=10, max_ms=100)
    out = np.zeros((10, 2), np.float32)
    r.write(block(1, 25))
    r.read(out)
    r.read(out)
    r.read(out)  # 5 of 10 left
    assert out[:5, 0].tolist() == [21, 22, 23, 24, 25] and not out[5:].any()
    assert r.underruns == 1
    r.write(block(100, 15))  # less than target + block - silence again until enough accumulates
    r.read(out)
    assert not out.any()


def test_drift_excess_dropped_to_target():
    r = Relay(2, SR, target_ms=30, max_ms=100)
    out = np.zeros((10, 2), np.float32)
    r.write(block(0, 200))  # the input got ahead of the output by 200 ms
    r.read(out)
    assert r.level == 30  # after reading exactly target remains
    assert out[0, 0] == 160  # the fresher part is played, the old one is dropped
    assert r.dropped == 160


def test_volume_applied():
    r = Relay(2, SR, target_ms=0, max_ms=100, volume=0.5)
    out = np.zeros((4, 2), np.float32)
    r.write(np.ones((4, 2), np.float32))
    r.read(out)
    assert np.allclose(out, 0.5)


def test_writer_overflow_keeps_freshest():
    r = Relay(2, SR, target_ms=0, max_ms=10_000, capacity_sec=0.05)
    r.write(block(0, 40))
    r.write(block(40, 40))  # does not fit: the old 30 are dropped
    out = np.zeros((50, 2), np.float32)
    r.read(out)
    assert out[:, 0].tolist() == list(range(30, 80))


DEVICES = [
    {"name": "Digital Audio Interface (USB Di", "hostapi": 0, "max_input_channels": 2, "max_output_channels": 0},
    {"name": "Speakers (Realtek(R) Audio)", "hostapi": 1, "max_input_channels": 0, "max_output_channels": 2},
    {"name": "Digital Audio Interface (USB Digital Audio)", "hostapi": 1, "max_input_channels": 2,
     "max_output_channels": 0},
]
HOSTAPIS = [{"name": "MME", "default_output_device": -1, "default_input_device": 0},
            {"name": "Windows WASAPI", "default_output_device": 1, "default_input_device": 2}]


def test_find_device_wasapi_only():
    assert find_device("digital audio", "input", DEVICES, HOSTAPIS) == 2
    assert find_device(None, "output", DEVICES, HOSTAPIS) == 1
    assert find_device("realtek", "output", DEVICES, HOSTAPIS) == 1
    with pytest.raises(RuntimeError):
        find_device("Arctis", "output", DEVICES, HOSTAPIS)

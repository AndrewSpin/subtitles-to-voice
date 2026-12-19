import numpy as np

from subreader.speech.player import AudioPlayer

SR = 1000  # a small rate for clarity: 1 sample = 1 ms


def out(frames):
    return np.full((frames, 1), 9.0, dtype=np.float32)


def test_silence_when_nothing_queued():
    p = AudioPlayer(sample_rate=SR)
    buf = out(10)
    p.fill(buf)
    assert not buf.any()


def test_pieces_play_in_order_across_callbacks():
    p = AudioPlayer(sample_rate=SR)
    p.push(np.ones(6, dtype=np.float32))
    p.push(np.full(6, 2.0, dtype=np.float32))
    a, b = out(8), out(8)
    p.fill(a)
    p.fill(b)
    assert a[:, 0].tolist() == [1] * 6 + [2] * 2
    assert b[:, 0].tolist() == [2] * 4 + [0] * 4


def test_remaining_sec_counts_unplayed_audio():
    p = AudioPlayer(sample_rate=SR)
    p.push(np.ones(500, dtype=np.float32))
    p.push(np.ones(300, dtype=np.float32))
    assert p.remaining_sec == 0.8
    p.fill(out(200))
    assert abs(p.remaining_sec - 0.6) < 1e-9


def test_on_start_fires_when_piece_begins_playing():
    p = AudioPlayer(sample_rate=SR)
    started = []
    p.push(np.ones(5, dtype=np.float32), on_start=lambda: started.append("a"))
    p.push(np.ones(5, dtype=np.float32), on_start=lambda: started.append("b"))
    assert started == []
    p.fill(out(3))
    assert started == ["a"]
    p.fill(out(3))  # finish a and start b
    assert started == ["a", "b"]


def test_on_end_fires_when_piece_finished():
    p = AudioPlayer(sample_rate=SR)
    ended = []
    p.push(np.ones(5, dtype=np.float32), on_end=lambda: ended.append("a"))
    p.fill(out(4))
    assert ended == []
    p.fill(out(4))
    assert ended == ["a"]


def test_clear_drops_queued_audio():
    p = AudioPlayer(sample_rate=SR)
    p.push(np.ones(50, dtype=np.float32))
    p.clear()
    buf = out(10)
    p.fill(buf)
    assert not buf.any()
    assert p.remaining_sec == 0


# an inaudible signal in the pauses: built-in laptop speakers and Bluetooth fall asleep from digital zeros

def test_keepalive_fills_silence_with_inaudible_noise():
    p = AudioPlayer(sample_rate=48000, keepalive_db=-70)
    out = np.ones((480, 1), np.float32)
    p.fill(out)
    assert np.any(out != 0)
    assert np.max(np.abs(out)) < 10 ** (-70 / 20) * 4  # about -70 dB, not louder


def test_keepalive_off_gives_digital_silence():
    p = AudioPlayer(sample_rate=48000)
    out = np.ones((480, 1), np.float32)
    p.fill(out)
    assert not out.any()


def test_keepalive_does_not_touch_speech():
    p = AudioPlayer(sample_rate=48000, keepalive_db=-70)
    p.push(np.full(100, 0.5, np.float32))
    out = np.ones((200, 1), np.float32)
    p.fill(out)
    assert np.all(out[:100, 0] == 0.5)
    assert np.max(np.abs(out[100:])) < 0.01


def test_gap_inside_utterance_is_counted():
    p = AudioPlayer(sample_rate=1000)
    out = np.zeros((10, 1), dtype=np.float32)
    p.push(np.ones(15, dtype=np.float32))
    p.fill(out)
    p.fill(out)  # 5 samples of sound, 5 - underrun: synthesis did not keep up
    p.fill(out)  # the whole block - underrun
    p.push(np.ones(10, dtype=np.float32))
    p.fill(out)
    p.push(np.zeros(0, dtype=np.float32), on_end=lambda: None)
    p.fill(out)
    assert p.last_gaps == (1, 0.015)


def test_silence_between_utterances_is_not_a_gap():
    p = AudioPlayer(sample_rate=1000)
    out = np.zeros((10, 1), dtype=np.float32)
    p.push(np.ones(10, dtype=np.float32))
    p.push(np.zeros(0, dtype=np.float32), on_end=lambda: None)
    p.fill(out)
    p.fill(out)
    p.push(np.ones(10, dtype=np.float32))
    p.push(np.zeros(0, dtype=np.float32), on_end=lambda: None)
    p.fill(out)
    assert p.last_gaps == (0, 0.0)


def test_piece_waits_for_start_at_without_counting_a_gap():
    now = {"t": 10.0}
    p = AudioPlayer(sample_rate=SR, clock=lambda: now["t"])
    started = []
    p.push(np.ones(5, dtype=np.float32), on_start=lambda: started.append(1), start_at=10.2)
    p.push(np.zeros(0, dtype=np.float32), on_end=lambda: None)
    a = out(8)
    p.fill(a)
    assert not a.any() and not started  # building up headroom: silence, the phrase has not started
    now["t"] = 10.2
    b = out(8)
    p.fill(b)
    assert b[:, 0].tolist() == [1] * 5 + [0] * 3 and started
    assert p.last_gaps == (0, 0.0)


def test_release_starts_held_piece_at_once():
    p = AudioPlayer(sample_rate=SR, clock=lambda: 0.0)
    piece = p.push(np.ones(4, dtype=np.float32), start_at=99.0)
    a = out(4)
    p.fill(a)
    assert not a.any()
    p.release(piece)
    p.fill(a)
    assert a[:, 0].tolist() == [1] * 4

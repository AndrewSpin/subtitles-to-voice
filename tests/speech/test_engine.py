import threading
import time

import numpy as np
import pytest

from subreader.speech.contract import SpeechEvent, Utterance
from subreader.speech.engine import QueuePolicy, SpeechEngine
from subreader.speech.router import SileroSpeaker, TtsRouter
from subreader.speech.voices import VoiceResolver

SR = 48000


class FakeTts:
    """Returns 0.1 s of audio per call and remembers the calls."""

    sample_rate = SR

    def __init__(self, fail_on: str | None = None):
        self.calls: list[tuple[str, str, str]] = []
        self.fail_on = fail_on

    def synth(self, text: str, voice: str, rate: str) -> np.ndarray:
        if self.fail_on and self.fail_on in text:
            raise ValueError("boom")
        self.calls.append((text, voice, rate))
        return np.zeros(SR // 10, dtype=np.float32)


class FakePlayer:
    """A player without sound: it "plays" a chunk at once and calls the callbacks."""

    def __init__(self):
        self.pieces: list[np.ndarray] = []
        self.remaining_sec = 0.0

    def push(self, audio, on_start=None, on_end=None):
        self.pieces.append(audio)
        if on_start:
            on_start()
        if on_end:
            on_end()

    def clear(self):
        pass


@pytest.fixture
def setup():
    events: list[SpeechEvent] = []
    tts, player = FakeTts(), FakePlayer()
    resolver = VoiceResolver(male=["aidar", "eugene"], female=["baya", "kseniya", "xenia"],
                             default_voice="eugene", speakers={"Иван": {"voice": "aidar"}})
    clock = {"now": 100.0}
    engine = SpeechEngine(router=TtsRouter(SileroSpeaker(tts)), player=player, resolver=resolver, policy=QueuePolicy(),
                          on_event=events.append, clock=lambda: clock["now"])
    return engine, tts, player, events, clock


def kinds(events, seq=None):
    return [e.kind for e in events if seq is None or e.seq == seq]


def test_utterance_is_normalized_voiced_and_played(setup):
    engine, tts, player, events, _ = setup
    engine.say(Utterance(seq=1, text="У меня 5 рублей.", speaker="Иван"))
    engine.run_once()
    assert tts.calls == [("У меня пять рублей.", "aidar", "medium")]
    assert len([p for p in player.pieces if len(p)]) == 1  # plus an empty marker chunk of the utterance end
    assert kinds(events) == ["queued", "synth_start", "synth_done", "audio_start", "audio_end"]


def test_unknown_speaker_uses_default_voice(setup):
    engine, tts, *_ = setup
    engine.say(Utterance(seq=1, text="Привет.", speaker=None))
    engine.run_once()
    assert tts.calls[0][1] == "eugene"


def test_text_without_letters_is_skipped(setup):
    engine, tts, player, events, _ = setup
    engine.say(Utterance(seq=1, text="♪ ♪"))
    engine.run_once()
    assert tts.calls == []
    assert kinds(events) == ["queued", "skipped"]


def test_long_text_is_split_into_sentences(setup):
    engine, tts, player, events, _ = setup
    engine.say(Utterance(seq=1, text="Стой. Кто идёт? Отвечай!"))
    engine.run_once()
    assert [c[0] for c in tts.calls] == ["Стой.", "Кто идёт?", "Отвечай!"]
    # the start and end of an utterance - one event each
    assert kinds(events).count("audio_start") == 1
    assert kinds(events).count("audio_end") == 1


@pytest.mark.parametrize("remaining, rate", [(0.0, "medium"), (1.5, "fast"), (3.0, "x-fast")])
def test_rate_depends_on_backlog(setup, remaining, rate):
    engine, tts, player, *_ = setup
    player.remaining_sec = remaining
    engine.say(Utterance(seq=1, text="Привет."))
    engine.run_once()
    assert tts.calls[0][2] == rate


def test_queued_utterances_count_into_backlog(setup):
    engine, tts, *_ = setup
    # three long utterances in the queue: while the first is synthesized, two more are ahead
    long_text = "Это довольно длинная реплика, которую нужно озвучить целиком."
    for i in range(3):
        engine.say(Utterance(seq=i, text=long_text))
    engine.run_once()
    assert tts.calls[0][2] != "medium"


def test_stale_utterance_is_dropped_when_newer_waits(setup):
    engine, tts, player, events, clock = setup
    engine.say(Utterance(seq=1, text="Старая.", t_detected=100.0))
    engine.say(Utterance(seq=2, text="Новая.", t_detected=104.5))
    clock["now"] = 105.0  # the first waits 5 s > max_wait_sec (4 s)
    engine.run_once()
    assert [c[0] for c in tts.calls] == ["Новая."]
    assert "dropped" in kinds(events, seq=1)


def test_last_utterance_is_never_dropped(setup):
    engine, tts, player, events, clock = setup
    engine.say(Utterance(seq=1, text="Одна.", t_detected=100.0))
    clock["now"] = 110.0
    engine.run_once()
    assert [c[0] for c in tts.calls] == ["Одна."]


def test_flush_clears_queue(setup):
    engine, tts, *_ = setup
    engine.say(Utterance(seq=1, text="Раз."))
    engine.say(Utterance(seq=2, text="Два."))
    engine.flush()
    assert engine.run_once() is False
    assert tts.calls == []


def test_synth_error_is_reported_and_engine_continues(setup):
    engine, tts, player, events, _ = setup
    tts.fail_on = "Плохая"
    engine.say(Utterance(seq=1, text="Плохая."))
    engine.say(Utterance(seq=2, text="Хорошая."))
    engine.run_once()
    engine.run_once()
    assert "error" in kinds(events, seq=1)
    assert [c[0] for c in tts.calls] == ["Хорошая."]


def test_t_detected_defaults_to_say_time(setup):
    engine, tts, player, events, clock = setup
    clock["now"] = 123.0
    engine.say(Utterance(seq=1, text="Привет."))
    queued = [e for e in events if e.kind == "queued"][0]
    assert queued.t == 123.0


def test_background_thread_plays_utterances():
    tts, player = FakeTts(), FakePlayer()
    resolver = VoiceResolver(male=["aidar"], female=["baya"], default_voice="aidar")
    done = threading.Event()
    engine = SpeechEngine(router=TtsRouter(SileroSpeaker(tts)), player=player, resolver=resolver, policy=QueuePolicy(),
                          on_event=lambda e: e.kind == "audio_end" and done.set())
    engine.start()
    try:
        engine.say(Utterance(seq=1, text="Привет.", speaker="Мария"))
        assert done.wait(timeout=5)
        assert tts.calls == [("Привет.", "baya", "medium")]
    finally:
        engine.stop()


@pytest.mark.parametrize("remaining, rate", [(0.0, "130%"), (1.5, "160%"), (3.0, "175%")])
def test_rates_are_configurable(remaining, rate):
    tts, player = FakeTts(), FakePlayer()
    resolver = VoiceResolver(male=["aidar"], female=["baya"], default_voice="aidar")
    policy = QueuePolicy(rate_normal="130%", rate_fast="160%", rate_xfast="175%")
    engine = SpeechEngine(router=TtsRouter(SileroSpeaker(tts)), player=player, resolver=resolver, policy=policy)
    player.remaining_sec = remaining
    engine.say(Utterance(seq=1, text="Привет."))
    engine.run_once()
    assert tts.calls[0][2] == rate


class _HoldPlayer(FakePlayer):
    """Remembers start_at and release, like a real player."""

    def __init__(self):
        super().__init__()
        self.holds, self.released = [], []

    def clock(self):
        return 50.0

    def push(self, audio, on_start=None, on_end=None, start_at=None):
        super().push(audio, on_start, on_end)
        self.holds.append(start_at)
        return len(self.holds) - 1

    def release(self, piece):
        self.released.append(piece)


class _HeadSpeaker(SileroSpeaker):
    def head_start(self, text):
        return 0.3


def test_head_start_holds_first_chunk_then_releases():
    tts, player, events = FakeTts(), _HoldPlayer(), []
    resolver = VoiceResolver(male=["aidar"], female=["baya"], default_voice="aidar")
    engine = SpeechEngine(router=TtsRouter(_HeadSpeaker(tts)), player=player, resolver=resolver,
                          policy=QueuePolicy(), on_event=events.append)
    engine.say(Utterance(seq=1, text="Раз. Два. Три."))
    engine.run_once()
    assert player.holds[0] == pytest.approx(50.3)          # the first chunk waits for the headroom
    assert all(h is None for h in player.holds[1:])         # the rest - right behind it
    assert player.released == [0]                           # synthesis finished - nothing to wait for

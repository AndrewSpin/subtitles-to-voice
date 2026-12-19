"""Интеграционные тесты: настоящая модель Silero (скачана в %LOCALAPPDATA%/sub-reader/models)."""

import numpy as np
import pytest

from subreader.speech.silero import SileroTts


@pytest.fixture(scope="module")
def tts():
    return SileroTts()


def test_synth_returns_mono_float_audio(tts):
    audio = tts.synth("Привет, как дела?", "xenia", "medium")
    assert audio.dtype == np.float32
    assert audio.ndim == 1
    assert 0.5 < len(audio) / tts.sample_rate < 3


def test_fast_rate_is_shorter(tts):
    text = "Это довольно длинная фраза для проверки темпа речи."
    medium = tts.synth(text, "aidar", "medium")
    fast = tts.synth(text, "aidar", "x-fast")
    assert len(fast) < len(medium) * 0.9


def test_ssml_special_chars_do_not_break_fast_rate(tts):
    # при rate != medium текст уходит в SSML — & и < должны экранироваться
    audio = tts.synth("Он & она < тут.", "baya", "fast")
    assert len(audio) > 0


def test_unknown_voice_rejected(tts):
    with pytest.raises(ValueError):
        tts.synth("Привет.", "nobody", "medium")


def test_unknown_rate_rejected(tts):
    with pytest.raises(ValueError):
        tts.synth("Привет.", "xenia", "warp")


def test_percent_rate_speeds_up(tts):
    text = "Это довольно длинная фраза для проверки темпа речи."
    medium = tts.synth(text, "xenia", "medium")
    faster = tts.synth(text, "xenia", "130%")
    assert len(faster) < len(medium) * 0.9


@pytest.mark.parametrize("bad", ["0%", "1000%", "abc%", "%"])
def test_bad_percent_rate_rejected(tts, bad):
    with pytest.raises(ValueError):
        tts.synth("Привет.", "xenia", bad)


def test_volume_scales_amplitude(tts):
    full = tts.synth("Привет.", "aidar", "medium")
    tts.volume = 0.5
    try:
        half = tts.synth("Привет.", "aidar", "medium")
    finally:
        tts.volume = 1.0
    assert np.allclose(half, full * 0.5, atol=1e-4)

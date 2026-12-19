"""Qwen voice names and tempo: voice gender, pitch shift in the name, tempo multiplier from the queue string."""

import re

MALE_VOICES = ("aiden", "dylan", "eric", "ryan", "uncle_fu")
FEMALE_VOICES = ("serena", "vivian", "sohee", "ono_anna")
_NAMED_RATES = {"x-slow": 0.75, "slow": 0.9, "medium": 1.0, "fast": 1.25, "x-fast": 1.5}
_PERCENT = re.compile(r"^(\d{2,3})%$")
_VIRTUAL = re.compile(r"^([A-Za-z0-9_]+)([+-]\d+(?:\.\d+)?)$")


def split_voice(voice: str) -> tuple[str, float]:
    """'ryan-3' -> ("ryan", -3.0): the Qwen voice and the pitch shift in semitones; "ryan" -> ("ryan", 0.0)."""
    m = _VIRTUAL.match(voice)
    return (m.group(1), float(m.group(2))) if m else (voice, 0.0)


def voice_gender(voice: str) -> str | None:
    """Qwen voice gender: built-in - from a list, clone - from the sample name prefix (m_ / f_)."""
    v = split_voice(voice)[0]
    if v in MALE_VOICES or v.startswith("m_"):
        return "male"
    if v in FEMALE_VOICES or v.startswith("f_"):
        return "female"
    return None


def rate_to_tempo(rate: str) -> float:
    """Queue tempo -> speed multiplier. Percentages are exact for Qwen: 115% = x1.15."""
    if rate in _NAMED_RATES:
        return _NAMED_RATES[rate]
    m = _PERCENT.match(rate)
    if not m:
        raise ValueError(f"неизвестный темп: {rate} (x-slow..x-fast или 50%..200%)")
    tempo = int(m.group(1)) / 100
    if not 0.5 <= tempo <= 2.0:
        raise ValueError(f"темп {rate} вне 50%..200%")
    return tempo

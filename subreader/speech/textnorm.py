"""Preparing utterance text for Silero synthesis.

Silero (v5_6_ru) silently skips digits and Latin letters, and fails on a string without letters,
so numbers are converted to words, and Latin letters and service symbols are removed.
"""

import re

from num2words import num2words

_DROP_CHARS = re.compile(r"[♪♫«»\"“”„*_#]")
_LEADING_DASH = re.compile(r"^\s*[-–—]+\s*")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
_LATIN_WORD = re.compile(r"[A-Za-z]+")
_SPACES = re.compile(r"\s+")
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([,.!?…:;])")
_CYRILLIC = re.compile(r"[А-Яа-яЁё]")
_SENTENCE = re.compile(r"[^.!?…]+(?:[.!?…]+|$)")


def _number_to_words(m: re.Match) -> str:
    raw = m.group(0).replace(",", ".")
    value = float(raw) if "." in raw else int(raw)
    return num2words(value, lang="ru")


def normalize(text: str) -> str:
    """Text suitable for Silero, or an empty string if there is nothing to speak."""
    text = _DROP_CHARS.sub("", text)
    text = _LEADING_DASH.sub("", text)
    text = _NUMBER.sub(_number_to_words, text)
    text = _LATIN_WORD.sub("", text)
    text = _SPACES.sub(" ", text)
    text = _SPACE_BEFORE_PUNCT.sub(r"\1", text).strip()
    return text if _CYRILLIC.search(text) else ""


def split_sentences(text: str) -> list[str]:
    """Splits text into sentences, keeping the sentence-ending marks."""
    return [s.strip() for s in _SENTENCE.findall(text) if s.strip()]

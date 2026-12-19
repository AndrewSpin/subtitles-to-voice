"""Подготовка текста реплики к синтезу Silero.

Silero (v5_6_ru) молча пропускает цифры и латиницу, а на строке без букв падает,
поэтому числа переводятся в слова, латиница и служебные символы убираются.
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
    """Текст, пригодный для Silero, или пустая строка, если озвучивать нечего."""
    text = _DROP_CHARS.sub("", text)
    text = _LEADING_DASH.sub("", text)
    text = _NUMBER.sub(_number_to_words, text)
    text = _LATIN_WORD.sub("", text)
    text = _SPACES.sub(" ", text)
    text = _SPACE_BEFORE_PUNCT.sub(r"\1", text).strip()
    return text if _CYRILLIC.search(text) else ""


def split_sentences(text: str) -> list[str]:
    """Делит текст на предложения, сохраняя знаки конца предложения."""
    return [s.strip() for s in _SENTENCE.findall(text) if s.strip()]

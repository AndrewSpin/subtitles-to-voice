"""Чистка текста после OCR и отсев повторно распознанных субтитров."""

import re
import time
from difflib import SequenceMatcher
from typing import Callable

# Латинские буквы, которые OCR путает с похожими русскими
_LATIN_TO_CYR = str.maketrans({
    "A": "А", "B": "В", "C": "С", "E": "Е", "H": "Н", "K": "К", "M": "М",
    "O": "О", "P": "Р", "T": "Т", "X": "Х", "Y": "У",
    "a": "а", "c": "с", "e": "е", "k": "к", "o": "о", "p": "р", "x": "х", "y": "у",
})
_WORD = re.compile(r"[A-Za-zА-Яа-яЁё0-9]+")
_CYR = re.compile(r"[А-Яа-яЁё]")
_LATIN_OR_ZERO = re.compile(r"[A-Za-z0]")
_SPACES = re.compile(r"[ \t ]+")
_BRACKETS = re.compile(r"\[[^\]]*\]")
_NOT_LETTER = re.compile(r"[\W_]+")


def _fix_word(m: re.Match) -> str:
    word = m.group(0)
    if not _CYR.search(word) or not _LATIN_OR_ZERO.search(word):
        return word
    letters = [c for c in word if c.isalpha()]
    zero = "О" if letters and all(c.isupper() for c in letters) else "о"
    return word.translate(_LATIN_TO_CYR).replace("0", zero)


def clean(text: str, strip_brackets: bool = True) -> str:
    """Убрать [пометки], исправить латиницу/0 внутри русских слов, нормализовать пробелы и строки."""
    if strip_brackets:
        text = _BRACKETS.sub(" ", text)  # пометки вроде [По-испански] не озвучиваем
    lines = (_SPACES.sub(" ", line).strip() for line in text.splitlines())
    return "\n".join(_WORD.sub(_fix_word, line) for line in lines if line)


def _signature(text: str) -> str:
    return _NOT_LETTER.sub("", text.casefold().translate(_LATIN_TO_CYR))


class Deduplicator:
    """Отсекает субтитр, если похожий уже был за последние window_sec секунд.

    Ловит повторное срабатывание на тот же субтитр, мелкие расхождения OCR,
    «мигание» A -> B -> A на смене кадров и часть недавнего субтитра (OCR на одном кадре
    прочитал одну строку из двух) — последнее только для текста от min_part_len букв.
    """

    def __init__(self, threshold: float = 0.85, window_sec: float = 5.0,
                 clock: Callable[[], float] = time.perf_counter, min_part_len: int = 15):
        self.threshold = threshold
        self.window_sec = window_sec
        self.min_part_len = min_part_len
        self.clock = clock
        self._recent: dict[str, float] = {}  # сигнатура -> когда видели последний раз

    def is_new(self, text: str) -> bool:
        sig = _signature(text)
        if not sig:
            return False
        now = self.clock()
        self._recent = {s: t for s, t in self._recent.items() if now - t <= self.window_sec}
        for s in self._recent:
            if SequenceMatcher(None, s, sig).ratio() >= self.threshold or self._part_of(sig, s):
                self._recent[s] = now  # субтитр ещё на экране — продлеваем
                return False
        self._recent[sig] = now
        return True

    def _part_of(self, sig: str, whole: str) -> bool:
        """sig почти целиком входит в whole (с поправкой на ошибки OCR)."""
        if len(sig) < self.min_part_len or len(sig) >= len(whole):
            return False
        m = SequenceMatcher(None, whole, sig, autojunk=False)
        return sum(b.size for b in m.get_matching_blocks()) / len(sig) >= self.threshold

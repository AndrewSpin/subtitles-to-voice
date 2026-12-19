"""Cleanup of text after OCR and dropping of re-recognized subtitles."""

import re
import time
from difflib import SequenceMatcher
from typing import Callable

# Latin letters that OCR confuses with similar Russian ones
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
    """Remove [notes], fix Latin letters/0 inside Russian words, normalize spaces and lines."""
    if strip_brackets:
        text = _BRACKETS.sub(" ", text)  # notes like [По-испански] are not spoken
    lines = (_SPACES.sub(" ", line).strip() for line in text.splitlines())
    return "\n".join(_WORD.sub(_fix_word, line) for line in lines if line)


def _signature(text: str) -> str:
    return _NOT_LETTER.sub("", text.casefold().translate(_LATIN_TO_CYR))


class Deduplicator:
    """Drops a subtitle if a similar one was already seen within the last window_sec seconds.

    Catches a repeated trigger on the same subtitle, small OCR discrepancies,
    "flicker" A -> B -> A at frame changes and part of a recent subtitle (OCR on one frame
    read one line of two) - the last only for text of min_part_len letters or more.
    """

    def __init__(self, threshold: float = 0.85, window_sec: float = 5.0,
                 clock: Callable[[], float] = time.perf_counter, min_part_len: int = 15):
        self.threshold = threshold
        self.window_sec = window_sec
        self.min_part_len = min_part_len
        self.clock = clock
        self._recent: dict[str, float] = {}  # signature -> when it was last seen

    def is_new(self, text: str) -> bool:
        sig = _signature(text)
        if not sig:
            return False
        now = self.clock()
        self._recent = {s: t for s, t in self._recent.items() if now - t <= self.window_sec}
        for s in self._recent:
            if SequenceMatcher(None, s, sig).ratio() >= self.threshold or self._part_of(sig, s):
                self._recent[s] = now  # the subtitle is still on screen - extend
                return False
        self._recent[sig] = now
        return True

    def _part_of(self, sig: str, whole: str) -> bool:
        """sig almost wholly fits into whole (allowing for OCR errors)."""
        if len(sig) < self.min_part_len or len(sig) >= len(whole):
            return False
        m = SequenceMatcher(None, whole, sig, autojunk=False)
        return sum(b.size for b in m.get_matching_blocks()) / len(sig) >= self.threshold

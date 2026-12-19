"""Склейка: сырой OCR-текст -> реплики для озвучки."""

from subreader.speech.contract import Utterance

from .cleanup import Deduplicator, clean
from .speaker import SpeakerParser


def _is_caps_line(line: str) -> bool:
    """Строка в основном заглавными (подсказки интерфейса игры: ВЫБРАТЬ, НАЗАД,
    в том числе с обрывком соседнего слова: «ть НАЗАД»)."""
    letters = [c for c in line if c.isalpha()]
    return len(letters) >= 3 and sum(c.isupper() for c in letters) >= 0.6 * len(letters)


def _is_foreign_line(line: str) -> bool:
    """Строка не на русском: вывески и надписи в мире игры (DOGS, RENT)."""
    letters = [c for c in line if c.isalpha()]
    cyr = sum("а" <= c.lower() <= "я" or c.lower() == "ё" for c in letters)
    return cyr < 0.5 * len(letters) or cyr < 2


class SubtitleProcessor:
    def __init__(self, parser: SpeakerParser | None = None,
                 dedup: Deduplicator | None = None, start_seq: int = 1,
                 drop_caps_lines: bool = True):
        self.parser = parser or SpeakerParser()
        self.dedup = dedup or Deduplicator()
        self._seq = start_seq
        self.drop_caps_lines = drop_caps_lines

    def process(self, raw_text: str, t_detected: float | None = None) -> list[Utterance]:
        """Один устоявшийся субтитр -> реплики. Пусто, если текст пуст или это повтор."""
        # если шаблон говорящего сам в квадратных скобках («[Имя] текст»), скобки не трогаем
        text = clean(raw_text, strip_brackets="[" not in self.parser.template)
        if self.drop_caps_lines:
            text = "\n".join(line for line in text.split("\n")
                             if not _is_caps_line(line) and not _is_foreign_line(line))
        if not text:
            return []
        result = []
        for line in self.parser.parse(text):
            # повтор отсеиваем по каждой реплике: субтитр из двух плашек меняется
            # целиком, когда одна из них исчезает или добавляется новая. Только по тексту:
            # имя говорящего делало разные короткие реплики одного персонажа «похожими»
            if not self.dedup.is_new(line.text):
                continue
            result.append(Utterance(seq=self._seq, text=line.text,
                                    speaker=line.speaker, t_detected=t_detected))
            self._seq += 1
        return result

    def reset(self) -> None:
        """Забыть последнего говорящего (например, при перемотке фильма)."""
        self.parser.reset()

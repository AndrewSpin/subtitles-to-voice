"""Gluing: raw OCR text -> utterances for speech."""

from subreader.speech.contract import Utterance

from .cleanup import Deduplicator, clean
from .speaker import SpeakerParser


def _is_caps_line(line: str) -> bool:
    """A line mostly in capitals (game interface hints: ВЫБРАТЬ, НАЗАД,
    including with a fragment of a neighboring word: "ть НАЗАД")."""
    letters = [c for c in line if c.isalpha()]
    return len(letters) >= 3 and sum(c.isupper() for c in letters) >= 0.6 * len(letters)


def _is_foreign_line(line: str) -> bool:
    """A line not in Russian: signs and inscriptions in the game world (DOGS, RENT)."""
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
        """One settled subtitle -> utterances. Empty if the text is empty or it is a repeat."""
        # if the speaker template is itself in square brackets ("[Имя] текст"), leave the brackets alone
        text = clean(raw_text, strip_brackets="[" not in self.parser.template)
        if self.drop_caps_lines:
            text = "\n".join(line for line in text.split("\n")
                             if not _is_caps_line(line) and not _is_foreign_line(line))
        if not text:
            return []
        result = []
        for line in self.parser.parse(text):
            # repeats are dropped per utterance: a subtitle of two plates changes
            # as a whole when one of them disappears or a new one is added. By text only:
            # the speaker name made different short utterances of one character "similar"
            if not self.dedup.is_new(line.text):
                continue
            result.append(Utterance(seq=self._seq, text=line.text,
                                    speaker=line.speaker, t_detected=t_detected))
            self._seq += 1
        return result

    def reset(self) -> None:
        """Forget the last speaker (for example, when rewinding a film)."""
        self.parser.reset()

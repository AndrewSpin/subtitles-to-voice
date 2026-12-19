"""Разбор субтитра на реплики с именами говорящих."""

import re
from dataclasses import dataclass
from difflib import SequenceMatcher

_DASH = re.compile(r"^\s*[-–—]\s*")
# слово имени: с заглавной буквы, дальше только буквы («Иван», «ИВАН»)
_WORD = r"[A-ZА-ЯЁ][^\W\d_]*"
# имя: «Иван», «Тётя Валя», «Анна-Мария»; или роль: «Сотрудница полиции»,
# «Местные жительницы» — со строчными словами, но тогда это должна быть именная
# группа (иначе «Слушай сюда: …» стало бы говорящим), см. _is_role
_LOWER_WORD = r"[а-яёa-z][^\W\d_]*"
_NAME = rf"{_WORD}(?:[-\s]{_WORD})?|{_WORD}(?:\s{_LOWER_WORD}){{1,2}}"
_MAX_NAME_LEN = 30
_MIN_FUZZY_LEN = 5


@dataclass(frozen=True)
class Line:
    """Одна реплика: кто говорит (None — неизвестно) и что."""

    speaker: str | None
    text: str


def compile_template(template: str) -> re.Pattern:
    """Шаблон «{name}: {text}» или регулярное выражение с группами name и text."""
    if "{name}" in template and "{text}" in template:
        parts = re.split(r"(\{name\}|\{text\})", template)
        out = []
        for part in parts:
            if part == "{name}":
                out.append(f"(?P<name>{_NAME})")
            elif part == "{text}":
                out.append("(?P<text>.*)")
            elif part.strip():
                out.append(r"\s*" + re.escape(part.strip()) + r"\s*")
            else:
                out.append(r"\s*")
        return re.compile(r"^\s*" + "".join(out) + r"\s*$")
    pattern = re.compile(template)
    if not {"name", "text"} <= set(pattern.groupindex):
        raise ValueError("В шаблоне должны быть группы name и text")
    return pattern


def _normalize(name: str) -> str:
    name = name.strip()
    return name.title() if name.isupper() else name


# части речи, которых не бывает в имени/роли: «Слушай сюда», «Вот что», «Я понял»
_NOT_NAME = {"VERB", "INFN", "PRCL", "CONJ", "ADVB", "PRED", "NPRO", "INTJ", "GRND", "COMP"}


def _is_role(name: str) -> bool:
    """Имя со строчными словами — роль («Сотрудница полиции», «Голос по рации»),
    если в нём нет глаголов, частиц, наречий, местоимений и т.п."""
    words = name.split()
    if len(words) < 2 or not any(w[0].islower() for w in words[1:]):
        return True  # обычное имя, проверять нечего
    from subreader.speech.voices import _morph

    return not any(_morph().parse(w)[0].tag.POS in _NOT_NAME for w in words)


def _key(name: str) -> str:
    return name.casefold().replace("ё", "е")


class SpeakerParser:
    def __init__(self, template: str = "{name}: {text}",
                 known_names: list[str] | None = None,
                 fuzzy_threshold: float = 0.8):
        self.template = template
        self.pattern = compile_template(template)
        self.fuzzy_threshold = fuzzy_threshold
        self._names: list[str] = [_normalize(n) for n in (known_names or [])]
        self._last: str | None = None

    def reset(self) -> None:
        """Забыть последнего говорящего (например, при перемотке)."""
        self._last = None

    def _canonical(self, raw: str) -> str:
        name = _normalize(raw)
        key = _key(name)
        for known in self._names:
            if _key(known) == key:
                return known
        if len(key) >= _MIN_FUZZY_LEN:
            best, best_ratio = None, 0.0
            for known in self._names:
                k = _key(known)
                if len(k) < _MIN_FUZZY_LEN:
                    continue
                ratio = SequenceMatcher(None, k, key).ratio()
                if ratio >= self.fuzzy_threshold and ratio > best_ratio:
                    best, best_ratio = known, ratio
            if best is not None:
                return best
        self._names.append(name)
        return name

    def _match(self, line: str) -> tuple[str, str] | None:
        m = self.pattern.match(line)
        if not m:
            return None
        name = m.group("name").strip()
        if not name or len(name) > _MAX_NAME_LEN or not _is_role(name):
            return None
        return name, m.group("text").strip()

    def parse(self, text: str) -> list[Line]:
        # сегмент: [говорящий, текст, можно ли подставить прошлого говорящего]
        segments: list[list] = []
        for raw in text.splitlines():
            if not raw.strip():
                continue
            dash = _DASH.match(raw)
            body = raw[dash.end():] if dash else raw
            found = self._match(body)
            if found:
                segments.append([self._canonical(found[0]), found[1], False])
            elif dash:
                segments.append([None, body.strip(), False])
            elif segments:
                segments[-1][1] = f"{segments[-1][1]} {body.strip()}"
            else:
                segments.append([None, body.strip(), True])
        lines = []
        for speaker, body, carry in segments:
            body = body.strip()
            if not body:
                continue
            lines.append(Line(self._last if carry and speaker is None else speaker, body))
        if lines:
            self._last = lines[-1].speaker
        return lines

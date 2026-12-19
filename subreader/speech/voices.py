"""Выбор голоса по имени говорящего."""

import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

MALE, FEMALE = "male", "female"


@lru_cache(maxsize=1)
def _morph():
    import pymorphy3

    return pymorphy3.MorphAnalyzer()


def guess_gender(name: str) -> str | None:
    """Пол по имени: "male", "female" или None, если имя бывает и мужским, и женским (Саша, Женя)."""
    words = name.strip().split()
    if not words:
        return None
    word = words[0]
    if len(words) > 1 and not any("Name" in p.tag for p in _morph().parse(word)):
        # роль («Местные жительницы», «Сотрудница полиции»): пол первого существительного
        for w in words:
            best = _morph().parse(w)[0]
            if best.tag.POS == "NOUN":
                gender = best.tag.gender or _morph().parse(best.normal_form)[0].tag.gender  # мн. ч. — по лемме
                if gender in ("masc", "femn"):
                    return MALE if gender == "masc" else FEMALE
                break
    names = [p for p in _morph().parse(word) if "Name" in p.tag]
    if names:
        best = max(names, key=lambda p: p.score)
        return {"masc": MALE, "femn": FEMALE}.get(best.tag.gender)
    # имени нет в словаре — по окончанию
    return FEMALE if word.lower()[-1] in "ая" else MALE


def _key(name: str | None) -> str:
    return (name or "").strip().casefold().replace("ё", "е")


class VoiceResolver:
    """Имя говорящего -> голос.

    Порядок: голос из конфига -> сохранённое назначение -> голос нужного пола
    из пула, наименее занятый. Назначения сохраняются в JSON, если задан путь.
    """

    def __init__(self, male: list[str], female: list[str], default_voice: str,
                 speakers: dict[str, dict] | None = None,
                 assignments_path: str | Path | None = None,
                 minor_patterns: list[str] | None = None,
                 minor_pools: dict[str, list[str]] | None = None):
        self.pools = {MALE: list(male), FEMALE: list(female)}
        # второстепенные (имя содержит одну из подстрок, напр. «житель», «местн») — голоса minor_pools
        # (Silero); без minor_pools правило выключено
        self.minor_patterns = [_key(p) for p in (minor_patterns or []) if _key(p)]
        self.minor_pools = {MALE: list((minor_pools or {}).get(MALE, [])),
                            FEMALE: list((minor_pools or {}).get(FEMALE, []))}
        self.default_voice = default_voice
        self.speakers = {_key(k): v or {} for k, v in (speakers or {}).items()}
        self.path = Path(assignments_path) if assignments_path else None
        known = set(male) | set(female) | set(self.minor_pools[MALE]) | set(self.minor_pools[FEMALE])
        self.assigned: dict[str, str] = {
            k: v for k, v in self._load().items() if v in known and k not in self._explicit()
        }

    def warmup(self) -> None:
        """Загрузить словарь pymorphy3 заранее (~0,5 с), а не на первой реплике."""
        _morph()

    def _explicit(self) -> dict[str, str]:
        return {k: v["voice"] for k, v in self.speakers.items() if v.get("voice")}

    def _load(self) -> dict[str, str]:
        if self.path and self.path.is_file():
            try:
                return json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return {}
        return {}

    def _save(self) -> None:
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.assigned, ensure_ascii=False, indent=1),
                                 encoding="utf-8")

    def style(self, speaker: str | None) -> str | None:
        """Описание манеры речи персонажа (characters.yaml) или None."""
        return self.speakers.get(_key(speaker), {}).get("style") or None

    def params(self, speaker: str | None) -> dict:
        """Настройки синтеза персонажа для Qwen: style, pitch (полутона), speed (множитель),
        instructions (свой стиль), temperature."""
        e = self.speakers.get(_key(speaker), {})
        out = {k: e[k] for k in ("style", "pitch", "speed", "instructions") if e.get(k)}
        if e.get("temperature") is not None:
            out["temperature"] = e["temperature"]
        return out

    def is_minor(self, speaker: str | None) -> bool:
        """Второстепенный персонаж: в имени есть подстрока из minor_patterns и он не в characters."""
        key = _key(speaker)
        if not key or not self.minor_patterns or key in self._explicit():
            return False
        if not (self.minor_pools[MALE] or self.minor_pools[FEMALE]):
            return False
        return any(p in key for p in self.minor_patterns)

    def resolve(self, speaker: str | None) -> str:
        key = _key(speaker)
        if not key:
            return self.default_voice
        explicit = self._explicit()
        if key in explicit:
            return explicit[key]
        minor = self.is_minor(speaker)
        if key in self.assigned:
            v = self.assigned[key]
            in_minor = v in self.minor_pools[MALE] or v in self.minor_pools[FEMALE]
            if in_minor == minor:  # правило поменяли — назначить заново
                return v

        gender = self.speakers.get(key, {}).get("gender") or guess_gender(speaker) or MALE
        used = Counter(list(explicit.values()) + list(self.assigned.values()))
        pool = (self.minor_pools if minor else self.pools)[gender] or self.pools[gender]
        voice = min(pool, key=lambda v: (used[v], pool.index(v)))
        self.assigned[key] = voice
        self._save()
        return voice

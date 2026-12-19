"""Choosing a voice by the speaker's name."""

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
    """Gender by name: "male", "female" or None if the name can be both male and female (Саша, Женя)."""
    words = name.strip().split()
    if not words:
        return None
    word = words[0]
    if len(words) > 1 and not any("Name" in p.tag for p in _morph().parse(word)):
        # a role ("Местные жительницы", "Сотрудница полиции"): the gender of the first noun
        for w in words:
            best = _morph().parse(w)[0]
            if best.tag.POS == "NOUN":
                gender = best.tag.gender or _morph().parse(best.normal_form)[0].tag.gender  # plural - by the lemma
                if gender in ("masc", "femn"):
                    return MALE if gender == "masc" else FEMALE
                break
    names = [p for p in _morph().parse(word) if "Name" in p.tag]
    if names:
        best = max(names, key=lambda p: p.score)
        return {"masc": MALE, "femn": FEMALE}.get(best.tag.gender)
    # the name is not in the dictionary - by the ending
    return FEMALE if word.lower()[-1] in "ая" else MALE


def _key(name: str | None) -> str:
    return (name or "").strip().casefold().replace("ё", "е")


class VoiceResolver:
    """Speaker name -> voice.

    Order: the voice from the config -> a saved assignment -> a voice of the right gender
    from the pool, the least used. Assignments are saved to JSON if a path is set.
    """

    def __init__(self, male: list[str], female: list[str], default_voice: str,
                 speakers: dict[str, dict] | None = None,
                 assignments_path: str | Path | None = None,
                 minor_patterns: list[str] | None = None,
                 minor_pools: dict[str, list[str]] | None = None):
        self.pools = {MALE: list(male), FEMALE: list(female)}
        # minor characters (the name contains one of the substrings, e.g. "житель", "местн") - minor_pools voices
        # (Silero); without minor_pools the rule is off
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
        """Load the pymorphy3 dictionary in advance (~0.5 s) rather than on the first utterance."""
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
        """The character's speech manner description (characters.yaml) or None."""
        return self.speakers.get(_key(speaker), {}).get("style") or None

    def params(self, speaker: str | None) -> dict:
        """The character's synthesis settings for Qwen: style, pitch (semitones), speed (multiplier),
        instructions (own style), temperature."""
        e = self.speakers.get(_key(speaker), {})
        out = {k: e[k] for k in ("style", "pitch", "speed", "instructions") if e.get(k)}
        if e.get("temperature") is not None:
            out["temperature"] = e["temperature"]
        return out

    def is_minor(self, speaker: str | None) -> bool:
        """A minor character: the name has a substring from minor_patterns and is not in characters."""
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
            if in_minor == minor:  # the rule was changed - assign again
                return v

        gender = self.speakers.get(key, {}).get("gender") or guess_gender(speaker) or MALE
        used = Counter(list(explicit.values()) + list(self.assigned.values()))
        pool = (self.minor_pools if minor else self.pools)[gender] or self.pools[gender]
        voice = min(pool, key=lambda v: (used[v], pool.index(v)))
        self.assigned[key] = voice
        self._save()
        return voice

"""Speech module settings (the speech section in config.yaml)."""

import os
from dataclasses import dataclass, field, fields
from pathlib import Path

from .engine import QueuePolicy
from .qwen_config import QwenConfig

_LOCAL = "%LOCALAPPDATA%/sub-reader"


def _path(value: str | Path | None) -> Path | None:
    if value is None:
        return None
    return Path(os.path.expandvars(str(value)))


@dataclass
class SpeechConfig:
    engine: str = "silero"   # silero | qwen (Qwen3-TTS via the CrispASR server, Silero is the fallback)
    qwen: QwenConfig = field(default_factory=QwenConfig)
    model: str = "v5_6_ru"
    model_dir: Path | None = field(default_factory=lambda: _path(f"{_LOCAL}/models"))
    sample_rate: int = 48000
    threads: int = 4
    default_voice: str = "eugene"
    male: list[str] = field(default_factory=lambda: ["aidar", "eugene"])
    female: list[str] = field(default_factory=lambda: ["baya", "kseniya", "xenia"])
    speakers: dict[str, dict] = field(default_factory=dict)
    # engine: qwen - minor characters (the name contains a substring, case-insensitive) are voiced by Silero
    silero_volume: float = 0.2   # Silero volume (amplitude multiplier): 0.2 - by ear half as loud as Qwen
    silero_speakers: list[str] = field(default_factory=lambda: ["житель", "жители", "местн", "работник", "работниц", "водитель", "турист"])
    # characters from the voices page (name -> voice, style); the path is relative to config.yaml
    characters_file: Path | None = field(default_factory=lambda: Path("characters.yaml"))
    assignments_file: Path | None = field(default_factory=lambda: _path(f"{_LOCAL}/voice_assignments.json"))
    queue: QueuePolicy = field(default_factory=QueuePolicy)
    output_device: int | str | None = None
    keepalive_db: float | None = None   # inaudible noise in the pauses, e.g. -70: keeps the speakers from falling asleep

    @classmethod
    def from_dict(cls, d: dict) -> "SpeechConfig":
        d = dict(d or {})
        c = cls()
        voices = d.pop("voices", None) or {}
        c.male = list(voices.get("male", c.male))
        c.female = list(voices.get("female", c.female))
        c.qwen = QwenConfig.from_dict(d.pop("qwen", None))
        queue = d.pop("queue", None) or {}
        known_q = {f.name for f in fields(QueuePolicy)}
        c.queue = QueuePolicy(**{k: v for k, v in queue.items() if k in known_q})
        for key in ("model_dir", "assignments_file", "characters_file"):
            if key in d:
                setattr(c, key, _path(d.pop(key)))
        for f in fields(cls):
            if f.name in d:
                setattr(c, f.name, d[f.name])
        c.speakers = dict(c.speakers or {})
        if c.engine not in ("silero", "qwen"):
            raise ValueError(f"speech.engine: {c.engine!r}, нужно silero или qwen")
        return c

    @classmethod
    def from_yaml(cls, path: str | Path) -> "SpeechConfig":
        p = Path(path)
        if not p.is_file():
            return cls()
        import yaml

        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        c = cls.from_dict(data.get("speech") or {})
        c.load_characters(base=p.parent)
        return c

    def characters_path(self, base: Path | None = None) -> Path | None:
        if self.characters_file is None:
            return None
        f = Path(self.characters_file)
        return f if f.is_absolute() or base is None else base / f

    def load_characters(self, base: Path | None = None) -> None:
        """Add the characters from characters.yaml to speakers (characters take precedence over config.yaml entries)."""
        from .characters import load

        path = self.characters_path(base)
        if path is None:
            return
        self.characters_file = path
        for name, entry in load(path).items():
            self.speakers[name] = {**self.speakers.get(name, {}), **entry}

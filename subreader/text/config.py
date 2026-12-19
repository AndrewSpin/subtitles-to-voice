"""Настройки текстового модуля (секция text в config.yaml)."""

from dataclasses import dataclass, fields
from pathlib import Path


@dataclass
class TextConfig:
    speaker_template: str = "{name}: {text}"
    fuzzy_threshold: float = 0.8
    dedup_threshold: float = 0.85
    dedup_window_sec: float = 5.0
    drop_caps_lines: bool = True   # отбрасывать строки целиком ЗАГЛАВНЫМИ (подсказки интерфейса)

    @classmethod
    def from_dict(cls, d: dict | None) -> "TextConfig":
        d = d or {}
        return cls(**{f.name: d[f.name] for f in fields(cls) if f.name in d})

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TextConfig":
        p = Path(path)
        if not p.is_file():
            return cls()
        import yaml

        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        return cls.from_dict(data.get("text") or {})

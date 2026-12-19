"""Чтение секции config.yaml в dataclass-настройки (для секций app, voicelab, qwenlab)."""

import os
from dataclasses import fields
from pathlib import Path


def load_section(path: str | Path, name: str) -> dict:
    """Секция name из yaml-файла; нет файла или секции — пустой словарь."""
    p = Path(path)
    if not p.is_file():
        return {}
    import yaml

    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    return dict(data.get(name) or {})


def fill(obj, d: dict | None, paths: tuple[str, ...] = ()):
    """Записать в поля dataclass значения из d (только известные ключи); поля из paths —
    пути с %ПЕРЕМЕННЫМИ% окружения, раскрываются."""
    for f in fields(obj):
        if d and f.name in d:
            v = d[f.name]
            setattr(obj, f.name, os.path.expandvars(str(v)) if f.name in paths else v)
    return obj

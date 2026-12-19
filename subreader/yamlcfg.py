"""Reading a config.yaml section into dataclass settings (for the app, voicelab, qwenlab sections)."""

import os
from dataclasses import fields
from pathlib import Path


def load_section(path: str | Path, name: str) -> dict:
    """Section name of a yaml file; no file or section - an empty dict."""
    p = Path(path)
    if not p.is_file():
        return {}
    import yaml

    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    return dict(data.get(name) or {})


def fill(obj, d: dict | None, paths: tuple[str, ...] = ()):
    """Write values from d into the dataclass fields (known keys only); fields from paths are
    paths with %VARIABLES% of the environment, they are expanded."""
    for f in fields(obj):
        if d and f.name in d:
            v = d[f.name]
            setattr(obj, f.name, os.path.expandvars(str(v)) if f.name in paths else v)
    return obj

"""Settings of the program as a whole (the app section in config.yaml)."""

from dataclasses import dataclass
from pathlib import Path

from subreader.yamlcfg import fill, load_section


@dataclass
class AppConfig:
    reconnect_delay_sec: float = 2.0   # pause before reconnecting a live source after a drop
    finish_wait_sec: float = 3.0       # at the end of a run: how long to wait for the speech to finish the last utterances
    debug_every_sec: float = 2.0       # --debug-dir: a frame snapshot every this many seconds (and a frame of each OCR run)
    record_max_minutes: float = 20.0   # --record stops after this many minutes (the program keeps running); 0 = no limit

    @classmethod
    def from_dict(cls, d: dict | None) -> "AppConfig":
        return fill(cls(), d)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "AppConfig":
        return cls.from_dict(load_section(path, "app"))

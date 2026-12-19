"""Настройки программы в целом (секция app в config.yaml)."""

from dataclasses import dataclass
from pathlib import Path

from subreader.yamlcfg import fill, load_section


@dataclass
class AppConfig:
    reconnect_delay_sec: float = 2.0   # пауза перед переподключением живого источника после обрыва
    finish_wait_sec: float = 3.0       # в конце прогона: сколько ждать, пока озвучка доиграет последние реплики
    debug_every_sec: float = 2.0       # --debug-dir: снимок кадра раз в столько секунд (и кадр каждого OCR)
    record_max_minutes: float = 20.0   # --record: после стольких минут запись останавливается (программа работает дальше); 0 — без предела

    @classmethod
    def from_dict(cls, d: dict | None) -> "AppConfig":
        return fill(cls(), d)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "AppConfig":
        return cls.from_dict(load_section(path, "app"))

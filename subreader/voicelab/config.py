"""Настройки страницы голосов (секция voicelab в config.yaml)."""

from dataclasses import dataclass
from pathlib import Path

from subreader.yamlcfg import fill, load_section


@dataclass
class VoicelabConfig:
    port: int = 8092   # порт страницы голосов (http://127.0.0.1:<port>); флаг --port важнее
    # кэш синтезированных образцов голосов; в имени файла — хэш общего стиля
    samples_dir: str = "%LOCALAPPDATA%/sub-reader/voice_samples"

    @classmethod
    def from_dict(cls, d: dict | None) -> "VoicelabConfig":
        return fill(cls(), d, paths=("samples_dir",))

    @classmethod
    def from_yaml(cls, path: str | Path) -> "VoicelabConfig":
        return cls.from_dict(load_section(path, "voicelab"))

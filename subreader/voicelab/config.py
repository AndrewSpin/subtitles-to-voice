"""Voices page settings (the voicelab section in config.yaml)."""

from dataclasses import dataclass
from pathlib import Path

from subreader.yamlcfg import fill, load_section


@dataclass
class VoicelabConfig:
    port: int = 8092   # voices page port (http://127.0.0.1:<port>); the --port flag takes precedence
    # cache of synthesized voice samples; the file name holds a hash of the general style
    samples_dir: str = "%LOCALAPPDATA%/sub-reader/voice_samples"

    @classmethod
    def from_dict(cls, d: dict | None) -> "VoicelabConfig":
        return fill(cls(), d, paths=("samples_dir",))

    @classmethod
    def from_yaml(cls, path: str | Path) -> "VoicelabConfig":
        return cls.from_dict(load_section(path, "voicelab"))

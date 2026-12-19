"""Qwen sandbox settings (the qwenlab section in config.yaml)."""

from dataclasses import dataclass
from pathlib import Path

from subreader.speech.qwen_config import QwenConfig
from subreader.yamlcfg import fill, load_section


@dataclass
class QwenLabConfig:
    port: int = 8094          # sandbox page port (http://127.0.0.1:<port>); the --port flag takes precedence
    server_port: int = 8093   # port of the sandbox's own CrispASR server; the --server-port flag takes precedence
    # takes (takes), clone samples (voices), sandbox server log
    data_dir: str = "%LOCALAPPDATA%/sub-reader/qwenlab"
    server_start_timeout_sec: float = 1800.0  # how long to wait for the server to be ready (including model download)
    request_timeout_sec: float = 300.0        # limit for waiting for a synthesis response
    transcribe_timeout_sec: float = 600.0     # limit for recognizing the sample text
    app_server_port: int = QwenConfig().port  # the program's server that the "Close" button stops: speech.qwen.port

    @classmethod
    def from_dict(cls, d: dict | None, app_server_port: int | None = None) -> "QwenLabConfig":
        c = fill(cls(), d, paths=("data_dir",))
        if app_server_port is not None and not (d and "app_server_port" in d):
            c.app_server_port = app_server_port
        return c

    @classmethod
    def from_yaml(cls, path: str | Path) -> "QwenLabConfig":
        port = QwenConfig.from_dict(load_section(path, "speech").get("qwen")).port
        return cls.from_dict(load_section(path, "qwenlab"), app_server_port=port)

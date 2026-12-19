"""Настройки песочницы Qwen (секция qwenlab в config.yaml)."""

from dataclasses import dataclass
from pathlib import Path

from subreader.speech.qwen_config import QwenConfig
from subreader.yamlcfg import fill, load_section


@dataclass
class QwenLabConfig:
    port: int = 8094          # порт страницы песочницы (http://127.0.0.1:<port>); флаг --port важнее
    server_port: int = 8093   # порт собственного сервера CrispASR песочницы; флаг --server-port важнее
    # дубли (takes), образцы клонов (voices), журнал сервера песочницы
    data_dir: str = "%LOCALAPPDATA%/sub-reader/qwenlab"
    server_start_timeout_sec: float = 1800.0  # сколько ждать готовности сервера (с докачкой модели)
    request_timeout_sec: float = 300.0        # предел ожидания ответа на запрос синтеза
    transcribe_timeout_sec: float = 600.0     # предел распознавания текста образца
    app_server_port: int = QwenConfig().port  # сервер программы, который кнопка «Закрыть» останавливает: speech.qwen.port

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

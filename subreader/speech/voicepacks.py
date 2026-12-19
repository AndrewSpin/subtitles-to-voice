"""Голосовые пакеты клонов: <имя>_x.gguf / <имя>_p.gguf рядом с образцом (tools/bake_voicepacks.py, tools/xvec_packs.py)."""

import os
from pathlib import Path

from .qwen_config import QwenConfig


def pack_name(cfg: QwenConfig, base: str) -> str:
    """Имя голоса для сервера: первый найденный пакет <имя><суффикс>.gguf (pack_suffixes), иначе сам образец."""
    if cfg.use_packs and cfg.voice_dir:
        d = Path(os.path.expandvars(cfg.voice_dir))
        for suffix in cfg.pack_suffixes:
            if (d / f"{base}{suffix}.gguf").is_file():
                return f"{base}{suffix}"
    return base

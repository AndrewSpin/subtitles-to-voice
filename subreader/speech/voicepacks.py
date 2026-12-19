"""Clone voice packs: <name>_x.gguf / <name>_p.gguf next to the sample (tools/bake_voicepacks.py, tools/xvec_packs.py)."""

import os
from pathlib import Path

from .qwen_config import QwenConfig


def pack_name(cfg: QwenConfig, base: str) -> str:
    """Voice name for the server: the first pack found <name><suffix>.gguf (pack_suffixes), otherwise the sample itself."""
    if cfg.use_packs and cfg.voice_dir:
        d = Path(os.path.expandvars(cfg.voice_dir))
        for suffix in cfg.pack_suffixes:
            if (d / f"{base}{suffix}.gguf").is_file():
                return f"{base}{suffix}"
    return base

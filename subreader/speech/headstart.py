"""Audio headroom before a phrase starts (speech.qwen.head_start_*)."""

from .qwen_config import QwenConfig


def head_start_sec(cfg: QwenConfig, parts: list[str]) -> float:
    """Headroom by the longest part of the phrase (parts - after splitting): head_start_sec plus, beyond
    head_start_from_chars characters, another head_start_per_char per character, no more than head_start_max_sec."""
    longest = max((len(p) for p in parts), default=0)
    extra = max(0, longest - cfg.head_start_from_chars) * cfg.head_start_per_char
    return max(0.0, min(cfg.head_start_max_sec, cfg.head_start_sec + extra))

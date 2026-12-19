"""Запас звука перед стартом фразы (speech.qwen.head_start_*)."""

from .qwen_config import QwenConfig


def head_start_sec(cfg: QwenConfig, parts: list[str]) -> float:
    """Запас по самой длинной части фразы (parts — после разбиения): head_start_sec и сверх
    head_start_from_chars символов ещё head_start_per_char на символ, не больше head_start_max_sec."""
    longest = max((len(p) for p in parts), default=0)
    extra = max(0, longest - cfg.head_start_from_chars) * cfg.head_start_per_char
    return max(0.0, min(cfg.head_start_max_sec, cfg.head_start_sec + extra))

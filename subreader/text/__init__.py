"""Text module: OCR cleanup, dropping repeats, speaker parsing."""

from .cleanup import Deduplicator
from .config import TextConfig
from .processor import SubtitleProcessor
from .speaker import SpeakerParser

__all__ = ["SubtitleProcessor", "SpeakerParser", "TextConfig", "build_processor"]


def build_processor(text_cfg: TextConfig,
                    known_names: list[str] | None = None) -> SubtitleProcessor:
    """Build a subtitle processor from the settings."""
    parser = SpeakerParser(template=text_cfg.speaker_template, known_names=known_names,
                           fuzzy_threshold=text_cfg.fuzzy_threshold)
    dedup = Deduplicator(threshold=text_cfg.dedup_threshold, window_sec=text_cfg.dedup_window_sec)
    return SubtitleProcessor(parser=parser, dedup=dedup, drop_caps_lines=text_cfg.drop_caps_lines)

"""Vision: video frames -> raw subtitle text. Plan: docs/archive/vision-plan.md."""

from .config import VisionConfig
from .reader import RawSubtitle, SubtitleReader

__all__ = ["VisionConfig", "RawSubtitle", "SubtitleReader"]

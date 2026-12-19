"""Зрение: кадры видео -> сырой текст субтитров. План: docs/archive/vision-plan.md."""

from .config import VisionConfig
from .reader import RawSubtitle, SubtitleReader

__all__ = ["VisionConfig", "RawSubtitle", "SubtitleReader"]

"""Data contract of the speech module (see docs/speech-module.md)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Utterance:
    """A single utterance for speech."""

    seq: int                          # monotonically increasing utterance number
    text: str                         # text without the name prefix
    speaker: str | None = None        # name as in the subtitle; None - the speaker is unknown
    t_detected: float | None = None   # time.perf_counter() of subtitle stabilization


@dataclass(frozen=True)
class SpeechEvent:
    """An event for metrics and debugging."""

    seq: int
    kind: str          # queued | skipped | dropped | error | synth_start | synth_done | audio_start | audio_end
    t: float           # time.perf_counter()
    voice: str | None = None
    rate: str | None = None
    info: str = ""

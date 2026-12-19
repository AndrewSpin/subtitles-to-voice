"""Контракт данных модуля озвучки (см. docs/speech-module.md)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Utterance:
    """Одна реплика для озвучки."""

    seq: int                          # монотонно растущий номер реплики
    text: str                         # текст без префикса имени
    speaker: str | None = None        # имя как в субтитре; None — говорящий неизвестен
    t_detected: float | None = None   # time.perf_counter() стабилизации субтитра


@dataclass(frozen=True)
class SpeechEvent:
    """Событие для метрик и отладки."""

    seq: int
    kind: str          # queued | skipped | dropped | error | synth_start | synth_done | audio_start | audio_end
    t: float           # time.perf_counter()
    voice: str | None = None
    rate: str | None = None
    info: str = ""

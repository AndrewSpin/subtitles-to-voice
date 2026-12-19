"""Speech engine selection. Each engine has one method: speak(text, voice, tempo, ...) -> audio chunks.

- SileroSpeaker: splits the text into sentences itself (Silero returns audio only whole - the first
  sentence sounds while the next ones are being synthesized). It maps a Qwen voice to a Silero voice of the same gender.
- QwenSpeaker: sends the text whole in one request, the sound arrives as a stream. On a connection error it marks the
  server as not ready (from then on everything goes to Silero until the server is up) and re-raises the error.
- TtsRouter.pick(voice): a Silero voice (minor characters), no Qwen or it is not ready - Silero,
  otherwise Qwen. speak_default - Silero speech, when the chosen engine failed.
"""

from typing import Callable, Iterator

import numpy as np

from .textnorm import split_sentences


class SileroSpeaker:
    name = "silero"

    def __init__(self, tts, voice_map: dict[str, str] | None = None, default_voice: str = "eugene"):
        """tts - SileroTts (synth(text, voice, rate)); voice_map - Qwen voice -> Silero voice."""
        from .qwen import voice_gender
        from .silero import VOICES

        self.tts = tts
        self.voices = set(VOICES)
        self.voice_map = voice_map or {}
        self.default_voice = default_voice
        # the Silero voice by gender for Qwen voices not from the pool: the first voice of that gender in the map
        self.gender_default: dict[str, str] = {}
        for v, sec in self.voice_map.items():
            g = voice_gender(v)
            if g:
                self.gender_default.setdefault(g, sec)

    @staticmethod
    def build_voice_map(qwen_pools: dict[str, list[str]],
                        silero_pools: dict[str, list[str]]) -> dict[str, str]:
        """Qwen voice -> the Silero voice of the same gender with the same position in the list."""
        m = {}
        for gender, voices in qwen_pools.items():
            sec = silero_pools.get(gender) or []
            for i, v in enumerate(voices):
                if sec:
                    m[v] = sec[i % len(sec)]
        return m

    def voice_for(self, voice: str) -> str:
        if voice in self.voices:
            return voice
        if voice in self.voice_map:
            return self.voice_map[voice]
        from .qwen import voice_gender  # a character's clone from characters.yaml - Silero of the same gender

        return self.gender_default.get(voice_gender(voice), self.default_voice)

    def speak(self, text: str, voice: str, rate: str, **params) -> Iterator[np.ndarray]:
        """params (the character's manner, pitch, speed) - for Qwen only, not used here."""
        sv = self.voice_for(voice)
        for sentence in split_sentences(text):
            yield self.tts.synth(sentence, sv, rate)


class QwenSpeaker:
    name = "qwen"

    def __init__(self, tts, log: Callable[[str], None] = print):
        """tts — QwenTts (synth_stream, ready, mark_failed)."""
        self.tts = tts
        self.log = log

    @property
    def ready(self) -> bool:
        return self.tts.ready

    def head_start(self, text: str) -> float:
        """How much audio to accumulate before a phrase starts (seconds)."""
        f = getattr(self.tts, "head_start_sec", None)
        return f(text) if f else 0.0

    def speak(self, text: str, voice: str, rate: str, **params) -> Iterator[np.ndarray]:
        try:
            yield from self.tts.synth_stream(text, voice, rate, **params)
        except Exception as e:
            self.log(f"Qwen: ошибка ({type(e).__name__}: {e}), дальше Silero, пока сервер не вернётся")
            self.tts.mark_failed()
            raise


class TtsRouter:
    def __init__(self, silero: SileroSpeaker, qwen: QwenSpeaker | None = None):
        self.default = silero
        self.qwen = qwen

    def pick(self, voice: str):
        """The engine for a voice: SileroSpeaker or QwenSpeaker."""
        if self.qwen is None or voice in self.default.voices or not self.qwen.ready:
            return self.default
        return self.qwen

    def speak_default(self, text: str, voice: str, rate: str, **params) -> Iterator[np.ndarray]:
        return self.default.speak(text, voice, rate, **params)

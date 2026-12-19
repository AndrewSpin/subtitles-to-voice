"""Выбор движка озвучки. У каждого движка один метод: speak(текст, голос, темп, ...) -> куски звука.

- SileroSpeaker: сам делит текст на предложения (Silero отдаёт звук только целиком — первое
  предложение звучит, пока синтезируются следующие). Голос Qwen переводит в голос Silero того же пола.
- QwenSpeaker: отдаёт текст целиком одним запросом, звук идёт потоком. При ошибке связи помечает
  сервер неготовым (дальше всё идёт в Silero, пока сервер не поднимется) и пробрасывает ошибку.
- TtsRouter.pick(голос): голос Silero (второстепенные персонажи), Qwen нет или он не готов — Silero,
  иначе Qwen. speak_default — озвучка Silero, когда выбранный движок упал.
"""

from typing import Callable, Iterator

import numpy as np

from .textnorm import split_sentences


class SileroSpeaker:
    name = "silero"

    def __init__(self, tts, voice_map: dict[str, str] | None = None, default_voice: str = "eugene"):
        """tts — SileroTts (synth(text, voice, rate)); voice_map — голос Qwen -> голос Silero."""
        from .qwen import voice_gender
        from .silero import VOICES

        self.tts = tts
        self.voices = set(VOICES)
        self.voice_map = voice_map or {}
        self.default_voice = default_voice
        # голос Silero по полу для голосов Qwen не из пула: первый голос этого пола в карте
        self.gender_default: dict[str, str] = {}
        for v, sec in self.voice_map.items():
            g = voice_gender(v)
            if g:
                self.gender_default.setdefault(g, sec)

    @staticmethod
    def build_voice_map(qwen_pools: dict[str, list[str]],
                        silero_pools: dict[str, list[str]]) -> dict[str, str]:
        """Голос Qwen -> голос Silero того же пола с тем же номером в списке."""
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
        from .qwen import voice_gender  # клон персонажа из characters.yaml — Silero того же пола

        return self.gender_default.get(voice_gender(voice), self.default_voice)

    def speak(self, text: str, voice: str, rate: str, **params) -> Iterator[np.ndarray]:
        """params (манера, высота, скорость персонажа) — только для Qwen, здесь не используются."""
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
        """Сколько звука накопить перед стартом фразы (секунды)."""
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
        """Движок для голоса: SileroSpeaker или QwenSpeaker."""
        if self.qwen is None or voice in self.default.voices or not self.qwen.ready:
            return self.default
        return self.qwen

    def speak_default(self, text: str, voice: str, rate: str, **params) -> Iterator[np.ndarray]:
        return self.default.speak(text, voice, rate, **params)

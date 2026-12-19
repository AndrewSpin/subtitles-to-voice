"""Очередь реплик: голос, темп по отставанию, движок от роутера (router.py), воспроизведение."""

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Iterator, Protocol

import numpy as np

from .contract import SpeechEvent, Utterance
from .textnorm import normalize
from .voices import VoiceResolver


class Speaker(Protocol):
    name: str

    def speak(self, text: str, voice: str, rate: str, **params) -> Iterator[np.ndarray]: ...


class Router(Protocol):
    default: Speaker

    def pick(self, voice: str) -> Speaker: ...

    def speak_default(self, text: str, voice: str, rate: str, **params) -> Iterator[np.ndarray]: ...


class Player(Protocol):
    remaining_sec: float

    def push(self, audio: np.ndarray, on_start: Callable[[], None] | None = None,
             on_end: Callable[[], None] | None = None, **kw): ...

    # запас перед стартом (нужны, только если движок его просит: head_start у Qwen)
    # push(..., start_at=clock() + сек) -> кусок; release(кусок); clock() -> float

    def clear(self) -> None: ...


@dataclass
class QueuePolicy:
    rate_fast_after: float = 1.0    # отставание (с), после которого темп fast
    rate_xfast_after: float = 2.5   # ... после которого x-fast
    max_wait_sec: float = 4.0       # реплику старше выбрасываем, если за ней есть новее
    sec_per_char: float = 0.075     # оценка длительности речи Silero на символ
    # Темп Silero: x-slow..x-fast или проценты. Проценты Silero применяет ступенчато:
    # 130% ≈ ×1,22, 160% ≈ ×1,61, 175% ≈ ×1,70 (замер на v5_6_ru)
    rate_normal: str = "medium"
    rate_fast: str = "fast"
    rate_xfast: str = "x-fast"

    def rate_for(self, backlog_sec: float) -> str:
        if backlog_sec < self.rate_fast_after:
            return self.rate_normal
        if backlog_sec < self.rate_xfast_after:
            return self.rate_fast
        return self.rate_xfast


@dataclass
class _Played:
    started: bool = False  # реплика уже начала звучать


@dataclass
class _Item:
    utt: Utterance
    t_ref: float  # момент появления субтитра (или постановки в очередь)


class SpeechEngine:
    def __init__(self, router: Router, player: Player, resolver: VoiceResolver,
                 policy: QueuePolicy | None = None,
                 on_event: Callable[[SpeechEvent], None] | None = None,
                 clock: Callable[[], float] = time.perf_counter):
        self.router = router
        self.player = player
        self.resolver = resolver
        self.policy = policy or QueuePolicy()
        self.on_event = on_event
        self.clock = clock
        self._queue: deque[_Item] = deque()
        self._cond = threading.Condition()
        self._stop = False
        self._thread: threading.Thread | None = None

    # --- публичный API ---

    def say(self, utt: Utterance) -> None:
        now = self.clock()
        with self._cond:
            self._queue.append(_Item(utt, utt.t_detected if utt.t_detected is not None else now))
            self._cond.notify()
        self._emit(utt.seq, "queued", t=now)

    def flush(self) -> None:
        with self._cond:
            self._queue.clear()

    @property
    def backlog_sec(self) -> float:
        with self._cond:
            queued = sum(self._estimate(i.utt) for i in self._queue)
        return self.player.remaining_sec + queued

    def run_once(self) -> bool:
        """Озвучить следующую реплику. False — очередь пуста."""
        item = self._take_next()
        if item is None:
            return False
        self._speak(item.utt)
        return True

    def start(self) -> None:
        self._stop = False
        self._thread = threading.Thread(target=self._loop, name="speech", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        if self._thread:
            self._thread.join(timeout=5)
            self._thread = None

    # --- внутреннее ---

    def _loop(self) -> None:
        while True:
            with self._cond:
                while not self._queue and not self._stop:
                    self._cond.wait()
                if self._stop:
                    return
            self.run_once()

    def _estimate(self, utt: Utterance) -> float:
        return len(utt.text) * self.policy.sec_per_char

    def _take_next(self) -> _Item | None:
        now = self.clock()
        dropped = []
        with self._cond:
            while len(self._queue) > 1 and now - self._queue[0].t_ref > self.policy.max_wait_sec:
                dropped.append(self._queue.popleft())
            item = self._queue.popleft() if self._queue else None
        for d in dropped:
            self._emit(d.utt.seq, "dropped", info=f"ждала {now - d.t_ref:.1f} с")
        return item

    def _speak(self, utt: Utterance) -> None:
        text = normalize(utt.text)
        if not text:
            self._emit(utt.seq, "skipped", info="нет букв после нормализации")
            return
        voice = self.resolver.resolve(utt.speaker)
        extra = self.resolver.params(utt.speaker)  # манера, высота, скорость персонажа — только Qwen
        rate = self.policy.rate_for(self.backlog_sec)
        self._emit(utt.seq, "synth_start", voice=voice, rate=rate)  # вышла из очереди
        speaker = self.router.pick(voice)
        played = _Played()
        try:
            # ahead: сколько звука в запасе у плеера
            head = getattr(speaker, "head_start", None)
            self._play(utt, speaker.speak(text, voice, rate, ahead=lambda: self.player.remaining_sec, **extra),
                       speaker.name, voice, rate, played, head(text) if head else 0.0)
        except Exception as e:  # noqa: BLE001 — одна плохая фраза не должна останавливать озвучку
            # движок упал до первого звука — та же фраза голосом Silero; уже звучащую не повторяем
            if played.started or speaker is self.router.default:
                return self._fail(utt, e, voice, rate, played)
            try:
                self._play(utt, self.router.speak_default(text, voice, rate), self.router.default.name,
                           voice, rate, played)
            except Exception as e2:  # noqa: BLE001
                return self._fail(utt, e2, voice, rate, played)
        if played.started:
            self._end(utt, voice, rate)

    def _play(self, utt: Utterance, chunks, who: str, voice: str, rate: str, played: "_Played",
              head_sec: float = 0.0) -> None:
        """Куски по мере синтеза: первый звучит, пока синтезируются следующие.

        head_sec — запас: первый кусок звучит не раньше чем через столько после прихода (синтез длинной
        фразы медленнее речи — без запаса звук рвётся); синтез кончился раньше — звучит сразу."""
        held = None
        try:
            for audio in chunks:
                first = not played.started
                played.started = True
                if first:  # при потоковом синтезе — готов первый кусок, а не вся фраза
                    self._emit(utt.seq, "synth_done", voice=voice, rate=rate, info=who)
                hold = {"start_at": self.player.clock() + head_sec} if first and head_sec > 0 else {}
                piece = self.player.push(
                    audio,
                    on_start=(lambda: self._emit(utt.seq, "audio_start", voice=voice, rate=rate, info=who))
                    if first else None, **hold)
                if hold:
                    held = piece
        finally:
            if held is not None:
                self.player.release(held)

    def _end(self, utt: Utterance, voice: str, rate: str) -> None:
        # конец реплики — пустой кусок после последнего: при потоке заранее не знаем, какой последний
        self.player.push(np.zeros(0, dtype=np.float32),
                         on_end=lambda: self._emit(utt.seq, "audio_end", voice=voice, rate=rate))

    def _fail(self, utt: Utterance, e: Exception, voice: str, rate: str, played: "_Played") -> None:
        self._emit(utt.seq, "error", voice=voice, rate=rate, info=f"{type(e).__name__}: {e}")
        if played.started:  # уже звучащая реплика должна получить audio_end
            self._end(utt, voice, rate)

    def _emit(self, seq: int, kind: str, t: float | None = None, **kw) -> None:
        if self.on_event:
            self.on_event(SpeechEvent(seq=seq, kind=kind, t=self.clock() if t is None else t, **kw))

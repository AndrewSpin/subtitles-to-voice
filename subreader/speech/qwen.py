"""Синтез Qwen3-TTS через сервер CrispASR (C++/CUDA, отдельный процесс). См. docs/qwen-tts-plan.md.

Сервер держит модель на видеокарте; запрос — OpenAI-style POST /v1/audio/speech со stream=true,
ответ — сырой PCM int16 24 кГц кусками по мере синтеза. Темп задаётся у нас (TempoStream):
поле speed сервера — простая перемотка, голос от него становится выше.

Модуль собирает клиент QwenTts; остальное — рядом: qwen_config (настройки), qwen_server (запуск
сервера), voicepacks (пакеты голосов), splitting (разбиение длинных фраз), headstart (запас перед
стартом), voicenames (имена голосов и темп). Имена из них реэкспортируются отсюда.
"""

import json
import threading
import time
import urllib.error
import urllib.request
from typing import Callable, Iterator

import numpy as np

from .headstart import head_start_sec
from .qwen_config import CONSENT, QWEN_RATE, VOICE_DIR, QwenConfig
from .qwen_server import CrispServer
from .splitting import split_long
from .tempo import LeadTrimmer, PauseTrimmer, TempoStream
from .voicenames import FEMALE_VOICES, MALE_VOICES, rate_to_tempo, split_voice, voice_gender
from .voicepacks import pack_name

__all__ = ["CONSENT", "FEMALE_VOICES", "MALE_VOICES", "QWEN_RATE", "VOICE_DIR", "QwenConfig", "QwenTts",
           "rate_to_tempo", "split_long", "split_voice", "voice_gender"]


class QwenTts:
    """Клиент сервера CrispASR. ready — сервер отвечает и прогрет; до этого synth падает."""

    def __init__(self, config: QwenConfig, sample_rate: int, log: Callable[[str], None] = print):
        self.cfg = config
        self.sample_rate = sample_rate
        self.log = log
        self.server = CrispServer(config, log)
        self.url = self.server.url
        self.ready = False
        self._starting = threading.Lock()
        # голоса, которые прогреть до готовности (кроме default_voice): первый запрос к клону сервер
        # обрабатывает в разы дольше (разбирает образец), дальше — быстро
        self.warm_voices: list[str] = []
        # замер последнего запроса (perf_counter): отправлен, первый байт сервера, первый кусок на выходе
        self.timing: dict[str, float] = {}
        self._packs: dict[str, str] = {}  # голос -> имя для сервера (пакет или сам образец)
        self.log_ahead = False  # писать в лог, какой запас звука нужен был фразе (замер рывков)

    # --- сервер ---

    def alive(self) -> bool:
        return self.server.alive()

    def backend(self) -> str | None:
        """Модель работающего сервера (поле backend в /v1/models) или None."""
        return self.server.backend()

    def wanted_backend(self) -> str | None:
        return self.server.wanted_backend()

    def start_async(self) -> threading.Thread:
        """Поднять сервер (если нужно) и прогреть в фоне; по готовности ready = True."""
        t = threading.Thread(target=self._bring_up, name="qwen-startup", daemon=True)
        t.start()
        return t

    def wait_ready(self, timeout: float) -> bool:
        t0 = time.monotonic()
        while not self.ready and time.monotonic() - t0 < timeout:
            time.sleep(0.2)
        return self.ready

    def _bring_up(self) -> None:
        if not self._starting.acquire(blocking=False):
            return  # уже поднимаем
        try:
            t0 = time.monotonic()
            have, want = self.backend(), self.wanted_backend()
            if have and want and have != want and self.cfg.start_server:
                # старый сервер программы с другой моделью (окно остаётся после выхода) — заменить
                self.log(f"Qwen: на порту {self.cfg.port} сервер с моделью {have}, нужна {want} — перезапускаю")
                self.server.stop_port_owner()
            if not self.alive():
                if not self.cfg.start_server:
                    self.log(f"Qwen: сервер на порту {self.cfg.port} не отвечает, озвучка Silero")
                    return
                self.server.launch()
            while not self.alive():
                if time.monotonic() - t0 > self.cfg.startup_timeout_sec:
                    self.log("Qwen: сервер не поднялся, озвучка Silero")
                    return
                if self.server.proc is not None and self.server.proc.poll() is not None:
                    self.log(f"Qwen: сервер завершился с кодом {self.server.proc.returncode}, озвучка Silero")
                    return
                time.sleep(1)
            voices = dict.fromkeys(split_voice(v)[0] for v in (self.cfg.default_voice, *self.warm_voices))
            for v in voices:  # первый запрос к каждому голосу медленный
                t1 = time.monotonic()
                try:
                    for _ in self._stream("Прогрев.", v, timeout=self.cfg.warmup_timeout_sec):
                        pass
                except urllib.error.HTTPError as e:  # нет образца и т.п. — остальные голоса работают
                    self.log(f"Qwen: голос {v} не работает: HTTP {e.code} {e.read()[:200]!r}")
                    continue
                self.log(f"Qwen: голос {v} прогрет за {time.monotonic() - t1:.1f} с")
            self.ready = True
            self.log(f"Qwen готов за {time.monotonic() - t0:.0f} с")
        except Exception as e:  # noqa: BLE001 — без Qwen работаем на Silero
            self.log(f"Qwen: не удалось запустить ({type(e).__name__}: {e}), озвучка Silero")
        finally:
            self._starting.release()

    def mark_failed(self) -> None:
        """Ошибка связи: считать неготовым и попробовать поднять заново в фоне."""
        if self.ready:
            self.ready = False
            self.start_async()

    # --- синтез ---

    def split(self, text: str) -> list[str]:
        c = self.cfg
        return split_long(text, c.split_min_chars, c.split_max_parts, c.split_target_chars, c.split_min_part_chars)

    def head_start_sec(self, text: str) -> float:
        """Запас звука перед стартом фразы — по самой длинной её части."""
        return head_start_sec(self.cfg, self.split(text))

    def max_len_sec(self, text: str) -> float:
        return max(self.cfg.max_len_min_sec, len(text) * self.cfg.max_len_sec_per_char)

    def server_voice(self, voice: str) -> str:
        """Имя голоса для сервера: пакет <имя>_x/_p.gguf, если есть, иначе образец."""
        base = split_voice(voice)[0]
        if base not in self._packs:
            self._packs[base] = pack_name(self.cfg, base)
        return self._packs[base]

    def request_body(self, text: str, voice: str, style: str | None = None,
                     instructions: str | None = None, temperature: float | None = None) -> dict:
        """Тело запроса. instructions/temperature персонажа заменяют общие из конфига."""
        body = {"model": "qwen3-tts", "input": text, "voice": self.server_voice(voice), "language": "ru",
                "stream": True, "response_format": "pcm"}
        temperature = self.cfg.temperature if temperature is None else temperature
        if temperature is not None:
            body["temperature"] = float(temperature)
        instructions = self.instructions_for(style if self.cfg.character_style else None, instructions)
        if instructions:
            body["instructions"] = instructions
        if self.cfg.consent and self.cfg.voice_dir:
            body["consent_attestation"] = self.cfg.consent
        if self.cfg.spoken_disclaimer is not None:
            # флаг сервера --no-spoken-disclaimer у клонов не действует (CrispASR 0.8.59): без этого
            # поля в начале каждой фразы ~3 с «This audio was generated by artificial intelligence»
            body["spoken_disclaimer"] = bool(self.cfg.spoken_disclaimer)
        return body

    def _stream(self, text: str, voice: str, timeout: float | None = None,
                style: str | None = None, instructions: str | None = None,
                temperature: float | None = None, keep_timing: bool = False) -> Iterator[np.ndarray]:
        """Сырые куски int16 24 кГц, не длиннее max_len_sec. style — манера речи персонажа.

        keep_timing — не следующая часть той же фразы: замер (timing) — по первой части."""
        limit = self.max_len_sec(text)
        body = self.request_body(text, voice, style, instructions, temperature)
        req = urllib.request.Request(f"{self.url}/v1/audio/speech", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        rest, left = b"", int(limit * QWEN_RATE)  # отсчётов до обрезки
        if not keep_timing:
            self.timing = {"request": time.perf_counter()}
        with urllib.request.urlopen(req, timeout=timeout or self.cfg.request_timeout_sec) as r:
            while left > 0:
                b = r.read1(8192)
                if not b:
                    break
                self.timing.setdefault("first_byte", time.perf_counter())
                b = rest + b
                cut = len(b) - len(b) % 2
                rest = b[cut:]
                if cut:
                    a = np.frombuffer(b[:cut], dtype="<i2")[:left]
                    left -= len(a)
                    yield a
            if left <= 0:
                self.log(f"Qwen: фраза длиннее {limit:.1f} с (зацикливание?), обрезана: {text[:40]}")

    def instructions_for(self, style: str | None, instructions: str | None = None) -> str:
        base = instructions or self.cfg.instructions or ""
        if not style:
            return base
        return f"{base} Character: {style}" if base else style

    def synth_stream(self, text: str, voice: str, rate: str, style: str | None = None,
                     pitch: float = 0.0, speed: float = 1.0,
                     ahead: Callable[[], float] | None = None, instructions: str | None = None,
                     temperature: float | None = None) -> Iterator[np.ndarray]:
        """Куски float32 с частотой self.sample_rate по мере синтеза.

        Паузы урезаны (пока ahead() — секунд звука в запасе у плеера — не меньше trim_min_ahead_sec),
        темп = темп очереди × speed персонажа, pitch — сдвиг высоты в полутонах.
        """
        t_first, given, need = None, 0.0, 0.0
        if ahead is None:  # без плеера — оценка: выдано звука минус прошло времени с первого куска
            def ahead():
                return 0.0 if t_first is None else given - (time.perf_counter() - t_first)
        pitch = float(pitch or 0.0) + split_voice(voice)[1]
        tempo = TempoStream(QWEN_RATE, self.sample_rate,
                            min(2.0, max(0.5, rate_to_tempo(rate) * float(speed or 1.0))), pitch)
        trim = (PauseTrimmer(QWEN_RATE, self.cfg.max_pause_sec, self.cfg.lead_silence_sec)
                if self.cfg.max_pause_sec > 0 else None)
        parts = self.split(text)
        rest = np.zeros(0, dtype=np.int16)
        for i, part in enumerate(parts):
            # PauseTrimmer и так срезает начало; без него — только начало каждой части
            lead = (LeadTrimmer(QWEN_RATE, self.cfg.lead_silence_sec, self.cfg.lead_max_cut_sec)
                    if trim is None and self.cfg.trim_lead else None)
            for chunk in self._stream(part, voice, style=style, instructions=instructions,
                                      temperature=temperature, keep_timing=i > 0):
                if trim:
                    chunk = trim.feed(chunk, trim=ahead() >= self.cfg.trim_min_ahead_sec)
                elif lead:
                    chunk = lead.feed(chunk)
                    if lead.done and i == 0:
                        self.timing.setdefault("lead_cut", lead.cut_sec)
                out = tempo.feed(chunk)
                if len(out):
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                        self.timing["first_out"] = t_first
                    # запас, с которым плеер должен был начать, чтобы этот кусок пришёл вовремя
                    need = max(need, (now - t_first) - given)
                    given += len(out) / self.sample_rate
                    yield out
            if lead:  # хвост части (тишина без речи) — в темп, следующая часть сразу за ним
                tail = lead.flush()
                out = tempo.feed(tail) if len(tail) else tail
                if len(out):
                    if t_first is not None:
                        need = max(need, (time.perf_counter() - t_first) - given)
                    given += len(out) / self.sample_rate
                    yield out
        if trim:
            rest = trim.flush()
        out = np.concatenate([tempo.feed(rest), tempo.flush()])
        if len(out):
            if t_first is not None:
                need = max(need, (time.perf_counter() - t_first) - given)
            given += len(out) / self.sample_rate
            yield out
        if t_first is not None and self.log_ahead:
            split = f", частей {len(parts)}" if len(parts) > 1 else ""
            self.log(f"        Qwen: звук {given:.2f} с за {time.perf_counter() - t_first:.2f} с синтеза{split}, "
                     f"для ровного звука нужен запас {need * 1000:.0f} мс "
                     f"(дан {self.head_start_sec(text) * 1000:.0f})")

    def synth(self, text: str, voice: str, rate: str, style: str | None = None,
              pitch: float = 0.0, speed: float = 1.0, instructions: str | None = None,
              temperature: float | None = None) -> np.ndarray:
        # целиком: играть начнут после синтеза — паузы можно урезать всегда
        parts = list(self.synth_stream(text, voice, rate, style, pitch, speed, ahead=lambda: float("inf"),
                                       instructions=instructions, temperature=temperature))
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)

"""Синтез Qwen3-TTS через сервер CrispASR (C++/CUDA, отдельный процесс). См. docs/qwen-tts-plan.md.

Сервер держит модель на видеокарте; запрос — OpenAI-style POST /v1/audio/speech со stream=true,
ответ — сырой PCM int16 24 кГц кусками по мере синтеза. Темп задаётся у нас (TempoStream):
поле speed сервера — простая перемотка, голос от него становится выше.
"""

import json
import os
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator

import numpy as np

from .tempo import LeadTrimmer, PauseTrimmer, TempoStream

QWEN_RATE = 24000
MALE_VOICES = ("aiden", "dylan", "eric", "ryan", "uncle_fu")
FEMALE_VOICES = ("serena", "vivian", "sohee", "ono_anna")
_NAMED_RATES = {"x-slow": 0.75, "slow": 0.9, "medium": 1.0, "fast": 1.25, "x-fast": 1.5}
_PERCENT = re.compile(r"^(\d{2,3})%$")
_VIRTUAL = re.compile(r"^([A-Za-z0-9_]+)([+-]\d+(?:\.\d+)?)$")


_SENTENCE_END = re.compile(r"[.!?…]+[»\"”)]*\s+(?=[«\"„(—–-]?\s*[А-ЯЁA-Z0-9])")


def split_long(text: str, min_chars: int = 60, max_parts: int = 3, target_chars: int = 45,
               min_part_chars: int = 15) -> list[str]:
    """Длинную фразу — на 2–max_parts части только по концам предложений, части по возможности ровные.

    Конец предложения — . ! ? … (с кавычкой или скобкой), за ним пробел и заглавная буква или цифра:
    «на... ну, ты понял» не делится. Части короче min_part_chars («Да уж...») не отделяются — выигрыша
    в скорости нет, а интонация рвётся. Короткая фраза или одно предложение — как есть.
    """
    text = text.strip()
    if min_chars <= 0 or len(text) < min_chars or max_parts < 2:
        return [text]
    cuts = [m.end() for m in _SENTENCE_END.finditer(text)]
    if not cuts:
        return [text]
    want = max(2, min(max_parts, round(len(text) / max(1, target_chars))))
    best = None
    from itertools import combinations
    for k in range(1, min(want - 1, len(cuts)) + 1):
        for combo in combinations(cuts, k):
            bounds = [0, *combo, len(text)]
            lens = [len(text[a:b].strip()) for a, b in zip(bounds, bounds[1:])]
            if min(lens) < min_part_chars:
                continue
            longest = max(lens)
            key = (longest, k)  # ровнее, при равенстве — меньше частей
            if best is None or key < best[0]:
                best = (key, bounds)
    if best is None:
        return [text]
    bounds = best[1]
    return [text[a:b].strip() for a, b in zip(bounds, bounds[1:]) if text[a:b].strip()]


def split_voice(voice: str) -> tuple[str, float]:
    """«ryan-3» -> ("ryan", -3.0): голос Qwen и сдвиг высоты в полутонах; «ryan» -> ("ryan", 0.0)."""
    m = _VIRTUAL.match(voice)
    return (m.group(1), float(m.group(2))) if m else (voice, 0.0)


_CRISP_DIR = "%LOCALAPPDATA%/sub-reader/crispasr/crispasr-windows-x86_64-cuda126"
# образцы для клонирования (<имя>.wav + <имя>.txt); их же правит и пополняет песочница (playground.bat)
VOICE_DIR = "%LOCALAPPDATA%/sub-reader/qwenlab/voices"
CONSENT = "Пользователь подтвердил право использовать голоса образцов (sub-reader)"


def voice_gender(voice: str) -> str | None:
    """Пол голоса Qwen: встроенный — по списку, клон — по приставке имени образца (m_ / f_)."""
    v = split_voice(voice)[0]
    if v in MALE_VOICES or v.startswith("m_"):
        return "male"
    if v in FEMALE_VOICES or v.startswith("f_"):
        return "female"
    return None


def rate_to_tempo(rate: str) -> float:
    """Темп очереди -> множитель скорости. Проценты для Qwen точные: 115% = ×1,15."""
    if rate in _NAMED_RATES:
        return _NAMED_RATES[rate]
    m = _PERCENT.match(rate)
    if not m:
        raise ValueError(f"неизвестный темп: {rate} (x-slow..x-fast или 50%..200%)")
    tempo = int(m.group(1)) / 100
    if not 0.5 <= tempo <= 2.0:
        raise ValueError(f"темп {rate} вне 50%..200%")
    return tempo


@dataclass
class QwenConfig:
    """Секция speech.qwen в config.yaml."""

    port: int = 8091
    exe: str = f"{_CRISP_DIR}/crispasr.exe"
    # 1.7B Base — клонирование по образцу (решение 15.12.2026: все персонажи — клоны); голосовое
    # «это ИИ» в начале клона выключено (решение пользователя)
    server_args: list[str] = field(default_factory=lambda: [
        "--backend", "qwen3-tts-1.7b-base", "-m", "auto", "-l", "ru", "--speaker-identity", "synthetic",
        "--no-spoken-disclaimer", "--accept-marking-responsibility"])
    voice_dir: str | None = VOICE_DIR   # --voice-dir сервера; None — не передавать (встроенные голоса)
    # голосовой пакет <имя>_p.gguf рядом с образцом (poc/bake_voicepacks.py) — запрашивать его:
    # сервер не кодирует образец при каждой смене голоса (замер: первый байт ~0,55 с против 1,2–1,5 с)
    use_packs: bool = True
    # какие пакеты искать, по порядку: _x — «только отпечаток голоса» (poc/xvec_packs.py, аналог
    # x_vector_only: первый звук ~0,33 с вместо ~0,51; выбран на слух 17.12.2026), _p — с образцом
    pack_suffixes: list[str] = field(default_factory=lambda: ["_x", "_p"])
    # длинная фраза (от split_min_chars символов) — 2–3 запроса по границам предложений (. ! ? …
    # и следующее с заглавной); по запятым, тире и пробелам не делится. Синтез Qwen замедляется к
    # концу длинной фразы (синтез/звук 0,9 → 1,2–1,6: рывки); половины идут ровно (замер
    # poc/qwen_split_bench.py, 17.12.2026). 0 — не делить
    split_min_chars: int = 60
    split_max_parts: int = 3
    split_target_chars: int = 45   # третья часть — только если частей по ~этой длине выходит три
    split_min_part_chars: int = 15  # часть короче («Да уж...») не отделять
    # запас звука перед стартом фразы: плеер начинает не сразу с первым куском, а через столько
    # (синтез кончился раньше — сразу). По самой длинной части после разбиения: head_start_sec, и
    # с head_start_from_chars символов ещё head_start_per_char на символ, не больше head_start_max_sec.
    # Замеры 17.12.2026 (запас, нужный для звука без разрывов): части 30–60 символов — 0,10–0,15 с,
    # одно предложение 87 символов — 0,55 с, 100 символов целиком — до 1,5 с (теперь делятся)
    head_start_sec: float = 0.15
    head_start_from_chars: int = 50
    head_start_per_char: float = 0.012
    head_start_max_sec: float = 1.0
    consent: str | None = CONSENT       # consent_attestation: без него сервер не клонирует
    # голосовое «это ИИ» в начале клона: false — без него (нужен --accept-marking-responsibility
    # у сервера), None — поле не передавать
    spoken_disclaimer: bool | None = False
    # предел длины фразы на сервере (QWEN3_TTS_MAX_FRAMES, кадры по 80 мс): зацикливание не держит
    # видеокарту минутами; 0 — без предела
    max_frames: int = 250
    start_server: bool = True      # запустить сервер, если он не отвечает
    # температура выборки (поле temperature запроса); None — своя у сервера, 0 сервер тоже понимает
    # как «своя». Замер 14.12.2026: ниже не ровнее — у serena при 0,3–0,1 фразы тянутся, при 0,1
    # 5 из 24 зацикливаются (docs/qwen-tts-plan.md)
    temperature: float | None = None
    # фраза длиннее этого (секунд на символ, не меньше max_len_min_sec) — зацикливание: звук
    # обрезается (поле max_new_tokens сервер v0.8.59 для Qwen не учитывает)
    max_len_sec_per_char: float = 0.2
    max_len_min_sec: float = 4.0
    # манера персонажа из characters.yaml (style). Выключено: персонажи различаются только высотой
    # и темпом, голос у всех ровный
    character_style: bool = False
    # общий стиль; у персонажа может быть свой (instructions в characters.yaml)
    instructions: str = "Speak quickly and calmly, in an even, neutral tone, without pauses."
    # манера персонажа дописывается к общему стилю: «<instructions> Character: <style>»
    # паузы длиннее урезаются до этой длины; 0 — не трогать. Выключено 14.12.2026: с урезанием
    # речь дёргалась внутри фраз под нагрузкой OCR (0,15 с — ещё и слишком коротко на слух)
    max_pause_sec: float = 0.0
    lead_silence_sec: float = 0.03       # тишина в начале фразы (у Qwen ~0,4 с — это задержка звука)
    # срезать тишину в начале фразы (у клонов 1.7B Base ~0,48 с), паузы внутри не трогать;
    # больше lead_max_cut_sec не срезать — тихое начало слова не потерять
    trim_lead: bool = True
    lead_max_cut_sec: float = 0.6
    # паузы урезаются, только пока в плеере столько звука в запасе: синтез потоком идёт ненамного
    # быстрее речи, и без пауз (особенно под нагрузкой OCR) плеер остаётся без звука посреди слова
    trim_min_ahead_sec: float = 0.6
    startup_timeout_sec: float = 300.0   # загрузка модели при первом запуске ~1 мин
    request_timeout_sec: float = 5.0     # нет звука дольше — ошибка, фраза уходит в Silero
    default_voice: str = "m_tovarisch_s"
    # пулы голосов-клонов (имена образцов); можно и со сдвигом высоты: «m_tovarisch-2» (split_voice)
    # выбраны пользователем на слух 15.12.2026; *_s — образцы, укороченные до ~5–6 с (быстрее
    # первый звук). Джейсон (m_jason) — в characters.yaml, в пул не входит
    male: list[str] = field(default_factory=lambda: ["m_tovarisch_s", "m_vd_bass_s", "m_vd_young_s"])
    female: list[str] = field(default_factory=lambda: ["f_lucia", "f_vd_crisp_s", "f_vd_young_s"])
    # темп очереди для Qwen (точные множители; у Silero проценты ступенчатые)
    rate_normal: str = "120%"
    rate_fast: str = "135%"
    rate_xfast: str = "150%"

    @classmethod
    def from_dict(cls, d: dict | None) -> "QwenConfig":
        d = dict(d or {})
        c = cls()
        voices = d.pop("voices", None) or {}
        c.male = list(voices.get("male", c.male))
        c.female = list(voices.get("female", c.female))
        for k, v in d.items():
            if hasattr(c, k):
                setattr(c, k, v)
        return c


class QwenTts:
    """Клиент сервера CrispASR. ready — сервер отвечает и прогрет; до этого synth падает."""

    def __init__(self, config: QwenConfig, sample_rate: int, log: Callable[[str], None] = print):
        self.cfg = config
        self.sample_rate = sample_rate
        self.log = log
        self.url = f"http://127.0.0.1:{config.port}"
        self.ready = False
        self._starting = threading.Lock()
        self._proc: subprocess.Popen | None = None
        # голоса, которые прогреть до готовности (кроме default_voice): первый запрос к клону сервер
        # обрабатывает в разы дольше (разбирает образец), дальше — быстро
        self.warm_voices: list[str] = []
        # замер последнего запроса (perf_counter): отправлен, первый байт сервера, первый кусок на выходе
        self.timing: dict[str, float] = {}
        self._packs: dict[str, str] = {}  # голос -> имя для сервера (пакет или сам образец)
        self.log_ahead = False  # писать в лог, какой запас звука нужен был фразе (замер рывков)

    # --- сервер ---

    def alive(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.url}/v1/models", timeout=2):
                return True
        except (OSError, urllib.error.URLError):
            return False

    def backend(self) -> str | None:
        """Модель работающего сервера (поле backend в /v1/models) или None."""
        try:
            with urllib.request.urlopen(f"{self.url}/v1/models", timeout=2) as r:
                data = json.loads(r.read()).get("data") or [{}]
            return data[0].get("backend")
        except (OSError, ValueError, urllib.error.URLError, AttributeError, IndexError):
            return None

    def wanted_backend(self) -> str | None:
        a = self.cfg.server_args
        return a[a.index("--backend") + 1] if "--backend" in a[:-1] else None

    def _stop_port_owner(self) -> None:
        """Закрыть процесс, который слушает наш порт (только Windows)."""
        if os.name != "nt":
            return
        out = subprocess.run(["netstat", "-ano", "-p", "TCP"], capture_output=True,
                             creationflags=subprocess.CREATE_NO_WINDOW).stdout.decode("cp866", "replace")
        for pid in set(re.findall(rf"127\.0\.0\.1:{self.cfg.port}\s+\S+\s+LISTENING\s+(\d+)", out)):
            subprocess.run(["taskkill", "/PID", pid, "/F"], capture_output=True,
                           creationflags=subprocess.CREATE_NO_WINDOW)
        t0 = time.monotonic()
        while self.alive() and time.monotonic() - t0 < 10:
            time.sleep(0.3)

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
                self._stop_port_owner()
            if not self.alive():
                if not self.cfg.start_server:
                    self.log(f"Qwen: сервер на порту {self.cfg.port} не отвечает, озвучка Silero")
                    return
                self._launch()
            while not self.alive():
                if time.monotonic() - t0 > self.cfg.startup_timeout_sec:
                    self.log("Qwen: сервер не поднялся, озвучка Silero")
                    return
                if self._proc is not None and self._proc.poll() is not None:
                    self.log(f"Qwen: сервер завершился с кодом {self._proc.returncode}, озвучка Silero")
                    return
                time.sleep(1)
            voices = dict.fromkeys(split_voice(v)[0] for v in (self.cfg.default_voice, *self.warm_voices))
            for v in voices:  # первый запрос к каждому голосу медленный
                t1 = time.monotonic()
                try:
                    for _ in self._stream("Прогрев.", v, timeout=60):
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

    def _launch(self) -> None:
        exe = Path(os.path.expandvars(self.cfg.exe))
        if not exe.is_file():
            raise FileNotFoundError(exe)
        args = [str(exe), *self.cfg.server_args, "--server", "--port", str(self.cfg.port)]
        if self.cfg.voice_dir:
            args += ["--voice-dir", os.path.expandvars(self.cfg.voice_dir)]
        env = dict(os.environ)
        if self.cfg.max_frames:
            env["QWEN3_TTS_MAX_FRAMES"] = str(int(self.cfg.max_frames))
        kw = {"env": env}
        if os.name == "nt":  # отдельное свёрнутое окно; сервер переживает выход программы
            si = subprocess.STARTUPINFO()
            si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            si.wShowWindow = 7  # SW_SHOWMINNOACTIVE
            kw |= {"startupinfo": si, "creationflags": subprocess.CREATE_NEW_CONSOLE}
        self.log("Qwen: запускаю сервер CrispASR (загрузка модели ~1 мин), пока озвучка Silero")
        self._proc = subprocess.Popen(args, cwd=str(exe.parent), **kw)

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
        c = self.cfg
        longest = max((len(p) for p in self.split(text)), default=0)
        extra = max(0, longest - c.head_start_from_chars) * c.head_start_per_char
        return max(0.0, min(c.head_start_max_sec, c.head_start_sec + extra))

    def max_len_sec(self, text: str) -> float:
        return max(self.cfg.max_len_min_sec, len(text) * self.cfg.max_len_sec_per_char)

    def server_voice(self, voice: str) -> str:
        """Имя голоса для сервера: первый найденный пакет <имя><суффикс>.gguf (pack_suffixes), иначе образец."""
        base = split_voice(voice)[0]
        if base not in self._packs:
            name = base
            if self.cfg.use_packs and self.cfg.voice_dir:
                d = Path(os.path.expandvars(self.cfg.voice_dir))
                for suffix in self.cfg.pack_suffixes:
                    if (d / f"{base}{suffix}.gguf").is_file():
                        name = f"{base}{suffix}"
                        break
            self._packs[base] = name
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

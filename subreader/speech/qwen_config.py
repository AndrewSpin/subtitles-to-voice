"""Настройки Qwen: секция speech.qwen в config.yaml."""

from dataclasses import dataclass, field

QWEN_RATE = 24000
_CRISP_DIR = "%LOCALAPPDATA%/sub-reader/crispasr/crispasr-windows-x86_64-cuda126"
# образцы для клонирования (<имя>.wav + <имя>.txt); их же правит и пополняет песочница (playground.bat)
VOICE_DIR = "%LOCALAPPDATA%/sub-reader/qwenlab/voices"
CONSENT = "Пользователь подтвердил право использовать голоса образцов (sub-reader)"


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
    # голосовой пакет <имя>_p.gguf рядом с образцом (tools/bake_voicepacks.py) — запрашивать его:
    # сервер не кодирует образец при каждой смене голоса (замер: первый байт ~0,55 с против 1,2–1,5 с)
    use_packs: bool = True
    # какие пакеты искать, по порядку: _x — «только отпечаток голоса» (tools/xvec_packs.py, аналог
    # x_vector_only: первый звук ~0,33 с вместо ~0,51; выбран на слух 17.12.2026), _p — с образцом
    pack_suffixes: list[str] = field(default_factory=lambda: ["_x", "_p"])
    # длинная фраза (от split_min_chars символов) — 2–3 запроса по границам предложений (. ! ? …
    # и следующее с заглавной); по запятым, тире и пробелам не делится. Синтез Qwen замедляется к
    # концу длинной фразы (синтез/звук 0,9 → 1,2–1,6: рывки); половины идут ровно (замер
    # tools/qwen_split_bench.py, 17.12.2026). 0 — не делить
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
    probe_timeout_sec: float = 2.0       # проверка, отвечает ли сервер (/v1/models)
    warmup_timeout_sec: float = 60.0     # прогрев одного голоса при старте (первый запрос к клону медленный)
    port_release_sec: float = 10.0       # сколько ждать освобождения порта после закрытия старого сервера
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

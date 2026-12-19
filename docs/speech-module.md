# Модуль озвучки (`subreader.speech`)

Получает готовые реплики и озвучивает их голосом нужного пола через колонки ПК с минимальной задержкой. Объединяет модули `voice_resolver`, `tts` и `playback` из [architecture.md](architecture.md) (§2.9–2.11). Движок — `speech.engine`: `qwen` (основной с 14.12.2026) — Qwen3-TTS через сервер CrispASR на видеокарте, звук потоком, темп без изменения высоты; Silero `v5_6_ru` на CPU — пока Qwen грузится и при его сбое. `silero` — только Silero. Подробности Qwen — [qwen-tts-plan.md](qwen-tts-plan.md).

**Граница ответственности:**

| Делает модуль озвучки | Делают модули до него |
|---|---|
| Выбор голоса по имени говорящего | OCR и исправление ошибок распознавания |
| Подготовка текста к синтезу (числа словами, мусорные символы) | Разбор шаблона `Имя: текст`, отделение имени от текста |
| Синтез, очередь, ускорение при отставании, воспроизведение | Нечёткое сопоставление имени с OCR-опечаткой и известными персонажами |
| События для замера задержки | «Перенос» говорящего на реплику без имени |
| | Дедупликация: одна реплика приходит **один раз** |

---

## 1. Входные данные

### `Utterance` — одна реплика

```python
@dataclass(frozen=True)
class Utterance:
    seq: int                   # монотонно растущий номер реплики (для логов и метрик)
    text: str                  # текст реплики БЕЗ префикса имени, одна или несколько фраз
    speaker: str | None = None # имя как в субтитре ("Иван"); None — говорящий неизвестен
    t_detected: float | None = None  # time.perf_counter(), когда субтитр стабилизировался
```

Требования к полям:
- `text`: непустой, кириллица в UTF-8. Регистр, кавычки, многоточия и цифры допустимы, модуль нормализует их сам. Если после нормализации букв не осталось, реплика пропускается с событием `skipped`.
- `speaker`: регистр и `ё/е` не важны: `"ИВАН"`, `"Иван"` и `"иван"` — один персонаж. `None` или пустая строка означают голос по умолчанию.
- `t_detected`: часы должны совпадать (`time.perf_counter()` того же процесса). Если не задано, берётся момент вызова `say()`.

Субтитр из двух говорящих (`- Иван: …` / `- Мария: …`) приходит **двумя** `Utterance` подряд.

### API

```python
engine = SpeechEngine(config: SpeechConfig, on_event: Callable[[SpeechEvent], None] | None = None)
engine.start()               # загрузка и прогрев модели, открытие аудиопотока (блокирует ~1–3 с)
engine.say(utt: Utterance)   # не блокирует, потокобезопасно; реплика встаёт в очередь
engine.flush()               # выбросить очередь (например, перемотка/пауза фильма); текущая фраза доигрывает
engine.stop()                # остановить, закрыть аудиопоток
engine.backlog_sec -> float  # сколько секунд речи ещё впереди (очередь + недоигранное)
```

---

## 2. Выходные данные

Звук идёт в колонки ПК: моно, 48 кГц, WASAPI, поток всегда открыт.

Для метрик и отладки — события `SpeechEvent`:

```python
@dataclass(frozen=True)
class SpeechEvent:
    seq: int
    kind: str      # queued | skipped | dropped | synth_done | audio_start | audio_end
    t: float       # time.perf_counter()
    voice: str | None = None
    rate: str | None = None    # темп, с которым синтезирована реплика
    info: str = ""             # причина skipped/dropped и т.п.
```

Ключевая метрика модуля: `audio_start.t − Utterance.t_detected`.

---

## 3. Выбор голоса

Порядок для имени `speaker`:

1. `config.speakers[имя].voice` — явное назначение.
2. Сохранённое назначение из `assignments_file` (JSON): персонаж звучит одинаково между запусками.
3. Пол: `config.speakers[имя].gender` → морфология pymorphy3 (`Name` + `masc`/`femn`) → эвристика по окончанию (`-а/-я` — женский, кроме `Илья`, `Никита`, `Фома`, `Кузьма`, `Савва`, `Лука` и уменьшительных мужских `Саша`, `Женя` и т.п. — для них пол неоднозначен, берётся мужской, если не указан в конфиге).
4. Голос этого пола из пула, наименее использованный. Назначение сохраняется в файл.

`speaker = None` → `config.default_voice`.

Голоса Silero: мужские `aidar`, `eugene`; женские `baya`, `kseniya`, `xenia`.
Голоса Qwen (с 15.12.2026): **клоны** на 1.7B Base — имя образца из `speech.qwen.voice_dir` (`%LOCALAPPDATA%\sub-reader\qwenlab\voices`, `<имя>.wav` + `<имя>.txt`, пополняется в песочнице `playground.bat`). Пол голоса — по приставке: `m_…` мужской, `f_…` женский. Пул по умолчанию — `speech.qwen.voices`. При запуске программа прогревает все голоса пулов и персонажей: первый запрос к клону сервер обрабатывает в разы дольше. Встроенные голоса CustomVoice (`ryan`, `serena` и др.) работают, только если вернуть `server_args` на `qwen3-tts-customvoice` и `voice_dir: null`.

**Второстепенные персонажи** (`speech.silero_speakers`, по умолчанию `[житель, жители, местн, работник, работниц, водитель, турист]`): если в имени говорящего есть одна из подстрок (регистр не важен), его озвучивает Silero голосом нужного пола, даже при `engine: qwen`. Персонаж, записанный в `characters.yaml` с голосом, под это правило не попадает.

**Персонажи** (`characters.yaml` в корне, страница `voices.bat`): имя → `voice` (голос Qwen), `style` (манера речи — дописывается к общему стилю `speech.qwen.instructions`: «… Character: <style>»), `pitch` (высота в полутонах, ±5), `speed` (множитель темпа), `instructions` (свой стиль вместо общего `speech.qwen.instructions`; передаётся всегда), `temperature` (своя температура Qwen). Персонажи дополняют `speakers` и важнее их; имена идут и в нечёткое исправление имён. Если голос персонажа чужого движка (ryan при `engine: silero`), берётся только его пол. Назначения голосов Qwen хранятся отдельно: `voice_assignments_qwen.json`.

---

## 4. Очередь и отставание

- Реплики озвучиваются строго по порядку, текущая фраза **не прерывается**.
- **Темп по отставанию** (`backlog_sec` в момент синтеза):

  | Отставание | Темп (параметр) | В config.yaml сейчас |
  |---|---|---|
  | < `rate_fast_after` (1,0 с) | `rate_normal` (по умолчанию `medium`) | `130%` ≈ ×1,22 |
  | < `rate_xfast_after` (2,5 с) | `rate_fast` (`fast` ≈ ×1,18) | `160%` ≈ ×1,61 |
  | больше | `rate_xfast` (`x-fast` ≈ ×1,44) | `175%` ≈ ×1,70 |

  Темп — `x-slow`…`x-fast` или проценты 50–300 %. Silero применяет проценты ступенчато: 110 % ≈ ×1,04, 115 % ≈ ×1,13, 120 % ≈ ×1,19, 130 % ≈ ×1,22, 135 % ≈ ×1,40, 200 % ≈ ×1,84 (замер 13.12.2026).

- **Сброс устаревших:** если реплика ждала дольше `max_wait_sec` (4 с), а за ней в очереди есть более новые, она выбрасывается с событием `dropped`. Последняя реплика в очереди не выбрасывается никогда.
- Движок выбирает роутер (`router.py`). Qwen получает реплику целиком одним запросом (звук и так идёт потоком; по предложениям модель теряла интонацию фразы). Silero сам делит реплику на предложения: первое синтезируется и начинает звучать сразу. Если Qwen упал до первого звука, ту же реплику озвучивает Silero (`speak_default`); уже звучавшую не повторяет.

---

## 5. Конфигурация (`config.yaml`, секция `speech`)

```yaml
speech:
  engine: qwen                 # qwen | silero
  qwen:                        # только для engine: qwen (значения по умолчанию)
    port: 8091                 # сервер CrispASR; не отвечает — запускается сам
    start_server: true
    server_args: [--backend, qwen3-tts-1.7b-base, -m, auto, -l, ru, --speaker-identity, synthetic,
                  --no-spoken-disclaimer, --accept-marking-responsibility]   # клоны, без голосового «это ИИ»
    voice_dir: "%LOCALAPPDATA%/sub-reader/qwenlab/voices"   # образцы; null — встроенные голоса
    consent: "…"               # consent_attestation в запросе: без него сервер не клонирует
    use_packs: true            # голосовые пакеты рядом с образцом, по порядку pack_suffixes
    pack_suffixes: [_x, _p]    # _x — только отпечаток голоса (первый звук ~0,33 с), _p — с образцом (~0,51 с)
    split_min_chars: 60        # длинная фраза — 2–3 запроса только по концам предложений; 0 — не делить
    split_max_parts: 3
    split_target_chars: 45     # третья часть — когда частей по ~45 символов выходит три (от ~113 символов)
    split_min_part_chars: 15   # часть короче не отделять
    head_start_sec: 0.15       # запас звука перед стартом фразы (синтез кончился раньше — сразу)
    head_start_from_chars: 50  # длинная часть: + head_start_per_char на символ сверх этого
    head_start_per_char: 0.012
    head_start_max_sec: 1.0
    max_frames: 250            # QWEN3_TTS_MAX_FRAMES сервера: фраза не длиннее 20 с
    instructions: "Speak quickly and calmly, in an even, neutral tone, without pauses."
    default_voice: m_tovarisch_s
    voices: {male: [m_tovarisch_s, m_vd_bass_s, m_vd_young_s], female: [f_lucia, f_vd_crisp_s, f_vd_young_s]}  # «m_tovarisch-2» — на 2 полутона ниже
    rate_normal: "120%"        # для Qwen проценты точные; fast/xfast при отставании
    rate_fast: "135%"
    rate_xfast: "150%"
    request_timeout_sec: 5     # нет звука дольше — фраза уходит в Silero
    max_pause_sec: 0           # урезать паузы внутри фразы до этой длины, напр. 0.25 (выключено: речь дёргалась)
    lead_silence_sec: 0.03     # тишина в начале фразы
    temperature: null          # своя у сервера; ниже не ровнее (замер), при 0,1 зацикливания
    max_len_sec_per_char: 0.2  # фраза длиннее (но не короче max_len_min_sec: 4) — зацикливание, обрезается
    character_style: false     # манеру персонажа (style) не передавать: голоса ровные
  characters_file: characters.yaml   # относительно config.yaml
  silero_speakers: [житель, жители, местн, работник, работниц, водитель, турист]   # второстепенные — голосами Silero
  silero_volume: 0.2    # громкость Silero (множитель амплитуды), 0.2 — на слух вдвое тише Qwen
  model: v5_6_ru
  model_dir: "%LOCALAPPDATA%/sub-reader/models"
  sample_rate: 48000
  threads: 4
  default_voice: eugene
  voices:
    male: [aidar, eugene]
    female: [baya, kseniya, xenia]
  speakers:                    # необязательно
    Иван:  { voice: aidar }
    Саша:  { gender: female }  # пол для неоднозначных имён
  assignments_file: "%LOCALAPPDATA%/sub-reader/voice_assignments.json"
  queue:
    rate_fast_after: 1.0
    rate_xfast_after: 2.5
    max_wait_sec: 4.0
  output_device: null          # null — устройство по умолчанию
```

---

## 6. Устройство

```
subreader/speech/
├─ contract.py    # Utterance, SpeechEvent
├─ config.py      # SpeechConfig + загрузка из dict/YAML
├─ textnorm.py    # нормализация текста, деление на предложения
├─ voices.py      # VoiceResolver
├─ silero.py      # SileroTts: synth(text, voice, rate) -> np.ndarray
├─ qwen.py        # QwenConfig, QwenTts: сервер CrispASR, synth_stream(text, voice, rate, style) -> куски
├─ tempo.py       # PauseTrimmer (урезает паузы), TempoStream: высота + темп + частота потоком (PyAV)
├─ router.py      # TtsRouter.pick → QwenSpeaker | SileroSpeaker (speak); Silero — пока Qwen не готов или упал
├─ characters.py  # characters.yaml: загрузка/сохранение
├─ player.py      # AudioPlayer: постоянный поток, очередь PCM, события начала/конца
├─ engine.py      # SpeechEngine: рабочий поток, политика очереди
└─ __main__.py    # ручная проверка: python -m subreader.speech (ввод «Имя: текст»)
```

Если у движка TTS есть `synth_stream`, очередь кладёт куски в плеер по мере синтеза (событие `synth_done` — готов первый кусок), конец реплики отмечается пустым куском с `audio_end`. Событиям `synth_done`/`audio_start` в `info` пишется, какой движок сработал (`qwen`/`silero`).

Синтез и воспроизведение развязаны: синтез в рабочем потоке, звук в callback звуковой карты (урок PoC с XTTS: иначе звук идёт рывками). Движок TTS и плеер подставляются через интерфейсы, поэтому логику очереди и голосов можно тестировать без модели и звуковой карты.

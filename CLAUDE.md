# sub-reader

Домашнее приложение. Видео с PlayStation приходит на Windows-ПК через HDMI-карту захвата (раньше — Android-телефон на штативе снимал телевизор), ПК распознаёт текст (OCR) и озвучивает реплики разными голосами: мужскими и женскими, по имени говорящего из шаблона `Имя: текст`. Главный критерий — **минимальная задержка**. Внешний вид не важен.

- Платформа: Windows (нативно), Python 3.12. WSL2 только для экспериментальных TTS-серверов.
- Железо: Android-телефон, NVIDIA GTX 1650 Ti (4 ГБ VRAM).
- Язык субтитров: только русский. Шаблон говорящего настраивается.

## Документация

- [README.md](README.md) — для людей: требования, установка, настройка, запуск, железо и сводка замеров. Новые замеры и требования — дописывать и туда.
- [docs/architecture.md](docs/architecture.md) — архитектура: поток данных, потоки исполнения, пакеты `subreader/`, конфигурация.
- [docs/qwen-tts-plan.md](docs/qwen-tts-plan.md) — Qwen3-TTS (локально на GPU через сервер CrispASR): замеры, темп и стиль, выбранные на слух, история неудачных вариантов (Python, vLLM-Omni). **Встроен, основной движок.**
- [docs/speech-module.md](docs/speech-module.md) — модуль озвучки `subreader.speech`: контракт данных (`Utterance` на входе, `SpeechEvent` на выходе), выбор голоса, политика очереди и ускорения, конфигурация.
- [docs/live-runs.md](docs/live-runs.md) — результаты живых прогонов в игре (задержка, разрывы звука, нужный запас по длине фразы, принятые решения); сырые журналы — `data/logs/`.
- [docs/archive/](docs/archive/) — архив: `tools-catalog.md` (каталог инструментов, исследование на декабрь 2026), `on-device-ocr-study.md` (можно ли распознавать текст прямо на телефоне Samsung S24 — **отклонено:** телефон остаётся только камерой, всё остальное на ПК), `vision-plan.md` (план зрения на цветных плашках).

## Код

### Озвучка

- `subreader/speech/` — модуль озвучки. `speech.engine: qwen` (основной): Qwen3-TTS через сервер CrispASR (`qwen.py`; программа сама поднимает сервер в свёрнутом окне, загрузка ~1 мин, окно остаётся после выхода), звук потоком, темп ×1,2 без изменения высоты (`tempo.py`, ffmpeg atempo через PyAV), Silero — пока Qwen грузится и при его сбое. Движок выбирает роутер (`router.py`: `TtsRouter.pick(голос)` → `QwenSpeaker` или `SileroSpeaker`, у обоих `speak`); очередь (`engine.py`) только берёт движок у роутера и вызывает `speak`, при ошибке до первого звука — `router.speak_default` (Silero). Qwen получает реплику целиком одним запросом, Silero сам делит её на предложения. `engine: silero` — только Silero (CPU). Ручная проверка из PowerShell в корне проекта: `& "$env:LOCALAPPDATA\sub-reader\venv\Scripts\python.exe" -m subreader.speech`.
- `qwen.py` разделён по ответственности (имена из него по-прежнему импортируются): `qwen_config.py` (`QwenConfig`), `qwen_server.py` (запуск и остановка сервера CrispASR), `voicepacks.py` (поиск пакетов `_x`/`_p`), `splitting.py` (разбиение длинных фраз), `headstart.py` (запас перед стартом), `voicenames.py` (пол голоса, сдвиг высоты, темп).
- Длинная фраза (от 60 символов) уходит в Qwen 2–3 запросами только по концам предложений (`speech.qwen.split_*`): целиком синтез к концу фразы не успевал за речью — рывки. Перед стартом фразы плеер копит запас звука (`speech.qwen.head_start_*`: 0,15 с, с 50 символов самой длинной части +12 мс на символ, не больше 1 с; синтез кончился раньше — звучит сразу), в журнале программы — «нужен запас N мс (дан M)». Подробности — docs/qwen-tts-plan.md. Замер озвучки без видео: `python -m subreader.speech.bench [--port N]`.
- Второстепенные (в имени «житель», «жители», «местн», «работник», «работниц», «водитель», «турист» — `speech.silero_speakers`) всегда озвучивает Silero, на слух вдвое тише Qwen (`speech.silero_volume: 0.2`; 0.5 было почти не слышно: Silero сам на ~3 дБ громче Qwen).
- Звук игры при `capture` — **выключен** (`game_audio.enabled: false`, 17.12.2026): с разветвителем звук идёт в телевизор. Без разветвителя звук приходит только в карту, тогда включить: `subreader/speech/passthrough.py`, секция `game_audio:` — вход карты «Digital Audio Interface» → выход Windows по умолчанию, WASAPI 48 кГц стерео, буфер 30 мс (лишнее при расхождении часов выбрасывается), задержка ~74 мс. Отдельный поток, озвучку Windows подмешивает сама. Выключить на запуск: `--no-game-audio`.

### Голоса и персонажи

- Голоса Qwen с 15.12.2026 — **клоны на 1.7B Base**: образцы `%LOCALAPPDATA%\sub-reader\qwenlab\voices\<имя>.wav + .txt` (общие с песочницей), пол по приставке `m_`/`f_`, сервер без голосового «это ИИ». Чем длиннее образец, тем медленнее синтез (сервер каждый раз ставит весь образец в начало генерации). При запуске прогреваются все голоса пулов и персонажей.
- Смена голоса у wav-образца стоит +0,6–0,9 с (сервер кодирует образец заново) — поэтому для каждого образца собирается голосовой пакет `<имя>_p.gguf` (`tools/bake_voicepacks.py`, окружение `%LOCALAPPDATA%\sub-reader\packenv`), а из него — пакет «только отпечаток голоса» `<имя>_x.gguf` (`tools/xvec_packs.py`, с 17.12.2026, первый звук ~0,33 с против ~0,51); программа берёт `_x`, потом `_p` (`speech.qwen.pack_suffixes`).
- Персонажи: `characters.yaml` в корне (имя → голос Qwen, манера речи — дописывается к общему стилю `speech.qwen.instructions`, высота в полутонах `pitch`, множитель темпа `speed`, свой стиль `instructions` и `temperature` — правятся только руками). Урезание пауз в речи Qwen (`speech.qwen.max_pause_sec`) выключено: под нагрузкой OCR речь дёргалась внутри фраз. Тишина в начале фразы Qwen (~0,48 с у клонов) срезается (`speech.qwen.trim_lead`, паузы внутри не трогаются). Основные голоса — m_tovarisch_s (Джейсон, живая запись, укороченный образец) и f_lucia (Люсия).
- Страница голосов: `voices.bat` (`python -m subreader.voicelab`, браузер, http://127.0.0.1:8092; порт — `voicelab.port`) — образцы всех голосов, проверка фразы с манерой, таблица персонажей.
- Песочница Qwen: `playground.bat` (`python -m subreader.qwenlab`, http://127.0.0.1:8094; порты — секция `qwenlab`) — свой сервер CrispASR на 8093 (сервер программы 8091 не трогает), любая из 5 моделей Qwen3-TTS (0.6B/1.7B CustomVoice, 0.6B/1.7B Base — клонирование по образцу, 1.7B VoiceDesign — голос по описанию), все настройки запроса и обработки, история дублей, A/B, «Берём» → `voice_picks.yaml` в корне (программа его не читает, настройки переносятся вручную). Образцы для клонирования — `%LOCALAPPDATA%\sub-reader\qwenlab\voices` (wav + txt), дубли — `...\qwenlab\takes`. См. docs/qwen-tts-plan.md, раздел «Песочница».
- Обе страницы отвечают 403 на запросы с чужим Host/Origin и на POST не с `application/json` (`subreader/localguard.py`): защита от чужих сайтов в браузере (CSRF, DNS rebinding).

### Текст

- `subreader/text/` — текст после OCR → реплики: `cleanup.py` (латиница/0 внутри русских слов, отсев повторов), `speaker.py` (шаблон говорящего `{name}: {text}` или regex, несколько говорящих в субтитре, перенос говорящего, нечёткое исправление имён), `processor.py` (склейка → `Utterance`). Настройки — секция `text:` в config.yaml. Ручная проверка цепочки текст → голос: `python -m subreader.text` (« / » во вводе — перенос строки субтитра).

### Зрение

- `subreader/vision/` — видео → сырой текст субтитров, секция `vision:` в config.yaml. Строки ищет нейросетевой детектор RapidOCR (`detect.py`, без цвета: цвет плашки зависит от освещения и сцены), наклон снимается при вырезании строки, смена субтитра — по рамкам строк (`change.py`), OCR — когда устоялось (`reader.py`). Старый поиск плашек по цвету (`find_boxes`, `deskew.py`, нарезка в `lines.py`) удалён 19.12.2026 (остался в истории git).
- RapidOCR работает на процессоре (onnxruntime без CUDA), `vision.ocr_threads: 2` и без активного ожидания потоков: с настройками по умолчанию он занимал все 8 ядер.
- Найденные строки с 17.12.2026 читает встроенный OCR Windows (`winocr.py`, `vision.ocr_engine: windows`, пакеты `winrt-*`, языковой пакет OCR ru): ~9 мс на субтитр против ~66 мс у RapidOCR, уверенности не отдаёт; недоступен — RapidOCR (`rapid`). Замер: `tools/winocr_bench.py`.
- С карты захвата и IP Webcam распаковывается только область поиска (`jpeg.py`, libjpeg-turbo через ctypes, `%LOCALAPPDATA%\sub-reader\turbojpeg\turbojpeg.dll` из conda-forge libjpeg-turbo 3.2.1): ~5 мс вместо ~10 на кадр 1080p; область пишется в холст размером с кадр (координаты те же, остальное — последний целый кадр, с `--show` целиком раз в `full_frame_every` кадров); без dll — целиком через OpenCV.
- Early OCR (`vision.early_ocr`, off by default, 19.12.2026): after a change, from the frame where the signature has been stable for `early_ocr_min_stable` frames, the lines are read on every frame; two identical readings in a row mean the subtitle is settled, so `stable_frames` is not awaited (`RawSubtitle.ocr_attempts` counts the readings, `reader.ocr_runs` all runs). Not yet measured on real footage: compare variants with `tools/replay_compare.py`.
- Область поиска субтитров задаётся при каждом запуске и в config.yaml не хранится: с камеры — мышью на первом кадре (Esc — весь кадр ниже `search_from`), в окне `--show` клавиша R — выделить заново, или `--roi`.

### Источники видео

- Карта захвата, основной источник с 16.12.2026 (`subreader/vision/capture.py`, `python -m subreader.app capture`, секция `capture:`): USB-карта на MacroSilicon MS2109 («USB Video», VID 345F PID 2109), DirectShow через PyAV, MJPEG 1920×1080 60 кадр/с; поток приёма берёт сырые JPEG-пакеты, распаковывается только свежий кадр (общая база с IP Webcam — `latest.py`). Без сигнала карта шлёт чёрные кадры. Media Foundation (`cv2.CAP_MSMF`) на ней зависал. Устройства: `--list-devices`. Выхода HDMI на телевизор у карты нет — с 17.12.2026 стоит разветвитель Ezcoo EZ-SP12H21 (PS5 → IN, OUT1 → телевизор, OUT2 → карта; SCALER карты ON = 4K→1080p, EDID копируется с OUT1); у PS5 выключить HDCP, иначе кадры чёрные.
- Камера телефона, запасной вариант: приложение IP Webcam (`subreader/vision/ipcam.py`, `python -m subreader.app ipcam`): MJPEG по Wi-Fi, ~57 кадр/с, при подключении выставляет фокус, экспозицию и баланс белого из секции `ipcam:` (список настроек: `<url>/status.json?show_avail=1`).
- Камера через scrcpy (`subreader/vision/camera.py`, `python -m subreader.app camera`): сервер scrcpy v5.1 (`%LOCALAPPDATA%\sub-reader\scrcpy\`, там же adb), сырой H.264, PyAV; фокус и экспозицию не фиксирует. Секция `camera:`, список камер: `--list-cameras`. При обрыве любая камера переподключается (пауза и тайм-ауты — секции `app`, `camera`, `capture`, `ipcam`).

### Запуск

- `subreader/app/` — всё вместе: `python -m subreader.app ВИДЕО|capture|camera|ipcam [--show] [--no-audio] [--fast] [--roi x0,y0,x1,y1]`. Пока программа работает, Windows не засыпает (`keepawake.py`). Учёт задержек — `app/metrics.py`: строки «от смены до звука» и «этапы, мс» по каждой реплике (формат разбирают журналы — не менять), в конце прогона после строки «Итого» — сводка по этапам (число, медиана, p90). Настройки программы — секция `app:`.
- Recording: `--record PATH.mkv` (capture and ipcam; e.g. `run_app.bat --record D:\rec\name.mkv`) writes the JPEG packets as is into mkv (`vision/record.py`): a separate thread with a queue, a full queue drops packets and counts them (summary at exit), time = receive moment in ms (pts, variable frame rate), limit `app.record_max_minutes` (20). `VideoFileSource` reads `.mkv` through PyAV with time from pts, so `python -m subreader.app rec.mkv --fast` replays it.
- Запуск двойным щелчком: `run_app.bat` в корне проекта (ярлык `sub-reader` на рабочем столе) — `capture --show`, лишние аргументы передаются дальше. Перед запуском bat закрепляет частоту видеокарты (`nvidia-smi -lgc 1500,2100`, спрашивает права администратора; до перезагрузки или `nvidia-smi -rgc`): в простое видеокарта сбрасывается до 300 МГц, и первая фраза Qwen после паузы ≥ 2 с приходила на ~250 мс позже (750–870 мс до первого байта против 575–611 с закреплением, замер 17.12.2026; в простое ~5,7 Вт). «Пинг» видеокарты не помогает: частота падает быстрее чем за 0,1 с, держит только непрерывная нагрузка (+22 Вт, отклонено); режим turbo ноутбука не влияет.
- Конфигурация — `config.yaml` (секции `capture`, `game_audio`, `camera`, `ipcam`, `app`, `voicelab`, `qwenlab`, `vision`, `text`, `speech`); значения по умолчанию заданы в dataclass-классах `*Config`, все секции необязательны. Зависимости: `pyproject.toml`.

### Тесты

- `./run_tests.sh` из WSL. Запускает pytest в Windows-окружении `%LOCALAPPDATA%\sub-reader\venv`, потому что torch и звук стоят там. Отбор тестов — через `-k`: относительные пути к тестам не работают, pytest запускается из `C:\`. `test_silero.py` грузит настоящую модель (~35 с).

### Инструменты (`tools/`)

- `tools/bake_voicepacks.py`, `tools/xvec_packs.py` — сборка голосовых пакетов (`_p`, `_x`), окружение `packenv`.
- `tools/replay_compare.py` — runs several vision settings variants over one recording (`--variant NAME:key=value,...` on top of config.yaml, `--roi`), without speech; prints replies, median/p90 of change-to-settled (video ms), OCR runs, ms per frame, and the replies that differ from the first variant.
- `tools/winocr_bench.py` — замер OCR Windows против RapidOCR; `tools/qwen_split_bench.py` — замер разбиения длинных фраз; `tools/crisp_bench.py` — замер сервера CrispASR (RTF ~0.4, первый звук ~0.3 с; wav — в `tools/out_bench/`). Образцы голосов для клонирования — [data/voices/README.md](data/voices/README.md) (LibriVox, общественное достояние): источники, пол, высота голоса.
- Сравнение других TTS на репликах из игры (17.12.2026): edge-tts и Piper (окружение `%LOCALAPPDATA%\sub-reader\ttsalt`, голоса Piper в `ttsalt\piper_voices`; edge-tts из нашей сети почти не отвечает), OpenAI TTS (gpt-4o-mini-tts, 13 голосов) проверен и **отклонён**: на слух уровень Silero; первый звук ~610 мс (450–910), ~$0,033 за 1000 символов, эндпоинт закрывается 6.01.2027; код удалён. Образцы — `%LOCALAPPDATA%\sub-reader\ttsalt\samples`, журнал расхода замера — `%LOCALAPPDATA%\sub-reader\openai_usage.jsonl`.
- Удалены 19.12.2026 (остались в истории git, папка `poc/`): интерактивная озвучка Silero `tts_play.py` (Silero теперь запасной TTS; XTTS-v2 сравнивали и удалили), интерактивный клиент Qwen `crisp_play.py`, `crisp_style.py`, `alt_tts_samples.py`. Windows-окружение: `%LOCALAPPDATA%\sub-reader\venv` (Python 3.11, torch CPU), модели в `%LOCALAPPDATA%\sub-reader\models`.

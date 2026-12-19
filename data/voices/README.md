# Образцы голосов для клонирования (TTS)

Фрагменты по 10–12 с из русских аудиокниг LibriVox. Все записи LibriVox — **общественное достояние** (Public Domain Mark 1.0): чтецы-добровольцы сами передают их в общее пользование. Атрибуция не обязательна, но указана для порядка.

Обработка: моно, 24 кГц, 16 бит. Фрагмент вырезан по паузам, громкость нормализована (loudnorm, −20 LUFS). F0 — медианная высота голоса (оценка автокорреляцией), по ней проверен пол.

| Файл | Пол | Чтец | Книга, глава | F0, Гц | Источник |
|---|---|---|---|---|---|
| `m_mark_chulsky.wav` | муж | Mark Chulsky | Мать и Катя — II | 136 | [LibriVox](https://librivox.org/mat-i-katya-by-boris-zaytsev/), [mp3](https://www.archive.org/download/matikatya_2304_librivox/matikatya_02_zaytsev_64kb.mp3) |
| `m_tovarisch.wav` | муж | tovarisch | Дворянское гнездо (Dvoryanskoe gnezdo) — Главы III и IV | 116 | [LibriVox](https://librivox.org/dvoryanskoegnezdo-by-ivan-turgenev/), [mp3](https://www.archive.org/download/dvoryanskoegnezdo_1906_librivox/dvoryanskoegnezdo_02_turgenev_64kb.mp3) |
| `f_hanna_ponomarenko.wav` | жен | Hanna Ponomarenko | Судный день ("Йом-Кипур") — II | 233 | [LibriVox](https://librivox.org/yom-kippur-by-vladimir-korolenko/), [mp3](https://www.archive.org/download/yomkippur_2612_librivox/jomkipur_02_korolenko_64kb.mp3) |
| `f_xenium5.wav` | жен | Xenium5 | Повести покойного Ивана Петровича Белкина — ВЫСТРЕЛ | 205 | [LibriVox](https://librivox.org/belkin-tales-by-alexander-pushkin/), [mp3](https://www.archive.org/download/belkintales_1406_librivox/belkintales_01_pushkin_64kb.mp3) |
| `f_lena_sukhaya.wav` | жен | Лена Сухая | Народные русские сказки (Russian Fairy Tales), Выпуск 2 — Волк | 233 | [LibriVox](https://librivox.org/russian-fairy-tales-2-by-alexander-nikolayevich-afanasyev/), [mp3](https://www.archive.org/download/russianfairytales2_2103_librivox/russianfairytales2_02_afanasyev_64kb.mp3) |
| `f_olga10k.wav` | жен | Olga10K | Белая стая. Часть 2-я — "Как ты можешь смотреть на Неву..." | 186 | [LibriVox](https://librivox.org/belaya-staya-2-by-anna-akhmatova/), [mp3](https://www.archive.org/download/belayastaya2_2408_librivox/belayastaya2_02_ahmatova_64kb.mp3) |

Заметки:
- `f_olga10k` взят из начала стихотворной записи (Ахматова). Интонация там «поэтическая», и во фрагмент может попасть стандартная вступительная фраза LibriVox. Это запасной образец.
- Тексты образцов — `<имя>.txt` рядом (нужны для клонирования Qwen3-TTS Base). Распознаны Qwen3-ASR и исправлены по текстам книг, по записи слово в слово не сверены. Песочница (`playground.bat`) копирует образцы с текстами к себе при запуске.
- XTTS-v2 сравнивали с этими образцами и удалили (Silero понравился больше). Образцы оставлены на случай новых экспериментов с клонированием.
- Valery Yakovlev (`Childhood - Детство`) пропущен: в записи не нашлось чистых пауз.

## Голоса для 1.7B Base, 15.12.2026

- `f_lucia` — Люсия: дубль VoiceDesign 1.7B (`A woman in her thirties with a warm, soft, medium-pitched voice. Calm and friendly…`), выбран пользователем на слух. Образец 5,8 с.
- `m_vd_*`, `f_vd_*` — придуманы VoiceDesign 1.7B по описанию (bass — низкий бас 50+, young — молодой тенор, rough — хриплый, baritone — ровный баритон; young — молодая звонкая, low — низкий бархатный, crisp — чёткий деловой), образец — фраза «Слушай, я всё понимаю…».
- `<имя>_s` — тот же образец, укороченный по паузе до ~5–8 с: Base каждый раз ставит образец целиком в начало генерации, короткий образец даёт первый звук на ~0,15 с раньше (замер: `%LOCALAPPDATA%\sub-reader\qwenlab\candidates\stats.json`). Тексты `_s` взяты из исходных выверенных текстов.

# Voice samples for cloning (TTS)

10–12 s fragments from Russian LibriVox audiobooks. All LibriVox recordings are **public domain** (Public Domain Mark 1.0): the volunteer readers release them into the public domain themselves. Attribution is not required, but is given for the record.

Processing: mono, 24 kHz, 16 bit. A fragment is cut at pauses, loudness is normalized (loudnorm, −20 LUFS). F0 is the median voice pitch (estimated by autocorrelation), the gender was checked against it.

| File | Gender | Reader | Book, chapter | F0, Hz | Source |
|---|---|---|---|---|---|
| `m_mark_chulsky.wav` | male | Mark Chulsky | Мать и Катя — II | 136 | [LibriVox](https://librivox.org/mat-i-katya-by-boris-zaytsev/), [mp3](https://www.archive.org/download/matikatya_2304_librivox/matikatya_02_zaytsev_64kb.mp3) |
| `m_tovarisch.wav` | male | tovarisch | Дворянское гнездо (Dvoryanskoe gnezdo) — Главы III и IV | 116 | [LibriVox](https://librivox.org/dvoryanskoegnezdo-by-ivan-turgenev/), [mp3](https://www.archive.org/download/dvoryanskoegnezdo_1906_librivox/dvoryanskoegnezdo_02_turgenev_64kb.mp3) |
| `f_hanna_ponomarenko.wav` | female | Hanna Ponomarenko | Судный день ("Йом-Кипур") — II | 233 | [LibriVox](https://librivox.org/yom-kippur-by-vladimir-korolenko/), [mp3](https://www.archive.org/download/yomkippur_2612_librivox/jomkipur_02_korolenko_64kb.mp3) |
| `f_xenium5.wav` | female | Xenium5 | Повести покойного Ивана Петровича Белкина — ВЫСТРЕЛ | 205 | [LibriVox](https://librivox.org/belkin-tales-by-alexander-pushkin/), [mp3](https://www.archive.org/download/belkintales_1406_librivox/belkintales_01_pushkin_64kb.mp3) |
| `f_lena_sukhaya.wav` | female | Лена Сухая | Народные русские сказки (Russian Fairy Tales), Выпуск 2 — Волк | 233 | [LibriVox](https://librivox.org/russian-fairy-tales-2-by-alexander-nikolayevich-afanasyev/), [mp3](https://www.archive.org/download/russianfairytales2_2103_librivox/russianfairytales2_02_afanasyev_64kb.mp3) |
| `f_olga10k.wav` | female | Olga10K | Белая стая. Часть 2-я — "Как ты можешь смотреть на Неву..." | 186 | [LibriVox](https://librivox.org/belaya-staya-2-by-anna-akhmatova/), [mp3](https://www.archive.org/download/belayastaya2_2408_librivox/belayastaya2_02_ahmatova_64kb.mp3) |

Notes:
- `f_olga10k` is taken from the start of a poetry recording (Akhmatova). The intonation there is "poetic", and the standard LibriVox opening phrase may get into the fragment. It is a spare sample.
- The sample texts are `<name>.txt` next to them (needed for Qwen3-TTS Base cloning). They were recognized by Qwen3-ASR and corrected against the book texts; they were not checked word for word against the recording. The sandbox (`playground.bat`) copies the samples with their texts to itself at startup.
- XTTS-v2 was compared on these samples and removed (Silero was liked more). The samples are kept for new cloning experiments.
- Valery Yakovlev (`Childhood - Детство`) was skipped: no clean pauses were found in the recording.

## Voices for 1.7B Base, 15.12.2026

- `f_lucia` — Люсия: a VoiceDesign 1.7B take (`A woman in her thirties with a warm, soft, medium-pitched voice. Calm and friendly…`), chosen by the user by ear. Sample 5.8 s.
- `m_vd_*`, `f_vd_*` — invented by VoiceDesign 1.7B from a description (bass — a low bass 50+, young — a young tenor, rough — husky, baritone — an even baritone; young — a young ringing voice, low — a low velvety one, crisp — a clear businesslike one), the sample is the phrase "Слушай, я всё понимаю…".
- `<name>_s` — the same sample, shortened at a pause to ~5–8 s: Base puts the whole sample at the start of generation every time, a short sample gives the first sound ~0.15 s earlier (measurement: `%LOCALAPPDATA%\sub-reader\qwenlab\candidates\stats.json`). The `_s` texts come from the original verified texts.

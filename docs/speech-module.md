# The speech module (`subreader.speech`)

It receives ready utterances and speaks them with a voice of the right gender through the PC speakers with minimal latency. The `subreader.speech` package in [architecture.md](architecture.md). The engine is `speech.engine`: `qwen` (the main one since 14.12.2026) — Qwen3-TTS via the CrispASR server on the GPU, streamed audio, tempo without changing pitch; Silero `v5_6_ru` on the CPU while Qwen loads and if it fails. `silero` — Silero only. Qwen details — [qwen-tts-plan.md](qwen-tts-plan.md).

**Division of responsibility:**

| The speech module does | The modules before it do |
|---|---|
| Choosing a voice by the speaker's name | OCR and correction of recognition errors |
| Preparing text for synthesis (numbers as words, junk symbols) | Parsing the `Name: text` template, separating the name from the text |
| Synthesis, queue, speed-up on lag, playback | Fuzzy matching of a name with an OCR typo against known characters |
| Events for latency measurement | "Carrying over" the speaker to an utterance without a name |
| | Deduplication: an utterance arrives **once** |

---

## 1. Input data

### `Utterance` — one utterance

```python
@dataclass(frozen=True)
class Utterance:
    seq: int                   # monotonically increasing utterance number (for logs and metrics)
    text: str                  # utterance text WITHOUT the name prefix, one or several phrases
    speaker: str | None = None # name as in the subtitle ("Иван"); None — the speaker is unknown
    t_detected: float | None = None  # time.perf_counter() when the subtitle stabilized
```

Field requirements:
- `text`: non-empty, Cyrillic in UTF-8. Case, quotes, ellipses and digits are allowed, the module normalizes them itself. If no letters are left after normalization, the utterance is skipped with a `skipped` event.
- `speaker`: case and `ё/е` do not matter: `"ИВАН"`, `"Иван"` and `"иван"` are one character. `None` or an empty string means the default voice.
- `t_detected`: the clocks must match (`time.perf_counter()` of the same process). If not set, the moment of the `say()` call is used.

A subtitle with two speakers (`- Иван: …` / `- Мария: …`) arrives as **two** `Utterance`s in a row.

### API

```python
engine = SpeechEngine(config: SpeechConfig, on_event: Callable[[SpeechEvent], None] | None = None)
engine.start()               # load and warm up the model, open the audio stream (blocks for ~1–3 s)
engine.say(utt: Utterance)   # does not block, thread-safe; the utterance is queued
engine.flush()               # drop the queue (e.g. rewinding/pausing the film); the current phrase plays out
engine.stop()                # stop, close the audio stream
engine.backlog_sec -> float  # how many seconds of speech are still ahead (queue + not yet played)
```

---

## 2. Output data

The sound goes to the PC speakers: mono, 48 kHz, WASAPI, the stream is always open.

For metrics and debugging — `SpeechEvent` events:

```python
@dataclass(frozen=True)
class SpeechEvent:
    seq: int
    kind: str      # queued | skipped | dropped | synth_done | audio_start | audio_end
    t: float       # time.perf_counter()
    voice: str | None = None
    rate: str | None = None    # the tempo the utterance was synthesized at
    info: str = ""             # the reason for skipped/dropped etc.
```

The module's key metric: `audio_start.t − Utterance.t_detected`.

---

## 3. Voice selection

The order for the name `speaker`:

1. `config.speakers[name].voice` — an explicit assignment.
2. A saved assignment from `assignments_file` (JSON): a character sounds the same between runs.
3. Gender: `config.speakers[name].gender` → pymorphy3 morphology (`Name` + `masc`/`femn`) → a heuristic by the ending (`-а/-я` — female, except `Илья`, `Никита`, `Фома`, `Кузьма`, `Савва`, `Лука` and the male diminutives `Саша`, `Женя` etc. — their gender is ambiguous, male is taken if it is not set in the config).
4. A voice of that gender from the pool, the least used. The assignment is saved to the file.

`speaker = None` → `config.default_voice`.

Silero voices: male `aidar`, `eugene`; female `baya`, `kseniya`, `xenia`.
Qwen voices (since 15.12.2026): **clones** on 1.7B Base — the name of a sample from `speech.qwen.voice_dir` (`%LOCALAPPDATA%\sub-reader\qwenlab\voices`, `<name>.wav` + `<name>.txt`, extended in the sandbox `playground.bat`). The voice gender is by prefix: `m_…` male, `f_…` female. The default pool is `speech.qwen.voices`. At startup the program warms up all voices of the pools and characters: the server handles the first request to a clone several times slower. The built-in CustomVoice voices (`ryan`, `serena` etc.) work only if `server_args` is set back to `qwen3-tts-customvoice` and `voice_dir: null`.

**Minor characters** (`speech.silero_speakers`, by default `[житель, жители, местн, работник, работниц, водитель, турист]`): if the speaker's name contains one of the substrings (case-insensitive), Silero voices them with a voice of the right gender, even with `engine: qwen`. A character listed in `characters.yaml` with a voice does not fall under this rule.

**Characters** (`characters.yaml` in the root, the `voices.bat` page): name → `voice` (a Qwen voice), `style` (speech manner — appended to the general style `speech.qwen.instructions`: "… Character: <style>"), `pitch` (pitch in semitones, ±5), `speed` (tempo multiplier), `instructions` (its own style instead of the general `speech.qwen.instructions`; always passed), `temperature` (its own Qwen temperature). Characters extend `speakers` and take precedence over them; the names also go into fuzzy name correction. If a character's voice belongs to another engine (ryan with `engine: silero`), only its gender is taken. Qwen voice assignments are stored separately: `voice_assignments_qwen.json`.

---

## 4. Queue and lag

- Utterances are spoken strictly in order, the current phrase is **not interrupted**.
- **Tempo by lag** (`backlog_sec` at the moment of synthesis):

  | Lag | Tempo (parameter) | In config.yaml now |
  |---|---|---|
  | < `rate_fast_after` (1.0 s) | `rate_normal` (default `medium`) | `130%` ≈ ×1.22 |
  | < `rate_xfast_after` (2.5 s) | `rate_fast` (`fast` ≈ ×1.18) | `160%` ≈ ×1.61 |
  | more | `rate_xfast` (`x-fast` ≈ ×1.44) | `175%` ≈ ×1.70 |

  The tempo is `x-slow`…`x-fast` or percentages 50–300 %. Silero applies percentages in steps: 110 % ≈ ×1.04, 115 % ≈ ×1.13, 120 % ≈ ×1.19, 130 % ≈ ×1.22, 135 % ≈ ×1.40, 200 % ≈ ×1.84 (measured 13.12.2026).

- **Dropping stale ones:** if an utterance waited longer than `max_wait_sec` (4 s) and there are newer ones behind it in the queue, it is dropped with a `dropped` event. The last utterance in the queue is never dropped.
- The engine is chosen by the router (`router.py`). Qwen gets the utterance whole in one request (the sound is streamed anyway; split by sentences the model lost the intonation of the phrase). Silero splits the utterance into sentences itself: the first is synthesized and starts sounding at once. If Qwen failed before the first sound, the same utterance is spoken by Silero (`speak_default`); one that has already sounded is not repeated.

---

## 5. Configuration (`config.yaml`, the `speech` section)

```yaml
speech:
  engine: qwen                 # qwen | silero
  qwen:                        # only for engine: qwen (default values)
    port: 8091                 # the CrispASR server; if it does not respond, it is started by itself
    start_server: true
    server_args: [--backend, qwen3-tts-1.7b-base, -m, auto, -l, ru, --speaker-identity, synthetic,
                  --no-spoken-disclaimer, --accept-marking-responsibility]   # clones, without the spoken "this is AI"
    voice_dir: "%LOCALAPPDATA%/sub-reader/qwenlab/voices"   # samples; null — built-in voices
    consent: "…"               # consent_attestation in the request: without it the server does not clone
    use_packs: true            # voice packs next to the sample, in the order of pack_suffixes
    pack_suffixes: [_x, _p]    # _x — voice fingerprint only (first sound ~0.33 s), _p — with the sample (~0.51 s)
    split_min_chars: 60        # a long phrase — 2–3 requests only at sentence ends; 0 — do not split
    split_max_parts: 3
    split_target_chars: 45     # a third part — when parts of ~45 characters give three (from ~113 characters)
    split_min_part_chars: 15   # do not separate a shorter part
    head_start_sec: 0.15       # audio headroom before a phrase starts (if synthesis finished earlier — at once)
    head_start_from_chars: 50  # a long part: + head_start_per_char per character beyond this
    head_start_per_char: 0.012
    head_start_max_sec: 1.0
    max_frames: 250            # the server's QWEN3_TTS_MAX_FRAMES: a phrase no longer than 20 s
    instructions: "Speak quickly and calmly, in an even, neutral tone, without pauses."
    default_voice: m_tovarisch_s
    voices: {male: [m_tovarisch_s, m_vd_bass_s, m_vd_young_s], female: [f_lucia, f_vd_crisp_s, f_vd_young_s]}  # "m_tovarisch-2" — 2 semitones lower
    rate_normal: "120%"        # for Qwen the percentages are exact; fast/xfast on lag
    rate_fast: "135%"
    rate_xfast: "150%"
    request_timeout_sec: 5     # no sound for longer — the phrase goes to Silero
    max_pause_sec: 0           # trim pauses inside a phrase to this length, e.g. 0.25 (off: the speech jerked)
    lead_silence_sec: 0.03     # silence at the start of a phrase
    temperature: null          # the server's own; lower is not smoother (measured), at 0.1 looping
    max_len_sec_per_char: 0.2  # a longer phrase (but not shorter than max_len_min_sec: 4) — looping, it is cut off
    character_style: false     # do not pass the character's manner (style): the voices are even
  characters_file: characters.yaml   # relative to config.yaml
  silero_speakers: [житель, жители, местн, работник, работниц, водитель, турист]   # minor characters — voiced by Silero
  silero_volume: 0.2    # Silero volume (amplitude multiplier), 0.2 — by ear half as loud as Qwen
  model: v5_6_ru
  model_dir: "%LOCALAPPDATA%/sub-reader/models"
  sample_rate: 48000
  threads: 4
  default_voice: eugene
  voices:
    male: [aidar, eugene]
    female: [baya, kseniya, xenia]
  speakers:                    # optional
    Иван:  { voice: aidar }
    Саша:  { gender: female }  # the gender for ambiguous names
  assignments_file: "%LOCALAPPDATA%/sub-reader/voice_assignments.json"
  queue:
    rate_fast_after: 1.0
    rate_xfast_after: 2.5
    max_wait_sec: 4.0
  output_device: null          # null — the default device
```

---

## 6. Structure

```
subreader/speech/
├─ contract.py    # Utterance, SpeechEvent
├─ config.py      # SpeechConfig + loading from dict/YAML
├─ textnorm.py    # text normalization, splitting into sentences
├─ voices.py      # VoiceResolver
├─ silero.py      # SileroTts: synth(text, voice, rate) -> np.ndarray
├─ qwen.py        # QwenConfig, QwenTts: the CrispASR server, synth_stream(text, voice, rate, style) -> chunks
├─ tempo.py       # PauseTrimmer (trims pauses), TempoStream: pitch + tempo + sample rate as a stream (PyAV)
├─ router.py      # TtsRouter.pick → QwenSpeaker | SileroSpeaker (speak); Silero — until Qwen is ready or if it failed
├─ characters.py  # characters.yaml: load/save
├─ player.py      # AudioPlayer: a permanent stream, a PCM queue, start/end events
├─ engine.py      # SpeechEngine: the worker thread, queue policy
└─ __main__.py    # manual check: python -m subreader.speech (input "Name: text")
```

If the TTS engine has `synth_stream`, the queue puts chunks into the player as they are synthesized (the `synth_done` event — the first chunk is ready), and the end of the utterance is marked by an empty chunk with `audio_end`. The `synth_done`/`audio_start` events carry in `info` which engine fired (`qwen`/`silero`).

Synthesis and playback are decoupled: synthesis in the worker thread, sound in the sound card callback (a lesson from the XTTS PoC: otherwise the sound comes in jerks). The TTS engine and the player are plugged in through interfaces, so the queue and voice logic can be tested without a model and a sound card.

# Qwen3-TTS instead of Silero

Status as of 14.12.2026: **integrated into `subreader.speech` (`speech.engine: qwen`), the main engine**; Silero is the fallback. The engine is the CrispASR server (C++/ggml). The Python implementations (qwen-tts, vLLM-Omni) do not suit the GTX 1650 Ti (see below), their environments were removed.

## How it is integrated (14.12.2026)

- `subreader/speech/qwen.py` — `QwenTts`: if the server on port 8091 does not respond, it starts `crispasr.exe` in a separate minimized window (the window stays after the program exits — the next start without loading the model), waits, warms up with one request, sets `ready`. Synthesis — `stream: true`, PCM 24 kHz in chunks.
- `subreader/speech/tempo.py` — tempo without changing pitch and 24 → 48 kHz resampling on the fly (ffmpeg `atempo` + `aresample` via PyAV). The ffmpeg graph returns audio one fed frame late, so the server's chunks are fed in 20 ms pieces — an addition to latency of ~50–70 ms.
- `subreader/speech/router.py` — engine choice: until Qwen is ready or after a connection error, Silero synthesizes the phrases (a voice of the same gender), and the server is brought up again in the background.
- The queue (`engine.py`) puts chunks into the player as they are synthesized; `synth_done` — the first chunk is ready. The queue tempo for Qwen is exact: 115 % / 135 % / 150 % (`speech.qwen.rate_*`).
- Characters — `characters.yaml` (name → voice + manner → `instructions`), the voices page `voices.bat` (`subreader/voicelab`).
- Client measurement on a live server (16 phrases × 2 tempos): first sound **0.29–0.32 s** (the first phrase after idle — 0.61 s), no pauses inside phrases at either ×1.15 or ×1.5.
- Test video (67 s, 29 utterances, OCR at the same time): from subtitle change to sound usually 0.5–1.0 s; longer — when an utterance waits in the queue while the previous one finishes.

## CrispASR (14.12.2026) — the working variant

- CrispASR v0.8.59, build `crispasr-windows-x86_64-cuda126` in `%LOCALAPPDATA%\sub-reader\crispasr\`; model `qwen3-tts-12hz-0.6b-customvoice-q8_0.gguf` (~1 GB, cache `%USERPROFILE%\.cache\crispasr`). The fp16 problem is solved there (the code predictor's FFN down-proj in fp32).
- Server: `crispasr.exe --backend qwen3-tts-customvoice -m auto -l ru --speaker-identity synthetic --server --port 8091`; an OpenAI-style request `POST /v1/audio/speech` `{"input", "voice": "<built-in voice>", "stream": true, "response_format": "pcm"}`. VRAM ~2.1 GB.
- Measurement (`tools/crisp_bench.py`, 8 phrases): whole synthesis median 1.37–1.53 s, RTF 0.39–0.40; streamed — first sound after 0.28–0.63 s, RTF ~0.6–0.7. With OCR load on the CPU (23 fps without pauses) — RTF 0.49 (+25 %).
- To listen: the interactive client `crisp_play.py` and `run_crisp.bat` were removed (they are in git history, the `tools/` folder); recordings — `tools/out_bench/crisp_*`.
- Not checked: cloning (backend `qwen3-tts`, Base, `--voice-dir`), 1.7B, quality by ear.

## Results of measuring the Python versions (14.12.2026, 0.6B-CustomVoice, 8 phrases of 2–5 s)

The measurement scripts, environments and weights of the Python versions were removed on 14.12.2026 — only the results are below.

| Engine | Phrase synthesis, median | RTF | VRAM |
|---|---|---|---|
| Silero v5 (CPU) | 0.12 s | 0.04 | — |
| Qwen 0.6B fp16 | fails: NaN in token sampling (`device-side assert`) | — | — |
| Qwen 0.6B fp32 | 14.2 s | ~4.0 | 4.0–4.2 GB (more than there is: Windows swaps to RAM) |
| Qwen 0.6B bf16 | 14.3–15.7 s | ~4.2 | 2.0 GB, peak 2.3 GB |

- The bottleneck is the CPU, not the GPU: during synthesis the GPU is 17–52 % loaded and drops its clock to ~640 MHz, the CPU — one thread at 100 % (~20 % of 12 logical). This is the overhead of launching commands at every generation step (HF `generate` of the talker and the nested `generate` of the code predictor).
- Criterion 1 (median ≤ 0.5 s) is missed by ~30 times. Even CUDA graphs (step 5), if they give a 3–5× speed-up, leave RTF around 1, i.e. a phrase is synthesized no faster than it sounds.
- vLLM-Omni 0.16 in WSL (a Python 3.12 environment from uv): the model fits (both stages ~2.3–2.7 GB), CUDA graphs are recorded, but **the very first synthesis fails**. The vLLM-Omni code for Qwen3-TTS hard-casts everything to bf16, and Turing does not support bf16; after replacing bf16 → fp16 in the installed copy (`*.py.orig` — the originals) — the same `device-side assert` as with fp16 in the ordinary implementation. fp32 does not fit in 4 GB. What had to be worked around on the way: NVML in WSL returns a broken GPU name (an explicit `dtype` is needed), the system Python has no `Python.h`, FlashInfer needs `nvcc` (`TRITON_ATTN` was taken), `max_model_len` 1024 instead of 2048, `init_timeout` 1500 s (loading + CUDA graphs ~5–8 min).
- The remaining path: find the layers where fp16 overflows and compute them in fp32 — hours of work with no guarantee of a result.
- Recordings: `tools/out_bench/` (silero_*, qwen0.6B_*).

## Why

Silero is fast (~0.12 s per phrase on the CPU, RTF 0.04), but sounds noticeably synthetic. Qwen3-TTS (open weights, 0.6B / 1.7B, Russian is officially supported) should sound more natural, can clone a voice from a sample and change intonation by instruction. Then there is no need to pay for a cloud API or rent a GPU server.

## Initial data

- OCR (RapidOCR, onnxruntime) runs **on the CPU only**, the GPU is free. The game runs on the PlayStation and does not load the PC.
- Qwen runs on the GPU: 4 GB VRAM, fp16 (bf16 and FlashAttention 2 are not supported on Turing), attention via `sdpa`.
- The environment was separate (`venv-qwen`: torch 2.6 cu124, qwen-tts 0.1.1), removed on 14.12.2026.

## "Good enough" criteria

Measure on 8 typical phrases (1.5–4 s of audio):

1. **Qwen alone:** phrase synthesis time. Target: median ≤ 0.5 s, maximum ≤ 1 s. If the median is noticeably above 1 s, we go no further: the architecture will not help here.
2. **Peak VRAM:** fits in 4 GB with margin.
3. **By ear:** Russian without a strong accent, stresses no worse than Silero, male and female voices distinguishable.
4. **Qwen together with OCR:** the same measurement while the application recognizes video (`python -m subreader.app VIDEO --no-audio`). Target: synthesis time grows by no more than 20–30 %.

## Steps if criteria 1–3 are met

### 1. Choosing the model and voices
- 0.6B-CustomVoice (built-in voices) or 0.6B-Base (cloning from the samples in `data/voices/`). Choose by ear.
- For cloning, get transcripts of the samples (Whisper) and compare with the `x_vector_only_mode` mode (without a transcript). Compute the voice prompts once at startup (`create_voice_clone_prompt`).
- Try 1.7B only if 0.6B is fast with margin and fits in VRAM.

### 1a. Tempo and style (CrispASR, checked by ear on 14.12.2026)

- **Tempo ×1.15** — liked. Speed it up on the client while keeping pitch (WSOLA; in the PoC — ffmpeg `atempo`). The CrispASR server's `speed` field for qwen3-tts is a plain speed-up of playback: the voice is ~22 % higher, not suitable. Streamed synthesis runs ~1.5 times faster than speech, so ×1.15 gives no pauses; the time to first sound does not change.
- **Style — the `instructions` field** in the request (OpenAI-style). Of the variants in `crisp_style.py` (removed, see git history) the best was `calm_en`: "Speak calmly in a flat, neutral, even tone, without emotion." A Russian instruction is worse. The "conversational, not like an audiobook" variants (`talk1`–`talk3`, samples in `tools/out_bench/crisp_talk/`) were rejected: they sound unpredictable and often miss the emotion. **Decision: `calm_en` — the most stable.**
- `temperature` in the request is ignored by Qwen. Temperature 0 — only via the variable `CRISPASR_QWEN3_TTS_GREEDY=1` when starting the server (`speech.qwen.greedy: true`). Checked on 14.12.2026 (`tools/out_bench/greedy/`, 16 phrases): 2 of 16 "run away" — 18 and 33 s instead of ~5 s (looping). Off by default. The normal mode is repeatable anyway: an identical request gives byte-for-byte identical sound.
- The tempo of the voices is on average the same: on 4 phrases from the video 80–92 ms per character for all 9 voices. The difference on a single phrase (one phrase — from 4.7 to 7.5 s) is pauses: they take 20–48 % of the sound, and the same phrase with one voice can be 6 or 8 s.
- **Pause trimming — off** (14.12.2026: on the camera the speech jerked inside phrases, even when trimming happened only with ≥ 0.6 s of headroom in the player; the cause is not proven). It was: `PauseTrimmer` in `tempo.py`, `speech.qwen.max_pause_sec: 0.25`, start — `lead_silence_sec: 0.03`): phrases are 14–37 % shorter without speeding up the words. The time to first speech did not change (median 0.31 s): in a stream the first chunk starts with speech anyway. Samples — `tools/out_bench/pitch_pause/1_pauses_*` (`old`/`new`).
- **The character's voice pitch** — `pitch` in semitones (`asetrate` + `atempo`, duration unchanged; the timbre shifts together with pitch): different characters from one voice. Samples — `2_pitch_*`.
- **Silence at the start of a phrase is cut** (`speech.qwen.trim_lead`, on by default, 15.12.2026; `LeadTrimmer` in `tempo.py`). In 1.7B Base clones a phrase starts with ~0.48 s of quiet background: in 24 takes of one phrase of 14 voices the first 0.48 s match byte for byte. The server returns the first chunk of 8 frames (0.64 s), the speech in it starts from the 7th frame; the player played this silence, and the word sounded 0.4 s (after ×1.2) later. Now 0.03 s remains before the first speech, no more than `lead_max_cut_sec` (0.6 s) is cut, pauses inside a phrase are untouched. Finding the speech start is a single numpy pass, ~0.03 ms per first chunk. Risk: after the cut the player has ~0.13 s of speech in reserve — if the server's next chunk is late, there will be a hole after the first syllable; checked by ear. The program log says "срезано тишины N" in the stages line. From the internet: the same silence in 1.7B Base is described in sglang-omni PR #2357 (forbidding "silent" codes in the first 2 generation frames, median speech start 495 → 155 ms; only for clones without a sample transcript), for us this is available only by patching the server.
- **The character's manner is appended** to the general style: "<instructions> Character: <style>". Samples — `3_style_*`.
- **The character's speed** — `speed`, a multiplier to the queue tempo (the result is limited to 0.5–2.0).
- The first sound after a pause ≥ 2 s is slower (the GPU lowers its clock at idle). Measured 17.12.2026 (1.7B clone, pack): back to back 515–550 ms to the first byte, after a 2–30 s pause — 750–870 ms. "Pings" (1–50 ms of CUDA work every 0.1–1 s) and warming up 0.1–0.35 s before the request do not help: the clock falls in under 0.1 s and rises in over 0.35 s. Continuous load removes the difference (505–520 ms), but +22 W — rejected. **Decision — `nvidia-smi -lgc 1500,2100`** (administrator rights, `run_app.bat` asks at launch): 575–611 ms after any pause, at idle ~5.7 W. The remaining ~60 ms is probably the memory clock in P5 (810 MHz), not checked.

### 1b. Sandbox (`playground.bat`, `subreader/qwenlab/`, 15.12.2026)

A page for choosing voices by ear: the model, all request fields, processing as in the program, take history, A/B, "Берём" → `voice_picks.yaml`. Its own server on port 8093; the model is changed by a restart (~1 min). The models are in `%USERPROFILE%\.cache\crispasr` (q8_0): 0.6B CustomVoice, 0.6B Base (~1 GB), 1.7B Base / CustomVoice / VoiceDesign (~1.9 GB).

What was checked (CrispASR 0.8.59):
- **Request fields that Qwen honors:** `seed`, `temperature`, `instructions`, `speed` (playback speed-up), `max_new_tokens` (the sound is different, the length is the same — the effect is unclear). **Not honored** (the sound is byte-identical): `top_k`, `top_p`, `min_p`, `repetition_penalty`, `frequency_penalty`, `do_sample`. Without `seed` the sound also repeats.
- **Server environment variables:** `CRISPASR_QWEN3_TTS_GREEDY`, `QWEN3_TTS_MAX_FRAMES` (length limit, 80 ms frames), `QWEN3_TTS_CODEC_CPU` (decoder on the CPU).
- **Cloning (Base):** a sample `<name>.wav` + `<name>.txt` in `--voice-dir`, `voice: <name>` in the request and the mandatory field `consent_attestation` (the server writes it to the log as `[CONSENT]`). By default the server adds a spoken warning "This audio was generated by artificial intelligence." at the start of a clone (~3 s, it arrives in the stream at once — which is why the "first sound" of clones in the measurements until the evening of 15.12.2026 looked like 0.01 s). **The server flag `--no-spoken-disclaimer` has no effect on clones** (log: `spoken_disclaimer=yes`); the request field `"spoken_disclaimer": false` works when the server is started with `--accept-marking-responsibility` (log: `spoken_disclaimer=no`). The user's decision — without the warning; the program and the sandbox pass the field. Base has no Russian in the model's language table: the server writes "language 'Russian' not in the model's codec_language table; using auto". The first sound of a 0.6B clone ~1.7 s (with the warning), RTF ~0.66 — slower than CustomVoice.
- **Sample texts** `data/voices/*.txt`: recognized by Qwen3-ASR (`crispasr --backend qwen3`) and corrected against the book texts. Not checked word for word against the recording: if a clone "stumbles" — fix the text on the page.
- **The "went quiet" failure** (VoiceDesign 1.7B, 15.12.2026): the model speaks for 2–5 s, then generates silence with no end of phrase until it hits `max_frames` (250 frames = 20 s of sound, ~27 s of waiting). It happened in 8 of 47 takes; all with `temperature` 0.1–0.3, 7 of 8 had "Without pauses" in the description, the last three "Speaks fast, without pauses". With the default `temperature` (0.8) never. Without `seed`, repeating the same request gives the same failure. The sandbox cuts the stream after 3 s of continuous silence after speech (`SilenceWatch` in `lab.py`, "✂ замолчала" in the history); on the saved takes it caught all 8 failures (at 5–10 s) and did not touch a single good take.
- **A clone's speed depends on the sample length** (1.7B Base, 15.12.2026): on every request the server encodes the sample again and puts it whole at the start of generation (`ICL prefill … codec_lens=<sample frames>`). The first request to a voice is noticeably longer. Video memory during synthesis ~3.9 of 4 GB: with a 15 s sample RTF reached 5.7. Samples longer than ~7 s were shortened at a pause (`<name>_s`), measurements — in `qwenlab\candidates\stats.json`.
- **A voice change costs +0.6–0.9 s** (measured 15.12.2026, `python -m subreader.speech.bench`, the server with `-v` and `CRISPASR_QWEN3_TTS_PROF=1`): the server remembers the parsed sample of only the last voice and on a change encodes the wav again ("voice prompt encoded"). The built-in sample cache (`CRISPASR_TTS_REF_CACHE`) does not kick in for Qwen — the cache folder is not created. A dialog of two characters is a change on almost every utterance: first byte 1.2–1.5 s versus ~0.8 s for the same voice.
- **The solution — `.gguf` voice packs** (a CrispASR format, `--voice-dir` accepts `<name>.gguf`): a ready speaker embedding and sample codes, the server only reads the file. Measured on a ready CrispASR pack: first byte ~0.55 s on any change. Built by `tools/bake_voicepacks.py` in a separate environment `%LOCALAPPDATA%\sub-reader\packenv` (qwen-tts 0.1.1, torch 2.6 CPU, the original model `Qwen/Qwen3-TTS-12Hz-1.7B-Base` F32, ~4.5 GB in `packenv\models`), the method is as in `bake-recipe.py` from `qwen3-tts-designed-voices-provenance.zip`. The pack `<name>_p.gguf` is put next to the sample; the program (`speech.qwen.use_packs`) requests the pack by itself if it exists.
- **"Voice fingerprint only" packs `<name>_x.gguf`** (17.12.2026, chosen by ear): the analog of Qwen3-TTS's `x_vector_only_mode`. The CrispASR server v0.8.59–0.8.60 does not expose this mode (the library has `qwen3_tts_set_voice_prompt_xvec_only`, the server does not call it), so `tools/xvec_packs.py` makes from a `_p` pack a pack with the same speaker embedding, sample codes of a single frame and the sample text ".": before the phrase the model gets ~2 tokens instead of 60–190 sample frames. The first sound is **~330 ms versus ~510 ms** with `_p` (on every phrase); it does not affect the speed of the middle of a long phrase. The program takes `_x`, then `_p` (`speech.qwen.pack_suffixes`). A new sample: `bake_voicepacks.py`, then `xvec_packs.py`.
- **A long phrase — 2–3 requests at sentence ends** (17.12.2026, `speech.qwen.split_*`, `split_long` in `qwen.py`). Synthesis slows down toward the end of a long phrase — it is a matter of the generation length itself, not of the sample (the same with `_x`): synthesis/audio (after the ×1.2 tempo) 0.9 in the first half → 1.2–1.6 in the second, the player needs a headroom of up to 1.5 s, otherwise the sound breaks up mid-phrase. In halves — 0.90 → 0.83, headroom 0 ms (max 87), synthesis 14 % shorter, the same first sound (`tools/qwen_split_bench.py`, the 8 longest utterances from the game). Only a phrase of 60 characters or more is split, only at a sentence end (. ! ? … followed by a capital letter; "на... ну" — no), never at commas, dashes and spaces (the user's decision); the parts are even, the third — from ~113 characters; a part shorter than 15 characters ("Да уж...") is not separated. The parts go in a row through one tempo, the silence at the start of each is cut. Earlier we tried splitting at every sentence — the intonation was lost; two or three parts are fine by ear.
- **Audio headroom before a phrase starts** (17.12.2026, `speech.qwen.head_start_*`, `AudioPlayer.push(start_at=…)`): the first chunk does not sound at once but after `0.15 s + 0.012 s × (characters of the longest part − 50)`, no more than 1 s; if synthesis finished earlier — at once (`release`). Measurements of the needed headroom: parts of 30–60 characters with `_x` — 0.10–0.15 s (the first chunk arrives early, a hole follows it), a single sentence of 87 characters — 0.55 s. Latency grows by exactly the headroom; while the player accumulates, it does not count as a gap.
- The "VoiceDesign → sample → Base" technique: a voice invented by a description is saved as a take, a sample is made from the take (the "→ образец" button), then Base clones it identically on any phrase.

### 2. Qwen as a separate long-lived process
- A synthesis server (that is how it was done: the CrispASR server): the model is loaded once, then it accepts `(text, voice, tempo)` and returns PCM.
- Communication with the application — a local socket or `multiprocessing` (without HTTP).
- Why: OCR and synthesis do not share the GIL of one Python process, the OS spreads them over different cores.
- In `subreader.speech` — a new class `QwenTts` with the same `Tts.synth()` protocol as `SileroTts`. The engine is chosen via `speech:` in config.yaml.

### 3. Process priorities
- The Qwen process gets a high Windows priority (`HIGH_PRIORITY_CLASS`), OCR — normal. When the CPU is short, let recognition wait (tens of ms), not the voice.

### 4. Streamed playback
- Qwen can deliver sound in chunks. Start playing the first chunk without waiting for the end of the phrase. Latency to first sound ≈ the time of the first chunk, not of the whole phrase.

### 5. CUDA graphs / `torch.compile` (only if steps 2–3 are not enough)
- Record the commands of one generation step into a CUDA graph: the CPU submits a step with one command instead of dozens. The CPU load drops several times.
- Check whether this is compatible with the `qwen-tts` package (static KV cache).

### 6. Fallback
- Silero stays in the code: on an error, a lack of VRAM or a Qwen server failure — automatic switching.
- An engine switch in config.yaml.

## If the criteria are not met

- Qwen is slow by itself → we stay on Silero or take a cloud API (Yandex SpeechKit, ~$0.7 per hour of play). Renting a GPU server does not beat the API on price.
- Qwen is fast but slows down next to OCR → steps 2–3, then 5.

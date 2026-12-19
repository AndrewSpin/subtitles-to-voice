# sub-reader — reading game subtitles aloud

A home program: video from a PlayStation reaches a Windows PC through an HDMI capture card. The PC finds and recognizes the subtitles (OCR) and reads the lines aloud. The voice is chosen by the speaker's name from a line of the form `Name: text`: the main characters have their own voices, the rest get a male or female voice by gender. The main goal is **minimal latency** from the moment a subtitle appears to the sound. Looks do not matter.

Russian is the supported subtitle language. The language is currently tied in several places, so supporting another one needs code changes: the OCR language (`vision.ocr_lang`), the RapidOCR eslav model, the OCR cleanup rules for Cyrillic, the speaker and sentence regexes, number-to-words conversion and the gender dictionary (pymorphy3), Silero `v5_6_ru`, and Qwen `-l ru`.

```
PS5 ──HDMI──► splitter ──► TV
                 └───────► capture card ──USB──► PC: line search → OCR → "Name: text" parsing → speech synthesis → speakers
```

## What it was tested on

| | |
|---|---|
| CPU | Intel Core i7-10750H (6 cores / 12 threads) |
| GPU | NVIDIA GeForce GTX 1650 Ti, 4 GB VRAM (Turing: no bf16) |
| RAM | 16 GB |
| OS | Windows 11 Home (build 26300) |
| Python | 3.11.9 (Windows, a separate environment) |
| Capture card | USB, MacroSilicon MS2109 chip ("USB Video", VID 345F PID 2109), MJPEG 1920×1080 at 60 fps |
| HDMI splitter | Ezcoo EZ-SP12H21: PS5 → IN, OUT1 → TV, OUT2 → card; SCALER switch = ON (4K → 1080p) |
| Console | PlayStation 5, **HDCP off** (otherwise the card gets black frames) |
| Fallback sources | Android phone: the IP Webcam app over Wi-Fi or scrcpy over USB |

## Requirements

**Hardware**
- Windows 10/11, x64.
- An NVIDIA GPU with CUDA and at least 4 GB of VRAM. The main voice, Qwen3-TTS 1.7B, runs on it: about 3.9 GB is used during synthesis. Without a GPU only Silero on the CPU remains (`speech.engine: silero`).
- An HDMI → USB capture card with MJPEG 1080p. If you do not have one, a phone with IP Webcam will do.

**Software and files.** All paths, except the model cache, are inside `%LOCALAPPDATA%\sub-reader\`.

| What | Where | What for |
|---|---|---|
| Python 3.11+ in the `venv` environment | `venv\` | the program itself (the environment paths are set in `*.bat` and `run_tests.sh`) |
| [CrispASR](https://github.com/CrispStrobe/CrispASR) v0.8.59, build `crispasr-windows-x86_64-cuda126` | `crispasr\` | the Qwen3-TTS server on the GPU. It downloads the `qwen3-tts-1.7b-base` model (q8_0, ~1.9 GB) itself into `%USERPROFILE%\.cache\crispasr` |
| Voice samples `<name>.wav` + `<name>.txt` and voice packs `<name>_x.gguf` / `<name>_p.gguf` | `qwenlab\voices\` | voice cloning. The packs are built by the `bake_voicepacks.py` and `xvec_packs.py` scripts in a separate `packenv\` environment (see [docs/qwen-tts-plan.md](docs/qwen-tts-plan.md)). Without packs the program uses the wav, but a voice change is then 0.6–0.9 s slower |
| Silero v5 model (`v5_6_ru`) | `models\` | the fallback voice and the voices of minor characters. Downloaded on first run |
| `turbojpeg.dll` (from conda-forge libjpeg-turbo 3.2.1) | `turbojpeg\` | fast decoding of only the needed frame region. Everything works without it, but the frame is then decoded whole through OpenCV |
| The "Optical character recognition" language pack for Russian | Windows | the built-in Windows OCR (`vision.ocr_engine: windows`). Without it the program reads lines with RapidOCR, which is slower |
| scrcpy v5.1 (with adb) | `scrcpy\` | only for the `camera` source |

## Installation

1. Create the environment and install the dependencies (PowerShell, in the project root):
   ```powershell
   py -3.11 -m venv "$env:LOCALAPPDATA\sub-reader\venv"
   $py = "$env:LOCALAPPDATA\sub-reader\venv\Scripts\python.exe"
   & $py -m pip install torch --index-url https://download.pytorch.org/whl/cpu
   & $py -m pip install -e ".[dev]"
   ```
   torch is needed only by Silero and runs on the CPU, so the CPU build is installed.
2. Unpack CrispASR into `%LOCALAPPDATA%\sub-reader\crispasr\`.
3. Put the voice samples into `%LOCALAPPDATA%\sub-reader\qwenlab\voices\`. The voice gender is set by the name prefix: `m_` — male, `f_` — female. The samples are described in [data/voices/README.md](data/voices/README.md). It is best to build `_x` packs for them.
4. Install the OCR language pack (PowerShell as administrator):
   ```powershell
   Add-WindowsCapability -Online -Name "Language.OCR~~~ru-RU~0.0.1.0"
   ```
5. Connect the console through the splitter and turn HDCP off in the PS5 settings. Check that the card is visible: `python -m subreader.app --list-devices`.

## Configuration

- **`config.yaml`** — all settings by section: `capture` (capture card), `game_audio` (game audio through the card), `camera` / `ipcam` (phone), `vision` (line search and OCR), `text` (speaker template, text cleanup), `speech` (engine, voices, tempo, audio headroom). Every section is optional: whatever is missing from the file takes its default value. The values are commented right in the file.
- **`characters.yaml`** — characters: name → Qwen voice, speech manner, pitch (`pitch`), tempo (`speed`). It is easier to edit on the voices page: `voices.bat` opens http://127.0.0.1:8092, where you can listen to all the voices and try a phrase.
- **Qwen sandbox** — `playground.bat` (http://127.0.0.1:8094): all models and synthesis parameters, A/B comparison of takes. Variants you like are saved to `voice_picks.yaml`; the program does not read this file: carrying them over into the settings is done by hand.
- **The subtitle search region** is set on every run and is not saved: with the mouse on the first frame, with the R key in the `--show` window, or with the `--roi x0,y0,x1,y1` option (fractions of the frame). Esc during selection — search the whole frame below `vision.search_from`.

## Running

- **The usual start is a double click on `run_app.bat`.** It runs `python -m subreader.app capture --show` and passes extra arguments on. Before starting, the bat file asks for administrator rights to lock the GPU clock (`nvidia-smi -lgc 1500,2100`). Without the lock, the first phrase after a pause sounds ~250 ms later. If you decline, the program starts anyway.
- On the first run the Qwen server loads for about a minute; during that time Silero speaks the lines. The server window stays open after exit, so the next start needs no loading.
- While the program is running, Windows does not go to sleep and does not turn off the screen.
- Exit — Esc or q in the window, or Ctrl+C in the console.

Other modes:

```powershell
python -m subreader.app capture --show --roi 0.21,0.69,0.79,0.98   # capture card with a ready region
python -m subreader.app ipcam --show        # phone, IP Webcam app (the address is ipcam.url)
python -m subreader.app camera --show       # phone over USB via scrcpy
python -m subreader.app video.mp4 --fast --no-audio   # a run over a recording, without sound
python -m subreader.speech                  # manual voice check
python -m subreader.text                    # check of the text → voice chain
python -m subreader.speech.bench            # speech measurement without video
```

Recording a session (capture and ipcam): `run_app.bat --record D:\rec\name.mkv`. JPEG packets are written as is, without re-encoding (about 6-12 MB/s at 60 fps; the real rate is printed two seconds after the start), the recording stops after `app.record_max_minutes` (20 by default) while the program keeps working. Play it back like any video: `python -m subreader.app D:\rec\name.mkv --fast --no-audio` (frame times come from the file's timestamps). Compare vision settings on a recording: `python tools\replay_compare.py D:\rec\name.mkv --roi x0,y0,x1,y1 --variant base --variant early:early_ocr=true`.

Tests — from WSL: `./run_tests.sh` (runs pytest in the Windows environment; the Silero test loads the real model, ~35 s).

## Measurements

Source: a live in-game run on 17.12.2026, 19 minutes, 217 utterances. Settings: capture card, Windows OCR, Qwen 1.7B (clones with `_x` packs), long-phrase splitting, audio headroom before the start. Details — [docs/live-runs.md](docs/live-runs.md), the raw log — `data/logs/`.

**From subtitle change to sound:** median **875 ms**, p90 2.2 s, maximum 4.2 s. The long tail is utterances that wait for the previous one to finish.

| Stage | Median | p90 |
|---|---|---|
| subtitle change → text (waiting for it to settle, + OCR) | 154 ms | 361 ms |
| waiting in the speech queue | 128 ms | 1.1 s |
| Qwen server to first sound | 348 ms | 490 ms |
| player: headroom before the start and output | 161 ms | 489 ms |

Throughput and load in the same run: 39.8 fps, 17.9 ms per frame including OCR, CPU ~1.8 cores (without the Qwen server). Utterances: Qwen 203, Silero 13, one dropped from the queue. No errors or crashes. In 41 of the 203 Qwen phrases there were audio gaps, usually 10–100 ms. The large ones (380–508 ms) were on long single-sentence phrases that cannot be split.

Individual measurements:

| What | Result |
|---|---|
| OCR of a subtitle line: Windows OCR / RapidOCR | ~9 ms / ~66 ms |
| RapidOCR line detector: PP-OCRv4 / PP-OCRv5 | ~29 ms / ~37 ms per frame |
| Decoding a 1080p frame: only the region (libjpeg-turbo) / whole | ~5 ms / ~10 ms |
| First sound of Qwen 1.7B: `_x` pack / `_p` pack | ~0.33 s / ~0.51 s |
| Voice change without a pack (encoding the wav sample) | +0.6–0.9 s |
| First phrase after a pause ≥ 2 s: with the GPU clock locked / without | 575–611 ms / 750–870 ms to the first byte |
| Silero v5 on the CPU | ~0.12 s per phrase, RTF 0.04 |
| Game audio through the card (if enabled) | latency ~74 ms |

Tried and rejected: Python implementations of Qwen and vLLM-Omni (30 times slower than needed on the GTX 1650 Ti, or crash), XTTS-v2, OpenAI TTS (Silero level by ear, first sound ~610 ms), recognition right on the phone. Details — in [docs/](docs/).

## Documentation

- [docs/architecture.md](docs/architecture.md) — design: data flow, threads, modules.
- [docs/speech-module.md](docs/speech-module.md) — the speech module: data contract, queue, speed-up.
- [docs/qwen-tts-plan.md](docs/qwen-tts-plan.md) — Qwen3-TTS: measurements, voices, packs, history of the variants.
- [docs/live-runs.md](docs/live-runs.md) — results of live runs.
- [CLAUDE.md](CLAUDE.md) — a detailed code memo.

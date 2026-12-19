# sub-reader architecture

Video from a PlayStation reaches a Windows PC through an HDMI capture card (fallback sources — a phone camera, a video file). The PC finds the subtitle lines, recognizes the text, determines the speaker by a template (by default `Name: text`) and speaks the utterance with a voice of the right gender or character.

**The main criterion is minimal latency** from the moment a subtitle appears to the start of speech. Platform: native Windows, Python 3.12 (WSL2 — development and experimental servers only). The phone is only a camera, recognition on it was rejected ([archive](archive/on-device-ocr-study.md)).

## Data flow

```
frame source ───▶ vision ─────────────▶ text ──────────────▶ speech ──────▶ speakers
(capture / ipcam /  line detector →    cleanup, speaker,    queue → voice →
 camera / file)     change → OCR       Utterance            Qwen | Silero → player
        └──────────────────────  app: assembly, --show window, latency metrics  ──────────────┘
```

Threads: frame reception (keeps only the last frame, extras are skipped), the main loop (vision and text), the speech queue (synthesis), the player's audio callback. The OCR and TTS models are loaded and warmed up before the first frame.

## `subreader/` packages

| Package | Purpose |
|---|---|
| `vision/` | Frames → raw text. Sources: `capture.py` (the card, DirectShow), `ipcam.py`, `camera.py` (scrcpy), `source.py` (a file); the common base `latest.py` and region decoding `jpeg.py`. `detect.py` — lines (RapidOCR), `change.py` — subtitle change, `ocr.py`/`winocr.py` — recognition, `reader.py` — everything together, `roi.py` — the search region. `box.py` — the box |
| `text/` | Raw text → `Utterance`: `cleanup.py`, `speaker.py`, `processor.py` |
| `speech/` | Speech. `engine.py` — the queue and tempo policy, `router.py` — engine choice, `player.py` — sound. Qwen: `qwen.py` (client) + `qwen_config.py`, `qwen_server.py`, `voicepacks.py`, `splitting.py`, `headstart.py`, `voicenames.py`; `tempo.py` — tempo without pitch change; `silero.py` — the fallback engine; `passthrough.py` — game audio from the card. The contract is `contract.py`, details — [speech-module.md](speech-module.md) |
| `app/` | The entry point `python -m subreader.app`: `__main__.py` (assembly and loop), `metrics.py` (latency accounting and summary), `keepawake.py` (sleep prevention), `config.py` |
| `voicelab/`, `qwenlab/` | Local web pages: characters and voices; the Qwen sandbox. Protection from foreign sites — `localguard.py` |
| `yamlcfg.py` | Reading `config.yaml` sections for the newer configs |

## Configuration

A single `config.yaml` with sections by package (`capture`, `camera`, `ipcam`, `game_audio`, `vision`, `text`, `speech`, `app`, `voicelab`, `qwenlab`); each section is read by a dataclass `*Config.from_yaml` with the same defaults, so all sections are optional. Characters — `characters.yaml`. The subtitle search region is not stored in the config.

## Tools and documents

- `tools/` — working scripts for measurements and for building voice packs (see CLAUDE.md).
- [qwen-tts-plan.md](qwen-tts-plan.md), [speech-module.md](speech-module.md), [live-runs.md](live-runs.md) — speech and live runs.
- [archive/](archive/) — outdated research: the tool catalog, OCR on the phone, the vision plan based on colored plates. The history of the TTS choice (XTTS-v2 was compared and removed) is in git, the former §2.10 of this file.

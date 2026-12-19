> **Archive:** this document is kept for history and does not reflect the current state of the project (the vision plan based on colored plates; the working path is now the RapidOCR line detector (docs/architecture.md)).

# Plan: getting subtitle text from video (`subreader/vision`)

The basis is a prototype tested on a recording from a phone (67 s, 1080p, ~59 fps): all utterances were found, frame processing 2.85 ms, recognition 25–90 ms per subtitle.

## What the subtitles look like (from the recording)

- An opaque blue-gray plate with a slight gradient. HSV: hue 112–130, saturation 70–150, value 80–170. Sharp edges.
- **The plate size depends on the text.** Each plate is searched for anew on every frame.
- **Two utterances — two plates one under the other, of different widths.** Each plate is processed separately.
- The text is white, **the name is colored, and each character has its own color** (yellow, turquoise, light). The text inside a plate is everything noticeably brighter than its background, whatever the hue.
- Interface hints (on the right, white capitals) and notifications (bottom right) are outside the plate, they are cut off by themselves.
- Notes like `[По-испански]` need not be spoken.

## Pipeline

```
frame ─► find_boxes (downscaled frame ×0.5, lower half only)
      ─► signature: plate geometry + downscaled text mask
      ─► ChangeDetector: the text changed → wait N stable frames → SETTLED
      ─► on SETTLED: for each plate line slicing → RapidOCR (without the detector) → lines
      ─► RawSubtitle(text="line1\nline2", t_changed, t_settled, ocr_ms)
      ─► subreader.text.SubtitleProcessor ─► subreader.speech.SpeechEngine
```

## Modules

| File | What it does |
|---|---|
| `vision/config.py` | `VisionConfig`: plate color, search zone, thresholds, N stable frames, min. OCR confidence. The `vision:` section in config.yaml |
| `vision/box.py` | `find_boxes(frame) -> list[Box]`: plate color mask → line bands → columns. Analysis scale ×0.5 |
| `vision/lines.py` | `text_mask(box_crop)`, `split_lines(box_crop) -> list[np.ndarray]`: bright pixels inside the plate → line profile → trimming at the text edges |
| `vision/change.py` | `ChangeDetector`: signature → `None` / `"settled"` / `"cleared"`. Robust to camera shake |
| `vision/ocr.py` | `Recognizer`: RapidOCR, PP-OCRv5 `eslav` mobile, recognition only. `recognize(lines) -> list[(text, score)]`. Warm-up on creation |
| `vision/reader.py` | `SubtitleReader.process(frame, t) -> RawSubtitle | None`: gluing everything above together |
| `vision/source.py` | `VideoFileSource(path, realtime)`: frames from a file, optionally at real-time pace (to imitate a camera) |
| `app/__main__.py` | `python -m subreader.app video.mp4`: video → text → parsing → speech; latencies by stage. Flags `--no-audio`, `--fast` |
| `text/cleanup.py` | + removal of notes in square brackets |

## Pitfalls from the prototype

- RapidOCR: `Rec.model_type` only as the enum `ModelType.MOBILE`, otherwise an error. For the detector (if needed) — `Det.limit_type=max`, otherwise a narrow strip is inflated to ~4200 px and the detector takes 1.5 s.
- Recognition by lines only (`use_det=False, use_cls=False`). The neural detector is not needed and missed lines.
- A mask change threshold of 5 % is too sensitive: camera shake gives 123 OCR runs for ~18 subtitles. The goal is no more than ~2 runs per subtitle.

## Readiness criteria

- Unit tests on individual frames from `tests/fixtures/frames/` (plates, number of lines, frames without subtitles) and on synthetic data (change detector, cleanup). **We do not run over the video recording itself**: the user checks on the video and reports problems.
- The command `python -m subreader.app <video>` starts and prints the recognized utterances and latencies by stage.

"""Vision module settings (the vision section in config.yaml). All thresholds are here."""

from dataclasses import dataclass, fields
from pathlib import Path


@dataclass
class VisionConfig:
    # --- where to look ---
    roi: tuple[float, float, float, float] | None = None  # search region (fractions of the frame x0, y0, x1, y1), set at startup; if set, search_from has no effect
    search_from: float = 0.5          # look for lines in the frame below this fraction of the height
    # --- text in the found lines ---
    text_over_median: int = 45        # text: brighter than the plate's local background by this much
    text_bg_kernel: int = 21          # background estimation window, px (larger than the letter stroke thickness)
    line_min_height: int = 14         # min. height of a text line, px (also for the detector: smaller is not a subtitle)
    # --- change detector ---
    sig_size: tuple[int, int] = (96, 12)   # size of the downscaled text mask (width, height)
    sig_dilate: int = 3               # mask dilation kernel before downscaling, px
    change_threshold: float = 0.25    # fraction of differing mask cells (of the occupied ones) to consider the text new
    geometry_tolerance: float = 0.015 # tolerance of plate shift/size, fraction of the frame size
    stable_frames: int = 3            # how many frames without changes until SETTLED
    # process no more than this many frames per second (extras are skipped, from a camera - not even
    # decoded); 0 - no limit. Measured 15.12.2026: 15 and 30 fps slow "settled" down
    # from 114 to 220-480 ms and lose utterances, and the CPU is saved by ocr_threads - hence turned off
    max_fps: float = 0.0
    # --- recognition ---
    det_model: str = "PP-OCRv4"       # RapidOCR line detector (mobile): PP-OCRv4 (29 ms per frame) or PP-OCRv5 (37 ms), quality on our frames is the same
    det_side: int = 480               # the region is downscaled to this many px on the longer side before the detector (640: slower, not more accurate)
    # onnxruntime threads per detector/OCR run; -1 - all cores (as in RapidOCR by default).
    # Measured 15.12.2026 on video: all cores - 7.7 of 8 cores busy, 34 ms per frame; 2 threads without
    # spinning - 2.3 cores, 32 ms per frame, "settled" and utterances the same; 4 threads - 2.9 cores
    ocr_threads: int = 2
    ocr_spinning: bool = False        # True - threads wait actively (as in onnxruntime by default)
    # what reads the found lines: "windows" - the built-in Windows OCR (8.5 ms per subtitle versus
    # 66 ms, measured 17.12.2026, tools/winocr_bench.py; it gives no confidence - min_score has no effect)
    # or "rapid" - RapidOCR PP-OCRv5 eslav. In both cases the lines are found by the RapidOCR detector.
    ocr_engine: str = "windows"
    ocr_lang: str = "ru"              # Windows OCR language (needs the OCR language pack in Windows)
    # decode only the search region from the capture card / IP Webcam (libjpeg-turbo): the subtitle
    # strip ~5 ms instead of ~10 ms for the whole frame; without turbojpeg.dll - whole, as before
    decode_roi: bool = True
    turbojpeg_dll: str = ""           # empty - %LOCALAPPDATA%\sub-reader\turbojpeg\turbojpeg.dll
    full_frame_every: int = 15        # with --show: once every this many frames decode the whole frame (the window background)
    # Early OCR: after a change, from the frame where the signature has not changed for
    # early_ocr_min_stable frames in a row, read the lines on every frame; when the text equals the
    # previous frame's, the subtitle is settled and we do not wait for stable_frames. No match before
    # stable_frames: same as without the flag. Off: needs measuring on a recording
    early_ocr: bool = False
    early_ocr_min_stable: int = 1
    min_score: float = 0.8            # below this the line is dropped (garbage on frames at the moment the plate appears: 0.4-0.83, normal lines >= 0.86)

    @classmethod
    def from_dict(cls, d: dict | None) -> "VisionConfig":
        d = d or {}
        c = cls()
        for f in fields(cls):
            if f.name in d:
                v = d[f.name]
                setattr(c, f.name, tuple(v) if isinstance(v, list) else v)
        return c

    @classmethod
    def from_yaml(cls, path: str | Path) -> "VisionConfig":
        p = Path(path)
        if not p.is_file():
            return cls()
        import yaml

        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        return cls.from_dict(data.get("vision") or {})

"""Measurement: RapidOCR (as in the program) versus the built-in Windows OCR (Windows.Media.Ocr).

Frames - jpg files from a folder (default tests/fixtures/frames). For each frame the lines are found by
the program's detector (TextDetector), then the same cropped lines are read by both engines.
Windows OCR finds text itself, so it has two modes: by lines and the whole subtitle strip
(the bounding rectangle of the lines) in one call. Plus the whole frame below search_from: RapidOCR
detector+OCR versus a single Windows OCR call.

Time: wall (perf_counter) and CPU (process_time, all threads of the process - Windows OCR
runs inside our process). Median and p95 over the repeats.

Run from PowerShell in the project root:
  & "$env:LOCALAPPDATA\\sub-reader\\venv\\Scripts\\python.exe" tools\\winocr_bench.py [folder] [--repeat N]
Needs the winrt-Windows.Media.Ocr packages (and the neighboring winrt-*) and the OCR language pack ru in Windows.
"""

import argparse
import asyncio
import difflib
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from subreader.vision.config import VisionConfig  # noqa: E402
from subreader.vision.detect import TextDetector, crop_line  # noqa: E402
from subreader.vision.ocr import make_engine  # noqa: E402

from winrt.windows.globalization import Language  # noqa: E402
from winrt.windows.graphics.imaging import BitmapPixelFormat, SoftwareBitmap  # noqa: E402
from winrt.windows.media.ocr import OcrEngine  # noqa: E402
from winrt.windows.storage.streams import DataWriter  # noqa: E402


def to_bitmap(img: np.ndarray) -> SoftwareBitmap:
    bgra = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    w = DataWriter()
    w.write_bytes(bgra.tobytes())
    return SoftwareBitmap.create_copy_from_buffer(
        w.detach_buffer(), BitmapPixelFormat.BGRA8, bgra.shape[1], bgra.shape[0])


async def win_read(engine: OcrEngine, img: np.ndarray) -> list[str]:
    res = await engine.recognize_async(to_bitmap(img))
    return [ln.text for ln in res.lines]


def rapid_rec(engine, img: np.ndarray, min_score: float) -> str:
    r = engine(img, use_det=False, use_cls=False, use_rec=True)
    if not r.txts or not r.txts[0] or float(r.scores[0]) < min_score:
        return ""
    return r.txts[0].strip()


def rapid_full(engine, img: np.ndarray, min_score: float) -> list[str]:
    r = engine(img, use_det=True, use_cls=False, use_rec=True)
    if r.txts is None:
        return []
    return [t.strip() for t, s in zip(r.txts, r.scores) if t and t.strip() and float(s) >= min_score]


async def timed(fn, repeat: int):
    """(result, [wall ms], [CPU ms])"""
    walls, cpus, out = [], [], None
    for _ in range(repeat):
        c0, t0 = time.process_time(), time.perf_counter()
        out = fn()
        if asyncio.iscoroutine(out):
            out = await out
        walls.append((time.perf_counter() - t0) * 1000)
        cpus.append((time.process_time() - c0) * 1000)
    return out, walls, cpus


def p95(xs):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(0.95 * (len(xs) - 1))))]


def norm(s: str) -> str:
    # Windows OCR splits words with spaces differently, so we compare without spaces
    return "".join(s.split()).casefold()


def sim(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames", nargs="?", default=str(ROOT / "tests" / "fixtures" / "frames"))
    ap.add_argument("--repeat", type=int, default=15)
    args = ap.parse_args()

    cfg = VisionConfig()
    rapid = make_engine(cfg)
    detector = TextDetector(cfg, rapid)
    win = OcrEngine.try_create_from_language(Language("ru"))
    if win is None:
        sys.exit("Windows OCR: нет языка ru (поставить языковой пакет OCR)")
    await win_read(win, np.full((48, 200, 3), 255, np.uint8))  # warm-up

    stats = {k: ([], []) for k in ("rapid_lines", "win_lines", "win_band", "rapid_full", "win_full")}
    sims_lines, sims_band = [], []
    files = sorted(Path(args.frames).glob("*.jpg"))
    print(f"Кадров: {len(files)}, повторов: {args.repeat}, ocr_threads={cfg.ocr_threads}\n")

    for f in files:
        frame = cv2.imread(str(f))
        region = frame[int(frame.shape[0] * cfg.search_from):]
        lines = detector.detect(region)

        # the whole frame below search_from: detector + OCR
        rf, w, c = await timed(lambda: rapid_full(rapid, region, cfg.min_score), args.repeat)
        stats["rapid_full"][0].extend(w); stats["rapid_full"][1].extend(c)
        wf, w, c = await timed(lambda: win_read(win, region), args.repeat)
        stats["win_full"][0].extend(w); stats["win_full"][1].extend(c)

        if not lines:
            print(f"{f.name}: строк нет | весь кадр: rapid {rf} | win {wf}")
            continue

        crops = [crop_line(region, ln.quad) for ln in lines]
        r_txt, w, c = await timed(lambda: [rapid_rec(rapid, im, cfg.min_score) for im in crops], args.repeat)
        stats["rapid_lines"][0].extend(w); stats["rapid_lines"][1].extend(c)

        async def win_lines():
            return [" ".join(await win_read(win, im)) for im in crops]

        w_txt, w, c = await timed(win_lines, args.repeat)
        stats["win_lines"][0].extend(w); stats["win_lines"][1].extend(c)

        x0 = max(0, min(ln.box.x0 for ln in lines) - 8)
        y0 = max(0, min(ln.box.y0 for ln in lines) - 8)
        x1 = max(ln.box.x1 for ln in lines) + 8
        y1 = max(ln.box.y1 for ln in lines) + 8
        band = region[y0:y1, x0:x1]
        b_txt, w, c = await timed(lambda: win_read(win, band), args.repeat)
        stats["win_band"][0].extend(w); stats["win_band"][1].extend(c)

        rapid_s = " / ".join(t for t in r_txt if t)
        sl, sb = sim(rapid_s, " ".join(w_txt)), sim(rapid_s, " ".join(b_txt))
        sims_lines.append(sl); sims_band.append(sb)
        print(f"{f.name} ({len(lines)} стр.)")
        print(f"  rapid      : {rapid_s}")
        print(f"  win строки : {' / '.join(w_txt)}   [сходство {sl:.2f}]")
        print(f"  win полоса : {' / '.join(b_txt)}   [сходство {sb:.2f}]")

    names = {
        "rapid_lines": "RapidOCR, только распознавание строк (как в программе)",
        "win_lines": "Windows OCR, каждая строка отдельно",
        "win_band": "Windows OCR, полоса субтитров одним вызовом",
        "rapid_full": "RapidOCR, детектор + распознавание, весь кадр ниже search_from",
        "win_full": "Windows OCR, весь кадр ниже search_from",
    }
    print("\nВремя на субтитр (кадр), мс:            стена медиана / p95   процессор медиана")
    for k, (walls, cpus) in stats.items():
        if walls:
            print(f"  {names[k]:<62} {statistics.median(walls):6.1f} / {p95(walls):6.1f}   {statistics.median(cpus):6.1f}")
    if sims_lines:
        print(f"\nСходство текста с RapidOCR (без пробелов): строки {statistics.mean(sims_lines):.2f}, "
              f"полоса {statistics.mean(sims_band):.2f}")


if __name__ == "__main__":
    asyncio.run(main())

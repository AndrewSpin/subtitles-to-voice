"""Compares vision settings on a recording: each variant is run over the video frame by frame
(like --fast, no speech), time comes from the file's pts.

Record: python -m subreader.app capture --record D:\\rec\\name.mkv (or use any video).
Run (project Windows environment):
  & "$env:LOCALAPPDATA\\sub-reader\\venv\\Scripts\\python.exe" tools\\replay_compare.py D:\\rec\\name.mkv ^
      --roi 0.05,0.6,0.95,0.9 --variant base --variant early:early_ocr=true ^
      --variant fast:early_ocr=true,stable_frames=2

--variant NAME[:key=value,...] sets fields of the vision section on top of config.yaml (values as in yaml).
The first variant is the reference: for every other one the replies missing from either side are
printed (matched by change time within +-0.3 s and by text). The recognizer and the line detector are
shared by all variants (model settings - det_model, det_side, ocr_engine, ocr_threads - come from the first).
"""

import argparse
import statistics
import sys
import time
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from subreader.text import TextConfig, build_processor  # noqa: E402
from subreader.vision import SubtitleReader, VisionConfig  # noqa: E402
from subreader.vision.detect import TextDetector  # noqa: E402
from subreader.vision.source import VideoFileSource  # noqa: E402

MATCH_SEC = 0.3


@dataclass
class Reply:
    t_changed: float   # change time in the video, s
    settle_ms: float   # change -> settled, video ms
    text: str


@dataclass
class Result:
    name: str
    replies: list[Reply] = field(default_factory=list)
    ocr_runs: int = 0
    frames: int = 0
    wall_sec: float = 0.0


def parse_variant(text: str, base: VisionConfig) -> tuple[str, VisionConfig]:
    """"name:key=value,key=value" -> (name, vision settings on top of base)."""
    name, _, rest = text.partition(":")
    known = {f.name for f in fields(VisionConfig)}
    changes = {}
    for pair in filter(None, rest.split(",")):
        k, sep, v = pair.partition("=")
        if not sep or k.strip() not in known:
            raise SystemExit(f"вариант «{text}»: неизвестная настройка или нет «=» в «{pair}»")
        val = yaml.safe_load(v)
        changes[k.strip()] = tuple(val) if isinstance(val, list) else val
    return name or "base", replace(base, **changes)


def run_variant(name: str, video: str, cfg: VisionConfig, recognizer, detector_engine=None,
                known_names=(), text_cfg: TextConfig | None = None) -> Result:
    reader = SubtitleReader(cfg, recognizer, TextDetector(cfg, detector_engine))
    proc = build_processor(text_cfg or TextConfig(), known_names=list(known_names))
    now = [0.0]
    proc.dedup.clock = lambda: now[0]  # the duplicate window follows video time, not the program clock
    res = Result(name)
    t0 = time.perf_counter()
    for frame, t in VideoFileSource(video, realtime=False):
        now[0] = t
        res.frames += 1
        raw = reader.process(frame, t)
        if raw is None:
            continue
        for u in proc.process(raw.text, t_detected=t):
            res.replies.append(Reply(raw.t_changed, (raw.t_settled - raw.t_changed) * 1000, u.text))
    res.wall_sec = time.perf_counter() - t0
    res.ocr_runs = reader.ocr_runs
    return res


def _key(text: str) -> str:
    return " ".join(text.split()).casefold()


def match_replies(a: list[Reply], b: list[Reply]) -> tuple[list[Reply], list[Reply]]:
    """(only in a, only in b): replies match when the text is the same and the change times differ by at most MATCH_SEC."""
    left = list(b)
    only_a = []
    for r in a:
        for i, o in enumerate(left):
            if _key(o.text) == _key(r.text) and abs(o.t_changed - r.t_changed) <= MATCH_SEC:
                del left[i]
                break
        else:
            only_a.append(r)
    return only_a, left


def p90(values: list[float]) -> float:
    s = sorted(values)
    return s[max(0, -(-9 * len(s) // 10) - 1)]


def report(results: list[Result]) -> list[str]:
    out = []
    for r in results:
        s = [x.settle_ms for x in r.replies]
        stat = f"смена→устоялось медиана {statistics.median(s):.0f} мс, p90 {p90(s):.0f} мс" if s else "реплик нет"
        ms_frame = r.wall_sec / r.frames * 1000 if r.frames else 0.0
        out.append(f"[{r.name}] реплик {len(r.replies)}, {stat}, запусков OCR {r.ocr_runs}, "
                   f"кадров {r.frames}, {ms_frame:.1f} мс на кадр")
    base = results[0]
    for r in results[1:]:
        only_base, only_r = match_replies(base.replies, r.replies)
        if not only_base and not only_r:
            out.append(f"[{r.name}] реплики те же, что в [{base.name}]")
            continue
        out.append(f"[{r.name}] расхождения с [{base.name}]:")
        out += [f"    только в {base.name}: {x.t_changed:7.2f} с  {x.text!r}" for x in only_base]
        out += [f"    только в {r.name}: {x.t_changed:7.2f} с  {x.text!r}" for x in only_r]
    return out


def main(argv=None) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--roi", help="x0,y0,x1,y1 as fractions of the frame")
    ap.add_argument("--variant", action="append", default=[], metavar="ИМЯ[:ключ=значение,...]")
    a = ap.parse_args(argv)
    base = VisionConfig.from_yaml(a.config)
    base.roi = tuple(float(x) for x in a.roi.split(",")) if a.roi else None
    variants = [parse_variant(v, base) for v in (a.variant or ["base"])]
    from subreader.speech import SpeechConfig
    from subreader.vision.ocr import make_engine, make_recognizer

    print("Загрузка OCR...", flush=True)
    engine = make_engine(variants[0][1])
    recognizer = make_recognizer(variants[0][1], engine)
    names = list(SpeechConfig.from_yaml(a.config).speakers)
    text_cfg = TextConfig.from_yaml(a.config)
    results = []
    for name, cfg in variants:
        print(f"Вариант {name}...", flush=True)
        results.append(run_variant(name, a.video, cfg, recognizer, engine, names, text_cfg))
    print()
    print("\n".join(report(results)))


if __name__ == "__main__":
    main()

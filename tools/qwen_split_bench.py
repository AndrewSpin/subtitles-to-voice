"""Measurement: a long Qwen phrase whole or in two halves (cut at the punctuation mark nearer the middle).

For each variant: first sound, synthesis time, synthesis/audio ratio (audio after the x1.2 tempo)
in the first and second half of the stream, and the audio headroom with which the player must start so that there are no
gaps. The halves are requested in turn (the second when the first has arrived), the silence at the start
of each is trimmed, as in the program. Run from PowerShell in the project root (the server starts by itself):
    & "$env:LOCALAPPDATA\\sub-reader\\venv\\Scripts\\python.exe" tools\\qwen_split_bench.py [--repeat 2]
Recordings: %LOCALAPPDATA%\\sub-reader\\ttsalt\\samples\\split\\{whole,split}_<number>.wav
"""
import argparse
import os
import re
import statistics
import sys
import time
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from subreader.speech import SpeechConfig  # noqa: E402
from subreader.speech.qwen import QWEN_RATE, QwenTts  # noqa: E402
from subreader.speech.tempo import LeadTrimmer, TempoStream  # noqa: E402

TEMPO = 1.2
OUT = Path(os.environ.get("LOCALAPPDATA", ".")) / "sub-reader" / "ttsalt" / "samples" / "split"
PHRASES = [  # the longest utterances from the logs of 17.12.2026
    ("m_tovarisch_s", "Если они смогут на ней заработать, им будет насрать, откуда она взялась. Просто успокоим их, и все."),
    ("m_tovarisch_s", "Если хочешь закупиться, пока мы тут, на Саут-Каннингем-драйв есть оружейный магазин. «Вудхетч»."),
    ("f_lucia", "Если хочешь разориться на черную икру и прочую херню с золотой посыпкой, то пожалуйста."),
    ("m_tovarisch_s", "В Капри? И какой декор, например? Большую люстру рядом с пилоном? Персидский ковер?"),
    ("f_lucia", "Скоро узнаем. А в случае чего... Ну, мы будем далеко от Вайс-Сити. Нас не найдут."),
    ("m_tovarisch_s", "Просто... Наша украдена чуть позже. Наплетем им что-нибудь, они и слопают."),
    ("m_tovarisch_s", "Серьезно? А я-то думал, купим дом у воды, чтобы яхту рядом швартовать."),
    ("f_lucia", "Чтобы было больше похоже на дом и меньше на... ну, ты понял. Да уж..."),
]


def split_half(text: str) -> tuple[str, str]:
    """Cut at a sentence end nearer the middle, otherwise at a comma/dash, otherwise at a space."""
    mid, n = len(text) / 2, len(text)
    for pattern in (r"[.!?…]+[»\"]?\s", r"[,;:—–]\s", r"\s"):
        cands = [m.end() for m in re.finditer(pattern, text) if 0.25 * n <= m.end() <= 0.75 * n]
        if cands:
            cut = min(cands, key=lambda p: abs(p - mid))
            return text[:cut].strip(), text[cut:].strip()
    return text, ""


def fetch(tts: QwenTts, text: str, voice: str):
    """A request; -> (send time, [(arrival time, samples)], int16 audio) after trimming the silence at the start."""
    lead = LeadTrimmer(QWEN_RATE, 0.03, 0.6)
    t0, arrivals, parts = time.perf_counter(), [], []
    for c in tts._stream(text, voice, timeout=60):
        c = lead.feed(c)
        if len(c):
            arrivals.append((time.perf_counter(), len(c)))
            parts.append(c)
    rest = lead.flush()
    if len(rest):
        arrivals.append((time.perf_counter(), len(rest)))
        parts.append(rest)
    return t0, arrivals, np.concatenate(parts) if parts else np.zeros(0, np.int16)


def analyse(t0: float, arrivals: list[tuple[float, int]]) -> dict:
    """Headroom for the player, first sound, synthesis/audio in the first and second half of the stream."""
    t_first = arrivals[0][0]
    played, need = 0.0, 0.0
    total = sum(n for _, n in arrivals) / QWEN_RATE / TEMPO
    half_t = None
    for t, n in arrivals:
        need = max(need, (t - t_first) - played)
        played += n / QWEN_RATE / TEMPO
        if half_t is None and played >= total / 2:
            half_t = (t, played)
    t_end = arrivals[-1][0]
    r1 = (half_t[0] - t0) / half_t[1]
    r2 = (t_end - half_t[0]) / max(1e-6, total - half_t[1])
    return {"first": t_first - t0, "need": need, "synth": t_end - t0, "audio": total, "r1": r1, "r2": r2}


def save(path: Path, audio: np.ndarray) -> None:
    ts = TempoStream(QWEN_RATE, QWEN_RATE, TEMPO)
    out = np.concatenate([ts.feed(audio), ts.flush()])
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(QWEN_RATE)
        w.writeframes((np.clip(out, -1, 1) * 32767).astype("<i2").tobytes())


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--modes", default="whole,split",
                    help="через запятую: whole, split, xwhole, xsplit (x — пакет <голос>_x.gguf, tools/xvec_packs.py)")
    a = ap.parse_args()
    modes = a.modes.split(",")
    cfg = SpeechConfig.from_yaml(Path(__file__).resolve().parents[1] / "config.yaml")
    tts = QwenTts(cfg.qwen, sample_rate=QWEN_RATE, log=lambda m: print(m, flush=True))
    tts.warm_voices = sorted({f"{v}_p" for v, _ in PHRASES} | ({f"{v}_x" for v, _ in PHRASES} if any(
        m.startswith("x") for m in modes) else set()))
    tts.start_async()
    if not tts.wait_ready(cfg.qwen.startup_timeout_sec):
        sys.exit("Qwen не готов")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = {m: [] for m in modes}
    for i, (voice, text) in enumerate(PHRASES, 1):
        p1, p2 = split_half(text)
        print(f"\n#{i} {voice} ({len(text)} симв.): {p1} | {p2}", flush=True)
        for rep in range(a.repeat):
            order = modes if rep % 2 == 0 else modes[::-1]
            for kind in order:
                v = f"{voice}_x" if kind.startswith("x") else f"{voice}_p"  # the pack explicitly: the program takes _x
                if kind.endswith("whole"):
                    t0, arr, audio = fetch(tts, text, v)
                else:
                    t0, arr1, a1 = fetch(tts, p1, v)
                    _, arr2, a2 = fetch(tts, p2, v)
                    arr, audio = arr1 + arr2, np.concatenate([a1, a2])
                r = analyse(t0, arr)
                rows[kind].append(r)
                print(f"  {kind:6}  1-й звук {r['first'] * 1000:4.0f} мс  синтез {r['synth']:5.2f} с  "
                      f"звук {r['audio']:5.2f} с  синтез/звук {r['r1']:.2f} → {r['r2']:.2f}  "
                      f"нужен запас {r['need'] * 1000:4.0f} мс", flush=True)
                if rep == 0:
                    save(OUT / f"{kind}_{i}.wav", audio)
    print("\nМедианы:")
    for kind, rs in rows.items():
        med = {k: statistics.median(r[k] for r in rs) for k in rs[0]}
        print(f"  {kind:6}  1-й звук {med['first'] * 1000:4.0f} мс  синтез {med['synth']:5.2f} с  звук {med['audio']:5.2f} с  "
              f"синтез/звук {med['r1']:.2f} → {med['r2']:.2f}  запас {med['need'] * 1000:4.0f} мс "
              f"(макс {max(r['need'] for r in rs) * 1000:.0f})")
    print(f"Записи: {OUT}")


if __name__ == "__main__":
    main()

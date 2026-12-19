"""PoC: Qwen3-TTS measurement via CrispASR (C++/ggml, CUDA) in server mode.

1. Start the server (Windows, the model loads once):
       crispasr.exe --backend qwen3-tts-customvoice -m auto -l ru --speaker-identity synthetic --server --port 8091
   (crispasr is in %LOCALAPPDATA%\\sub-reader\\crispasr\\crispasr-windows-x86_64-cuda126\\)
2. Measurement (any Python 3, standard library only):
       python tools\\crisp_bench.py [--speakers aiden serena] [--port 8091]

Prints the phrase synthesis time (request -> whole wav), audio length, RTF; the wav files go to tools/out_bench/crisp_<voice>/.
"""

import argparse
import io
import json
import statistics
import time
import urllib.request
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "tools" / "out_bench"

PHRASES = [
    "Стой! Дальше не ходи.",
    "Ты правда думаешь, что я тебе поверю?",
    "Мы потеряли связь с отрядом около часа назад.",
    "Местная жительница сказала, что видела их у старой мельницы.",
    "Если мы не успеем до рассвета, всё было зря.",
    "Хорошо. Встретимся у ворот через десять минут.",
    "Я не знаю, кто это сделал, но я обязательно выясню.",
    "Тише! Кажется, там кто-то есть.",
]


def synth(port: int, text: str, speaker: str | None) -> tuple[bytes, float]:
    body = {"model": "qwen3-tts", "input": text, "response_format": "wav", "language": "ru"}
    if speaker:
        body["voice"] = speaker  # CustomVoice: name of a built-in voice
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/audio/speech",
                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as r:
        data = r.read()
    return data, time.perf_counter() - t0


def duration(wav_bytes: bytes) -> float:
    with wave.open(io.BytesIO(wav_bytes)) as w:
        return w.getnframes() / w.getframerate()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8091)
    p.add_argument("--speakers", nargs="+", default=["aiden", "serena"])
    args = p.parse_args()

    for spk in args.speakers:
        synth(args.port, "Прогрев модели.", spk)
        out = OUT / f"crisp_{spk}"
        out.mkdir(parents=True, exist_ok=True)
        rows = []
        for i, text in enumerate(PHRASES):
            data, t = synth(args.port, text, spk)
            (out / f"{i:02d}.wav").write_bytes(data)
            rows.append((t, duration(data), text))
        print(f"\n== crisp {spk}")
        print(f"{'синтез, с':>9} {'звук, с':>8} {'RTF':>5}  фраза")
        for t, d, text in rows:
            print(f"{t:9.2f} {d:8.2f} {t / d:5.2f}  {text}")
        ts = [r[0] for r in rows]
        print(f"медиана {statistics.median(ts):.2f} с, макс {max(ts):.2f} с; "
              f"средний RTF {statistics.mean(r[0] / r[1] for r in rows):.2f}")


if __name__ == "__main__":
    main()

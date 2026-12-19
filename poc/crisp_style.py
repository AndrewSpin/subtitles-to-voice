"""PoC: можно ли через CrispASR сделать Qwen3-TTS спокойнее (instructions) и быстрее (speed).

Сервер должен быть запущен (см. poc/run_crisp.bat). Запуск (любой Python 3, только stdlib):
    python poc\\crisp_style.py [--port 8091]

Для каждой фразы и голоса пишет wav-файлы в poc/out_bench/crisp_style/:
    <голос>_<N>_base.wav       — как есть
    <голос>_<N>_calm_ru.wav    — instructions по-русски
    <голос>_<N>_calm_en.wav    — instructions по-английски
    <голос>_<N>_speed.wav      — поле speed=1.25 (если сервер его учитывает, звук станет короче)
и печатает время синтеза и длину звука.
"""

import argparse
import io
import json
import time
import urllib.request
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "poc" / "out_bench" / "crisp_style"

PHRASES = [
    "Ты правда думаешь, что я тебе поверю?",
    "Если мы не успеем до рассвета, всё было зря.",
    "Тише! Кажется, там кто-то есть.",
    "Хорошо. Встретимся у ворот через десять минут.",
]

VARIANTS = {
    "base": {},
    "calm_ru": {"instructions": "Говори спокойно и ровно, нейтральным тоном, без эмоций."},
    "calm_en": {"instructions": "Speak calmly in a flat, neutral, even tone, without emotion."},
    "speed": {"speed": 1.25},
    # разговорно, не как аудиокнига (calm_en понравился больше всего, 14.12.2026)
    "talk1": {"instructions": "Speak casually and naturally, like a person in an everyday conversation, "
                              "not like an audiobook narrator. Calm, understated, not theatrical."},
    "talk2": {"instructions": "Conversational tone, as if talking to a friend in the same room. "
                              "Relaxed, plain delivery, no dramatic emphasis, no narration style."},
    "talk3": {"instructions": "A character speaking in a movie dialogue: natural, low-key, "
                              "matter-of-fact, slightly quiet. Avoid expressive storytelling intonation."},
}


def synth(port: int, body: dict) -> tuple[bytes, float]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/audio/speech",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as r:
        data = r.read()
    return data, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--speakers", nargs="+", default=["aiden", "serena"])
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for spk in a.speakers:
        for i, text in enumerate(PHRASES, 1):
            for name in a.variants:
                extra = VARIANTS[name]
                body = {"model": "qwen3-tts", "input": text, "voice": spk,
                        "response_format": "wav", "language": "ru", **extra}
                try:
                    data, dt = synth(a.port, body)
                except urllib.error.HTTPError as e:
                    print(f"{spk} {i} {name:8s} HTTP {e.code}: {e.read()[:200]!r}")
                    continue
                with wave.open(io.BytesIO(data)) as w:
                    dur = w.getnframes() / w.getframerate()
                (out / f"{spk}_{i}_{name}.wav").write_bytes(data)
                print(f"{spk} {i} {name:8s} синтез {dt:5.2f} с  звук {dur:5.2f} с")


if __name__ == "__main__":
    main()

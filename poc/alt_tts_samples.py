"""Образцы edge-tts и Piper на репликах из игры: послушать и сравнить с Qwen/Silero.

Запуск (Windows, отдельное окружение):
    %LOCALAPPDATA%\\sub-reader\\ttsalt\\Scripts\\python.exe poc\\alt_tts_samples.py
Файлы: %LOCALAPPDATA%\\sub-reader\\ttsalt\\samples\\<движок>_<голос>_<номер>.(mp3|wav)
Темп ×1,2, как у основной озвучки.
"""
import asyncio
import os
import time
import wave
from pathlib import Path

ROOT = Path(os.environ["LOCALAPPDATA"]) / "sub-reader" / "ttsalt"
OUT = ROOT / "samples"
TEMPO = 1.2

PHRASES = [
    "Купим что-нибудь для квартиры?",
    "Что?",
    "Чтобы было больше похоже на дом и меньше на... ну, ты понял. Да уж...",
    "В Капри? И какой декор, например? Большую люстру рядом с пилоном? Персидский ковер?",
    "Хотя, Буби понравится.",
    "Хах, да. Пожалуй, не стоит...",
]

EDGE_VOICES = ["ru-RU-DmitryNeural", "ru-RU-SvetlanaNeural"]
PIPER_VOICES = ["ru_RU-denis-medium", "ru_RU-dmitri-medium", "ru_RU-ruslan-medium", "ru_RU-irina-medium"]


async def edge_one(voice: str, text: str, path: Path) -> tuple[float, float]:
    import edge_tts

    rate = f"+{round((TEMPO - 1) * 100)}%"
    t0 = time.perf_counter()
    first = None
    with path.open("wb") as f:
        async for chunk in edge_tts.Communicate(text, voice, rate=rate).stream():
            if chunk["type"] == "audio":
                if first is None:
                    first = time.perf_counter() - t0
                f.write(chunk["data"])
    return first or 0.0, time.perf_counter() - t0


def run_edge() -> None:
    for v in EDGE_VOICES:
        short = v.split("-")[2].replace("Neural", "").lower()
        for i, text in enumerate(PHRASES, 1):
            p = OUT / f"edge_{short}_{i}.mp3"
            try:
                first, total = asyncio.run(edge_one(v, text, p))
                print(f"edge  {short:9} #{i}  1-й звук {first * 1000:5.0f} мс  всё {total * 1000:5.0f} мс  ({len(text)} симв.)")
            except Exception as e:  # сеть, блокировка
                print(f"edge  {short:9} #{i}  ОШИБКА: {e!r}")


def run_piper() -> None:
    from piper import PiperVoice, SynthesisConfig

    cfg = SynthesisConfig(length_scale=1 / TEMPO)
    for name in PIPER_VOICES:
        t = time.perf_counter()
        voice = PiperVoice.load(str(ROOT / "piper_voices" / f"{name}.onnx"))
        print(f"piper {name}: загрузка {(time.perf_counter() - t) * 1000:.0f} мс")
        short = name.split("-")[1]
        voice.synthesize_wav("Прогрев.", wave.open(str(OUT / "_warm.wav"), "wb"), syn_config=cfg)
        for i, text in enumerate(PHRASES, 1):
            p = OUT / f"piper_{short}_{i}.wav"
            t0 = time.perf_counter()
            with wave.open(str(p), "wb") as w:
                voice.synthesize_wav(text, w, syn_config=cfg)
            took = time.perf_counter() - t0
            with wave.open(str(p), "rb") as w:
                dur = w.getnframes() / w.getframerate()
            print(f"piper {short:9} #{i}  синтез {took * 1000:5.0f} мс  звук {dur:4.2f} с  ({len(text)} симв.)")
    (OUT / "_warm.wav").unlink(missing_ok=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "phrases.txt").write_text("\n".join(f"{i}. {t}" for i, t in enumerate(PHRASES, 1)), encoding="utf-8")
    run_edge()
    run_piper()
    print(f"\nГотово: {OUT}")

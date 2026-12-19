"""PoC: интерактивная озвучка русского текста через Silero TTS.

Запуск (Windows):
    %LOCALAPPDATA%\\sub-reader\\venv\\Scripts\\python.exe poc\\tts_play.py

Ввод:
    Привет, как дела?          -> текущим голосом
    xenia: Привет!             -> голосом xenia (можно и по-русски: Ксения: ...)
    все: Привет!               -> по очереди всеми голосами
    /voice aidar               -> сменить текущий голос
    /rate fast                 -> темп: x-slow | slow | medium | fast | x-fast
    /sr 24000                  -> частота: 8000 | 24000 | 48000
    /device cuda               -> синтез на GPU (нужна CUDA-сборка torch), /device cpu
    /voices                    -> список голосов
    /save                      -> сохранить последнюю фразу в wav
    q                          -> выход
"""

import os
import sys
import time
import wave
from html import escape

import numpy as np
import sounddevice as sd
import torch

MODEL_ID = "v5_6_ru"
MODEL_URL = f"https://models.silero.ai/models/tts/ru/{MODEL_ID}.pt"
CACHE_DIR = os.path.join(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), "sub-reader", "models")

VOICES = {  # голос -> пол
    "aidar": "м", "eugene": "м",
    "baya": "ж", "kseniya": "ж", "xenia": "ж",
}
ALIASES = {
    "айдар": "aidar", "евгений": "eugene", "женя": "eugene",
    "бая": "baya", "ксения": "kseniya", "ксеня": "xenia", "сеня": "xenia",
}
RATES = ["x-slow", "slow", "medium", "fast", "x-fast"]


def load_model(device: str):
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, f"{MODEL_ID}.pt")
    if not os.path.isfile(path):
        print(f"Скачиваю модель {MODEL_ID} -> {path}")
        torch.hub.download_url_to_file(MODEL_URL, path)
    model = torch.package.PackageImporter(path).load_pickle("tts_models", "model")
    model.to(torch.device(device))
    return model


def synth(model, text: str, voice: str, sr: int, rate: str) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    if rate == "medium":
        audio = model.apply_tts(text=text, speaker=voice, sample_rate=sr)
    else:
        ssml = f'<speak><prosody rate="{rate}">{escape(text)}</prosody></speak>'
        audio = model.apply_tts(ssml_text=ssml, speaker=voice, sample_rate=sr)
    dt = time.perf_counter() - t0
    return audio.cpu().numpy().astype(np.float32), dt


def resolve_voice(name: str) -> str | None:
    n = name.strip().lower()
    if n in VOICES:
        return n
    return ALIASES.get(n)


def save_wav(audio: np.ndarray, sr: int) -> str:
    path = os.path.abspath(time.strftime("tts_%Y%m%d_%H%M%S.wav"))
    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return path


def main():
    torch.set_num_threads(4)
    device, voice, rate, sr = "cpu", "xenia", "medium", 48000
    print(f"torch {torch.__version__}, загрузка модели...")
    model = load_model(device)
    synth(model, "Прогрев модели.", voice, sr, rate)  # первый вызов всегда медленный
    print("Готово. Введите текст (q — выход, /voices — голоса).")
    last = None

    while True:
        try:
            line = input(f"[{voice}|{rate}|{sr}|{device}]> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        if line.lower() in ("q", "quit", "exit", "й"):
            break

        if line.startswith("/"):
            cmd, _, arg = line[1:].partition(" ")
            arg = arg.strip()
            if cmd == "voices":
                for v, g in VOICES.items():
                    print(f"  {v} ({g})")
            elif cmd == "voice" and resolve_voice(arg):
                voice = resolve_voice(arg)
            elif cmd == "rate" and arg in RATES:
                rate = arg
            elif cmd == "sr" and arg in ("8000", "24000", "48000"):
                sr = int(arg)
            elif cmd == "device" and arg in ("cpu", "cuda"):
                if arg == "cuda" and not torch.cuda.is_available():
                    print("CUDA недоступна в этой сборке torch")
                else:
                    device = arg
                    model.to(torch.device(device))
                    synth(model, "Прогрев.", voice, sr, rate)
            elif cmd == "save" and last is not None:
                print("Сохранено:", save_wav(*last))
            else:
                print("Неизвестная команда или аргумент")
            continue

        # "голос: текст" / "все: текст"
        targets, text = [voice], line
        head, sep, tail = line.partition(":")
        if sep and tail.strip():
            if head.strip().lower() in ("все", "all"):
                targets, text = list(VOICES), tail.strip()
            elif resolve_voice(head):
                targets, text = [resolve_voice(head)], tail.strip()

        for v in targets:
            try:
                audio, dt = synth(model, text, v, sr, rate)
            except Exception as e:  # модель падает на некоторых символах/пустом тексте
                print(f"  ошибка синтеза: {e}")
                break
            dur = len(audio) / sr
            print(f"  {v}: синтез {dt*1000:.0f} мс, аудио {dur:.2f} с, RTF {dt/dur:.2f}")
            sd.play(audio, sr)
            sd.wait()
            last = (audio, sr)


if __name__ == "__main__":
    sys.exit(main())

"""PoC: интерактивная озвучка через Qwen3-TTS в CrispASR (сервер на видеокарте).

Запуск: poc\\run_crisp.bat — поднимет сервер CrispASR (если ещё не запущен) и этот скрипт.

Ввод:
    Привет, как дела?          -> текущим голосом
    serena: Привет!            -> указанным голосом
    все: Привет!               -> по очереди всеми голосами
    /voice ryan                -> сменить текущий голос
    /voices                    -> список голосов
    q                          -> выход

Звук играет потоком: первые куски — пока синтезируются следующие.
Печатает время до первого звука и полное время синтеза.
"""

import json
import sys
import time
import urllib.error
import urllib.request

import numpy as np
import sounddevice as sd

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8091
URL = f"http://127.0.0.1:{PORT}/v1/audio/speech"
SR = 24000
VOICES = ["aiden", "dylan", "eric", "ono_anna", "ryan", "serena", "sohee", "uncle_fu", "vivian"]


def wait_server(timeout=300):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=2)
            return True
        except Exception:  # noqa: BLE001 — сервер ещё грузится
            time.sleep(1)
    return False


def say(text: str, voice: str):
    body = {"input": text, "voice": voice, "stream": True, "response_format": "pcm", "language": "ru"}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first = None
    n = 0
    rest = b""
    with sd.RawOutputStream(samplerate=SR, channels=1, dtype="int16") as out, \
            urllib.request.urlopen(req, timeout=300) as r:
        while True:
            b = r.read1(8192)
            if not b:
                break
            if first is None:
                first = time.perf_counter() - t0
            b = rest + b
            cut = len(b) - len(b) % 2
            rest = b[cut:]
            out.write(np.frombuffer(b[:cut], dtype="<i2"))
            n += cut
        total = time.perf_counter() - t0
        print(f"  [{voice}] первый звук {first:.2f} с, синтез {total:.2f} с, звук {n / 2 / SR:.2f} с")


def main():
    print(f"Жду сервер CrispASR на порту {PORT} (первый запуск грузит модель ~1 мин)...")
    if not wait_server():
        print("Сервер не отвечает. Запустите poc\\run_crisp.bat")
        return
    voice = "aiden"
    print(__doc__.split("Ввод:")[1].split("Звук")[0])
    while True:
        try:
            line = input(f"[{voice}]> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        if line.lower() in ("q", "quit", "exit", "й"):
            break
        if line == "/voices":
            print(", ".join(VOICES))
            continue
        if line.startswith("/voice"):
            v = line[len("/voice"):].strip().lower()
            if v in VOICES:
                voice = v
            else:
                print("Нет такого голоса. /voices — список")
            continue
        targets, text = [voice], line
        if ":" in line:
            head, rest = line.split(":", 1)
            h = head.strip().lower()
            if h == "все":
                targets, text = VOICES, rest.strip()
            elif h in VOICES:
                targets, text = [h], rest.strip()
        for v in targets:
            try:
                say(text, v)
            except urllib.error.URLError as e:
                print(f"  ошибка: {e}")


if __name__ == "__main__":
    main()

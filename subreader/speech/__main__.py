"""Manual check of the speech module.

    python -m subreader.speech [config.yaml]

Input: "Name: text" or just "text". An empty line or q - exit.
Several utterances in a row separated by " | ": "Ivan: Stop! | Maria: Don't shoot!" -
this shows how the queue and speed-up work.
"""

import sys
import time

from . import SpeechConfig, Utterance, build_engine

_t_detected: dict[int, float] = {}


def _print_event(e):
    if e.kind == "audio_start":
        lag = (e.t - _t_detected[e.seq]) * 1000 if e.seq in _t_detected else 0
        print(f"  #{e.seq} звук пошёл через {lag:.0f} мс [{', '.join(filter(None, (e.info, e.voice, e.rate)))}]", flush=True)
    elif e.kind in ("skipped", "dropped", "error"):
        print(f"  #{e.seq} {e.kind}: {e.info}", flush=True)


def main():
    config = SpeechConfig.from_yaml(sys.argv[1] if len(sys.argv) > 1 else "config.yaml")
    print("Загрузка Silero..." + (" Qwen поднимается в фоне, пока он не готов — звучит Silero."
                                   if config.engine == "qwen" else ""))
    engine = build_engine(config, on_event=_print_event)
    print("Готово. Ввод: «Имя: текст», несколько реплик через « | », q — выход.")
    seq = 0
    try:
        while True:
            line = input("> ").strip()
            if not line or line.lower() in ("q", "й"):
                break
            for part in line.split("|"):
                name, sep, text = part.partition(":")
                speaker, text = (name.strip(), text.strip()) if sep else (None, part.strip())
                seq += 1
                _t_detected[seq] = time.perf_counter()
                engine.say(Utterance(seq=seq, text=text, speaker=speaker, t_detected=_t_detected[seq]))
            time.sleep(0.05)
    except (EOFError, KeyboardInterrupt):
        pass
    finally:
        engine.stop()
        engine.player.stop()


if __name__ == "__main__":
    main()

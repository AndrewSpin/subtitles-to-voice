"""Manual check of the text -> speech chain.

    python -m subreader.text [config.yaml]

Input: raw subtitle text; " / " inside - a subtitle line break,
for example "- Иван: Кто там? / - Мария: Это я.". An empty line or q - exit.
"""

import sys
import time

from subreader.speech import SpeechConfig, build_engine

from . import TextConfig, build_processor

_t_detected: dict[int, float] = {}


def _print_event(e):
    if e.kind == "audio_start":
        lag = (e.t - _t_detected[e.seq]) * 1000 if e.seq in _t_detected else 0
        print(f"  #{e.seq} звук пошёл через {lag:.0f} мс [{e.voice}, {e.rate}]", flush=True)
    elif e.kind in ("skipped", "dropped", "error"):
        print(f"  #{e.seq} {e.kind}: {e.info}", flush=True)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    speech_config = SpeechConfig.from_yaml(path)
    processor = build_processor(TextConfig.from_yaml(path), known_names=list(speech_config.speakers))
    print("Загрузка Silero...")
    engine = build_engine(speech_config, on_event=_print_event)
    print("Готово. Ввод: текст субтитра, « / » — перенос строки, q — выход.")
    try:
        while True:
            line = input("> ").strip()
            if not line or line.lower() in ("q", "й"):
                break
            t = time.perf_counter()
            utterances = processor.process(line.replace(" / ", "\n"), t_detected=t)
            if not utterances:
                print("  повтор — пропущено", flush=True)
            for u in utterances:
                _t_detected[u.seq] = t
                print(f"  #{u.seq} {u.speaker or '—'}: {u.text}", flush=True)
                engine.say(u)
            time.sleep(0.05)
    except (EOFError, KeyboardInterrupt):
        pass
    finally:
        engine.stop()
        engine.player.stop()


if __name__ == "__main__":
    main()

"""Speech latency measurement without video and OCR: the dialog is fed straight into the speech module.

    python -m subreader.speech.bench [--config config.yaml] [--port 8091] [--no-audio-wait]
                                     [--file dialog.txt] [--repeat N]

An utterance is fed when the previous one has finished playing (+ the --gap pause) - there is no queue, only the
synthesis latency is visible. For each utterance: the voice, latency to sound and the stages (before the request,
server to first byte, tempo processing, player). At the end - a summary by voice and by voice change.
The default dialog is the utterances from the test video (Jason, Lucia, Workers).
"""

import argparse
import statistics
import sys
import threading
import time
from collections import defaultdict

from . import SpeechConfig, Utterance, build_engine

DIALOG = """\
Лусия: Давай. Жди, я сейчас приеду.
Работники: Погоди... Что такое?
Джейсон: Окей, извини. Продолжай.
Работники: На хер иди...
Джейсон: Доброе утро.
Работники: Ты хочешь нам что-то продать?
Джейсон: Успокоишь подружку?
Лусия: Не хочешь ни на шаг меня отпускать.
Джейсон: Ха. Ну да, может быть.
Лусия: Думаешь, тут есть хоть один честный коп?
Джейсон: Ну, мы видели, что тут делают с честными. Думаю, они всех убрали.
Лусия: Я видела, как копы ждали в тачке у банкомата, пока парень снимет для них бабки.
Лусия: Даже не прятались. Видели, что я на них смотрю. Им насрать.
Джейсон: Не слишком долго пялилась? У них в отделе наверняка есть твоя фотка.
Лусия: Да, я знаю, я просто ушла.
"""


def parse(text: str) -> list[tuple[str | None, str]]:
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, sep, rest = line.partition(":")
        out.append((name.strip(), rest.strip()) if sep else (None, line))
    return out


def main(argv: list[str] | None = None) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--port", type=int, help="порт сервера CrispASR (по умолчанию из config.yaml)")
    ap.add_argument("--file", help="диалог: строки «Имя: текст»")
    ap.add_argument("--repeat", type=int, default=1, help="прогнать диалог столько раз")
    ap.add_argument("--gap", type=float, default=0.3, help="пауза после конца реплики, с")
    a = ap.parse_args(argv)

    cfg = SpeechConfig.from_yaml(a.config)
    if a.port:
        cfg.qwen.port = a.port
    lines = parse(open(a.file, encoding="utf-8").read() if a.file else DIALOG) * a.repeat

    ev = defaultdict(dict)        # seq -> {kind: t}
    info: dict[int, tuple] = {}   # seq -> (engine, voice)
    timing: dict[int, dict] = {}  # seq -> Qwen measurement
    done = threading.Event()
    engine = None

    def on_event(e):
        ev[e.seq].setdefault(e.kind, e.t)
        if e.kind == "synth_done":
            qwen = engine.router.qwen
            if e.info == "qwen" and qwen is not None:
                timing[e.seq] = dict(qwen.tts.timing)
        if e.kind == "audio_start":
            info[e.seq] = (e.info, e.voice)
        if e.kind in ("audio_end", "error", "skipped", "dropped"):
            done.set()

    engine = build_engine(cfg, on_event=on_event, log=lambda m: print(m, flush=True))
    if cfg.engine == "qwen":
        print("Жду Qwen...", flush=True)
        if not engine.router.qwen.tts.wait_ready(cfg.qwen.startup_timeout_sec):
            print("Qwen не готов", flush=True)
    rows = []
    prev_voice = None
    try:
        for seq, (speaker, text) in enumerate(lines, 1):
            done.clear()
            t0 = time.perf_counter()
            engine.say(Utterance(seq=seq, text=text, speaker=speaker, t_detected=t0))
            done.wait(60)
            e, q = ev[seq], timing.get(seq, {})
            eng, voice = info.get(seq, ("?", "?"))
            lag = (e["audio_start"] - t0) * 1000 if "audio_start" in e else float("nan")
            parts = []
            if "request" in q and "first_byte" in q:
                parts.append(f"сервер {(q['first_byte'] - q['request']) * 1000:4.0f}")
            if "first_out" in q and "first_byte" in q:
                parts.append(f"темп {(q['first_out'] - q['first_byte']) * 1000:3.0f}")
            if "lead_cut" in q:
                parts.append(f"срезано {q['lead_cut'] * 1000:3.0f}")
            if "synth_done" in e and "audio_start" in e:
                parts.append(f"плеер {(e['audio_start'] - e['synth_done']) * 1000:3.0f}")
            switch = eng == "qwen" and prev_voice is not None and voice != prev_voice
            print(f"#{seq:2d} {eng:6s} {voice:16s} {lag:6.0f} мс  {'смена ' if switch else '       '}"
                  f"[{', '.join(parts)}]  {speaker}: {text[:40]}", flush=True)
            rows.append((eng, voice, lag, switch, q))
            if eng == "qwen":
                prev_voice = voice
            time.sleep(a.gap)
    except KeyboardInterrupt:
        pass
    finally:
        engine.stop()
        engine.player.stop()

    print("\nСводка (мс до звука, медиана / макс):")
    groups = defaultdict(list)
    for eng, voice, lag, switch, _ in rows:
        groups[voice].append(lag)
        if eng == "qwen":
            groups["Qwen: смена голоса" if switch else "Qwen: тот же голос"].append(lag)
    for k, v in groups.items():
        print(f"  {k:22s} {len(v):2d} реплик  {statistics.median(v):6.0f} / {max(v):6.0f}")


if __name__ == "__main__":
    main()

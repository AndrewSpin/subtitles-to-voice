"""Utterance latency accounting: from subtitle change to sound, by stage, and a per-run summary.

The console line format is parsed by the logs (data/logs, docs/live-runs.md) - do not change it.
"""

import math
import statistics
from collections.abc import Callable

# summary stages: key -> name in the console
STAGES = {
    "text": "смена -> текст",
    "queue": "очередь",
    "server": "сервер до 1-го байта",
    "player": "плеер",
    "total": "от смены до звука",
}


def percentile(values: list[float], q: float) -> float:
    """Percentile q (0..1) by nearest rank."""
    s = sorted(values)
    return s[max(0, math.ceil(q * len(s)) - 1)]


class LatencyTracker:
    """Speech events (on_event) + the moment of subtitle change (expect) -> latency lines.

    engine_getter - the speech engine (needed for Qwen timings and player gaps); the engine itself
    is created after the tracker, so it is fetched lazily."""

    def __init__(self, engine_getter: Callable[[], object] = lambda: None, log: Callable[[str], None] | None = None):
        self._engine = engine_getter
        self._log = log or (lambda m: print(m, flush=True))
        self.t_audio: dict[int, float] = {}
        self.t_synth: dict[int, float] = {}
        self.t_began: dict[int, float] = {}  # the utterance left the speech queue
        self.qwen_timing: dict[int, dict] = {}
        self.pending: list[tuple[int, float]] = []  # (seq, moment of the change) - waiting for sound
        self._text_ms: dict[int, float] = {}
        self.stats: dict[str, list[float]] = {k: [] for k in STAGES}

    def expect(self, seq: int, t_change: float, text_ms: float | None = None) -> None:
        """The utterance was handed to speech; t_change - the moment of the subtitle change (perf_counter),
        text_ms - how much time passed from the change to the finished text."""
        self.pending.append((seq, t_change))
        if text_ms is not None:
            self._text_ms[seq] = text_ms

    def on_event(self, e) -> None:
        engine = self._engine()
        if e.kind == "synth_start":
            self.t_began[e.seq] = e.t
        elif e.kind == "synth_done":
            self.t_synth[e.seq] = e.t
            qwen = getattr(getattr(engine, "router", None), "qwen", None)
            if e.info == "qwen" and qwen is not None:
                self.qwen_timing[e.seq] = dict(qwen.tts.timing)
        elif e.kind == "audio_start":
            self.t_audio[e.seq] = e.t
            self._log(f"    #{e.seq} звук пошёл [{', '.join(filter(None, (e.info, e.voice, e.rate)))}]")
        elif e.kind == "audio_end":
            n, sec = getattr(getattr(engine, "player", None), "last_gaps", (0, 0.0))
            if n:
                self._log(f"    #{e.seq} разрывы звука: {n}, всего {sec * 1000:.0f} мс (синтез не успевает)")
        elif e.kind in ("skipped", "dropped", "error"):
            self._log(f"    #{e.seq} {e.kind}: {e.info}")

    def report_ready(self) -> None:
        """Print the latencies of utterances that have already started sounding (in order)."""
        while self.pending and self.pending[0][0] in self.t_audio:
            seq, tc = self.pending.pop(0)
            total = (self.t_audio[seq] - tc) * 1000
            synth = f"синтез готов через {(self.t_synth[seq] - tc) * 1000:.0f} мс, " if seq in self.t_synth else ""
            self._log(f"    #{seq} {synth}от смены до звука {total:.0f} мс")
            self.stats["total"].append(total)
            if seq in self._text_ms:
                self.stats["text"].append(self._text_ms[seq])
            if seq in self.t_began:
                queue = (self.t_began[seq] - tc) * 1000
                parts = [f"очередь {queue:.0f}"]
                self.stats["queue"].append(queue)
                q = self.qwen_timing.get(seq, {})
                if "request" in q and "first_byte" in q:
                    server = (q["first_byte"] - q["request"]) * 1000
                    parts += [f"до запроса {(q['request'] - self.t_began[seq]) * 1000:.0f}",
                              f"сервер до 1-го байта {server:.0f}"]
                    self.stats["server"].append(server)
                    if "first_out" in q:
                        parts.append(f"темп до 1-го куска {(q['first_out'] - q['first_byte']) * 1000:.0f}")
                    if "lead_cut" in q:
                        parts.append(f"срезано тишины {q['lead_cut'] * 1000:.0f}")
                if seq in self.t_synth:
                    player = (self.t_audio[seq] - self.t_synth[seq]) * 1000
                    parts.append(f"плеер {player:.0f}")
                    self.stats["player"].append(player)
                self._log(f"        этапы, мс: {', '.join(parts)}")

    def report_rest(self) -> None:
        """At the end of a run: utterances that started sounding after the last frame."""
        for seq, tc in self.pending:
            if seq in self.t_audio:
                total = (self.t_audio[seq] - tc) * 1000
                self._log(f"    #{seq} от смены до звука {total:.0f} мс")
                self.stats["total"].append(total)
                if seq in self._text_ms:
                    self.stats["text"].append(self._text_ms[seq])

    def summary_lines(self) -> list[str]:
        """Per-run summary: per stage - count, median, p90 (ms). Empty if there are no measurements."""
        rows = [(name, self.stats[k]) for k, name in STAGES.items() if self.stats[k]]
        if not rows:
            return []
        out = ["Задержки по этапам, мс (число / медиана / p90):"]
        for name, v in rows:
            out.append(f"    {name}: {len(v)} / {statistics.median(v):.0f} / {percentile(v, 0.9):.0f}")
        return out

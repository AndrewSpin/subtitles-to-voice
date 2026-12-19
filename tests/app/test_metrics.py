"""Latency accounting: console lines (the format is parsed by the logs) and the per-run summary."""

from types import SimpleNamespace

import pytest

from subreader.app.metrics import LatencyTracker, percentile
from subreader.speech import SpeechEvent


class FakeEngine:
    def __init__(self, timing=None, gaps=(0, 0.0)):
        self.router = SimpleNamespace(qwen=SimpleNamespace(tts=SimpleNamespace(timing=timing or {})))
        self.player = SimpleNamespace(last_gaps=gaps)


def make(engine=None):
    out = []
    return LatencyTracker(lambda: engine, log=out.append), out


def ev(seq, kind, t, **kw):
    return SpeechEvent(seq=seq, kind=kind, t=t, **kw)


def test_percentile_nearest_rank():
    assert percentile([5], 0.9) == 5
    assert percentile(list(range(1, 11)), 0.9) == 9
    assert percentile([30, 10, 20], 0.5) == 20


def test_full_line_format_with_qwen_stages():
    timing = {"request": 10.30, "first_byte": 10.55, "first_out": 10.60, "lead_cut": 0.4}
    tr, out = make(FakeEngine(timing))
    tr.expect(1, 10.0, 120.0)
    tr.on_event(ev(1, "synth_start", 10.2))
    tr.on_event(ev(1, "synth_done", 10.7, info="qwen"))
    tr.report_ready()
    assert out == []  # no sound yet
    tr.on_event(ev(1, "audio_start", 10.8, voice="m_x", rate="120%", info="qwen"))
    tr.report_ready()
    assert out == [
        "    #1 звук пошёл [qwen, m_x, 120%]",
        "    #1 синтез готов через 700 мс, от смены до звука 800 мс",
        "        этапы, мс: очередь 200, до запроса 100, сервер до 1-го байта 250, "
        "темп до 1-го куска 50, срезано тишины 400, плеер 100",
    ]
    assert tr.pending == []


def test_gaps_and_error_lines():
    tr, out = make(FakeEngine(gaps=(2, 0.15)))
    tr.on_event(ev(3, "audio_end", 1.0))
    tr.on_event(ev(4, "dropped", 1.0, info="очередь"))
    assert out == ["    #3 разрывы звука: 2, всего 150 мс (синтез не успевает)", "    #4 dropped: очередь"]


def test_pending_reported_in_order():
    tr, out = make()
    tr.expect(1, 0.0)
    tr.expect(2, 0.0)
    tr.on_event(ev(2, "audio_start", 1.0))
    tr.report_ready()
    assert [r for r in out if "от смены" in r] == []  # #1 has not sounded yet, #2 waits for it
    tr.on_event(ev(1, "audio_start", 0.5))
    tr.report_ready()
    assert [r.split()[0] for r in out if "от смены" in r] == ["#1", "#2"]


def test_rest_reports_late_audio():
    tr, out = make()
    tr.expect(5, 0.0)
    tr.on_event(ev(5, "audio_start", 2.0))
    tr.report_rest()
    assert out[-1] == "    #5 от смены до звука 2000 мс"


def test_summary_counts_median_p90():
    tr, _ = make()
    for i, total in enumerate([100, 200, 300, 400, 1000], start=1):
        tr.expect(i, 0.0, 50.0)
        tr.on_event(ev(i, "audio_start", total / 1000))
    tr.report_ready()
    lines = tr.summary_lines()
    assert lines[0].startswith("Задержки по этапам")
    assert "    смена -> текст: 5 / 50 / 50" in lines
    assert "    от смены до звука: 5 / 300 / 1000" in lines


def test_summary_empty_without_data():
    tr, _ = make()
    assert tr.summary_lines() == []

import json
import wave

import numpy as np
import pytest
import yaml

from subreader.qwenlab.lab import Lab, postprocess, request_body, wav_bytes
from subreader.qwenlab.server import ServerOptions

RATE = 24000


def tone(sec: float, amp: int = 8000) -> np.ndarray:
    t = np.arange(int(sec * RATE)) / RATE
    return (amp * np.sin(2 * np.pi * 200 * t)).astype(np.int16)


def test_request_body_preset():
    b = request_body({"text": "Привет", "voice": "ryan", "instructions": "Calm.", "seed": "3",
                      "temperature": "0.5", "max_new_tokens": "", "server_speed": "1"}, "preset")
    assert b["voice"] == "ryan" and b["instructions"] == "Calm." and b["seed"] == 3
    assert b["temperature"] == 0.5 and "max_new_tokens" not in b and "speed" not in b
    assert b["stream"] and b["response_format"] == "pcm" and b["language"] == "ru"


def test_request_body_design_and_clone():
    d = request_body({"text": "x", "voice": "ryan", "instructions": "A deep voice.", "server_speed": "1.2"}, "design")
    assert "voice" not in d and d["instructions"] == "A deep voice." and d["speed"] == 1.2
    c = request_body({"text": "x", "voice": "m_tovarisch", "consent": "да"}, "clone")
    assert c["voice"] == "m_tovarisch" and c["consent_attestation"] == "да"
    assert "consent_attestation" not in request_body({"text": "x", "voice": "v", "consent": "да"}, "preset")
    assert "spoken_disclaimer" not in c
    nd = request_body({"text": "x", "voice": "m_tovarisch", "no_spoken_disclaimer": True}, "clone")
    assert nd["spoken_disclaimer"] is False


def test_server_options():
    o = ServerOptions.from_dict({"model": "base06", "greedy": True, "max_frames": "300", "codec_cpu": True})
    args = o.args("crispasr.exe", 8093, "C:/v")
    assert args[args.index("--backend") + 1] == "qwen3-tts" and "--voice-dir" in args
    assert "--no-spoken-disclaimer" not in args
    assert o.env() == {"CRISPASR_QWEN3_TTS_GREEDY": "1", "QWEN3_TTS_MAX_FRAMES": "300", "QWEN3_TTS_CODEC_CPU": "1"}
    assert "--voice-dir" not in ServerOptions().args("e", 1, "v")
    with pytest.raises(ValueError):
        ServerOptions.from_dict({"model": "nope"})


def test_postprocess_tempo_pause():
    x = np.concatenate([np.zeros(RATE // 2, np.int16), tone(1.0), np.zeros(RATE, np.int16), tone(1.0)])
    assert len(postprocess(x)) == len(x)
    trimmed = postprocess(x, max_pause_sec=0.2, lead_silence_sec=0.05)
    assert abs(len(trimmed) / RATE - 2.25) < 0.05
    fast = postprocess(x, tempo=1.25)
    assert abs(len(fast) / len(x) - 0.8) < 0.03
    assert abs(len(postprocess(x, pitch=3)) / len(x) - 1.0) < 0.03


@pytest.fixture
def lab(tmp_path):
    root = tmp_path / "proj"
    (root / "data" / "voices").mkdir(parents=True)
    (root / "data" / "voices" / "m_a.wav").write_bytes(wav_bytes(tone(2.0)))
    (root / "data" / "voices" / "m_a.txt").write_text("Текст образца.", encoding="utf-8")
    return Lab(root, tmp_path / "lab")


def test_bundled_voices_imported(lab):
    assert lab.clone_voices() == [{"name": "m_a", "sec": 2.0, "text": "Текст образца."}]


def test_save_voice_from_take_and_validation(lab):
    tid = "20261215-101010-abcdef"
    lab._take_file(tid, "raw").write_bytes(wav_bytes(tone(3.0)))
    lab.save_voice("new_v", "Сказано так.", take=tid, start=0.5, end=2.5)
    v = {x["name"]: x for x in lab.clone_voices()}["new_v"]
    assert v["sec"] == 2.0 and v["text"] == "Сказано так."
    with pytest.raises(ValueError):
        lab.save_voice("../bad", "x", take=tid)
    with pytest.raises(ValueError):
        lab.save_voice("short", "x", take=tid, start=0, end=0.5)
    lab.delete_voice("new_v")
    assert "new_v" not in {x["name"] for x in lab.clone_voices()}


def test_pick_writes_yaml(lab):
    tid = "20261215-101010-abcdef"
    meta = {"id": tid, "text": "Привет", "model": "base06", "voice": "m_a", "instructions": "Calm.",
            "seed": 2, "temperature": None, "max_new_tokens": None, "server_speed": "1",
            "tempo": 1.15, "pitch": -2.0, "max_pause_sec": 0.0, "lead_silence_sec": 0.0,
            "server": {"model": "base06", "greedy": False, "max_frames": 0, "codec_cpu": False,
                       "no_spoken_disclaimer": False, "extra_args": ""}}
    lab._take_file(tid, "json").write_text(json.dumps(meta), encoding="utf-8")
    lab._take_file(tid, "out").write_bytes(wav_bytes(tone(1.0)))
    lab.pick(tid, "Джейсон", "низкий")
    data = yaml.safe_load(lab.picks_file.read_text(encoding="utf-8"))["picks"]
    assert len(data) == 1
    p = data[0]
    assert p["name"] == "Джейсон" and p["backend"] == "qwen3-tts" and p["pitch"] == -2.0
    assert p["clone_text"] == "Текст образца." and "temperature" not in p and p["server"] == {}
    lab.pick(tid, "Джейсон 2")  # again - a replacement, not a duplicate
    assert [x["name"] for x in lab.picks()] == ["Джейсон 2"]
    lab.clear_history()
    assert lab._take_file(tid, "json").exists()  # the picked one is not deleted
    lab.unpick(tid)
    assert lab.picks() == []


def test_wav_bytes_roundtrip(tmp_path):
    f = tmp_path / "a.wav"
    f.write_bytes(wav_bytes(tone(0.5)))
    with wave.open(str(f)) as w:
        assert w.getframerate() == RATE and w.getnframes() == RATE // 2


def test_silence_watch_cuts_after_speech_then_silence():
    from subreader.qwenlab.lab import SilenceWatch, SILENCE_CUT_SEC
    rate = 24000
    lead = np.zeros(rate, dtype="<i2")                       # silence before speech does not count
    speech = (np.sin(np.arange(rate * 2) / 5) * 3000).astype("<i2")
    pause = np.zeros(int(rate * 1.5), dtype="<i2")           # an ordinary pause between phrases
    w = SilenceWatch(rate)
    assert not w.feed(lead.tobytes() + speech.tobytes() + pause.tobytes() + speech.tobytes())
    tail = np.zeros(int(rate * (SILENCE_CUT_SEC + 0.2)), dtype="<i2").tobytes()
    hits = [w.feed(tail[i:i + 8192]) for i in range(0, len(tail), 8192)]
    assert hits[-1] and not hits[0]

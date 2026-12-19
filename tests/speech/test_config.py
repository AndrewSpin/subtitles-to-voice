import os

from subreader.speech.config import SpeechConfig


def test_defaults():
    c = SpeechConfig.from_dict({})
    assert c.model == "v5_6_ru"
    assert c.sample_rate == 48000
    assert c.default_voice == "eugene"
    assert c.male == ["aidar", "eugene"]
    assert c.female == ["baya", "kseniya", "xenia"]
    assert c.speakers == {}
    assert c.queue.max_wait_sec == 4.0


def test_overrides_from_dict():
    c = SpeechConfig.from_dict({
        "default_voice": "aidar",
        "voices": {"female": ["xenia"]},
        "speakers": {"Иван": {"voice": "aidar"}},
        "queue": {"max_wait_sec": 2.5},
    })
    assert c.default_voice == "aidar"
    assert c.female == ["xenia"]
    assert c.male == ["aidar", "eugene"]
    assert c.speakers == {"Иван": {"voice": "aidar"}}
    assert c.queue.max_wait_sec == 2.5
    assert c.queue.rate_fast_after == 1.0


def test_env_vars_in_paths_are_expanded(monkeypatch):
    monkeypatch.setenv("SUBREADER_TEST_DIR", "C:/tmp/x")
    c = SpeechConfig.from_dict({"model_dir": "%SUBREADER_TEST_DIR%/models"})
    assert str(c.model_dir).replace("\\", "/") == "C:/tmp/x/models"


def test_from_yaml_reads_speech_section(tmp_path):
    f = tmp_path / "config.yaml"
    f.write_text("speech:\n  default_voice: baya\n  speakers:\n    Мария: {voice: xenia}\n", encoding="utf-8")
    c = SpeechConfig.from_yaml(f)
    assert c.default_voice == "baya"
    assert c.speakers == {"Мария": {"voice": "xenia"}}


def test_missing_yaml_gives_defaults(tmp_path):
    assert SpeechConfig.from_yaml(tmp_path / "nope.yaml").default_voice == "eugene"


def test_queue_rates_from_dict():
    c = SpeechConfig.from_dict({"queue": {"rate_normal": "130%", "rate_fast": "160%"}})
    assert c.queue.rate_normal == "130%"
    assert c.queue.rate_fast == "160%"
    assert c.queue.rate_xfast == "x-fast"


def test_keepalive_db_from_dict():
    assert SpeechConfig().keepalive_db is None
    assert SpeechConfig.from_dict({"keepalive_db": -70}).keepalive_db == -70

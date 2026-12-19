from subreader.text.config import TextConfig


def test_defaults():
    c = TextConfig()
    assert c.speaker_template == "{name}: {text}"
    assert c.fuzzy_threshold == 0.8
    assert c.dedup_threshold == 0.85
    assert c.dedup_window_sec == 5.0


def test_overrides_from_dict():
    c = TextConfig.from_dict({"speaker_template": "[{name}] {text}", "dedup_window_sec": 3})
    assert c.speaker_template == "[{name}] {text}"
    assert c.dedup_window_sec == 3
    assert c.fuzzy_threshold == 0.8


def test_unknown_keys_ignored_and_none_gives_defaults():
    assert TextConfig.from_dict({"bogus": 1}) == TextConfig()
    assert TextConfig.from_dict(None) == TextConfig()


def test_from_yaml_reads_text_section(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text("speech:\n  threads: 2\ntext:\n  fuzzy_threshold: 0.9\n", encoding="utf-8")
    assert TextConfig.from_yaml(p).fuzzy_threshold == 0.9


def test_missing_yaml_gives_defaults(tmp_path):
    assert TextConfig.from_yaml(tmp_path / "nope.yaml") == TextConfig()


def test_build_processor_uses_config():
    from subreader.text import build_processor

    c = TextConfig(speaker_template="[{name}] {text}")
    p = build_processor(c, known_names=["Константин"])
    out = p.process("[Канстантин] Привет.")
    assert (out[0].speaker, out[0].text) == ("Константин", "Привет.")


def test_drop_caps_lines_default_and_override():
    assert TextConfig().drop_caps_lines is True
    assert TextConfig.from_dict({"drop_caps_lines": False}).drop_caps_lines is False

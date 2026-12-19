import pytest

from subreader.speech.voices import VoiceResolver, guess_gender

MALE = ["aidar", "eugene"]
FEMALE = ["baya", "kseniya", "xenia"]


def make(**kw):
    kw.setdefault("male", MALE)
    kw.setdefault("female", FEMALE)
    kw.setdefault("default_voice", "eugene")
    return VoiceResolver(**kw)


# --- gender by name ---

def test_gender_of_common_names():
    assert guess_gender("Мария") == "female"
    assert guess_gender("Иван") == "male"


def test_gender_of_male_names_ending_in_a():
    assert guess_gender("Илья") == "male"
    assert guess_gender("Никита") == "male"


def test_ambiguous_names_have_no_gender():
    assert guess_gender("Саша") is None
    assert guess_gender("Женя") is None


def test_gender_of_unknown_names_by_ending():
    assert guess_gender("Брумхильда") == "female"
    assert guess_gender("Кварг") == "male"


# --- voice selection ---

def test_no_speaker_gets_default_voice():
    r = make()
    assert r.resolve(None) == "eugene"
    assert r.resolve("") == "eugene"
    assert r.resolve("   ") == "eugene"


def test_explicit_voice_from_config_ignores_case():
    r = make(speakers={"Иван": {"voice": "aidar"}})
    assert r.resolve("ИВАН") == "aidar"
    assert r.resolve("иван") == "aidar"


def test_female_name_gets_female_voice():
    assert make().resolve("Мария") in FEMALE


def test_male_name_gets_male_voice():
    assert make().resolve("Пётр") in MALE


def test_same_character_keeps_voice():
    r = make()
    first = r.resolve("Мария")
    r.resolve("Ольга")
    assert r.resolve("Мария") == first


def test_different_characters_get_different_voices_while_pool_lasts():
    r = make()
    voices = [r.resolve(n) for n in ("Мария", "Ольга", "Анна")]
    assert sorted(voices) == sorted(FEMALE)


def test_voice_reused_when_pool_exhausted():
    r = make()
    for n in ("Мария", "Ольга", "Анна"):
        r.resolve(n)
    assert r.resolve("Елена") in FEMALE


def test_config_gender_overrides_ambiguous_name():
    assert make(speakers={"Саша": {"gender": "female"}}).resolve("Саша") in FEMALE


def test_ambiguous_name_without_config_is_male():
    assert make().resolve("Женя") in MALE


def test_yo_and_ye_are_same_character():
    r = make()
    assert r.resolve("Алёна") == r.resolve("АЛЕНА")


def test_explicit_voice_counts_as_used():
    # aidar is taken by Иван from the config, a new male character gets eugene
    r = make(speakers={"Иван": {"voice": "aidar"}})
    assert r.resolve("Пётр") == "eugene"


# --- saving assignments between runs ---

def test_assignments_survive_restart(tmp_path):
    path = tmp_path / "assignments.json"
    r1 = make(assignments_path=path)
    voices = {n: r1.resolve(n) for n in ("Мария", "Ольга", "Пётр")}

    r2 = make(assignments_path=path)
    for name, voice in voices.items():
        assert r2.resolve(name) == voice


def test_saved_voice_not_in_pool_is_reassigned(tmp_path):
    # the voice was removed from the config - the saved assignment must not bring it back
    path = tmp_path / "assignments.json"
    make(assignments_path=path, female=["olga_old"]).resolve("Мария")
    assert make(assignments_path=path).resolve("Мария") in FEMALE


# --- warm-up ---

def test_warmup_loads_morphology_up_front():
    from subreader.speech import voices

    voices._morph.cache_clear()
    make().warmup()
    assert voices._morph.cache_info().currsize == 1


@pytest.mark.parametrize("role, gender", [("Местные жительницы", "female"), ("Местные жители", "male"),
                                          ("Сотрудница полиции", "female"), ("Охранник торгового центра", "male"),
                                          ("Старая продавщица", "female")])
def test_gender_of_role_from_its_noun(role, gender):
    assert guess_gender(role) == gender


# --- minor characters -> Silero ---

def _minor(**kw):
    return make(male=["m_a", "m_b"], female=["f_a"], default_voice="m_a",
                minor_patterns=["житель", "жители", "местн", "работник", "работниц"],
                minor_pools={"male": ["aidar", "eugene"], "female": ["baya", "xenia"]}, **kw)


@pytest.mark.parametrize("name,pool", [
    ("Местный житель", ["aidar", "eugene"]), ("Жительница", ["baya", "xenia"]),
    ("Местные жительницы", ["baya", "xenia"]), ("МЕСТНЫЙ", ["aidar", "eugene"]),
    ("Жители деревни", ["aidar", "eugene"]), ("Работники", ["aidar", "eugene"]),
    ("Работница", ["baya", "xenia"]),
])
def test_minor_speakers_get_silero_voices(name, pool):
    assert _minor().resolve(name) in pool


def test_regular_and_character_speakers_keep_main_voices():
    r = _minor(speakers={"Местный Боб": {"voice": "m_b"}})
    assert r.resolve("Иван") in ["m_a", "m_b"]
    assert r.resolve("Местный Боб") == "m_b"  # a character from characters.yaml is not minor
    assert not r.is_minor("Местный Боб")


def test_minor_reassigned_when_rule_changes(tmp_path):
    f = tmp_path / "a.json"
    f.write_text('{"местный житель": "m_a"}', encoding="utf-8")
    assert _minor(assignments_path=f).resolve("Местный житель") in ["aidar", "eugene"]


def test_minor_rule_off_without_pools():
    assert make(minor_patterns=["житель"]).resolve("Житель") in MALE


def test_default_silero_speakers_include_workers():
    from subreader.speech.config import SpeechConfig

    assert "работник" in SpeechConfig().silero_speakers


def test_default_silero_speakers_include_driver_and_tourist():
    from subreader.speech.config import SpeechConfig

    c = SpeechConfig()
    assert "водитель" in c.silero_speakers and "турист" in c.silero_speakers
    assert c.silero_volume == 0.2

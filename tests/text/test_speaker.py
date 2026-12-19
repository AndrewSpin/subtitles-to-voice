import pytest

from subreader.text.speaker import Line, SpeakerParser, compile_template


# --- template ---

def test_default_template_name_colon_text():
    assert SpeakerParser().parse("Иван: Стой!") == [Line("Иван", "Стой!")]


def test_simple_template_with_brackets():
    p = SpeakerParser(template="[{name}] {text}")
    assert p.parse("[Мария] Не стреляй!") == [Line("Мария", "Не стреляй!")]


def test_regex_template():
    p = SpeakerParser(template=r"^(?P<name>\w+)\s*>\s*(?P<text>.+)$")
    assert p.parse("Иван > Стой!") == [Line("Иван", "Стой!")]


def test_regex_template_must_have_name_and_text_groups():
    with pytest.raises(ValueError):
        compile_template(r"^(?P<who>\w+): (?P<text>.+)$")


def test_time_is_not_a_speaker():
    assert SpeakerParser().parse("Встречаемся в 10:30.") == [Line(None, "Встречаемся в 10:30.")]


def test_long_phrase_before_colon_is_not_a_speaker():
    # the name is limited in length, otherwise any "Он сказал так: ..." would become a speaker
    text = "Он сказал мне очень странную вещь, а именно: уходи."
    assert SpeakerParser().parse(text) == [Line(None, text)]


def test_phrase_with_lowercase_word_is_not_a_speaker():
    # in names every word is capitalized: "Тётя Валя", "ИВАН"; "Слушай сюда" is just a phrase
    assert SpeakerParser().parse("Слушай сюда: это важно.") == [Line(None, "Слушай сюда: это важно.")]


def test_two_word_capitalized_name():
    assert SpeakerParser().parse("Тётя Валя: Обед готов.") == [Line("Тётя Валя", "Обед готов.")]


def test_uppercase_name_normalized():
    assert SpeakerParser().parse("ИВАН: Стой!") == [Line("Иван", "Стой!")]


def test_two_part_name():
    assert SpeakerParser().parse("Анна-Мария: Привет.") == [Line("Анна-Мария", "Привет.")]


# --- several lines and speakers ---

def test_continuation_line_joins_same_speaker():
    assert SpeakerParser().parse("Иван: Стой, я\nсказал!") == [Line("Иван", "Стой, я сказал!")]


def test_two_speakers_with_dashes():
    p = SpeakerParser()
    assert p.parse("- Иван: Кто там?\n- Мария: Это я.") == [
        Line("Иван", "Кто там?"), Line("Мария", "Это я."),
    ]


def test_dash_line_without_name_is_unknown_speaker():
    # in a dialog "- text" without a name is another person, not a continuation
    p = SpeakerParser()
    assert p.parse("- Иван: Кто там?\n- Это я.") == [Line("Иван", "Кто там?"), Line(None, "Это я.")]


def test_empty_text_after_name_dropped():
    assert SpeakerParser().parse("Иван:") == []


# --- carrying the speaker between subtitles ---

def test_subtitle_without_name_continues_last_speaker():
    p = SpeakerParser()
    p.parse("Иван: Стой!")
    assert p.parse("Кто идёт?") == [Line("Иван", "Кто идёт?")]


def test_first_subtitle_without_name_has_no_speaker():
    assert SpeakerParser().parse("Кто идёт?") == [Line(None, "Кто идёт?")]


def test_last_named_speaker_is_carried():
    p = SpeakerParser()
    p.parse("- Иван: Кто там?\n- Мария: Это я.")
    assert p.parse("Открой.") == [Line("Мария", "Открой.")]


def test_reset_forgets_last_speaker():
    p = SpeakerParser()
    p.parse("Иван: Стой!")
    p.reset()
    assert p.parse("Кто идёт?") == [Line(None, "Кто идёт?")]


# --- OCR typos in names ---

def test_ocr_typo_in_known_name_is_corrected():
    p = SpeakerParser(known_names=["Константин"])
    assert p.parse("Канстантин: Привет.") == [Line("Константин", "Привет.")]


def test_typo_matches_name_seen_earlier():
    p = SpeakerParser()
    p.parse("Александра: Привет.")
    assert p.parse("Алексондра: Пока.") == [Line("Александра", "Пока.")]


def test_different_short_names_not_merged():
    p = SpeakerParser(known_names=["Иван"])
    assert p.parse("Иона: Привет.") == [Line("Иона", "Привет.")]


# a role instead of a name: "Сотрудница полиции", "Охранник банка" - the first word is a noun

def test_role_with_lowercase_words_is_speaker():
    assert SpeakerParser().parse("Сотрудница полиции: Ладно. В следующий раз не нарывайтесь.") == [
        Line("Сотрудница полиции", "Ладно. В следующий раз не нарывайтесь.")]


def test_three_word_role():
    assert SpeakerParser().parse("Охранник торгового центра: Стоять!") == [
        Line("Охранник торгового центра", "Стоять!")]


@pytest.mark.parametrize("phrase", ["Слушай сюда: это важно.", "Скажу так: никогда.", "Вот что: иди домой."])
def test_phrase_starting_with_non_noun_is_not_speaker(phrase):
    assert SpeakerParser().parse(phrase) == [Line(None, phrase)]


def test_caps_role_normalized_like_names():
    assert SpeakerParser().parse("СОТРУДНИЦА ПОЛИЦИИ: Стоять.") == [Line("Сотрудница Полиции", "Стоять.")]


@pytest.mark.parametrize("role", ["Местные жительницы", "Местные жители", "Старый рыбак", "Охранник банка"])
def test_role_starting_with_adjective_is_speaker(role):
    assert SpeakerParser().parse(f"{role}: Ну да, наверное...") == [Line(role, "Ну да, наверное...")]


# the speaker is everything before the first colon; only clear phrases (verb, particle, adverb...) are rejected

@pytest.mark.parametrize("role", ["Странный тип", "Мистер Джей", "Двое у бара", "Голос по рации"])
def test_any_short_prefix_before_colon_is_speaker(role):
    assert SpeakerParser().parse(f"{role}: Ну да.") == [Line(role, "Ну да.")]


@pytest.mark.parametrize("phrase", ["Скажи мне: где деньги?", "Короче говоря: нет.", "Я понял: уходим."])
def test_prefix_with_verb_or_pronoun_is_not_speaker(phrase):
    assert SpeakerParser().parse(phrase) == [Line(None, phrase)]

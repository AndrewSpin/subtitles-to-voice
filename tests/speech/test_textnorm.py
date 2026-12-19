from subreader.speech.textnorm import normalize, split_sentences


def test_digits_become_words():
    # Silero silently skips digits: "У меня 25 рублей" sounds like "У меня рублей"
    assert normalize("У меня 25 рублей.") == "У меня двадцать пять рублей."


def test_decimal_number_with_comma():
    assert normalize("Ровно 3,5 метра.") == "Ровно три целых пять десятых метра."


def test_whitespace_and_newlines_collapsed():
    assert normalize("Привет,\nкак   дела?") == "Привет, как дела?"


def test_leading_dialogue_dash_removed():
    assert normalize("- Привет!") == "Привет!"
    assert normalize("— Привет!") == "Привет!"


def test_quotes_and_music_notes_removed():
    assert normalize("♪ Он сказал «стой» ♪") == "Он сказал стой"


def test_latin_words_removed():
    assert normalize("Это Hello мир.") == "Это мир."


def test_no_letters_gives_empty_string():
    # on a string of pure punctuation Silero fails with ValueError
    assert normalize("...") == ""
    assert normalize("♪ ♪") == ""
    assert normalize("   ") == ""


def test_split_sentences_keeps_punctuation():
    assert split_sentences("Привет. Как дела? Хорошо!") == ["Привет.", "Как дела?", "Хорошо!"]


def test_split_single_sentence():
    assert split_sentences("Просто фраза") == ["Просто фраза"]


def test_split_ellipsis():
    assert split_sentences("Ну... ладно.") == ["Ну...", "ладно."]

from subreader.text.cleanup import Deduplicator, clean


# --- similar Latin letters and digits inside Russian words ---

def test_latin_lookalikes_in_russian_word_become_cyrillic():
    # "Сто" with Latin C and o - a typical OCR error
    assert clean("Cтoй!") == "Стой!"


def test_uppercase_lookalikes():
    assert clean("ПPИBET") == "ПРИВЕТ"


def test_zero_inside_russian_word_becomes_o():
    assert clean("П0дожди") == "Подожди"
    assert clean("Д0М") == "ДОМ"


def test_pure_latin_words_untouched():
    assert clean("Это OK и TV.") == "Это OK и TV."


def test_numbers_untouched():
    assert clean("В 10:30 приходи, 2000 рублей.") == "В 10:30 приходи, 2000 рублей."


def test_lines_and_spaces_normalized():
    assert clean("  Привет,\n   как дела? ") == "Привет,\nкак дела?"


def test_empty_lines_removed():
    assert clean("Привет\n\n \nпока") == "Привет\nпока"


# --- repeats ---

class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_first_subtitle_is_new():
    assert Deduplicator(clock=Clock()).is_new("Привет")


def test_same_subtitle_again_is_not_new():
    d = Deduplicator(clock=Clock())
    d.is_new("Привет, как дела?")
    assert not d.is_new("Привет, как дела?")


def test_slightly_different_ocr_of_same_subtitle_is_not_new():
    d = Deduplicator(clock=Clock())
    d.is_new("Привет, как дела?")
    assert not d.is_new("Привет, как дeла ?")


def test_different_subtitle_is_new():
    d = Deduplicator(clock=Clock())
    d.is_new("Привет, как дела?")
    assert d.is_new("Нормально, а у тебя?")


def test_same_subtitle_after_window_is_new():
    # "Да." can legitimately sound twice a minute apart
    clock = Clock()
    d = Deduplicator(window_sec=5.0, clock=clock)
    d.is_new("Да.")
    clock.now = 10.0
    assert d.is_new("Да.")


def test_flicker_back_to_older_subtitle_is_not_new():
    # A -> B -> A again (OCR at a frame transition) - do not repeat A
    d = Deduplicator(clock=Clock())
    d.is_new("Первая реплика здесь")
    d.is_new("Вторая реплика тут")
    assert not d.is_new("Первая реплика здесь")


def test_one_line_of_recent_two_line_subtitle_is_not_new():
    # live test 17.12.2026: on one frame OCR read only the first line of a subtitle
    # that had already been spoken whole - Люсия started the utterance again
    d = Deduplicator(clock=Clock())
    d.is_new("Если хочешь разориться на черную икру и прочую херню с золотой посыпкой, то пожалуйста.")
    assert not d.is_new("Если хочешь разориться на черную икру и прочую")
    assert not d.is_new("херню с золотой посыпкой, то пожалуйста.")


def test_short_reply_inside_recent_subtitle_is_new():
    # a short utterance can legitimately repeat a word from the previous one
    d = Deduplicator(clock=Clock())
    d.is_new("Да, я знаю, я просто ушла.")
    assert d.is_new("Да.")


def test_empty_text_is_not_new():
    assert not Deduplicator(clock=Clock()).is_new("  ")


# --- notes in square brackets ---

def test_bracket_annotation_removed():
    assert clean("Работники: [По-испански] Эй, отвечай!") == "Работники: Эй, отвечай!"


def test_line_with_only_annotation_dropped():
    assert clean("[Смеётся]\nПривет") == "Привет"


def test_multiple_annotations_and_spaces():
    assert clean("Привет [тихо] как [вздыхает] дела?") == "Привет как дела?"

from subreader.text.cleanup import Deduplicator, clean


# --- похожие латинские буквы и цифры внутри русских слов ---

def test_latin_lookalikes_in_russian_word_become_cyrillic():
    # «Сто» с латинскими C и o — типичная ошибка OCR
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


# --- повторы ---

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
    # «Да.» может честно прозвучать дважды с разницей в минуту
    clock = Clock()
    d = Deduplicator(window_sec=5.0, clock=clock)
    d.is_new("Да.")
    clock.now = 10.0
    assert d.is_new("Да.")


def test_flicker_back_to_older_subtitle_is_not_new():
    # A -> B -> снова A (OCR на переходе кадров) — A не повторяем
    d = Deduplicator(clock=Clock())
    d.is_new("Первая реплика здесь")
    d.is_new("Вторая реплика тут")
    assert not d.is_new("Первая реплика здесь")


def test_one_line_of_recent_two_line_subtitle_is_not_new():
    # живой тест 17.12.2026: на одном кадре OCR прочитал только первую строку субтитра,
    # который уже озвучен целиком, — Люсия начала реплику заново
    d = Deduplicator(clock=Clock())
    d.is_new("Если хочешь разориться на черную икру и прочую херню с золотой посыпкой, то пожалуйста.")
    assert not d.is_new("Если хочешь разориться на черную икру и прочую")
    assert not d.is_new("херню с золотой посыпкой, то пожалуйста.")


def test_short_reply_inside_recent_subtitle_is_new():
    # короткая реплика может честно повторить слово из предыдущей
    d = Deduplicator(clock=Clock())
    d.is_new("Да, я знаю, я просто ушла.")
    assert d.is_new("Да.")


def test_empty_text_is_not_new():
    assert not Deduplicator(clock=Clock()).is_new("  ")


# --- пометки в квадратных скобках ---

def test_bracket_annotation_removed():
    assert clean("Работники: [По-испански] Эй, отвечай!") == "Работники: Эй, отвечай!"


def test_line_with_only_annotation_dropped():
    assert clean("[Смеётся]\nПривет") == "Привет"


def test_multiple_annotations_and_spaces():
    assert clean("Привет [тихо] как [вздыхает] дела?") == "Привет как дела?"

from subreader.speech.contract import Utterance
from subreader.text.cleanup import Deduplicator
from subreader.text.processor import SubtitleProcessor


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def make():
    clock = Clock()
    return SubtitleProcessor(dedup=Deduplicator(clock=clock)), clock


def test_simple_line():
    p, _ = make()
    assert p.process("Иван: Стой!") == [Utterance(seq=1, text="Стой!", speaker="Иван")]


def test_two_speakers_consecutive_seq():
    p, _ = make()
    out = p.process("- Иван: Кто там?\n- Мария: Это я.")
    assert [(u.seq, u.speaker, u.text) for u in out] == [
        (1, "Иван", "Кто там?"), (2, "Мария", "Это я."),
    ]


def test_repeated_subtitle_suppressed():
    p, clock = make()
    assert len(p.process("Иван: Стой!")) == 1
    clock.now = 1.0
    assert p.process("Иван: Стой!") == []


def test_latin_lookalikes_cleaned_before_parsing():
    p, _ = make()
    out = p.process("Ивaн: Cтoй!")
    assert (out[0].speaker, out[0].text) == ("Иван", "Стой!")


def test_subtitle_without_name_carries_last_speaker():
    p, _ = make()
    p.process("Иван: Стой!")
    out = p.process("Кто идёт?")
    assert out[0].speaker == "Иван"


def test_t_detected_passed_through():
    p, _ = make()
    out = p.process("Иван: Стой!", t_detected=12.5)
    assert out[0].t_detected == 12.5


def test_seq_continues_across_calls():
    p, _ = make()
    p.process("Иван: Стой!")
    out = p.process("Мария: Не стреляй!")
    assert out[0].seq == 2


def test_start_seq():
    p = SubtitleProcessor(dedup=Deduplicator(clock=Clock()), start_seq=10)
    assert p.process("Иван: Стой!")[0].seq == 10


def test_empty_text_returns_nothing():
    p, _ = make()
    assert p.process("  \n ") == []


def test_reset_forgets_speaker():
    p, _ = make()
    p.process("Иван: Стой!")
    p.reset()
    assert p.process("Кто идёт?")[0].speaker is None


# game interface hints (ФОТОСТУДИЯ, ВЫБРАТЬ, УСПОКОИТЬ) are typed in capitals - not subtitles

def test_all_caps_ui_prompt_dropped():
    p, _ = make()
    assert p.process("ФОТОСТУДИЯ  ВЫБРАТЬ НАЗАД", t_detected=0.0) == []
    assert p.process("ВЫБРАТ", t_detected=0.0) == []


def test_all_caps_line_dropped_but_subtitle_kept():
    p, _ = make()
    out = p.process("Лусия: Привет.\nВЫБРАТЬ НАЗАД", t_detected=0.0)
    assert [(u.speaker, u.text) for u in out] == [("Лусия", "Привет.")]


def test_caps_speaker_name_with_normal_text_kept():
    p, _ = make()
    out = p.process("ЛУСИЯ: Привет, как дела?", t_detected=0.0)
    assert [u.text for u in out] == ["Привет, как дела?"]


def test_short_caps_word_inside_subtitle_kept():
    p, _ = make()
    out = p.process("Джейсон: Это ФБР, стоять!", t_detected=0.0)
    assert len(out) == 1


def test_drop_caps_can_be_disabled():
    p = SubtitleProcessor(drop_caps_lines=False)
    out = p.process("СТОЙ НА МЕСТЕ", t_detected=0.0)
    assert [u.text for u in out] == ["СТОЙ НА МЕСТЕ"]


def test_remaining_box_not_repeated_after_other_disappears():
    # two plates, then the lower one disappeared: the remaining utterance has already been spoken
    p, _ = make()
    first = p.process("Лусия: Окей, сейчас ты получишь урок...\nРаботники: О! О! Вот это ты зря!", t_detected=0.0)
    assert len(first) == 2
    assert p.process("Лусия: Окей, сейчас ты получишь урок...", t_detected=0.0) == []


def test_new_box_added_below_only_new_line_spoken():
    p, _ = make()
    p.process("Работники: Твою мать...", t_detected=0.0)
    out = p.process("Работники: Твою мать...\nЛусия: Как у него вена вздулась.", t_detected=0.0)
    assert [(u.speaker, u.text) for u in out] == [("Лусия", "Как у него вена вздулась.")]


def test_mostly_caps_fragment_dropped():
    # a fragment of a menu hint: "...ть НАЗАД"
    p, _ = make()
    assert p.process("ть НАЗАД", t_detected=0.0) == []


def test_foreign_lines_dropped():
    # signs in the game world that the text detector finds
    p, _ = make()
    assert p.process("DOGS\nX\nЛусия: Привет!") and [u.text for u in p.process("RENT\nДжейсон: Пока.")] == ["Пока."]


def test_same_speaker_short_lines_not_merged_by_name():
    # the speaker name must not make different short utterances "similar" (it was 0.87 >= 0.85)
    p, clock = make()
    p.process("Местные жители: Вот гнида вонючая...")
    clock.now = 2.0
    out = p.process("Местные жители: Скотина вонючая!")
    assert [u.text for u in out] == ["Скотина вонючая!"]


def test_repeat_suppressed_when_ocr_misreads_speaker():
    p, clock = make()
    assert len(p.process("Местный житель: Хочешь сдохнуть прямо на дороге?")) == 1
    clock.now = 1.0
    assert p.process("Местные жители: Хочешь сдохнуть прямо на дороге?") == []

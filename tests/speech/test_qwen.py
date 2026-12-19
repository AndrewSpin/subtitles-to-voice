import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from subreader.speech.config import SpeechConfig
from subreader.speech.contract import Utterance
from subreader.speech.engine import QueuePolicy, SpeechEngine
from subreader.speech.router import QwenSpeaker, SileroSpeaker, TtsRouter
from subreader.speech.qwen import QWEN_RATE, QwenConfig, QwenTts, rate_to_tempo, split_long, split_voice
from subreader.speech.tempo import TempoStream
from subreader.speech.voices import VoiceResolver

SR = 48000


# --- tempo ---

@pytest.mark.parametrize("rate, tempo", [("medium", 1.0), ("115%", 1.15), ("150%", 1.5), ("x-fast", 1.5)])
def test_rate_to_tempo(rate, tempo):
    assert rate_to_tempo(rate) == pytest.approx(tempo)


@pytest.mark.parametrize("rate", ["fastest", "300%", "40%"])
def test_rate_to_tempo_rejects_bad(rate):
    with pytest.raises(ValueError):
        rate_to_tempo(rate)


def _tone(sec, rate=QWEN_RATE, hz=200.0):
    t = np.arange(int(sec * rate)) / rate
    return (np.sin(2 * np.pi * hz * t) * 10000).astype(np.int16)


@pytest.mark.parametrize("tempo", [1.0, 1.15, 1.5])
def test_tempo_stream_shortens_and_resamples(tempo):
    ts = TempoStream(QWEN_RATE, SR, tempo)
    x = _tone(2.0)
    out = [ts.feed(x[i:i + 2400]) for i in range(0, len(x), 2400)] + [ts.flush()]
    y = np.concatenate(out)
    assert y.dtype == np.float32
    assert len(y) / SR == pytest.approx(2.0 / tempo, rel=0.02)


def test_tempo_keeps_pitch():
    """atempo, not a plain speed-up: the fundamental frequency is the same."""
    ts = TempoStream(QWEN_RATE, SR, 1.25)
    y = np.concatenate([ts.feed(_tone(2.0, hz=200.0)), ts.flush()])
    spec = np.abs(np.fft.rfft(y[SR // 4: SR // 4 + SR]))
    assert np.argmax(spec) == pytest.approx(200, abs=3)  # bin = 1 Hz on a 1 s window


def test_tempo_streams_before_end():
    ts = TempoStream(QWEN_RATE, SR, 1.15)
    first = ts.feed(_tone(0.3))
    assert len(first) > 0  # sound comes out without waiting for the end of the phrase


# --- server client ---

class _FakeServer:
    """A fake CrispASR: /v1/models and streaming /v1/audio/speech."""

    def __init__(self, sec=0.5, fail=False, lead=0.0):
        self.requests: list[dict] = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"data": []}')

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append(body)
                if fail:
                    self.send_response(500)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "audio/pcm")
                self.end_headers()
                pcm = np.concatenate([np.zeros(int(lead * QWEN_RATE), dtype=np.int16), _tone(sec)]).tobytes()
                for i in range(0, len(pcm), 4801):  # odd chunks: half samples at the boundaries
                    self.wfile.write(pcm[i:i + 4801])
                    self.wfile.flush()

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def server():
    s = _FakeServer()
    yield s
    s.close()


def test_qwen_synth_stream(server):
    q = QwenTts(QwenConfig(port=server.port, start_server=False), sample_rate=SR, log=lambda m: None)
    chunks = list(q.synth_stream("Привет.", "serena", "115%"))
    assert len(chunks) > 1
    audio = np.concatenate(chunks)
    assert len(audio) / SR == pytest.approx(0.5 / 1.15, rel=0.05)
    req = server.requests[-1]
    assert req["voice"] == "serena" and req["input"] == "Привет." and req["stream"] is True
    assert req["response_format"] == "pcm"
    assert req["instructions"] == QwenConfig().instructions
    assert "speed" not in req  # the speed is on our side, not the server's
    assert "temperature" not in req  # the server's own
    assert req["consent_attestation"]  # clones: without consent the server does not synthesize
    assert req["spoken_disclaimer"] is False  # without the spoken "this is AI" at the start


def test_no_consent_without_voice_dir(server):
    q = QwenTts(QwenConfig(port=server.port, start_server=False, voice_dir=None), sample_rate=SR,
                log=lambda m: None)
    list(q.synth_stream("Привет.", "serena", "115%"))
    assert "consent_attestation" not in server.requests[-1]


def test_character_instructions_and_temperature(server):
    # without packs: the real voices folder may hold m_tovarisch_p.gguf
    q = QwenTts(QwenConfig(port=server.port, start_server=False, use_packs=False), sample_rate=SR,
                log=lambda m: None)
    list(q.synth_stream("Привет.", "m_tovarisch", "115%", instructions="Flat.", temperature=0.5))
    req = server.requests[-1]
    assert req["voice"] == "m_tovarisch" and req["instructions"] == "Flat." and req["temperature"] == 0.5


def test_voice_pack_used_when_present(server, tmp_path):
    (tmp_path / "f_a.wav").write_bytes(b"")
    (tmp_path / "m_b.wav").write_bytes(b"")
    (tmp_path / "f_a_p.gguf").write_bytes(b"")
    q = QwenTts(QwenConfig(port=server.port, start_server=False, voice_dir=str(tmp_path)), sample_rate=SR,
                log=lambda m: None)
    list(q.synth_stream("Привет.", "f_a+2", "115%"))
    assert server.requests[-1]["voice"] == "f_a_p"
    list(q.synth_stream("Привет.", "m_b", "115%"))
    assert server.requests[-1]["voice"] == "m_b"
    q2 = QwenTts(QwenConfig(port=server.port, start_server=False, voice_dir=str(tmp_path), use_packs=False),
                 sample_rate=SR, log=lambda m: None)
    assert q2.server_voice("f_a") == "f_a"


def test_xvec_pack_preferred_over_full_pack(server, tmp_path):
    for f in ("f_a.wav", "f_a_p.gguf", "f_a_x.gguf", "m_b.wav", "m_b_p.gguf"):
        (tmp_path / f).write_bytes(b"")
    q = QwenTts(QwenConfig(port=server.port, start_server=False, voice_dir=str(tmp_path)), sample_rate=SR,
                log=lambda m: None)
    assert q.server_voice("f_a") == "f_a_x"
    assert q.server_voice("m_b") == "m_b_p"  # no _x - the pack with the sample
    q2 = QwenTts(QwenConfig(port=server.port, start_server=False, voice_dir=str(tmp_path), pack_suffixes=["_p"]),
                 sample_rate=SR, log=lambda m: None)
    assert q2.server_voice("f_a") == "f_a_p"


# --- long phrase: parts at sentence ends ---

def test_split_long_only_at_sentence_ends():
    t = "Если они смогут на ней заработать, им будет насрать, откуда она взялась. Просто успокоим их, и все."
    assert split_long(t) == ["Если они смогут на ней заработать, им будет насрать, откуда она взялась.",
                             "Просто успокоим их, и все."]
    t = "В Капри? И какой декор, например? Большую люстру рядом с пилоном? Персидский ковер?"
    assert split_long(t) == ["В Капри? И какой декор, например?", "Большую люстру рядом с пилоном? Персидский ковер?"]


def test_split_long_keeps_one_sentence_and_short_text():
    # commas, dashes and spaces are not boundaries
    t = "Если хочешь разориться на черную икру и прочую херню с золотой посыпкой, то пожалуйста."
    assert split_long(t) == [t]
    assert split_long("Купим что-нибудь? Для квартиры.") == ["Купим что-нибудь? Для квартиры."]  # short
    assert split_long("Длинная фраза номер один без конца, а дальше, ну... ещё и ещё много текста тут") == \
        ["Длинная фраза номер один без конца, а дальше, ну... ещё и ещё много текста тут"]  # "ну..." in lowercase


def test_split_long_no_tiny_parts():
    t = "Если хочешь закупиться, пока мы тут, на Саут-Каннингем-драйв есть оружейный магазин. «Вудхетч»."
    assert split_long(t) == [t]
    t = "Чтобы было больше похоже на дом и меньше на... ну, ты понял. Да уж..."
    assert split_long(t) == [t]


def test_split_long_three_parts_max():
    t = ("Скоро узнаем. А в случае чего... Ну, мы будем далеко от Вайс-Сити. Нас не найдут. "
         "Так что расслабься и не думай об этом больше, ладно? Всё будет хорошо, я обещаю тебе.")
    parts = split_long(t)
    assert len(parts) == 3 and " ".join(parts) == t
    assert all(p[-1] in ".?!…" for p in parts)


def test_head_start_grows_with_longest_part():
    q = QwenTts(QwenConfig(start_server=False), sample_rate=SR, log=lambda m: None)
    assert q.head_start_sec("Что?") == pytest.approx(0.15)
    one = "Если хочешь разориться на черную икру и прочую херню с золотой посыпкой, то пожалуйста."  # 87
    assert q.head_start_sec(one) == pytest.approx(0.15 + (87 - 50) * 0.012)
    two = "Если они смогут на ней заработать, им будет насрать, откуда она взялась. Просто успокоим их, и все."
    assert q.head_start_sec(two) == pytest.approx(0.15 + (72 - 50) * 0.012)  # by the long part, not the whole
    assert q.head_start_sec("а" * 400) == pytest.approx(1.0)  # the limit


def test_long_phrase_goes_as_parts(server):
    q = QwenTts(QwenConfig(port=server.port, start_server=False, use_packs=False), sample_rate=SR,
                log=lambda m: None)
    t = "В Капри? И какой декор, например? Большую люстру рядом с пилоном? Персидский ковер?"
    audio = np.concatenate(list(q.synth_stream(t, "serena", "100%")))
    assert [r["input"] for r in server.requests] == ["В Капри? И какой декор, например?",
                                                     "Большую люстру рядом с пилоном? Персидский ковер?"]
    assert len(audio) / SR == pytest.approx(1.0, rel=0.05)  # two parts of 0.5 s
    assert q.timing["request"] < q.timing["first_byte"] < q.timing["first_out"]
    q.cfg.split_min_chars = 0
    list(q.synth_stream(t, "serena", "100%"))
    assert server.requests[-1]["input"] == t


def test_voice_gender():
    from subreader.speech.qwen import voice_gender

    assert voice_gender("m_tovarisch") == "male" and voice_gender("f_xenium5-2") == "female"
    assert voice_gender("ryan") == "male" and voice_gender("serena") == "female"
    assert voice_gender("voice_45ea0d") is None


def test_split_voice():
    assert split_voice("ryan") == ("ryan", 0.0)
    assert split_voice("ryan-3") == ("ryan", -3.0)
    assert split_voice("serena+1.5") == ("serena", 1.5)
    assert split_voice("f_xenium5-2") == ("f_xenium5", -2.0)
    assert split_voice("f_olga10k") == ("f_olga10k", 0.0)


def test_virtual_voice_sends_base_and_shifts_pitch(server):
    q = QwenTts(QwenConfig(port=server.port, start_server=False), sample_rate=SR, log=lambda m: None)
    y = q.synth("Привет.", "ryan+12", "100%")
    assert server.requests[-1]["voice"] == "ryan"
    assert len(y) / SR == pytest.approx(0.5, rel=0.05)
    spec = np.abs(np.fft.rfft(y[SR // 8: SR // 8 + SR // 4]))  # step 4 Hz
    assert np.argmax(spec) * 4 == pytest.approx(400, abs=12)  # 200 Hz an octave higher


def test_runaway_phrase_is_cut():
    s = _FakeServer(sec=3.0)
    try:
        logs = []
        q = QwenTts(QwenConfig(port=s.port, start_server=False, max_len_min_sec=1.0, max_len_sec_per_char=0.01),
                    sample_rate=SR, log=logs.append)
        y = q.synth("Привет.", "ryan", "100%")
        assert len(y) / SR == pytest.approx(1.0, rel=0.05)
        assert "обрезана" in logs[-1]
    finally:
        s.close()


def test_qwen_becomes_ready_after_warmup(server):
    q = QwenTts(QwenConfig(port=server.port, start_server=False), sample_rate=SR, log=lambda m: None)
    q.start_async()
    assert q.wait_ready(10)
    assert server.requests[0]["input"] == "Прогрев."


def test_qwen_warms_every_voice_once(server):
    q = QwenTts(QwenConfig(port=server.port, start_server=False, default_voice="m_a"), sample_rate=SR,
                log=lambda m: None)
    q.warm_voices = ["m_a", "f_b+2", "f_b", "m_c"]
    q.start_async().join(10)
    assert q.ready and [r["voice"] for r in server.requests] == ["m_a", "f_b", "m_c"]


def test_backend_of_running_server(server):
    q = QwenTts(QwenConfig(port=server.port, start_server=False), sample_rate=SR, log=lambda m: None)
    assert q.backend() is None  # the fake server does not report a model
    assert q.wanted_backend() == "qwen3-tts-1.7b-base"


def test_qwen_without_server_stays_not_ready():
    s = _FakeServer()
    port = s.port
    s.close()
    logs = []
    q = QwenTts(QwenConfig(port=port, start_server=False), sample_rate=SR, log=logs.append)
    q.start_async().join(5)
    assert not q.ready
    assert any("Silero" in m for m in logs)


# --- switching to Silero ---

class _Silero:
    sample_rate = SR

    def __init__(self):
        self.calls = []

    def synth(self, text, voice, rate):
        self.calls.append((text, voice, rate))
        return np.ones(100, dtype=np.float32)


class _Primary:
    def __init__(self, ready=True, fail_after=None):
        self.ready = ready
        self.fail_after = fail_after
        self.failed = 0
        self.texts = []

    def synth_stream(self, text, voice, rate, style=None, **kw):
        self.style = style
        self.texts.append(text)
        for i in range(3):
            if self.fail_after is not None and i >= self.fail_after:
                raise ConnectionResetError("сервер упал")
            yield np.full(10, 0.5, dtype=np.float32)

    def mark_failed(self):
        self.failed += 1
        self.ready = False


def _router(primary):
    sil = _Silero()
    vm = SileroSpeaker.build_voice_map({"male": ["aiden", "ryan"], "female": ["serena"]},
                                       {"male": ["aidar", "eugene"], "female": ["baya", "xenia"]})
    return TtsRouter(SileroSpeaker(sil, vm), QwenSpeaker(primary, log=lambda m: None)), sil


def test_voice_map_by_gender_and_index():
    vm = SileroSpeaker.build_voice_map({"male": ["aiden", "ryan", "eric"], "female": ["serena"]},
                                       {"male": ["aidar", "eugene"], "female": ["baya"]})
    assert vm == {"aiden": "aidar", "ryan": "eugene", "eric": "aidar", "serena": "baya"}


def test_router_picks_qwen_when_ready():
    router, sil = _router(_Primary())
    sp = router.pick("serena")
    assert sp.name == "qwen"
    assert len(list(sp.speak("Привет. Как дела?", "serena", "115%"))) == 3 and sil.calls == []


def test_qwen_gets_whole_text():
    p = _Primary()
    router, _ = _router(p)
    list(router.pick("serena").speak("Стой. Кто идёт?", "serena", "115%"))
    assert p.texts == ["Стой. Кто идёт?"]


def test_router_picks_silero_until_ready():
    router, sil = _router(_Primary(ready=False))
    sp = router.pick("ryan")
    assert sp is router.default
    list(sp.speak("Привет.", "ryan", "115%"))
    assert sil.calls == [("Привет.", "eugene", "115%")]


def test_router_without_qwen_picks_silero():
    router = TtsRouter(SileroSpeaker(_Silero()))
    assert router.pick("aidar") is router.default


def test_silero_splits_into_sentences():
    router, sil = _router(_Primary(ready=False))
    list(router.speak_default("Стой. Кто идёт? Отвечай!", "serena", "115%", style="x", pitch=1))
    assert [c[0] for c in sil.calls] == ["Стой.", "Кто идёт?", "Отвечай!"]


def test_qwen_error_marks_server_failed():
    p = _Primary(fail_after=0)
    router, _ = _router(p)
    with pytest.raises(ConnectionResetError):
        list(router.pick("serena").speak("Привет.", "serena", "115%"))
    assert p.failed == 1 and not p.ready and router.pick("serena") is router.default


# --- queue with streaming synthesis ---

class _StreamTts:
    def __init__(self, n=3, fail_at=None):
        self.n, self.fail_at = n, fail_at
        self.styles = []
        self.ready = True
        self.failed = 0

    def mark_failed(self):
        self.failed += 1
        self.ready = False

    def synth_stream(self, text, voice, rate, **kw):
        self.styles.append(kw.get("style"))
        for i in range(self.n):
            if i == self.fail_at:
                raise RuntimeError("boom")
            yield np.full(10, 0.1, dtype=np.float32)


class _Player:
    def __init__(self):
        self.pieces = []
        self.remaining_sec = 0.0

    def push(self, audio, on_start=None, on_end=None):
        self.pieces.append(audio)
        if on_start:
            on_start()
        if on_end:
            on_end()

    def clear(self):
        pass


def _engine(tts, speakers=None, silero=None):
    events, player = [], _Player()
    resolver = VoiceResolver(male=["aiden"], female=["serena"], default_voice="aiden", speakers=speakers)
    vm = {"aiden": "aidar", "serena": "baya"}
    router = TtsRouter(SileroSpeaker(silero or _Silero(), vm), QwenSpeaker(tts, log=lambda m: None))
    eng = SpeechEngine(router=router, player=player, resolver=resolver, policy=QueuePolicy(),
                       on_event=events.append, clock=lambda: 0.0)
    return eng, player, events


def test_engine_streams_chunks_with_single_start_and_end():
    eng, player, events = _engine(_StreamTts(n=3))
    eng.say(Utterance(seq=1, text="Стой. Кто идёт?"))
    eng.run_once()
    assert len([p for p in player.pieces if len(p)]) == 3  # the whole utterance in one request, 3 chunks
    assert [e.kind for e in events] == ["queued", "synth_start", "synth_done", "audio_start", "audio_end"]
    assert events[2].info == "qwen"


def test_engine_stream_error_still_ends_utterance():
    sil = _Silero()
    eng, player, events = _engine(_StreamTts(n=3, fail_at=1), silero=sil)
    eng.say(Utterance(seq=1, text="Стой."))
    eng.run_once()
    assert [e.kind for e in events] == ["queued", "synth_start", "synth_done", "audio_start", "error", "audio_end"]
    assert sil.calls == []  # a phrase that already sounded is not repeated by Silero


def test_engine_qwen_error_before_audio_speaks_default():
    sil, q = _Silero(), _StreamTts(n=3, fail_at=0)
    eng, player, events = _engine(q, silero=sil)
    eng.say(Utterance(seq=1, text="Стой. Кто идёт?"))
    eng.run_once()
    assert sil.calls == [("Стой.", "aidar", "medium"), ("Кто идёт?", "aidar", "medium")]
    assert [e.kind for e in events] == ["queued", "synth_start", "synth_done", "audio_start", "audio_end"]
    assert events[2].info == "silero" and q.failed == 1


# --- config ---

def test_config_qwen_section():
    c = SpeechConfig.from_dict({"engine": "qwen", "qwen": {"port": 9000, "voices": {"female": ["vivian"]},
                                                           "rate_normal": "120%"}})
    assert c.engine == "qwen"
    assert c.qwen.port == 9000 and c.qwen.female == ["vivian"] and c.qwen.male == QwenConfig().male
    assert c.qwen.rate_normal == "120%"
    assert SpeechConfig.from_dict({}).engine == "silero"


def test_config_rejects_unknown_engine():
    with pytest.raises(ValueError):
        SpeechConfig.from_dict({"engine": "xtts"})


# --- characters and speech manner ---

def test_engine_passes_character_style():
    tts = _StreamTts(n=1)
    eng, _, _ = _engine(tts, speakers={"Лусия": {"voice": "serena", "style": "Весёлая"}})
    eng.say(Utterance(seq=1, text="Привет.", speaker="Лусия"))
    eng.say(Utterance(seq=2, text="Привет.", speaker="Джейсон"))
    eng.run_once()
    eng.run_once()
    assert tts.styles == ["Весёлая", None]


def test_style_ignored_by_default(server):
    q = QwenTts(QwenConfig(port=server.port, start_server=False), sample_rate=SR, log=lambda m: None)
    list(q.synth_stream("Привет.", "serena", "115%", style="Весёлая"))
    assert server.requests[-1]["instructions"] == QwenConfig().instructions


def test_style_goes_to_instructions(server):
    q = QwenTts(QwenConfig(port=server.port, start_server=False, character_style=True), sample_rate=SR,
                log=lambda m: None)
    list(q.synth_stream("Привет.", "serena", "115%", style="Весёлая, задорная"))
    assert server.requests[-1]["instructions"] == f"{QwenConfig().instructions} Character: Весёлая, задорная"


def test_router_sends_silero_voice_straight_to_silero():
    router, sil = _router(_Primary())
    sp = router.pick("baya")
    assert sp is router.default
    list(sp.speak("Привет.", "baya", "120%", style="x"))
    assert sil.calls == [("Привет.", "baya", "120%")]


def test_silero_maps_clone_outside_pool_by_gender():
    sil = _Silero()
    vm = SileroSpeaker.build_voice_map({"male": ["m_tovarisch"], "female": ["f_lucia"]},
                                       {"male": ["aidar"], "female": ["baya"]})
    list(SileroSpeaker(sil, vm).speak("Привет.", "f_vd_low", "120%"))
    assert sil.calls == [("Привет.", "baya", "120%")]


def test_qwen_gets_style():
    p = _Primary()
    router, _ = _router(p)
    list(router.pick("serena").speak("Привет.", "serena", "115%", style="Грустная"))
    assert p.style == "Грустная"


def test_characters_roundtrip_and_merge(tmp_path):
    from subreader.speech import characters

    (tmp_path / "config.yaml").write_text(
        "speech:\n  engine: qwen\n  speakers:\n    Джейсон: {voice: aidar, gender: male}\n", encoding="utf-8")
    characters.save(tmp_path / "characters.yaml", {
        "Джейсон": {"voice": "ryan", "style": "Спокойный, тихий"}, "Лусия": {"voice": "serena", "style": ""}, "": {}})
    assert characters.load(tmp_path / "characters.yaml") == {
        "Джейсон": {"voice": "ryan", "style": "Спокойный, тихий"}, "Лусия": {"voice": "serena"}}
    c = SpeechConfig.from_yaml(tmp_path / "config.yaml")
    assert c.speakers["Джейсон"] == {"voice": "ryan", "gender": "male", "style": "Спокойный, тихий"}
    assert c.speakers["Лусия"] == {"voice": "serena"}


def test_speakers_for_other_engine_keeps_gender():
    from subreader.speech import speakers_for

    sp = {"Джейсон": {"voice": "ryan", "style": "x"}, "Мия": {"voice": "baya"}}
    assert speakers_for(sp, ["aidar", "eugene"], ["baya"]) == {"Джейсон": {"gender": "male", "style": "x"},
                                                               "Мия": {"voice": "baya"}}
    assert speakers_for(sp, ["ryan"], ["serena"])["Мия"] == {"gender": "female"}


def test_speakers_for_keeps_clone_outside_pools():
    from subreader.speech import speakers_for

    sp = {"Джейсон": {"voice": "m_jason"}, "Мия": {"voice": "baya"}}
    out = speakers_for(sp, ["m_a"], ["f_a"], clones=True)
    assert out["Джейсон"] == {"voice": "m_jason"}
    assert out["Мия"] == {"gender": "female"}
    assert speakers_for(sp, ["aidar"], ["baya"])["Джейсон"] == {"gender": "male"}  # Silero


def test_voicelab_state_and_save(tmp_path, monkeypatch):
    from subreader.voicelab.__main__ import Lab

    (tmp_path / "config.yaml").write_text("speech:\n  engine: qwen\n", encoding="utf-8")
    lab = Lab(tmp_path / "config.yaml")
    lab.cfg.assignments_file = tmp_path / "voice_assignments.json"
    (tmp_path / "voice_assignments_qwen.json").write_text('{"работники": "ryan", "лусия": "serena"}', encoding="utf-8")
    lab.cfg.qwen.voice_dir = str(tmp_path / "voices")
    (tmp_path / "voices").mkdir()
    (tmp_path / "voices" / "f_new.wav").write_bytes(b"")
    from subreader.speech import characters

    characters.save(lab.chars_path, {"Лусия": {"voice": "f_lucia", "instructions": "Свой стиль."}})
    lab.save([{"name": "Лусия", "voice": "f_lucia", "style": "Весёлая"}])
    st = lab.state()
    # there is no instructions on the page - it was kept from the file
    assert st["characters"] == [{"name": "Лусия", "voice": "f_lucia", "style": "Весёлая",
                                 "instructions": "Свой стиль."}]
    assert st["seen"] == ["Работники"]  # Лусия is already among the characters
    assert {v["name"] for v in st["voices"] if v["main"]} == {"m_tovarisch_s", "f_lucia"}
    assert {"f_new": "female", "m_tovarisch_s": "male"}.items() <= {v["name"]: v["gender"] for v in st["voices"]}.items()
    assert st["ready"] is False


# --- pauses, pitch, character speed ---

def _speech_with_pauses():
    """0.4 s of silence, 0.5 s of tone, 0.8 s of silence, 0.5 s of tone, 0.3 s of silence."""
    z = lambda sec: np.zeros(int(sec * QWEN_RATE), dtype=np.int16)
    return np.concatenate([z(0.4), _tone(0.5), z(0.8), _tone(0.5), z(0.3)])


def test_pause_trimmer_shortens_pauses_streaming():
    from subreader.speech.tempo import PauseTrimmer

    x = _speech_with_pauses()
    tr = PauseTrimmer(QWEN_RATE, max_pause=0.15, lead=0.03)
    y = np.concatenate([tr.feed(x[i:i + 1777]) for i in range(0, len(x), 1777)] + [tr.flush()])
    # start 0.03 + tone 0.5 + pause 0.15 + tone 0.5 + tail 0.15
    assert len(y) / QWEN_RATE == pytest.approx(1.33, abs=0.03)
    assert np.abs(y[:int(0.05 * QWEN_RATE)]).max() > 0  # sound almost at once


def test_tempo_pitch_shift_keeps_duration():
    ts = TempoStream(QWEN_RATE, SR, 1.0, pitch=12)  # an octave up
    y = np.concatenate([ts.feed(_tone(2.0, hz=200.0)), ts.flush()])
    assert len(y) / SR == pytest.approx(2.0, rel=0.03)
    spec = np.abs(np.fft.rfft(y[SR // 4: SR // 4 + SR]))
    assert np.argmax(spec) == pytest.approx(400, abs=5)


def test_qwen_applies_character_speed(server):
    q = QwenTts(QwenConfig(port=server.port, start_server=False, max_pause_sec=0), sample_rate=SR,
                log=lambda m: None)
    a = q.synth("Привет.", "ryan", "100%", speed=1.25)
    assert len(a) / SR == pytest.approx(0.5 / 1.25, rel=0.05)


def test_engine_passes_character_params():
    tts = _StreamTts(n=1)
    tts.kw = []
    orig = tts.synth_stream

    def spy(text, voice, rate, **kw):
        tts.kw.append(kw)
        return orig(text, voice, rate, **kw)

    tts.synth_stream = spy
    eng, _, _ = _engine(tts, speakers={"Джейсон": {"voice": "ryan", "style": "Тихий", "pitch": -2, "speed": 1.1}})
    eng.say(Utterance(seq=1, text="Привет.", speaker="Джейсон"))
    eng.run_once()
    assert len(tts.kw) == 1 and callable(tts.kw[0].pop("ahead"))
    assert tts.kw == [{"style": "Тихий", "pitch": -2, "speed": 1.1}]


def test_engine_passes_character_instructions_and_temperature():
    tts = _StreamTts(n=1)
    tts.kw = []
    orig = tts.synth_stream

    def spy(text, voice, rate, **kw):
        tts.kw.append(kw)
        return orig(text, voice, rate, **kw)

    tts.synth_stream = spy
    eng, _, _ = _engine(tts, speakers={"Джейсон": {"voice": "ryan", "instructions": "Flat.", "temperature": 0}})
    eng.say(Utterance(seq=1, text="Привет.", speaker="Джейсон"))
    eng.run_once()
    tts.kw[0].pop("ahead")
    assert tts.kw == [{"instructions": "Flat.", "temperature": 0}]


def test_characters_numbers_roundtrip(tmp_path):
    from subreader.speech import characters

    f = tmp_path / "c.yaml"
    characters.save(f, {"Джейсон": {"voice": "ryan", "pitch": "-2", "speed": "1.10"},
                        "Мия": {"voice": "serena", "pitch": 0, "speed": 1}})
    assert characters.load(f) == {"Джейсон": {"voice": "ryan", "pitch": -2, "speed": 1.1}, "Мия": {"voice": "serena"}}
    characters.save(f, {"Джейсон": {"voice": "m_tovarisch", "instructions": " Flat. ", "temperature": "0"},
                        "Мия": {"voice": "f_lucia", "temperature": ""}})
    assert characters.load(f) == {"Джейсон": {"voice": "m_tovarisch", "instructions": "Flat.", "temperature": 0.0},
                                  "Мия": {"voice": "f_lucia"}}


def test_pause_trimmer_keeps_pauses_without_reserve():
    from subreader.speech.tempo import PauseTrimmer

    x = _speech_with_pauses()
    tr = PauseTrimmer(QWEN_RATE, max_pause=0.15, lead=0.03)
    y = np.concatenate([tr.feed(x, trim=False), tr.flush()])
    # the start is always trimmed, the 0.8 pause and 0.3 tail - whole
    assert len(y) / QWEN_RATE == pytest.approx(0.03 + 0.5 + 0.8 + 0.5 + 0.3, abs=0.03)


def test_qwen_keeps_pauses_when_player_is_starving(server):
    q = QwenTts(QwenConfig(port=server.port, start_server=False), sample_rate=SR, log=lambda m: None)
    starving = np.concatenate(list(q.synth_stream("Привет.", "ryan", "100%", ahead=lambda: 0.0)))
    plenty = np.concatenate(list(q.synth_stream("Привет.", "ryan", "100%", ahead=lambda: 5.0)))
    assert len(starving) == len(plenty)  # there are no pauses in the server's tone - the length is the same, the call does not fail


def test_lead_trimmer_cuts_silence_before_speech_streaming():
    from subreader.speech.tempo import LeadTrimmer

    x = _speech_with_pauses()  # 0.4 s of silence at the start
    tr = LeadTrimmer(QWEN_RATE, keep=0.03, max_cut=0.6)
    y = np.concatenate([tr.feed(x[i:i + 1777]) for i in range(0, len(x), 1777)] + [tr.flush()])
    # only the start is cut: 0.03 + 0.5 + 0.8 (the pause inside is untouched) + 0.5 + 0.3
    assert len(y) / QWEN_RATE == pytest.approx(0.03 + 0.5 + 0.8 + 0.5 + 0.3, abs=0.011)
    assert tr.cut_sec == pytest.approx(0.37, abs=0.011)
    assert np.abs(y[:int(0.05 * QWEN_RATE)]).max() > 0  # sound almost at once


def test_lead_trimmer_never_cuts_more_than_max():
    from subreader.speech.tempo import LeadTrimmer

    x = np.concatenate([np.zeros(QWEN_RATE, dtype=np.int16), _tone(0.5)])  # 1 s of silence
    tr = LeadTrimmer(QWEN_RATE, keep=0.03, max_cut=0.6)
    y = np.concatenate([tr.feed(x[i:i + 2400]) for i in range(0, len(x), 2400)] + [tr.flush()])
    assert tr.cut_sec == pytest.approx(0.6, abs=1e-6)
    assert len(y) == len(x) - int(0.6 * QWEN_RATE)


def test_lead_trimmer_keeps_speech_from_first_sample():
    from subreader.speech.tempo import LeadTrimmer

    x = _tone(0.5)
    tr = LeadTrimmer(QWEN_RATE)
    y = np.concatenate([tr.feed(x), tr.flush()])
    assert np.array_equal(y, x) and tr.cut_sec == 0


def test_qwen_cuts_lead_silence_by_default():
    s = _FakeServer(lead=0.48)
    try:
        q = QwenTts(QwenConfig(port=s.port, start_server=False), sample_rate=SR, log=lambda m: None)
        audio = np.concatenate(list(q.synth_stream("Привет.", "ryan", "100%")))
        assert len(audio) / SR == pytest.approx(0.03 + 0.5, abs=0.02)
        assert q.timing["lead_cut"] == pytest.approx(0.45, abs=0.011)
        off = QwenTts(QwenConfig(port=s.port, start_server=False, trim_lead=False), sample_rate=SR,
                      log=lambda m: None)
        audio = np.concatenate(list(off.synth_stream("Привет.", "ryan", "100%")))
        assert len(audio) / SR == pytest.approx(0.48 + 0.5, abs=0.02)
    finally:
        s.close()

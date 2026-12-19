"""Qwen settings: the speech.qwen section in config.yaml."""

from dataclasses import dataclass, field

QWEN_RATE = 24000
_CRISP_DIR = "%LOCALAPPDATA%/sub-reader/crispasr/crispasr-windows-x86_64-cuda126"
# cloning samples (<name>.wav + <name>.txt); the sandbox (playground.bat) edits and extends them too
VOICE_DIR = "%LOCALAPPDATA%/sub-reader/qwenlab/voices"
CONSENT = "Пользователь подтвердил право использовать голоса образцов (sub-reader)"


@dataclass
class QwenConfig:
    """The speech.qwen section in config.yaml."""

    port: int = 8091
    exe: str = f"{_CRISP_DIR}/crispasr.exe"
    # 1.7B Base - cloning from a sample (decision of 15.12.2026: all characters are clones); the spoken
    # "this is AI" at the start of a clone is turned off (the user's decision)
    server_args: list[str] = field(default_factory=lambda: [
        "--backend", "qwen3-tts-1.7b-base", "-m", "auto", "-l", "ru", "--speaker-identity", "synthetic",
        "--no-spoken-disclaimer", "--accept-marking-responsibility"])
    voice_dir: str | None = VOICE_DIR   # the server's --voice-dir; None - do not pass it (built-in voices)
    # a voice pack <name>_p.gguf next to the sample (tools/bake_voicepacks.py) - request it:
    # the server does not encode the sample on every voice change (measured: first byte ~0.55 s vs 1.2-1.5 s)
    use_packs: bool = True
    # which packs to look for, in order: _x - "voice fingerprint only" (tools/xvec_packs.py, the analog of
    # x_vector_only: first sound ~0.33 s instead of ~0.51; chosen by ear on 17.12.2026), _p - with the sample
    pack_suffixes: list[str] = field(default_factory=lambda: ["_x", "_p"])
    # a long phrase (from split_min_chars characters) - 2-3 requests at sentence boundaries (. ! ? ...
    # and the next one capitalized); it is not split at commas, dashes and spaces. Qwen synthesis slows down toward
    # the end of a long phrase (synthesis/audio 0.9 -> 1.2-1.6: jerks); the halves go smoothly (measured
    # tools/qwen_split_bench.py, 17.12.2026). 0 - do not split
    split_min_chars: int = 60
    split_max_parts: int = 3
    split_target_chars: int = 45   # a third part - only if splitting into parts of ~this length gives three
    split_min_part_chars: int = 15  # a shorter part ("Да уж...") is not separated
    # audio headroom before a phrase starts: the player does not start at once with the first chunk, but after this long
    # (synthesis finished earlier - at once). By the longest part after splitting: head_start_sec, and
    # from head_start_from_chars characters another head_start_per_char per character, no more than head_start_max_sec.
    # Measurements of 17.12.2026 (the headroom needed for gap-free sound): parts of 30-60 characters - 0.10-0.15 s,
    # one sentence of 87 characters - 0.55 s, 100 characters whole - up to 1.5 s (now split)
    head_start_sec: float = 0.15
    head_start_from_chars: int = 50
    head_start_per_char: float = 0.012
    head_start_max_sec: float = 1.0
    consent: str | None = CONSENT       # consent_attestation: without it the server does not clone
    # the spoken "this is AI" at the start of a clone: false - without it (needs --accept-marking-responsibility
    # on the server), None - do not pass the field
    spoken_disclaimer: bool | None = False
    # phrase length limit on the server (QWEN3_TTS_MAX_FRAMES, 80 ms frames): looping does not hold
    # the GPU for minutes; 0 - no limit
    max_frames: int = 250
    start_server: bool = True      # start the server if it does not respond
    # sampling temperature (the temperature request field); None - the server's own, the server also understands 0
    # as "its own". Measured 14.12.2026: lower is not smoother - with serena at 0.3-0.1 phrases drag, at 0.1
    # 5 of 24 loop (docs/qwen-tts-plan.md)
    temperature: float | None = None
    # a phrase longer than this (seconds per character, no less than max_len_min_sec) is looping: the sound
    # is cut off (the max_new_tokens field is ignored by server v0.8.59 for Qwen)
    max_len_sec_per_char: float = 0.2
    max_len_min_sec: float = 4.0
    # the character's manner from characters.yaml (style). Turned off: characters differ only in pitch
    # and tempo, every voice is even
    character_style: bool = False
    # the general style; a character may have its own (instructions in characters.yaml)
    instructions: str = "Speak quickly and calmly, in an even, neutral tone, without pauses."
    # the character's manner is appended to the general style: "<instructions> Character: <style>"
    # longer pauses are trimmed to this length; 0 - leave alone. Turned off 14.12.2026: with trimming
    # speech jerked inside phrases under OCR load (0.15 s was also too short by ear)
    max_pause_sec: float = 0.0
    lead_silence_sec: float = 0.03       # silence at the start of a phrase (~0.4 s in Qwen - this is sound latency)
    # cut the silence at the start of a phrase (~0.48 s in 1.7B Base clones), leave pauses inside alone;
    # do not cut more than lead_max_cut_sec - so as not to lose a quiet word start
    trim_lead: bool = True
    lead_max_cut_sec: float = 0.6
    # pauses are trimmed only while the player has this much audio in reserve: streaming synthesis is only a little
    # faster than speech, and without pauses (especially under OCR load) the player runs out of sound mid-word
    trim_min_ahead_sec: float = 0.6
    startup_timeout_sec: float = 300.0   # model loading on first run ~1 min
    request_timeout_sec: float = 5.0     # no sound for longer - an error, the phrase goes to Silero
    probe_timeout_sec: float = 2.0       # check whether the server responds (/v1/models)
    warmup_timeout_sec: float = 60.0     # warming up one voice at startup (the first request to a clone is slow)
    port_release_sec: float = 10.0       # how long to wait for the port to be released after closing the old server
    default_voice: str = "m_tovarisch_s"
    # pools of clone voices (sample names); a pitch shift is also possible: "m_tovarisch-2" (split_voice)
    # chosen by the user by ear on 15.12.2026; *_s - samples shortened to ~5-6 s (faster
    # first sound). Jason (m_jason) is in characters.yaml, not in the pool
    male: list[str] = field(default_factory=lambda: ["m_tovarisch_s", "m_vd_bass_s", "m_vd_young_s"])
    female: list[str] = field(default_factory=lambda: ["f_lucia", "f_vd_crisp_s", "f_vd_young_s"])
    # queue tempo for Qwen (exact multipliers; Silero's percentages are stepped)
    rate_normal: str = "120%"
    rate_fast: str = "135%"
    rate_xfast: str = "150%"

    @classmethod
    def from_dict(cls, d: dict | None) -> "QwenConfig":
        d = dict(d or {})
        c = cls()
        voices = d.pop("voices", None) or {}
        c.male = list(voices.get("male", c.male))
        c.female = list(voices.get("female", c.female))
        for k, v in d.items():
            if hasattr(c, k):
                setattr(c, k, v)
        return c

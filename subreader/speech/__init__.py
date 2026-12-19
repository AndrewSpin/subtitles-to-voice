"""Speech module: utterances -> voice -> Silero or Qwen3-TTS -> speakers. Contract: docs/speech-module.md."""

from typing import Callable

from .config import SpeechConfig
from .contract import SpeechEvent, Utterance
from .engine import QueuePolicy, SpeechEngine

__all__ = ["SpeechConfig", "SpeechEngine", "SpeechEvent", "Utterance", "QueuePolicy", "build_engine",
           "speakers_for"]


def build_engine(config: SpeechConfig,
                 on_event: Callable[[SpeechEvent], None] | None = None,
                 log: Callable[[str], None] = print) -> SpeechEngine:
    """Build an engine with a sound card. Silero loads in a few seconds.

    engine: qwen - Qwen3-TTS via the CrispASR server; the server starts in the background,
    and Silero speaks until it is ready (and if it fails). Readiness: engine.router.qwen.ready.
    """
    from dataclasses import replace

    from .player import AudioPlayer
    from .router import QwenSpeaker, SileroSpeaker, TtsRouter
    from .silero import SileroTts
    from .voices import VoiceResolver

    silero = SileroTts(model=config.model, model_dir=config.model_dir,
                       sample_rate=config.sample_rate, threads=config.threads,
                       volume=config.silero_volume)
    player = AudioPlayer(sample_rate=config.sample_rate, device=config.output_device,
                         keepalive_db=config.keepalive_db)
    player.start()
    policy = config.queue
    if config.engine == "qwen":
        from .qwen import QwenTts, voice_gender

        q = config.qwen
        qwen = QwenTts(q, sample_rate=config.sample_rate, log=log)
        qwen.warm_voices = [*q.male, *q.female, *(e["voice"] for e in config.speakers.values()
                                                  if (e or {}).get("voice") and voice_gender(e["voice"]))]
        qwen.start_async()
        voice_map = SileroSpeaker.build_voice_map({"male": q.male, "female": q.female},
                                                  {"male": config.male, "female": config.female})
        router = TtsRouter(SileroSpeaker(silero, voice_map, default_voice=config.default_voice),
                           QwenSpeaker(qwen, log=log))
        policy = replace(policy, rate_normal=q.rate_normal, rate_fast=q.rate_fast, rate_xfast=q.rate_xfast)
        male, female, default_voice = q.male, q.female, q.default_voice
        minor = {"patterns": config.silero_speakers, "pools": {"male": config.male, "female": config.female}}
        assignments = config.assignments_file
        if assignments is not None:  # Qwen has its own voices - its own assignments file
            assignments = assignments.with_name(assignments.stem + "_qwen" + assignments.suffix)
    else:
        router = TtsRouter(SileroSpeaker(silero, default_voice=config.default_voice))
        male, female, default_voice = config.male, config.female, config.default_voice
        minor = {"patterns": [], "pools": {}}
        assignments = config.assignments_file
    resolver = VoiceResolver(male=male, female=female, default_voice=default_voice,
                             speakers=speakers_for(config.speakers, male, female,
                                                   clones=config.engine == "qwen"),
                             assignments_path=assignments,
                             minor_patterns=minor["patterns"], minor_pools=minor["pools"])
    resolver.warmup()
    engine = SpeechEngine(router=router, player=player, resolver=resolver, policy=policy,
                          on_event=on_event)
    engine.start()
    return engine


def speakers_for(speakers: dict[str, dict], male: list[str], female: list[str],
                 clones: bool = False) -> dict[str, dict]:
    """A character's voice from another engine (aidar in Qwen, ryan in Silero) is replaced by this engine's voice of the same gender.

    clones: the Qwen engine with clones - any clone (m_... / f_...) is kept as is, even if it is not in the pools."""
    from .qwen import FEMALE_VOICES, MALE_VOICES, split_voice, voice_gender
    from .silero import VOICES as SILERO

    gender_of = {v: "male" for v in (*MALE_VOICES, *SILERO[:2])} | {v: "female" for v in (*FEMALE_VOICES, *SILERO[2:])}
    gender_of |= {v: g for name, e in speakers.items() if (v := (e or {}).get("voice"))
                  and (g := voice_gender(v))}
    gender_of |= {v: "male" for v in male} | {v: "female" for v in female}
    own = set(male) | set(female)
    out = {}
    for name, entry in speakers.items():
        entry = dict(entry or {})
        v = entry.get("voice")
        if v and v not in own and not (clones and split_voice(v)[0] not in SILERO and voice_gender(v)
                                        and split_voice(v)[0] not in (*MALE_VOICES, *FEMALE_VOICES)):
            entry.pop("voice")
            if v in gender_of:
                entry.setdefault("gender", gender_of[v])
        out[name] = entry
    return out

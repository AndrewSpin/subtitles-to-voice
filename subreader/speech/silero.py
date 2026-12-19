"""Silero v5 speech synthesis (Russian) on the CPU."""

import os
import re
from html import escape
from pathlib import Path

import numpy as np

VOICES = ("aidar", "eugene", "baya", "kseniya", "xenia")
RATES = ("x-slow", "slow", "medium", "fast", "x-fast")
_PERCENT = re.compile(r"^(\d{2,3})%$")
DEFAULT_MODEL_DIR = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "sub-reader" / "models"


class SileroTts:
    def __init__(self, model: str = "v5_6_ru", model_dir: str | Path = DEFAULT_MODEL_DIR,
                 sample_rate: int = 48000, threads: int = 4, device: str = "cpu",
                 volume: float = 1.0):
        import torch

        torch.set_num_threads(threads)
        self.sample_rate = sample_rate
        self.volume = volume
        path = Path(model_dir) / f"{model}.pt"
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.hub.download_url_to_file(f"https://models.silero.ai/models/tts/ru/{model}.pt", str(path))
        self._model = torch.package.PackageImporter(str(path)).load_pickle("tts_models", "model")
        self._model.to(torch.device(device))
        self.synth("Прогрев.", "xenia", "medium")  # the first call is always slow

    def synth(self, text: str, voice: str, rate: str) -> np.ndarray:
        """Mono float32 at self.sample_rate. The text must already be normalized."""
        if voice not in VOICES:
            raise ValueError(f"неизвестный голос Silero: {voice}")
        if rate not in RATES:
            m = _PERCENT.match(rate)
            if not m or not 50 <= int(m.group(1)) <= 300:
                raise ValueError(f"неизвестный темп: {rate} (x-slow..x-fast или 50%..300%)")
        if rate == "medium":
            audio = self._model.apply_tts(text=text, speaker=voice, sample_rate=self.sample_rate)
        else:
            ssml = f'<speak><prosody rate="{rate}">{escape(text)}</prosody></speak>'
            audio = self._model.apply_tts(ssml_text=ssml, speaker=voice, sample_rate=self.sample_rate)
        out = audio.cpu().numpy().astype(np.float32).reshape(-1)
        return out * np.float32(self.volume) if self.volume != 1.0 else out

"""Qwen3-TTS 1.7B Base voice packs for CrispASR: <name>.wav + <name>.txt -> <name>_p.gguf.

Why: the CrispASR server remembers the parsed sample of only the last voice and on every voice
change encodes the wav again (+0.6-0.9 s to the first sound). A pack stores the ready speaker
embedding and sample codes - the server just reads it (measured 15.12.2026: a voice change is free,
first byte ~0.55 s versus 1.2-1.46 s with a wav).

The format and method are as in CrispASR's bake-recipe.py (qwen3-tts-designed-voices-provenance.zip,
MIT): Qwen3TTSModel.create_voice_clone_prompt(x_vector_only_mode=False) on the original
F32 model on the CPU; tensors voicepack.spk.<name>.embd (F32, 2048) and
voicepack.code.<name>.codes (I32, N x 16).

Run in a separate environment (torch 2.6 CPU, qwen-tts 0.1.1, transformers 4.57.3, gguf 0.19):
    %LOCALAPPDATA%\\sub-reader\\packenv\\Scripts\\python.exe tools\\bake_voicepacks.py [name ...]
Without names - all m_* / f_* samples in the voices folder that have no pack yet (--force - again).
The model (~4.5 GB) is downloaded once into %LOCALAPPDATA%\\sub-reader\\packenv\\models.
"""

import argparse
import hashlib
import os
import sys
from pathlib import Path

LOCAL = Path(os.path.expandvars("%LOCALAPPDATA%")) / "sub-reader"
VOICES = LOCAL / "qwenlab" / "voices"
MODEL_DIR = LOCAL / "packenv" / "models" / "1.7b-base"
REPO, REVISION = "Qwen/Qwen3-TTS-12Hz-1.7B-Base", "fd4b254389122332181a7c3db7f27e918eec64e3"
DIM = 2048


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_model():
    import torch
    from huggingface_hub import snapshot_download
    from qwen_tts import Qwen3TTSModel

    torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))
    path = snapshot_download(REPO, revision=REVISION, local_dir=str(MODEL_DIR),
                             allow_patterns=["*.json", "*.safetensors", "*.txt", "speech_tokenizer/*"])
    print(f"Модель: {REPO}@{REVISION[:8]} (F32, процессор)", flush=True)
    return Qwen3TTSModel.from_pretrained(path, device_map="cpu", dtype=torch.float32,
                                        attn_implementation="eager")


def bake_one(model, name: str) -> Path:
    import numpy as np
    import soundfile as sf
    import torch
    from gguf import GGMLQuantizationType as Type, GGUFReader, GGUFWriter

    wav, txt = VOICES / f"{name}.wav", VOICES / f"{name}.txt"
    text = txt.read_text(encoding="utf-8").strip()
    audio, rate = sf.read(str(wav), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    with torch.inference_mode():
        prompt = model.create_voice_clone_prompt(ref_audio=(audio, rate), ref_text=text,
                                                 x_vector_only_mode=False)[0]
    speaker = np.ascontiguousarray(prompt.ref_spk_embedding.detach().cpu().float().numpy().reshape(-1))
    codes = np.ascontiguousarray(prompt.ref_code.detach().cpu().numpy().astype(np.int32))
    assert speaker.shape == (DIM,) and np.isfinite(speaker).all() and np.linalg.norm(speaker) > 0
    assert codes.ndim == 2 and codes.shape[1] == 16 and codes.shape[0] > 0
    assert codes.min() >= 0 and codes.max() < 2048

    pack_name = f"{name}_p"
    out = VOICES / f"{pack_name}.gguf"
    tmp = out.with_suffix(".tmp")
    w = GGUFWriter(str(tmp), arch="qwen3tts.voicepack")
    w.add_array("voicepack.names", [pack_name])
    w.add_array("voicepack.ref_texts", [text])
    w.add_string("voicepack.source_model", REPO)
    w.add_string("voicepack.source_revision", REVISION)
    w.add_uint32("voicepack.speaker_dimension", DIM)
    w.add_string(f"voicepack.reference.{pack_name}.sha256", sha(wav))
    w.add_string(f"voicepack.reference.{pack_name}.description", f"sub-reader: {wav.name}")
    w.add_string("crispasr.voice.speaker_identity", "unknown")
    # honestly: m_tovarisch, f_xenium5 etc. are recordings of people (LibriVox), m_vd_*/f_vd_*/f_lucia - VoiceDesign
    w.add_bool("crispasr.voice.cloned_from_recording", not (name.startswith(("m_vd_", "f_vd_")) or
                                                              name.startswith("f_lucia")))
    w.add_tensor(f"voicepack.spk.{pack_name}.embd", speaker, raw_dtype=Type.F32)
    w.add_tensor(f"voicepack.code.{pack_name}.codes", codes, raw_dtype=Type.I32)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    r = GGUFReader(str(tmp))  # check: exactly what was written was read back
    got = {t.name: np.asarray(t.data) for t in r.tensors}
    assert np.array_equal(got[f"voicepack.spk.{pack_name}.embd"].reshape(-1), speaker)
    assert np.array_equal(got[f"voicepack.code.{pack_name}.codes"].reshape(codes.shape), codes)
    del r, got
    os.replace(tmp, out)
    print(f"{out.name}: коды {codes.shape[0]}×16, |эмбеддинг| {np.linalg.norm(speaker):.2f}", flush=True)
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    names = a.names or sorted(p.stem for p in VOICES.glob("*.wav")
                              if p.stem.startswith(("m_", "f_")) and p.with_suffix(".txt").is_file())
    if not a.force:
        names = [n for n in names if not (VOICES / f"{n}_p.gguf").exists()]
    if not names:
        print("Все пакеты уже есть (--force — пересобрать).")
        return
    model = load_model()
    for n in names:
        try:
            bake_one(model, n)
        except Exception as e:  # noqa: BLE001 — one bad sample does not block the others
            print(f"{n}: ошибка {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()

"""Голосовые пакеты Qwen3-TTS 1.7B Base для CrispASR: <имя>.wav + <имя>.txt -> <имя>_p.gguf.

Зачем: сервер CrispASR помнит разобранный образец только последнего голоса и при каждой смене
голоса кодирует wav заново (+0,6–0,9 с к первому звуку). Пакет хранит уже готовые эмбеддинг
говорящего и коды образца — сервер его просто читает (замер 15.12.2026: смена голоса бесплатна,
первый байт ~0,55 с против 1,2–1,46 с у wav).

Формат и способ — как в bake-recipe.py CrispASR (qwen3-tts-designed-voices-provenance.zip,
MIT): Qwen3TTSModel.create_voice_clone_prompt(x_vector_only_mode=False) на оригинальной
F32-модели на процессоре; тензоры voicepack.spk.<имя>.embd (F32, 2048) и
voicepack.code.<имя>.codes (I32, N×16).

Запуск — в отдельном окружении (torch 2.6 CPU, qwen-tts 0.1.1, transformers 4.57.3, gguf 0.19):
    %LOCALAPPDATA%\\sub-reader\\packenv\\Scripts\\python.exe tools\\bake_voicepacks.py [имя ...]
Без имён — все образцы m_* / f_* в папке голосов, у которых пакета ещё нет (--force — заново).
Модель (~4,5 ГБ) скачивается один раз в %LOCALAPPDATA%\\sub-reader\\packenv\\models.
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
    # честно: m_tovarisch, f_xenium5 и т.п. — записи людей (LibriVox), m_vd_*/f_vd_*/f_lucia — VoiceDesign
    w.add_bool("crispasr.voice.cloned_from_recording", not (name.startswith(("m_vd_", "f_vd_")) or
                                                              name.startswith("f_lucia")))
    w.add_tensor(f"voicepack.spk.{pack_name}.embd", speaker, raw_dtype=Type.F32)
    w.add_tensor(f"voicepack.code.{pack_name}.codes", codes, raw_dtype=Type.I32)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    r = GGUFReader(str(tmp))  # проверка: прочиталось ровно то, что записали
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
        except Exception as e:  # noqa: BLE001 — один плохой образец не мешает остальным
            print(f"{n}: ошибка {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()

"""Packs of the "voice fingerprint only" kind (the analog of Qwen3-TTS x_vector_only_mode) from ready <name>_p.gguf.

The CrispASR server (v0.8.59-0.8.60) does not expose x_vector_only mode: it exists only in the library
(qwen3_tts_set_voice_prompt_xvec_only). The workaround: a pack <name>_x.gguf with the same speaker embedding,
sample codes of a single frame (the last frame of the sample) and the sample text "." - before the phrase
the model gets ~2 tokens instead of ~70-90 frames of the sample and its text. No model is needed.
Run (an environment with gguf): %LOCALAPPDATA%\\sub-reader\\packenv\\Scripts\\python.exe tools\\xvec_packs.py [name ...]
Without names - for all <name>_p.gguf. The program takes _x before _p (speech.qwen.pack_suffixes).
A new sample: first tools/bake_voicepacks.py (the _p pack), then this script.
"""
import os
import sys
from pathlib import Path

import numpy as np
from gguf import GGUFReader, GGUFWriter
from gguf.constants import GGMLQuantizationType as Type

VOICES = Path(os.path.expandvars("%LOCALAPPDATA%/sub-reader/qwenlab/voices"))


def make(name: str) -> Path:
    src = VOICES / f"{name}_p.gguf"
    r = GGUFReader(str(src))
    t = {x.name: np.asarray(x.data) for x in r.tensors}
    speaker = np.ascontiguousarray(t[f"voicepack.spk.{name}_p.embd"].reshape(-1).astype(np.float32))
    codes = t[f"voicepack.code.{name}_p.codes"].reshape(-1, 16).astype(np.int32)
    one = np.ascontiguousarray(codes[-1:])
    dim = speaker.shape[0]
    del r, t
    pack = f"{name}_x"
    out = VOICES / f"{pack}.gguf"
    tmp = out.with_suffix(".tmp")
    w = GGUFWriter(str(tmp), arch="qwen3tts.voicepack")
    w.add_array("voicepack.names", [pack])
    w.add_array("voicepack.ref_texts", ["."])
    w.add_uint32("voicepack.speaker_dimension", dim)
    w.add_string(f"voicepack.reference.{pack}.description", f"sub-reader: x-vector only from {src.name}")
    w.add_string("crispasr.voice.speaker_identity", "unknown")
    w.add_tensor(f"voicepack.spk.{pack}.embd", speaker, raw_dtype=Type.F32)
    w.add_tensor(f"voicepack.code.{pack}.codes", one, raw_dtype=Type.I32)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    os.replace(tmp, out)
    print(f"{out.name}: эмбеддинг {dim}, коды {codes.shape[0]} -> 1 кадр", flush=True)
    return out


if __name__ == "__main__":
    # by default - for all <name>_p.gguf packs in the voices folder
    for n in sys.argv[1:] or sorted(f.name[:-len("_p.gguf")] for f in VOICES.glob("*_p.gguf")):
        make(n)

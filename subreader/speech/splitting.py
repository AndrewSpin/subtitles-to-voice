"""Splitting a long phrase into parts at sentence ends (see docs/qwen-tts-plan.md)."""

import re
from itertools import combinations

_SENTENCE_END = re.compile(r"[.!?…]+[»\"”)]*\s+(?=[«\"„(—–-]?\s*[А-ЯЁA-Z0-9])")


def split_long(text: str, min_chars: int = 60, max_parts: int = 3, target_chars: int = 45,
               min_part_chars: int = 15) -> list[str]:
    """A long phrase into 2..max_parts parts only at sentence ends, parts as even as possible.

    A sentence end is . ! ? ... (with a quote or bracket), followed by a space and a capital letter or digit:
    "на... ну, ты понял" is not split. Parts shorter than min_part_chars ("Да уж...") are not separated - there is no gain
    in speed, and the intonation breaks. A short phrase or a single sentence - as is.
    """
    text = text.strip()
    if min_chars <= 0 or len(text) < min_chars or max_parts < 2:
        return [text]
    cuts = [m.end() for m in _SENTENCE_END.finditer(text)]
    if not cuts:
        return [text]
    want = max(2, min(max_parts, round(len(text) / max(1, target_chars))))
    best = None
    for k in range(1, min(want - 1, len(cuts)) + 1):
        for combo in combinations(cuts, k):
            bounds = [0, *combo, len(text)]
            lens = [len(text[a:b].strip()) for a, b in zip(bounds, bounds[1:])]
            if min(lens) < min_part_chars:
                continue
            longest = max(lens)
            key = (longest, k)  # more even; on a tie - fewer parts
            if best is None or key < best[0]:
                best = (key, bounds)
    if best is None:
        return [text]
    bounds = best[1]
    return [text[a:b].strip() for a, b in zip(bounds, bounds[1:]) if text[a:b].strip()]

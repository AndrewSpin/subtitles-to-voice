"""Персонажи: имя -> голос Qwen и описание манеры речи (characters.yaml, правится на странице голосов).

Формат:
    Джейсон: {voice: ryan, style: "Спокойный, меланхоличный, немногословный", pitch: -2, speed: 1.1}
    Лусия: {voice: serena, style: "Весёлая, задорная, эмоциональная"}

style дописывается к общему стилю speech.qwen.instructions; pitch — сдвиг высоты в полутонах
(тот же голос звучит ниже/выше — так из одного голоса получаются разные персонажи);
speed — множитель к общему темпу; instructions — свой стиль вместо общего speech.qwen.instructions;
temperature — своя температура Qwen.
"""

from pathlib import Path

HEADER = ("# Персонажи: имя -> голос Qwen, манера речи (дописывается к общему стилю),\n"
          "# pitch — высота в полутонах, speed — множитель темпа.\n"
          "# Файл пишет страница голосов (voices.bat); править руками тоже можно.\n")


def _clean(v: dict) -> dict:
    """voice, style — строки; pitch, speed — числа; пустые и нейтральные (0, 1) — не пишем."""
    out = {}
    for k in ("voice", "style", "instructions"):
        if v.get(k) and str(v[k]).strip():
            out[k] = str(v[k]).strip()
    for k, neutral in (("pitch", 0.0), ("speed", 1.0)):
        try:
            x = float(v.get(k))
        except (TypeError, ValueError):
            continue
        if abs(x - neutral) > 1e-6:
            out[k] = int(x) if x == int(x) else round(x, 2)
    try:
        out["temperature"] = round(float(v["temperature"]), 2) if v.get("temperature") not in (None, "") else None
    except (TypeError, ValueError):
        pass
    if out.get("temperature") is None:
        out.pop("temperature", None)
    return out


def load(path: str | Path) -> dict[str, dict]:
    p = Path(path)
    if not p.is_file():
        return {}
    import yaml

    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    out = {}
    for name, v in data.items():
        v = v or {}
        entry = _clean(v)
        if str(name).strip():
            out[str(name).strip()] = entry
    return out


def save(path: str | Path, characters: dict[str, dict]) -> None:
    import yaml

    clean = {}
    for name, v in characters.items():
        name = str(name).strip()
        if not name:
            continue
        clean[name] = _clean(v)
    body = yaml.safe_dump(clean, allow_unicode=True, sort_keys=False, default_flow_style=None, width=200)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(HEADER + body, encoding="utf-8")

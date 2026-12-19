"""Распознавание строк текста: RapidOCR, PP-OCRv5 eslav mobile."""

import numpy as np

from .config import VisionConfig


def _no_spinning() -> None:
    """Потоки onnxruntime между запусками ждут активно (крутятся) и держат ядра занятыми —
    у RapidOCR это не настраивается, поэтому дописываем в его параметры сессии."""
    from rapidocr.inference_engine.onnxruntime import main as ort_main

    if getattr(ort_main.OrtInferSession, "_subreader_patched", False):
        return
    orig = ort_main.OrtInferSession._init_sess_opts

    def init(cfg):
        opts = orig(cfg)
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
        return opts

    ort_main.OrtInferSession._init_sess_opts = staticmethod(init)
    ort_main.OrtInferSession._subreader_patched = True


def make_engine(cfg: VisionConfig | None = None):
    """RapidOCR: детектор строк (det_model, кадр уменьшается до det_side по большей
    стороне) и распознавание PP-OCRv5 eslav mobile. Один движок на детектор и OCR."""
    from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR

    cfg = cfg or VisionConfig()
    if not cfg.ocr_spinning:
        _no_spinning()
    engine = RapidOCR(params={
        "EngineConfig.onnxruntime.intra_op_num_threads": int(cfg.ocr_threads or -1),
        "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        "Det.ocr_version": OCRVersion(cfg.det_model),
        "Det.model_type": ModelType.MOBILE,
        "Det.limit_type": "max",
        "Det.limit_side_len": cfg.det_side,
        "Rec.lang_type": LangRec.ESLAV,
        "Rec.ocr_version": OCRVersion.PPOCRV5,
        "Rec.model_type": ModelType.MOBILE,
        "Global.log_level": "error",
    })
    # прогрев: первый вызов заметно медленнее
    engine(np.full((160, 1400, 3), 40, np.uint8), use_det=True, use_cls=False, use_rec=False)
    engine(np.full((48, 200, 3), 255, np.uint8), use_det=False, use_cls=False, use_rec=True)
    return engine


def make_recognizer(cfg: VisionConfig, engine=None, log=print):
    """Распознавание строк по cfg.ocr_engine: "windows" — встроенный OCR Windows
    (быстрее в ~7 раз, winocr.py), "rapid" — RapidOCR eslav. Windows OCR недоступен —
    RapidOCR. engine — уже созданный RapidOCR (общий с детектором строк)."""
    if cfg.ocr_engine == "windows":
        try:
            from .winocr import WindowsRecognizer

            return WindowsRecognizer(cfg.ocr_lang)
        except Exception as e:  # нет пакетов winrt, не Windows, нет языка ru
            log(f"Windows OCR недоступен ({e}): распознаёт RapidOCR")
    elif cfg.ocr_engine != "rapid":
        log(f"vision.ocr_engine: неизвестно «{cfg.ocr_engine}», распознаёт RapidOCR")
    return Recognizer(cfg, engine)


class Recognizer:
    def __init__(self, cfg: VisionConfig | None = None, engine=None):
        self.cfg = cfg or VisionConfig()
        self.engine = engine if engine is not None else make_engine(self.cfg)

    def recognize(self, lines: list[np.ndarray]) -> list[tuple[str, float]]:
        """Текст и уверенность по каждой строке; слабые и пустые результаты отброшены."""
        out = []
        for ln in lines:
            r = self.engine(ln, use_det=False, use_cls=False, use_rec=True)
            if not r.txts or not r.txts[0] or not r.txts[0].strip():
                continue
            score = float(r.scores[0])
            if score < self.cfg.min_score:
                continue
            out.append((r.txts[0].strip(), score))
        return out

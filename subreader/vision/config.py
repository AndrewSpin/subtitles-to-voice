"""Настройки модуля зрения (секция vision в config.yaml). Все пороги — здесь."""

from dataclasses import dataclass, fields
from pathlib import Path


@dataclass
class VisionConfig:
    # --- где искать ---
    roi: tuple[float, float, float, float] | None = None  # область поиска (доли кадра x0, y0, x1, y1), задаётся при запуске; задана — search_from не действует
    search_from: float = 0.5          # искать строки в кадре ниже этой доли высоты
    # --- текст в найденных строках ---
    text_over_median: int = 45        # текст: ярче местного фона плашки на столько
    text_bg_kernel: int = 21          # окно оценки фона, px (больше толщины штриха буквы)
    line_min_height: int = 14         # мин. высота строки текста, px (и для детектора: мельче — не субтитр)
    # --- детектор изменений ---
    sig_size: tuple[int, int] = (96, 12)   # размер уменьшенной маски текста (ширина, высота)
    sig_dilate: int = 3               # ядро расширения маски перед уменьшением, px
    change_threshold: float = 0.25    # доля отличающихся ячеек маски (от занятых), чтобы счесть текст новым
    geometry_tolerance: float = 0.015 # допуск сдвига/размера плашки, доля размера кадра
    stable_frames: int = 3            # сколько кадров без изменений до SETTLED
    # обрабатывать не чаще стольких кадров в секунду (лишние пропускаются, с камеры — даже не
    # декодируются); 0 — без предела. Замер 15.12.2026: 15 и 30 кадр/с замедляют «устоялось»
    # со 114 до 220–480 мс и теряют реплики, а процессор экономит ocr_threads — поэтому выключено
    max_fps: float = 0.0
    # --- распознавание ---
    det_model: str = "PP-OCRv4"       # детектор строк RapidOCR (mobile): PP-OCRv4 (29 мс на кадр) или PP-OCRv5 (37 мс), качество на наших кадрах одинаковое
    det_side: int = 480               # область уменьшается до стольких px по большей стороне перед детектором (640: дольше, не точнее)
    # потоки onnxruntime на один запуск детектора/OCR; -1 — все ядра (как у RapidOCR по умолчанию).
    # Замер 15.12.2026 на видео: все ядра — 7,7 ядра из 8 занято, 34 мс на кадр; 2 потока без
    # активного ожидания — 2,3 ядра, 32 мс на кадр, «устоялось» и реплики те же; 4 потока — 2,9 ядра
    ocr_threads: int = 2
    ocr_spinning: bool = False        # True — потоки ждут активно (как у onnxruntime по умолчанию)
    # чем читать найденные строки: "windows" — встроенный OCR Windows (8,5 мс на субтитр против
    # 66 мс, замер 17.12.2026, tools/winocr_bench.py; уверенности не отдаёт — min_score не действует)
    # или "rapid" — RapidOCR PP-OCRv5 eslav. Строки в обоих случаях ищет детектор RapidOCR.
    ocr_engine: str = "windows"
    ocr_lang: str = "ru"              # язык Windows OCR (нужен языковой пакет OCR в Windows)
    # распаковывать с карты захвата / IP Webcam только область поиска (libjpeg-turbo): полоса
    # субтитров ~5 мс вместо ~10 мс целиком; без turbojpeg.dll — целиком, как раньше
    decode_roi: bool = True
    turbojpeg_dll: str = ""           # пусто — %LOCALAPPDATA%\sub-reader\turbojpeg\turbojpeg.dll
    full_frame_every: int = 15        # с --show: раз в столько кадров распаковать целиком (фон окна)
    # Early OCR: after a change, from the frame where the signature has not changed for
    # early_ocr_min_stable frames in a row, read the lines on every frame; when the text equals the
    # previous frame's, the subtitle is settled and we do not wait for stable_frames. No match before
    # stable_frames: same as without the flag. Off: needs measuring on a recording
    early_ocr: bool = False
    early_ocr_min_stable: int = 1
    min_score: float = 0.8            # ниже — строку отбрасываем (мусор на кадрах в момент появления плашки: 0.4–0.83, нормальные строки ≥ 0.86)

    @classmethod
    def from_dict(cls, d: dict | None) -> "VisionConfig":
        d = d or {}
        c = cls()
        for f in fields(cls):
            if f.name in d:
                v = d[f.name]
                setattr(c, f.name, tuple(v) if isinstance(v, list) else v)
        return c

    @classmethod
    def from_yaml(cls, path: str | Path) -> "VisionConfig":
        p = Path(path)
        if not p.is_file():
            return cls()
        import yaml

        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        return cls.from_dict(data.get("vision") or {})

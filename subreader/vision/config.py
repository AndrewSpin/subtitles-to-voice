"""Настройки модуля зрения (секция vision в config.yaml). Все пороги — здесь."""

from dataclasses import dataclass, fields
from pathlib import Path


@dataclass
class VisionConfig:
    # --- плашка субтитров (OpenCV HSV: тон 0-179, остальное 0-255) ---
    box_hsv_low: tuple[int, int, int] = (112, 70, 80)
    box_hsv_high: tuple[int, int, int] = (130, 160, 205)  # яркость шире измеренных 170: левый край плашки светлее
    # мягкий диапазон: края уже найденной плашки (камера видит их другим оттенком)
    box_grow_low: tuple[int, int, int] = (104, 60, 70)
    box_grow_high: tuple[int, int, int] = (132, 170, 215)
    roi: tuple[float, float, float, float] | None = None  # область поиска (доли кадра x0, y0, x1, y1), задаётся при запуске; задана — search_from не действует
    search_from: float = 0.5          # искать плашки в кадре ниже этой доли высоты
    analysis_scale: float = 0.5       # масштаб кадра для поиска плашек
    row_fill: float = 0.12            # доля ширины с цветом плашки, чтобы строка считалась плашкой
    row_min_height: int = 30          # мин. высота плашки, px (в масштабе анализа)
    row_max_gap: int = 6              # допустимый разрыв по вертикали, px
    letter_fill: float = 0.03         # ширина заливки букв при поиске щели между плашками, доля ширины кадра
    max_box_height: float = 0.3       # плашка выше этой доли кадра — панель меню (3 строки субтитра ≈ 0,22)
    row_split_ratio: float = 0.3      # строка беднее соседей сверху и снизу в столько раз — щель между плашками
    col_fill: float = 0.35            # доля высоты полосы с цветом плашки для столбца
    col_min_width: float = 0.08       # мин. ширина плашки, доля ширины кадра
    col_max_gap: float = 0.03         # допустимый разрыв по горизонтали, доля ширины кадра
    deskew: bool = True               # выравнивать наклон камеры по нижнему краю плашки
    tilt_every: int = 10              # оценивать наклон раз в столько кадров
    # --- текст внутри плашки ---
    text_min_v: int = 170             # яркость, выше которой пиксель — текст
    text_over_median: int = 45        # текст: ярче местного фона плашки на столько
    text_bg_kernel: int = 21          # окно оценки фона, px (больше толщины штриха буквы)
    line_min_pixels: int = 3          # мин. число пикселей текста в строке пикселей
    line_min_height: int = 14         # мин. высота строки текста, px (и для детектора: мельче — не субтитр)
    line_max_gap: int = 2             # разрыв внутри строки текста, px
    line_pad: float = 0.3             # отступ вокруг строки, доля её высоты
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
    # 66 мс, замер 17.12.2026, poc/winocr_bench.py; уверенности не отдаёт — min_score не действует)
    # или "rapid" — RapidOCR PP-OCRv5 eslav. Строки в обоих случаях ищет детектор RapidOCR.
    ocr_engine: str = "windows"
    ocr_lang: str = "ru"              # язык Windows OCR (нужен языковой пакет OCR в Windows)
    # распаковывать с карты захвата / IP Webcam только область поиска (libjpeg-turbo): полоса
    # субтитров ~5 мс вместо ~10 мс целиком; без turbojpeg.dll — целиком, как раньше
    decode_roi: bool = True
    turbojpeg_dll: str = ""           # пусто — %LOCALAPPDATA%\sub-reader\turbojpeg\turbojpeg.dll
    full_frame_every: int = 15        # с --show: раз в столько кадров распаковать целиком (фон окна)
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

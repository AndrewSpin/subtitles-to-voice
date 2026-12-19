"""Распаковка JPEG-кадра с камеры: целиком или только область поиска субтитров.

Карта захвата и IP Webcam присылают каждый кадр готовым JPEG. Целиком 1920x1080 он
распаковывается ~10 мс; полоса субтитров внизу кадра (20 % высоты) через libjpeg-turbo
(tj3SetCroppingRegion) — ~5 мс: строки ниже области не трогаются вовсе, выше — только
разбираются без пересчёта в пиксели (замер 17.12.2026 на кадрах 1080p в формате карты:
целиком 10,5 мс через OpenCV, полоса 5,1 мс, всё ниже 30 % высоты 8,0 мс).

Чтобы координаты не менялись, область распаковывается прямо в «холст» размером с кадр:
остальной холст хранит последний целиком распакованный кадр (для окна --show и выбора
области). Холст переиспользуется: кадр, отданный раньше, перезаписывается следующим —
обработчик должен закончить с кадром до того, как попросит следующий (так и есть: всё
в одном потоке).

Без turbojpeg.dll (или decode_roi: false) — как раньше, cv2.imdecode целиком.
"""

import ctypes as C
import os
from pathlib import Path

import cv2
import numpy as np

from .roi import roi_pixels

_TJINIT_DECOMPRESS = 1
_TJPARAM_SUBSAMP, _TJPARAM_JPEGWIDTH, _TJPARAM_JPEGHEIGHT = 4, 5, 6
_TJPF_BGR = 1
_TJERR_WARNING = 0
# ширина блока (iMCU) по TJSAMP_*: 444, 422, 420, GRAY, 440, 411, 441
_MCU_WIDTH = {0: 8, 1: 16, 2: 16, 3: 8, 4: 8, 5: 32, 6: 8}
_MARGIN = 16  # px вокруг области


def default_dll() -> Path:
    return Path(os.environ.get("LOCALAPPDATA", "")) / "sub-reader" / "turbojpeg" / "turbojpeg.dll"


class _Region(C.Structure):
    _fields_ = [("x", C.c_int), ("y", C.c_int), ("w", C.c_int), ("h", C.c_int)]


class TurboJpeg:
    """Минимальная обёртка TurboJPEG 3 (libjpeg-turbo ≥ 3.0) через ctypes. Один поток."""

    def __init__(self, dll: str | Path):
        lib = C.CDLL(str(dll))
        lib.tj3Init.restype = C.c_void_p
        lib.tj3Init.argtypes = [C.c_int]
        lib.tj3DecompressHeader.argtypes = [C.c_void_p, C.c_char_p, C.c_size_t]
        lib.tj3Get.argtypes = [C.c_void_p, C.c_int]
        lib.tj3SetCroppingRegion.argtypes = [C.c_void_p, _Region]
        lib.tj3Decompress8.argtypes = [C.c_void_p, C.c_char_p, C.c_size_t, C.c_void_p, C.c_int, C.c_int]
        lib.tj3GetErrorCode.argtypes = [C.c_void_p]
        lib.tj3Destroy.argtypes = [C.c_void_p]
        self._lib = lib
        self._h = lib.tj3Init(_TJINIT_DECOMPRESS)
        if not self._h:
            raise OSError("tj3Init не удался")

    def __del__(self):
        h, self._h = getattr(self, "_h", None), None
        if h:
            self._lib.tj3Destroy(h)

    def _ok(self, rc: int) -> bool:
        # предупреждение (битый хвост пакета и т. п.) — картинка всё равно есть
        return rc == 0 or self._lib.tj3GetErrorCode(self._h) == _TJERR_WARNING

    def header(self, buf: bytes) -> tuple[int, int, int] | None:
        """(ширина, высота, ширина блока) или None, если это не JPEG."""
        if self._lib.tj3DecompressHeader(self._h, buf, len(buf)) != 0:
            return None
        sub = self._lib.tj3Get(self._h, _TJPARAM_SUBSAMP)
        return (self._lib.tj3Get(self._h, _TJPARAM_JPEGWIDTH), self._lib.tj3Get(self._h, _TJPARAM_JPEGHEIGHT),
                _MCU_WIDTH.get(sub, 32))

    def decode_into(self, buf: bytes, out: np.ndarray, x: int = 0, y: int = 0,
                    w: int = 0, h: int = 0) -> bool:
        """Распаковать область (x, y, w, h) кадра в out[y:y+h, x:x+w] (out — BGR размером с кадр).
        w = h = 0 — целиком. x должен быть кратен ширине блока. Сначала header()."""
        if self._lib.tj3SetCroppingRegion(self._h, _Region(x, y, w, h)) != 0:
            return False
        pitch = out.strides[0]
        ptr = out.ctypes.data + y * pitch + x * 3
        return self._ok(self._lib.tj3Decompress8(self._h, buf, len(buf), ptr, pitch, _TJPF_BGR))


def load_turbojpeg(dll: str | Path | None = None, log=print) -> TurboJpeg | None:
    path = Path(dll) if dll else default_dll()
    if not path.is_file():
        log(f"turbojpeg.dll не найдена ({path}): кадр распаковывается целиком")
        return None
    try:
        return TurboJpeg(path)
    except (OSError, AttributeError) as e:  # AttributeError — старая libjpeg-turbo без tj3*
        log(f"turbojpeg.dll не загрузилась ({e}): кадр распаковывается целиком")
        return None


def _cv2_decode(buf: bytes) -> np.ndarray | None:
    return cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)


class FrameDecoder:
    """JPEG -> кадр BGR. roi (доли кадра x0, y0, x1, y1) задаёт программа: если задана,
    распаковывается только она (в холст размером с кадр), иначе кадр целиком.
    full_every > 0 — раз в столько кадров целиком (свежий фон для окна --show);
    request_full() — следующий кадр целиком (перед выбором области мышью)."""

    def __init__(self, tj: TurboJpeg | None = None, full_every: int = 0):
        self.tj = tj
        self.full_every = full_every
        self.roi: tuple[float, float, float, float] | None = None
        self._canvas: np.ndarray | None = None
        self._since_full = 0
        self._want_full = False

    def request_full(self) -> None:
        self._want_full = True

    def __call__(self, buf: bytes) -> np.ndarray | None:
        if self.tj is None:
            return _cv2_decode(buf)
        hdr = self.tj.header(buf)
        if hdr is None:
            return None
        W, H, mcu = hdr
        canvas = self._canvas
        full = (self.roi is None or self._want_full or canvas is None or canvas.shape[:2] != (H, W)
                or (self.full_every > 0 and self._since_full + 1 >= self.full_every))
        if full:
            # новый холст: кадр, отданный раньше, остаётся целым
            canvas = np.empty((H, W, 3), np.uint8)
            if not self.tj.decode_into(buf, canvas):
                return None
            self._canvas, self._since_full, self._want_full = canvas, 0, False
            return canvas
        x0, y0, x1, y1 = roi_pixels(canvas.shape, self.roi)
        # запас в блок с каждой стороны: на краю вырезки цвет восстанавливается без соседей
        # и крайние пиксели отличаются (до ~20 уровней) — пусть это будут пиксели вне области
        x0, y0 = max(0, x0 - _MARGIN), max(0, y0 - _MARGIN)
        x1, y1 = min(W, x1 + _MARGIN), min(H, y1 + _MARGIN)
        x0 -= x0 % mcu
        if x1 <= x0 or y1 <= y0:
            return canvas
        if not self.tj.decode_into(buf, canvas, x0, y0, x1 - x0, y1 - y0):
            return None
        self._since_full += 1
        return canvas

"""Line recognition with the built-in Windows OCR (Windows.Media.Ocr, winrt-* packages).

Measured 17.12.2026 (tools/winocr_bench.py, 22 phone frames): lines of one subtitle -
8.5 ms median / 16 ms p95 versus 66 / 110 ms for RapidOCR eslav (2 threads), several times
less CPU. Utterances are read just as well; all-caps button labels are worse (they are filtered
by text.drop_caps_lines). Windows gives no per-line confidence - min_score has no effect.

The lines are still found by the RapidOCR detector; cropped and straightened
lines arrive here. The OCR language pack ru is needed (Settings -> Language; check:
OcrEngine.available_recognizer_languages).
"""

import asyncio

import cv2
import numpy as np


class WindowsRecognizer:
    """recognize(lines) -> [(text, 1.0)], like Recognizer. Call from one thread."""

    def __init__(self, lang: str = "ru"):
        from winrt.windows.globalization import Language
        from winrt.windows.graphics.imaging import BitmapPixelFormat, SoftwareBitmap
        from winrt.windows.media.ocr import OcrEngine
        from winrt.windows.storage.streams import DataWriter

        self._SoftwareBitmap, self._BGRA8, self._DataWriter = SoftwareBitmap, BitmapPixelFormat.BGRA8, DataWriter
        self._engine = OcrEngine.try_create_from_language(Language(lang))
        if self._engine is None:
            raise RuntimeError(f"в Windows нет языкового пакета OCR «{lang}»")
        self._loop = asyncio.new_event_loop()
        self.read(np.full((48, 200, 3), 255, np.uint8))  # warm-up

    def _bitmap(self, img: np.ndarray):
        bgra = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
        w = self._DataWriter()
        w.write_bytes(bgra.tobytes())
        return self._SoftwareBitmap.create_copy_from_buffer(
            w.detach_buffer(), self._BGRA8, bgra.shape[1], bgra.shape[0])

    async def _recognize(self, img: np.ndarray):
        return await self._engine.recognize_async(self._bitmap(img))

    def read(self, img: np.ndarray) -> str:
        """All the text of an image; several found lines - joined with a space."""
        res = self._loop.run_until_complete(self._recognize(img))
        return " ".join(ln.text for ln in res.lines).strip()

    def recognize(self, lines: list[np.ndarray]) -> list[tuple[str, float]]:
        out = []
        for ln in lines:
            if ln.shape[0] < 2 or ln.shape[1] < 2:
                continue
            txt = self.read(ln)
            if txt:
                out.append((txt, 1.0))
        return out

    def close(self) -> None:
        self._loop.close()

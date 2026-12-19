"""Распознавание строк встроенным OCR Windows (Windows.Media.Ocr, пакеты winrt-*).

Замер 17.12.2026 (tools/winocr_bench.py, 22 кадра с телефона): строки одного субтитра —
8,5 мс медиана / 16 мс p95 против 66 / 110 мс у RapidOCR eslav (2 потока), процессора
в разы меньше. Реплики читаются так же; заглавные надписи кнопок — хуже (их отсекает
text.drop_caps_lines). Уверенности по строке Windows не отдаёт — min_score не действует.

Строки по-прежнему находит детектор RapidOCR; сюда приходят вырезанные и выпрямленные
строки. Нужен языковой пакет OCR ru (Параметры → Язык; проверка:
OcrEngine.available_recognizer_languages).
"""

import asyncio

import cv2
import numpy as np


class WindowsRecognizer:
    """recognize(строки) -> [(текст, 1.0)], как Recognizer. Вызывать из одного потока."""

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
        self.read(np.full((48, 200, 3), 255, np.uint8))  # прогрев

    def _bitmap(self, img: np.ndarray):
        bgra = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
        w = self._DataWriter()
        w.write_bytes(bgra.tobytes())
        return self._SoftwareBitmap.create_copy_from_buffer(
            w.detach_buffer(), self._BGRA8, bgra.shape[1], bgra.shape[0])

    async def _recognize(self, img: np.ndarray):
        return await self._engine.recognize_async(self._bitmap(img))

    def read(self, img: np.ndarray) -> str:
        """Весь текст картинки; несколько найденных строк — через пробел."""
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

"""Не давать Windows уходить в сон и гасить экран, пока программа работает.

SetThreadExecutionState с ES_CONTINUOUS действует, пока поток не снимет флаги или не завершится
(вместе с процессом), поэтому вызывать из главного потока. Закрытие крышки ноутбука это не отменяет.
"""

import ctypes
import sys

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
ES_DISPLAY_REQUIRED = 0x00000002


def _set(flags: int) -> bool:
    if sys.platform != "win32":
        return False
    return ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint32(flags)) != 0


def keep_awake() -> bool:
    """Запретить сон и отключение экрана. True — Windows приняла запрос."""
    return _set(ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED)


def allow_sleep() -> None:
    """Вернуть обычные настройки питания."""
    _set(ES_CONTINUOUS)

"""Keep Windows from going to sleep or turning off the screen while the program is running.

SetThreadExecutionState with ES_CONTINUOUS stays in effect until the thread clears the flags or ends
(together with the process), so call it from the main thread. Closing the laptop lid does not cancel this.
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
    """Prevent sleep and screen turn-off. True - Windows accepted the request."""
    return _set(ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED)


def allow_sleep() -> None:
    """Restore the normal power settings."""
    _set(ES_CONTINUOUS)

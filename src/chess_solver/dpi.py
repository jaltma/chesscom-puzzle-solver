"""Windows DPI awareness initialization.

Must be called before creating any Tk window, mss capture instance, or Win32
mouse call so captured pixel coordinates and mouse coordinates match 1:1 in
physical pixels across scaled and multi-monitor displays.
"""

from __future__ import annotations

import ctypes
import sys

_DPI_INITIALIZED = False


def enable_dpi_awareness() -> bool:
    """Enable Per-Monitor v2 DPI awareness on Windows.

    Returns True if DPI awareness was successfully enabled (or already active),
    False on non-Windows platforms or if all Win32 calls failed.
    """
    global _DPI_INITIALIZED
    if _DPI_INITIALIZED:
        return True
    if sys.platform != "win32":
        _DPI_INITIALIZED = True
        return False

    user32 = ctypes.windll.user32
    # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = (DPI_AWARENESS_CONTEXT)-4
    try:
        user32.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        user32.SetProcessDpiAwarenessContext.restype = ctypes.c_bool
        if user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
            _DPI_INITIALIZED = True
            return True
    except (AttributeError, OSError):
        pass

    # Fallback: PROCESS_PER_MONITOR_DPI_AWARE = 2
    try:
        shcore = ctypes.windll.shcore
        if shcore.SetProcessDpiAwareness(2) == 0:
            _DPI_INITIALIZED = True
            return True
    except (AttributeError, OSError):
        pass

    # Final fallback: system-wide DPI awareness
    try:
        if user32.SetProcessDPIAware():
            _DPI_INITIALIZED = True
            return True
    except (AttributeError, OSError):
        pass

    return False

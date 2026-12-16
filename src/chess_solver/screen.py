"""High-speed thread-safe screen capture via mss."""

from __future__ import annotations

import threading

import mss
import numpy as np

from chess_solver.config import BoardRegion


class ScreenCapturer:
    """Thread-safe wrapper around `mss.mss()`.

    On Windows, `mss` binds GDI device contexts per thread, so each worker
    thread lazily owns its own `mss` instance via `threading.local()`.
    """

    def __init__(self) -> None:
        self._local = threading.local()

    def _get_sct(self) -> mss.mss:
        sct = getattr(self._local, "sct", None)
        if sct is None:
            sct = mss.mss()
            self._local.sct = sct
        return sct

    def list_monitors(self) -> list[dict]:
        """Return monitor descriptors reported by mss (index 0 = virtual desktop)."""
        return list(self._get_sct().monitors)

    def grab_virtual_screen(self) -> tuple[np.ndarray, int, int]:
        """Capture the entire virtual desktop as an RGB array plus `(offset_x, offset_y)`.

        Multi-monitor setups on Windows can have negative `left` or `top` offsets
        for monitors positioned left of or above the primary monitor.
        """
        sct = self._get_sct()
        mon = sct.monitors[0]
        raw = sct.grab(mon)
        bgra = np.asarray(raw, dtype=np.uint8)
        # Drop alpha and reorder BGRA -> RGB cleanly.
        rgb = np.ascontiguousarray(bgra[:, :, 2::-1])
        return rgb, int(mon["left"]), int(mon["top"])

    def grab_monitors(self) -> list[tuple[np.ndarray, int, int]]:
        """Capture each physical monitor individually as `(rgb, left, top)`.

        Avoids dead void pixels and monitor-seam artifacts on multi-monitor setups.
        """
        sct = self._get_sct()
        monitors = sct.monitors[1:] if len(sct.monitors) > 1 else [sct.monitors[0]]
        captures: list[tuple[np.ndarray, int, int]] = []
        for mon in monitors:
            raw = sct.grab(mon)
            bgra = np.asarray(raw, dtype=np.uint8)
            rgb = np.ascontiguousarray(bgra[:, :, 2::-1])
            captures.append((rgb, int(mon["left"]), int(mon["top"])))
        return captures

    def grab_region(self, region: BoardRegion) -> np.ndarray:
        """Capture a specific `BoardRegion` as a contiguous RGB `H x W x 3` array."""
        sct = self._get_sct()
        bbox = {
            "left": int(region.left),
            "top": int(region.top),
            "width": int(region.size),
            "height": int(region.size),
        }
        raw = sct.grab(bbox)
        bgra = np.asarray(raw, dtype=np.uint8)
        return np.ascontiguousarray(bgra[:, :, 2::-1])

    def grab_bbox(
        self, left: int, top: int, width: int, height: int
    ) -> tuple[np.ndarray, int, int] | None:
        """Capture an arbitrary screen box clamped to virtual desktop bounds."""
        sct = self._get_sct()
        mon = sct.monitors[0]
        vx0 = int(mon["left"])
        vy0 = int(mon["top"])
        vx1 = vx0 + int(mon["width"])
        vy1 = vy0 + int(mon["height"])

        x0 = max(vx0, int(left))
        y0 = max(vy0, int(top))
        x1 = min(vx1, int(left + width))
        y1 = min(vy1, int(top + height))
        if x1 - x0 < 16 or y1 - y0 < 16:
            return None

        raw = sct.grab({"left": x0, "top": y0, "width": x1 - x0, "height": y1 - y0})
        bgra = np.asarray(raw, dtype=np.uint8)
        rgb = np.ascontiguousarray(bgra[:, :, 2::-1])
        return rgb, x0, y0

    def close(self) -> None:
        """Close the current thread's mss instance if open."""
        sct = getattr(self._local, "sct", None)
        if sct is not None:
            try:
                sct.close()
            except Exception:
                pass
            self._local.sct = None

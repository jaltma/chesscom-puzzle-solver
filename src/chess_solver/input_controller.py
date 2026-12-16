"""DPI-aware Win32 mouse controller for click and drag chess moves."""

from __future__ import annotations

import ctypes
import sys
import threading
import time

import chess

from chess_solver.config import BoardRegion
from chess_solver.game_state import square_to_grid_rc

INPUT_MOUSE = 0
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_VIRTUALDESK = 0x4000
MOUSEEVENTF_ABSOLUTE = 0x8000

SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79

ULONG_PTR = ctypes.c_size_t


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_long),
        ("dy", ctypes.c_long),
        ("mouseData", ctypes.c_ulong),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", ULONG_PTR),
    ]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", ctypes.c_ushort),
        ("wScan", ctypes.c_ushort),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", ULONG_PTR),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", ctypes.c_ulong),
        ("wParamL", ctypes.c_ushort),
        ("wParamH", ctypes.c_ushort),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", _MOUSEINPUT),
        ("ki", _KEYBDINPUT),
        ("hi", _HARDWAREINPUT),
    ]


class _INPUT(ctypes.Structure):
    _anonymous_ = ("_union",)
    _fields_ = [
        ("type", ctypes.c_ulong),
        ("_union", _INPUT_UNION),
    ]


_PROMOTION_SLOT_OFFSET: dict[int, int] = {
    chess.QUEEN: 0,
    chess.KNIGHT: 1,
    chess.ROOK: 2,
    chess.BISHOP: 3,
}


def square_to_screen_xy(
    square: chess.Square,
    region: BoardRegion,
    white_at_bottom: bool,
) -> tuple[int, int]:
    """Return physical screen center `(x, y)` of `square` inside `region`."""
    r, c = square_to_grid_rc(square, white_at_bottom)
    sq_size = region.square_size
    x = int(round(region.left + (c + 0.5) * sq_size))
    y = int(round(region.top + (r + 0.5) * sq_size))
    return x, y


def promotion_choice_screen_xy(
    to_square: chess.Square,
    promotion: int,
    region: BoardRegion,
    white_at_bottom: bool,
) -> tuple[int, int]:
    """Return screen `(x, y)` of the Chess.com promotion menu slot for `promotion`."""
    r, c = square_to_grid_rc(to_square, white_at_bottom)
    offset = _PROMOTION_SLOT_OFFSET.get(promotion, 0)
    # Menu opens inward from the promotion rank toward the board center
    step_r = 1 if r == 0 else -1
    target_r = max(0, min(7, r + step_r * offset))
    sq_size = region.square_size
    x = int(round(region.left + (c + 0.5) * sq_size))
    y = int(round(region.top + (target_r + 0.5) * sq_size))
    return x, y


class MoveExecutor:
    """Executes chess moves via Win32 SendInput across multi-monitor virtual desktops."""

    def __init__(self, stop_event: threading.Event | None = None) -> None:
        self._stop_event = stop_event
        if sys.platform == "win32":
            self._user32 = ctypes.windll.user32
            self._user32.SendInput.argtypes = [
                ctypes.c_uint,
                ctypes.POINTER(_INPUT),
                ctypes.c_int,
            ]
            self._user32.SendInput.restype = ctypes.c_uint
        else:
            self._user32 = None

    def _aborted(self) -> bool:
        return self._stop_event is not None and self._stop_event.is_set()

    def _to_virtual_absolute(self, x: int, y: int) -> tuple[int, int]:
        assert self._user32 is not None
        vx = self._user32.GetSystemMetrics(SM_XVIRTUALSCREEN)
        vy = self._user32.GetSystemMetrics(SM_YVIRTUALSCREEN)
        vw = max(2, self._user32.GetSystemMetrics(SM_CXVIRTUALSCREEN))
        vh = max(2, self._user32.GetSystemMetrics(SM_CYVIRTUALSCREEN))
        nx = int(round(((x - vx) * 65535.0) / (vw - 1)))
        ny = int(round(((y - vy) * 65535.0) / (vh - 1)))
        return max(0, min(65535, nx)), max(0, min(65535, ny))

    def _send_mouse(self, x: int, y: int, flags: int) -> None:
        if self._user32 is None:
            return
        nx, ny = self._to_virtual_absolute(x, y)
        inp = _INPUT(
            type=INPUT_MOUSE,
            mi=_MOUSEINPUT(
                dx=nx,
                dy=ny,
                mouseData=0,
                dwFlags=flags | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
                time=0,
                dwExtraInfo=0,
            ),
        )
        self._user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))

    def click_at(self, x: int, y: int) -> None:
        """Move cursor to `(x, y)` and perform a left click."""
        if self._aborted():
            return
        self._send_mouse(x, y, MOUSEEVENTF_MOVE)
        time.sleep(0.008)
        if self._aborted():
            return
        self._send_mouse(x, y, MOUSEEVENTF_LEFTDOWN)
        time.sleep(0.010)
        self._send_mouse(x, y, MOUSEEVENTF_LEFTUP)

    def drag_between(self, x0: int, y0: int, x1: int, y1: int) -> None:
        """Drag piece smoothly from `(x0, y0)` to `(x1, y1)` across 3 steps."""
        if self._aborted():
            return
        self._send_mouse(x0, y0, MOUSEEVENTF_MOVE)
        time.sleep(0.008)
        if self._aborted():
            return
        self._send_mouse(x0, y0, MOUSEEVENTF_LEFTDOWN)
        time.sleep(0.012)
        for frac in (0.33, 0.67, 1.0):
            if self._aborted():
                break
            ix = int(round(x0 + (x1 - x0) * frac))
            iy = int(round(y0 + (y1 - y0) * frac))
            self._send_mouse(ix, iy, MOUSEEVENTF_MOVE)
            time.sleep(0.010)
        self._send_mouse(x1, y1, MOUSEEVENTF_LEFTUP)

    def play_move(
        self,
        move: chess.Move,
        region: BoardRegion,
        white_at_bottom: bool,
        mode: str = "click",
        auto_queen_enabled: bool = False,
        click_delay_ms: int = 12,
        dry_run: bool = False,
    ) -> float:
        """Execute `move` on screen and return elapsed execution time in ms."""
        t0 = time.perf_counter()
        if dry_run or self._aborted():
            return (time.perf_counter() - t0) * 1000.0

        x0, y0 = square_to_screen_xy(move.from_square, region, white_at_bottom)
        x1, y1 = square_to_screen_xy(move.to_square, region, white_at_bottom)

        if mode == "drag":
            self.drag_between(x0, y0, x1, y1)
        else:
            self.click_at(x0, y0)
            time.sleep(max(0.004, click_delay_ms / 1000.0))
            self.click_at(x1, y1)

        if move.promotion is not None and not (
            auto_queen_enabled and move.promotion == chess.QUEEN
        ):
            time.sleep(0.045)
            px, py = promotion_choice_screen_xy(
                move.to_square, move.promotion, region, white_at_bottom
            )
            self.click_at(px, py)

        return (time.perf_counter() - t0) * 1000.0

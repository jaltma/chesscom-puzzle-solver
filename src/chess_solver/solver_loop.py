"""Continuous auto-loop and single-shot puzzle solver state machine."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import chess
import chess.engine
import numpy as np

from chess_solver.board_detector import (
    BoardDetection,
    BoardPalette,
    detect_board,
    detect_next_puzzle_button,
    detect_retry_puzzle_button,
    next_button_roi,
    refine_and_verify_region,
    verify_board_region,
)
from chess_solver.config import BoardRegion, EnginePreset, SolverConfig, profiles_dir
from chess_solver.engine import StockfishEngine
from chess_solver.game_state import (
    detect_highlighted_squares,
    extract_game_state,
    grid_rc_to_square,
    square_to_grid_rc,
)
from chess_solver.input_controller import MoveExecutor
from chess_solver.piece_classifier import PieceClassifier
from chess_solver.screen import ScreenCapturer
from chess_solver.templates import (
    calibrate_from_starting_board,
    ensure_builtin_staunton_profile,
)

_SYMBOL_TO_CODE: dict[str, str] = {
    "P": "wP",
    "N": "wN",
    "B": "wB",
    "R": "wR",
    "Q": "wQ",
    "K": "wK",
    "p": "bP",
    "n": "bN",
    "b": "bB",
    "r": "bR",
    "q": "bQ",
    "k": "bK",
}

GridSignature = tuple[tuple[str | None, ...], ...]


def _grid_to_signature(grid: list[list[str | None]]) -> GridSignature:
    return tuple(tuple(row) for row in grid)


def _board_to_grid_signature(board: chess.Board, white_at_bottom: bool) -> GridSignature:
    rows: list[tuple[str | None, ...]] = []
    for r in range(8):
        row_items: list[str | None] = []
        for c in range(8):
            sq = grid_rc_to_square(r, c, white_at_bottom)
            piece = board.piece_at(sq)
            row_items.append(_SYMBOL_TO_CODE[piece.symbol()] if piece is not None else None)
        rows.append(tuple(row_items))
    return tuple(rows)


def count_grid_diff(a: GridSignature, b: GridSignature) -> int:
    """Count the number of differing squares between two 8x8 board signatures."""
    diff = 0
    for r in range(8):
        row_a = a[r]
        row_b = b[r]
        for c in range(8):
            if row_a[c] != row_b[c]:
                diff += 1
    return diff


def is_own_move_highlighted(
    grid: list[list[str | None]],
    highlighted: list[tuple[int, int]],
    last_move: chess.Move,
    player_color: chess.Color,
    white_at_bottom: bool,
) -> bool:
    """Return True when the screen still highlights our own last played move."""
    r_from, c_from = square_to_grid_rc(last_move.from_square, white_at_bottom)
    r_to, c_to = square_to_grid_rc(last_move.to_square, white_at_bottom)
    hl_set = set(highlighted)
    if (r_from, c_from) not in hl_set or (r_to, c_to) not in hl_set:
        return False
    if grid[r_from][c_from] is not None:
        return False
    to_piece = grid[r_to][c_to]
    if to_piece is None:
        return False
    my_prefix = "w" if player_color == chess.WHITE else "b"
    return to_piece.startswith(my_prefix)


def needs_setup_highlight(
    highlighted: list[tuple[int, int]],
    active_white_bottom: bool | None,
    orientation_override: str,
    just_retried: bool,
) -> bool:
    """Wait on brand-new puzzles until Chess.com finishes animating the setup move."""
    return (
        active_white_bottom is None
        and orientation_override == "auto"
        and not just_retried
        and len(highlighted) < 2
    )


def orientation_contradicts_board(
    grid: list[list[str | None]],
    highlighted: list[tuple[int, int]],
    active_white_bottom: bool,
    active_player_color: chess.Color,
) -> bool:
    """Return True when live highlights or king ranks contradict locked puzzle side."""
    empty_hl = [(r, c) for r, c in highlighted if grid[r][c] is None]
    occ_hl = [(r, c, grid[r][c]) for r, c in highlighted if grid[r][c] is not None]
    if empty_hl and occ_hl:
        colors_in_occ = {code[0] for _, _, code in occ_hl if code is not None}
        if len(colors_in_occ) == 1:
            moved_color = chess.WHITE if next(iter(colors_in_occ)) == "w" else chess.BLACK
            if (not moved_color) != active_player_color:
                return True

    w_king_row: int | None = None
    b_king_row: int | None = None
    for r in range(8):
        for c in range(8):
            code = grid[r][c]
            if code == "wK":
                w_king_row = r
            elif code == "bK":
                b_king_row = r

    if w_king_row is not None and b_king_row is not None:
        if w_king_row <= 1 and b_king_row >= 6 and active_white_bottom:
            return True
        if w_king_row >= 6 and b_king_row <= 1 and not active_white_bottom:
            return True

    return False


@dataclass
class TimingBreakdown:
    """Millisecond latency breakdown for a single solve cycle."""

    capture_ms: float = 0.0
    vision_ms: float = 0.0
    engine_ms: float = 0.0
    click_ms: float = 0.0
    total_ms: float = 0.0


@dataclass
class SolveAttempt:
    """Outcome of a single solve attempt."""

    success: bool
    move_san: str = ""
    move_uci: str = ""
    score_str: str = ""
    fen: str = ""
    from_cache: bool = False
    timing: TimingBreakdown = field(default_factory=TimingBreakdown)
    error: str = ""


@dataclass
class SolverStatus:
    """Thread-safe snapshot of controller state for GUI/CLI display."""

    state_label: str = "Idle"
    auto_running: bool = False
    locked_region: BoardRegion | None = None
    profile_name: str = "staunton"
    moves_played: int = 0
    avg_total_ms: float = 0.0
    last_move_san: str = "-"
    last_eval: str = "-"
    last_timing: TimingBreakdown = field(default_factory=TimingBreakdown)
    last_error: str = ""


class PuzzleSolverController:
    """Coordinates capture, board detection, classification, engine, and mouse input."""

    def __init__(
        self,
        config: SolverConfig | None = None,
        on_status_change: Callable[[SolverStatus], None] | None = None,
    ) -> None:
        self.config = config or SolverConfig.load()
        self._on_status_change = on_status_change
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._loop_thread: threading.Thread | None = None

        self._capturer = ScreenCapturer()
        self._executor = MoveExecutor(stop_event=self._stop_event)

        ensure_builtin_staunton_profile()
        self._classifier = self._load_classifier(self.config.profile_name)
        self._engine: StockfishEngine | None = None
        if self.config.stockfish_path and Path(self.config.stockfish_path).is_file():
            self._engine = self._create_engine()

        self._palette: BoardPalette | None = None
        self._status = SolverStatus(
            locked_region=self.config.locked_region,
            profile_name=self.config.profile_name,
        )
        self._total_ms_sum = 0.0

    def _create_engine(self) -> StockfishEngine:
        return StockfishEngine(
            stockfish_path=self.config.stockfish_path,
            threads=self.config.threads,
            hash_mb=self.config.hash_mb,
            use_mate_pv_cache=self.config.use_mate_pv_cache,
        )

    def _ensure_engine(self) -> StockfishEngine:
        if self._engine is None:
            if not self.config.stockfish_path or not Path(self.config.stockfish_path).is_file():
                raise FileNotFoundError(
                    "Stockfish executable is missing. Run `python scripts/setup_stockfish.py`."
                )
            self._engine = self._create_engine()
        return self._engine

    def _load_classifier(self, profile_name: str) -> PieceClassifier:
        p_dir = profiles_dir() / profile_name
        if not (p_dir / "wK.png").is_file():
            p_dir = profiles_dir() / "staunton"
            self.config.profile_name = "staunton"
        return PieceClassifier(p_dir)

    def _emit_status(self) -> None:
        if self._on_status_change is not None:
            self._on_status_change(self.get_status())

    def get_status(self) -> SolverStatus:
        """Return a shallow copy of current solver status."""
        with self._lock:
            return SolverStatus(
                state_label=self._status.state_label,
                auto_running=self._status.auto_running,
                locked_region=self._status.locked_region,
                profile_name=self._status.profile_name,
                moves_played=self._status.moves_played,
                avg_total_ms=self._status.avg_total_ms,
                last_move_san=self._status.last_move_san,
                last_eval=self._status.last_eval,
                last_timing=self._status.last_timing,
                last_error=self._status.last_error,
            )

    def set_profile(self, profile_name: str) -> None:
        """Switch active piece template profile."""
        with self._lock:
            self._classifier = self._load_classifier(profile_name)
            self.config.profile_name = profile_name
            self._status.profile_name = profile_name
            self._status.state_label = f"Profile: {profile_name}"
        self._emit_status()

    def detect_board_on_screen(self) -> BoardDetection | None:
        """Scan every physical monitor for a chessboard and lock the best match."""
        with self._lock:
            self._status.state_label = "Scanning screen..."
        self._emit_status()

        best_det: BoardDetection | None = None
        for img_rgb, off_x, off_y in self._capturer.grab_monitors():
            det = detect_board(img_rgb, offset_x=off_x, offset_y=off_y)
            if det is not None and (
                best_det is None or det.confidence > best_det.confidence
            ):
                best_det = det

        with self._lock:
            if best_det is None:
                self._status.state_label = "No board found"
                self._status.last_error = "Could not detect an 8x8 chessboard on screen."
            else:
                self.config.locked_region = best_det.region
                self._palette = best_det.palette
                self._status.locked_region = best_det.region
                self._status.last_error = ""
                self._status.state_label = (
                    f"Board locked ({best_det.region.size}px @ "
                    f"{best_det.region.left},{best_det.region.top})"
                )
        self._emit_status()
        return best_det

    def set_manual_region(self, region: BoardRegion) -> BoardDetection | None:
        """Snap and lock a manually dragged screen region."""
        cx = region.left + region.size // 2
        cy = region.top + region.size // 2
        det: BoardDetection | None = None

        for img_rgb, off_x, off_y in self._capturer.grab_monitors():
            mh, mw, _ = img_rgb.shape
            if off_x <= cx < off_x + mw and off_y <= cy < off_y + mh:
                rel_l = max(0, min(region.left - off_x, mw - region.size))
                rel_t = max(0, min(region.top - off_y, mh - region.size))
                det = refine_and_verify_region(
                    img_rgb,
                    left=rel_l,
                    top=rel_t,
                    size=region.size,
                    offset_x=off_x,
                    offset_y=off_y,
                )
                break

        with self._lock:
            if det is not None:
                self.config.locked_region = det.region
                self._palette = det.palette
                self._status.locked_region = det.region
                self._status.last_error = ""
                self._status.state_label = (
                    f"Board locked ({det.region.size}px @ "
                    f"{det.region.left},{det.region.top})"
                )
            else:
                # Fall back to raw user region if palette verification was inconclusive
                self.config.locked_region = region
                raw_crop = self._capturer.grab_region(region)
                self._palette = verify_board_region(raw_crop, min_inliers_per_parity=16)
                self._status.locked_region = region
                self._status.last_error = ""
                self._status.state_label = (
                    f"Manual lock ({region.size}px @ {region.left},{region.top})"
                )
        self._emit_status()
        return det

    def calibrate_from_screen(self, profile_name: str = "chesscom") -> Path:
        """Re-detect starting board on screen, extract RGBA templates, and save config."""
        det = self.detect_board_on_screen()
        if det is None or self.config.locked_region is None:
            msg = "No chessboard detected on screen for calibration."
            with self._lock:
                self._status.last_error = msg
                self._status.state_label = msg
            self._emit_status()
            raise RuntimeError(msg)

        board_rgb = self._capturer.grab_region(self.config.locked_region)
        palette = verify_board_region(board_rgb)
        if palette is None:
            msg = "Detected region does not show a valid chessboard."
            with self._lock:
                self._status.last_error = msg
                self._status.state_label = msg
            self._emit_status()
            raise RuntimeError(msg)

        try:
            out_dir = calibrate_from_starting_board(board_rgb, profile_name=profile_name)
        except ValueError as exc:
            with self._lock:
                self._status.last_error = str(exc)
                self._status.state_label = str(exc)
            self._emit_status()
            raise

        with self._lock:
            self._palette = palette
            self.config.profile_name = profile_name
            self._classifier = self._load_classifier(profile_name)
            self._status.profile_name = profile_name
            self._status.last_error = ""
            self._status.state_label = f"Calibrated '{profile_name}'!"
        self.config.save()
        self._emit_status()
        return out_dir

    def _format_invalid_state_error(self, error: str, cls_res) -> str:
        if (
            self.config.profile_name == "staunton"
            or cls_res.mean_piece_confidence < 0.55
        ):
            return "Uncalibrated! Open chess.com/analysis & press F7"
        return error or "Invalid chess position"

    def _run_solve_pipeline(self, board_rgb: np.ndarray, capture_ms: float) -> SolveAttempt:
        """Execute vision -> FEN -> Stockfish -> click on a captured board frame."""
        t_vis0 = time.perf_counter()
        palette = verify_board_region(board_rgb, self._palette)
        if palette is None:
            return SolveAttempt(
                success=False,
                error="Board obscured or invalid checkerboard",
                timing=TimingBreakdown(capture_ms=capture_ms),
            )
        self._palette = palette

        cls_res = self._classifier.classify_board(board_rgb)
        state = extract_game_state(
            cls_res,
            palette=palette,
            orientation_override=self.config.orientation_override,
        )
        vision_ms = (time.perf_counter() - t_vis0) * 1000.0

        if not state.valid or state.board is None:
            return SolveAttempt(
                success=False,
                fen=state.fen,
                error=self._format_invalid_state_error(state.error, cls_res),
                timing=TimingBreakdown(capture_ms=capture_ms, vision_ms=vision_ms),
            )

        engine = self._ensure_engine()
        move_res = engine.analyze_best_move(state.board, self.config.get_engine_preset())

        assert self.config.locked_region is not None
        click_ms = self._executor.play_move(
            move_res.move,
            region=self.config.locked_region,
            white_at_bottom=state.white_at_bottom,
            mode=self.config.input_mode,
            auto_queen_enabled=self.config.auto_queen_enabled,
            click_delay_ms=self.config.click_delay_ms,
            dry_run=self.config.dry_run,
        )

        total_ms = capture_ms + vision_ms + move_res.elapsed_ms + click_ms
        timing = TimingBreakdown(
            capture_ms=capture_ms,
            vision_ms=vision_ms,
            engine_ms=move_res.elapsed_ms,
            click_ms=click_ms,
            total_ms=total_ms,
        )
        return SolveAttempt(
            success=True,
            move_san=move_res.san,
            move_uci=move_res.move.uci(),
            score_str=move_res.score_str,
            fen=state.fen,
            from_cache=move_res.from_cache,
            timing=timing,
        )

    def solve_once(self) -> SolveAttempt:
        """Capture once and play the best move for the current board position."""
        with self._lock:
            if not self._status.auto_running:
                self._stop_event.clear()
        if self.config.locked_region is None:
            det = self.detect_board_on_screen()
            if det is None:
                return SolveAttempt(success=False, error="No board detected on screen.")

        assert self.config.locked_region is not None
        t_cap0 = time.perf_counter()
        board_rgb = self._capturer.grab_region(self.config.locked_region)
        capture_ms = (time.perf_counter() - t_cap0) * 1000.0

        if verify_board_region(board_rgb, self._palette) is None:
            # Board may have shifted after navigating between pages; try re-detecting once
            if self.detect_board_on_screen() is not None and self.config.locked_region is not None:
                t_cap0 = time.perf_counter()
                board_rgb = self._capturer.grab_region(self.config.locked_region)
                capture_ms = (time.perf_counter() - t_cap0) * 1000.0

        attempt = self._run_solve_pipeline(board_rgb, capture_ms)
        self._record_attempt(attempt)
        return attempt

    def _record_attempt(self, attempt: SolveAttempt) -> None:
        with self._lock:
            if attempt.success:
                self._status.moves_played += 1
                self._total_ms_sum += attempt.timing.total_ms
                self._status.avg_total_ms = self._total_ms_sum / self._status.moves_played
                self._status.last_move_san = attempt.move_san
                self._status.last_eval = attempt.score_str
                self._status.last_timing = attempt.timing
                self._status.last_error = ""
                prefix = "[DRY] " if self.config.dry_run else ""
                self._status.state_label = f"{prefix}Played {attempt.move_san} ({attempt.score_str})"
            else:
                self._status.last_error = attempt.error
                self._status.last_timing = attempt.timing
                if not self._status.auto_running:
                    self._status.state_label = f"Skipped: {attempt.error}"
        self._emit_status()

    def start_auto_loop(self) -> bool:
        """Start the continuous background puzzle-solving loop."""
        with self._lock:
            if self._loop_thread is not None and self._loop_thread.is_alive():
                return False
            self._stop_event.clear()
            self._status.auto_running = True
            self._status.state_label = "Auto-Loop Running"
            self._loop_thread = threading.Thread(
                target=self._auto_loop_worker,
                name="chess-auto-loop",
                daemon=True,
            )
            self._loop_thread.start()
        self._emit_status()
        return True

    def stop_auto_loop(self) -> None:
        """Stop the continuous auto-loop immediately (emergency stop safe)."""
        self._stop_event.set()
        thread = self._loop_thread
        if thread is not None and thread.is_alive() and threading.current_thread() is not thread:
            thread.join(timeout=1.0)
        with self._lock:
            self._status.auto_running = False
            self._status.state_label = "Stopped"
        self._emit_status()

    def _auto_loop_worker(self) -> None:
        try:
            if self.config.locked_region is None:
                if self.detect_board_on_screen() is None:
                    return

            assert self.config.locked_region is not None
            prev_frame: np.ndarray | None = None
            last_acted_grid: GridSignature | None = None
            expected_post_grid: GridSignature | None = None
            last_puzzle_grid: GridSignature | None = None
            last_played_move: chess.Move | None = None
            active_white_bottom: bool | None = None
            active_player_color: chess.Color | None = None
            last_acted_time: float = 0.0
            last_redetect_time: float = 0.0
            last_next_click_time: float = 0.0
            last_retry_click_time: float = 0.0
            stable_streak: int = 0
            puzzle_retry_clicks: int = 0
            just_retried = False
            force_drag_once = False
            saw_board_leave_acted = False
            rejected_moves: dict[GridSignature, set[chess.Move]] = {}
            retry_count: dict[GridSignature, int] = {}
            unmoved_retries: dict[GridSignature, int] = {}

            def _reset_puzzle_state(clear_puzzle_grid: bool = True) -> None:
                nonlocal prev_frame, last_acted_grid, expected_post_grid, last_played_move
                nonlocal last_puzzle_grid, active_white_bottom, active_player_color
                nonlocal stable_streak, puzzle_retry_clicks, just_retried
                nonlocal force_drag_once, saw_board_leave_acted
                prev_frame = None
                last_acted_grid = None
                expected_post_grid = None
                if clear_puzzle_grid:
                    last_puzzle_grid = None
                last_played_move = None
                active_white_bottom = None
                active_player_color = None
                stable_streak = 0
                puzzle_retry_clicks = 0
                just_retried = False
                force_drag_once = False
                saw_board_leave_acted = False
                rejected_moves.clear()
                retry_count.clear()
                unmoved_retries.clear()

            while not self._stop_event.is_set():
                region = self.config.locked_region
                if region is None:
                    break

                # Check footer for solved (green Next) or failed (red Retry) buttons
                now = time.perf_counter()
                if self.config.auto_next_puzzle or self.config.auto_retry_puzzle:
                    roi_box = next_button_roi(region)
                    grabbed_roi = self._capturer.grab_bbox(*roi_box)
                    if grabbed_roi is not None:
                        roi_rgb, roi_ox, roi_oy = grabbed_roi
                        btn_xy = None
                        if (
                            self.config.auto_next_puzzle
                            and now - last_next_click_time >= 0.55
                        ):
                            btn_xy = detect_next_puzzle_button(
                                roi_rgb, roi_ox, roi_oy, board_size=region.size
                            )
                        if btn_xy is not None:
                            if not self.config.dry_run:
                                self._executor.click_at(btn_xy[0], btn_xy[1])
                            last_next_click_time = time.perf_counter()
                            _reset_puzzle_state()
                            with self._lock:
                                self._status.state_label = "Next puzzle ->"
                            self._emit_status()
                            self._stop_event.wait(
                                max(0.45, self.config.auto_delay_ms / 1000.0)
                            )
                            continue

                        if (
                            self.config.auto_retry_puzzle
                            and now - last_retry_click_time >= 0.85
                        ):
                            retry_xy = detect_retry_puzzle_button(
                                roi_rgb, roi_ox, roi_oy, board_size=region.size
                            )
                            if retry_xy is not None:
                                if (
                                    last_acted_grid is not None
                                    and last_played_move is not None
                                ):
                                    rejected_moves.setdefault(
                                        last_acted_grid, set()
                                    ).add(last_played_move)
                                if puzzle_retry_clicks >= 5:
                                    with self._lock:
                                        self._status.state_label = (
                                            "Paused (max retries reached)"
                                        )
                                    self._emit_status()
                                    self._stop_event.wait(0.20)
                                    continue
                                if not self.config.dry_run:
                                    self._executor.click_at(retry_xy[0], retry_xy[1])
                                puzzle_retry_clicks += 1
                                last_retry_click_time = time.perf_counter()
                                just_retried = True
                                last_acted_grid = None
                                expected_post_grid = None
                                last_played_move = None
                                prev_frame = None
                                stable_streak = 0
                                force_drag_once = False
                                saw_board_leave_acted = False
                                unmoved_retries.clear()
                                with self._lock:
                                    self._status.state_label = "Retrying puzzle..."
                                self._emit_status()
                                self._stop_event.wait(
                                    max(0.55, self.config.auto_delay_ms / 1000.0)
                                )
                                continue

                t_cap0 = time.perf_counter()
                frame = self._capturer.grab_region(region)
                capture_ms = (time.perf_counter() - t_cap0) * 1000.0

                palette = verify_board_region(frame, self._palette)
                if palette is None:
                    prev_frame = None
                    stable_streak = 0
                    now = time.perf_counter()
                    if now - last_redetect_time >= 2.0:
                        last_redetect_time = now
                        if self.detect_board_on_screen() is not None:
                            continue
                    with self._lock:
                        self._status.state_label = "Waiting (board obscured)"
                    self._emit_status()
                    self._stop_event.wait(0.05)
                    continue

                # Frame stability gate: require 2 consecutive stable diffs paced by auto_delay_ms
                settle_sec = max(self.config.stability_ms, self.config.auto_delay_ms // 2) / 1000.0
                if prev_frame is None or prev_frame.shape != frame.shape:
                    prev_frame = frame
                    stable_streak = 0
                    self._stop_event.wait(settle_sec)
                    continue

                diff = float(
                    np.abs(frame.astype(np.int16) - prev_frame.astype(np.int16)).mean()
                )
                if diff >= 1.8:
                    if last_acted_grid is not None:
                        saw_board_leave_acted = True
                    prev_frame = frame
                    stable_streak = 0
                    self._stop_event.wait(settle_sec)
                    continue

                stable_streak += 1
                if stable_streak < 2:
                    prev_frame = frame
                    self._stop_event.wait(settle_sec)
                    continue

                t_vis0 = time.perf_counter()
                cls_res = self._classifier.classify_board(frame)
                grid_sig = _grid_to_signature(cls_res.grid)
                highlighted = detect_highlighted_squares(cls_res.bg_colors, palette)

                # Guard 1: wait if screen still shows our own last move highlighted
                if (
                    last_played_move is not None
                    and active_white_bottom is not None
                    and active_player_color is not None
                    and is_own_move_highlighted(
                        cls_res.grid,
                        highlighted,
                        last_played_move,
                        active_player_color,
                        active_white_bottom,
                    )
                ):
                    saw_board_leave_acted = True
                    self._stop_event.wait(max(0.005, self.config.poll_interval_ms / 1000.0))
                    continue

                # Guard 2: multi-move continuity vs new puzzle detection (works even if expected_post_grid is None)
                ref_grid = expected_post_grid if expected_post_grid is not None else last_puzzle_grid
                if ref_grid is not None and grid_sig != last_acted_grid:
                    changed = count_grid_diff(grid_sig, ref_grid)
                    if expected_post_grid is not None and changed == 0:
                        saw_board_leave_acted = True
                        self._stop_event.wait(max(0.005, self.config.poll_interval_ms / 1000.0))
                        continue
                    if changed > 4:
                        # Completely new puzzle loaded: reset puzzle-level state
                        _reset_puzzle_state()
                    else:
                        # Same puzzle continuation: keep orientation locked
                        saw_board_leave_acted = True

                # Auto-reset stale orientation/color if board contradicts locked puzzle state
                if (
                    active_white_bottom is not None
                    and active_player_color is not None
                    and self.config.orientation_override == "auto"
                    and orientation_contradicts_board(
                        cls_res.grid,
                        highlighted,
                        active_white_bottom,
                        active_player_color,
                    )
                ):
                    _reset_puzzle_state()

                if needs_setup_highlight(
                    highlighted,
                    active_white_bottom,
                    self.config.orientation_override,
                    just_retried,
                ):
                    with self._lock:
                        self._status.state_label = "Waiting (opponent setup move)"
                    self._emit_status()
                    self._stop_event.wait(0.05)
                    continue

                # Guard 3: distinguish rejected move (reverted) vs failed input (piece never moved)
                if last_acted_grid is not None and grid_sig != last_acted_grid:
                    saw_board_leave_acted = True
                    force_drag_once = False
                elif last_acted_grid is not None and grid_sig == last_acted_grid:
                    if self.config.dry_run:
                        self._stop_event.wait(max(0.005, self.config.poll_interval_ms / 1000.0))
                        continue
                    elapsed_since = time.perf_counter() - last_acted_time
                    if elapsed_since < 0.65:
                        self._stop_event.wait(max(0.005, self.config.poll_interval_ms / 1000.0))
                        continue
                    if saw_board_leave_acted and last_played_move is not None:
                        tries = retry_count.get(grid_sig, 0)
                        if tries >= 4:
                            self._stop_event.wait(0.05)
                            continue
                        rejected_moves.setdefault(grid_sig, set()).add(last_played_move)
                        retry_count[grid_sig] = tries + 1
                        saw_board_leave_acted = False
                        force_drag_once = False
                    else:
                        # Piece never moved on screen: try drag fallback, then reset stale orientation
                        u_tries = unmoved_retries.get(grid_sig, 0)
                        if u_tries == 0:
                            force_drag_once = True
                            unmoved_retries[grid_sig] = 1
                        elif u_tries == 1:
                            _reset_puzzle_state()
                            unmoved_retries[grid_sig] = 2
                        else:
                            with self._lock:
                                self._status.state_label = "Waiting (move could not execute)"
                            self._emit_status()
                            self._stop_event.wait(0.20)
                            continue

                if self.config.orientation_override != "auto":
                    orient_arg = self.config.orientation_override
                elif active_white_bottom is not None:
                    orient_arg = "white" if active_white_bottom else "black"
                else:
                    orient_arg = "auto"

                state = extract_game_state(
                    cls_res,
                    palette=palette,
                    orientation_override=orient_arg,
                    turn_hint=active_player_color,
                )
                vision_ms = (time.perf_counter() - t_vis0) * 1000.0

                if not state.valid or state.board is None:
                    err_msg = self._format_invalid_state_error(state.error, cls_res)
                    with self._lock:
                        self._status.state_label = f"Waiting ({err_msg})"
                    self._emit_status()
                    self._stop_event.wait(0.025)
                    continue

                excluded = rejected_moves.get(grid_sig)
                preset = self.config.get_engine_preset()
                if excluded or just_retried:
                    preset = EnginePreset(
                        name="max",
                        depth=max(preset.depth, 26),
                        time_sec=max(preset.time_sec, 1.0),
                    )

                engine = self._ensure_engine()
                try:
                    move_res = engine.analyze_best_move(
                        state.board, preset, exclude_moves=excluded
                    )
                except (ValueError, chess.engine.EngineError, OSError) as exc:
                    prev_frame = None
                    with self._lock:
                        self._status.last_error = str(exc)
                        self._status.state_label = f"Waiting ({exc})"
                    self._emit_status()
                    self._stop_event.wait(0.10)
                    continue
                if self._stop_event.is_set():
                    break

                play_mode = "drag" if force_drag_once else self.config.input_mode
                force_drag_once = False
                click_ms = self._executor.play_move(
                    move_res.move,
                    region=region,
                    white_at_bottom=state.white_at_bottom,
                    mode=play_mode,
                    auto_queen_enabled=self.config.auto_queen_enabled,
                    click_delay_ms=self.config.click_delay_ms,
                    dry_run=self.config.dry_run,
                )

                total_ms = capture_ms + vision_ms + move_res.elapsed_ms + click_ms
                attempt = SolveAttempt(
                    success=True,
                    move_san=move_res.san,
                    move_uci=move_res.move.uci(),
                    score_str=move_res.score_str,
                    fen=state.fen,
                    from_cache=move_res.from_cache,
                    timing=TimingBreakdown(
                        capture_ms=capture_ms,
                        vision_ms=vision_ms,
                        engine_ms=move_res.elapsed_ms,
                        click_ms=click_ms,
                        total_ms=total_ms,
                    ),
                )
                self._record_attempt(attempt)

                last_acted_grid = grid_sig
                last_puzzle_grid = grid_sig
                last_acted_time = time.perf_counter()
                last_played_move = move_res.move
                active_white_bottom = state.white_at_bottom
                active_player_color = state.board.turn
                just_retried = False
                saw_board_leave_acted = False

                sim = state.board.copy(stack=False)
                sim.push(move_res.move)
                expected_post_grid = _board_to_grid_signature(sim, state.white_at_bottom)

                prev_frame = None
                stable_streak = 0
                wait_sec = max(self.config.post_move_wait_ms, self.config.auto_delay_ms) / 1000.0
                self._stop_event.wait(wait_sec)
        except Exception as exc:
            with self._lock:
                self._status.last_error = str(exc)
                self._status.state_label = f"Error: {exc}"
            self._emit_status()
        finally:
            with self._lock:
                self._status.auto_running = False
                if self._status.state_label == "Auto-Loop Running":
                    self._status.state_label = "Stopped"
            self._emit_status()

    def close(self) -> None:
        """Stop background work, close Stockfish, and release screen capturer."""
        self.stop_auto_loop()
        if self._engine is not None:
            self._engine.close()
            self._engine = None
        self._capturer.close()

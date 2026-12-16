"""Persistent Stockfish UCI engine wrapper with forced-mate PV caching."""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import chess
import chess.engine

from chess_solver.config import EnginePreset


@dataclass(frozen=True)
class MoveResult:
    """Result from Stockfish analysis or cached forced-mate PV."""

    move: chess.Move
    san: str
    score_str: str
    depth: int
    pv: list[chess.Move]
    elapsed_ms: float
    from_cache: bool = False


def _position_cache_key(board: chess.Board) -> str:
    """Normalized key covering piece placement, turn, castling, and ep square."""
    parts = board.fen().split(" ")
    return " ".join(parts[:4])


def _format_score(score: chess.engine.PovScore | None) -> str:
    if score is None:
        return "0.00"
    mate = score.mate()
    if mate is not None:
        return f"#+{mate}" if mate > 0 else f"#{mate}"
    cp = score.score()
    if cp is None:
        return "0.00"
    return f"{cp / 100.0:+.2f}"


class StockfishEngine:
    """Thread-safe persistent Stockfish process with auto-restart and mate-PV cache."""

    def __init__(
        self,
        stockfish_path: str | Path,
        threads: int = 4,
        hash_mb: int = 256,
        use_mate_pv_cache: bool = True,
    ) -> None:
        self.stockfish_path = Path(stockfish_path)
        if not self.stockfish_path.is_file():
            raise FileNotFoundError(
                f"Stockfish binary not found at: {self.stockfish_path}. "
                "Run `python scripts/setup_stockfish.py` first."
            )

        self._threads = threads
        self._hash_mb = hash_mb
        self.use_mate_pv_cache = use_mate_pv_cache
        self._mate_cache: dict[str, tuple[chess.Move, str, int, list[chess.Move]]] = {}
        self._lock = threading.RLock()
        self._engine: chess.engine.SimpleEngine | None = None
        self._start_engine()

    def _start_engine(self) -> None:
        creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        engine = chess.engine.SimpleEngine.popen_uci(
            str(self.stockfish_path),
            creationflags=creationflags,
        )

        # Configure supported UCI options cleanly
        config_opts: dict[str, int] = {}
        if "Threads" in engine.options:
            opt = engine.options["Threads"]
            max_t = int(opt.max) if opt.max is not None else self._threads
            min_t = int(opt.min) if opt.min is not None else 1
            config_opts["Threads"] = max(min_t, min(max_t, self._threads))
        if "Hash" in engine.options:
            opt = engine.options["Hash"]
            max_h = int(opt.max) if opt.max is not None else self._hash_mb
            min_h = int(opt.min) if opt.min is not None else 1
            config_opts["Hash"] = max(min_h, min(max_h, self._hash_mb))
        if config_opts:
            engine.configure(config_opts)
        self._engine = engine

    def restart(self) -> None:
        """Close any dead Stockfish process and start a fresh UCI engine."""
        with self._lock:
            self._close_locked()
            self._start_engine()

    def clear_cache(self) -> None:
        """Clear the forced-mate PV cache."""
        with self._lock:
            self._mate_cache.clear()

    def _query_engine_once(
        self,
        board: chess.Board,
        limit: chess.engine.Limit,
        root_moves: list[chess.Move] | None = None,
    ) -> tuple[list[chess.Move], chess.engine.PovScore | None, int]:
        assert self._engine is not None
        info = self._engine.analyse(board, limit, root_moves=root_moves)
        pv: list[chess.Move] = list(info.get("pv", []))
        if not pv:
            play_res = self._engine.play(board, limit, root_moves=root_moves)
            if play_res.move is None:
                raise RuntimeError("Stockfish returned no legal move.")
            pv = [play_res.move]
        pov_score = info.get("score")
        depth = int(info.get("depth", limit.depth or 0))
        return pv, pov_score, depth

    def analyze_best_move(
        self,
        board: chess.Board,
        preset: EnginePreset,
        exclude_moves: set[chess.Move] | None = None,
    ) -> MoveResult:
        """Compute the optimal move for `board` under `preset`, optionally excluding moves."""
        if not board.is_valid():
            raise ValueError(f"Invalid chess board: {board.status()}")

        allowed_moves: list[chess.Move] | None = None
        if exclude_moves:
            allowed_moves = [m for m in board.legal_moves if m not in exclude_moves]
            if not allowed_moves:
                raise ValueError("All legal moves were already rejected.")

        t0 = time.perf_counter()
        with self._lock:
            if self.use_mate_pv_cache and not exclude_moves:
                key = _position_cache_key(board)
                cached = self._mate_cache.get(key)
                if cached is not None:
                    c_move, c_score, c_depth, c_pv = cached
                    if board.is_legal(c_move):
                        elapsed_ms = (time.perf_counter() - t0) * 1000.0
                        return MoveResult(
                            move=c_move,
                            san=board.san(c_move),
                            score_str=c_score,
                            depth=c_depth,
                            pv=c_pv,
                            elapsed_ms=elapsed_ms,
                            from_cache=True,
                        )

            limit = chess.engine.Limit(depth=preset.depth, time=preset.time_sec)
            if self._engine is None:
                self._start_engine()

            try:
                pv, pov_score, depth = self._query_engine_once(
                    board, limit, root_moves=allowed_moves
                )
            except (
                chess.engine.EngineTerminatedError,
                chess.engine.EngineError,
                BrokenPipeError,
                OSError,
            ):
                self.restart()
                pv, pov_score, depth = self._query_engine_once(
                    board, limit, root_moves=allowed_moves
                )

            best_move = pv[0]
            relative_score = pov_score.pov(board.turn) if pov_score is not None else None
            score_str = _format_score(relative_score)
            depth = depth or preset.depth

            # Pre-cache subsequent forced-mate replies along the PV
            if self.use_mate_pv_cache and relative_score is not None:
                mate_in = relative_score.mate()
                if mate_in is not None and 1 <= mate_in <= 6 and len(pv) >= 3:
                    sim = board.copy(stack=False)
                    try:
                        sim.push(pv[0])
                        step = 1
                        remaining_mate = mate_in - 1
                        while step + 1 < len(pv) and remaining_mate >= 1:
                            opp_move = pv[step]
                            our_move = pv[step + 1]
                            if not sim.is_legal(opp_move):
                                break
                            sim.push(opp_move)
                            if not sim.is_legal(our_move):
                                break
                            self._mate_cache[_position_cache_key(sim)] = (
                                our_move,
                                f"#+{remaining_mate}",
                                depth,
                                pv[step + 1 :],
                            )
                            sim.push(our_move)
                            step += 2
                            remaining_mate -= 1
                    except Exception:
                        pass

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return MoveResult(
                move=best_move,
                san=board.san(best_move),
                score_str=score_str,
                depth=depth,
                pv=pv,
                elapsed_ms=elapsed_ms,
                from_cache=False,
            )

    def _close_locked(self) -> None:
        engine = self._engine
        self._engine = None
        if engine is None:
            return
        try:
            engine.quit()
        except Exception:
            try:
                engine.close()
            except Exception:
                pass

    def close(self) -> None:
        """Terminate the Stockfish subprocess cleanly."""
        with self._lock:
            self._close_locked()

    def __enter__(self) -> StockfishEngine:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

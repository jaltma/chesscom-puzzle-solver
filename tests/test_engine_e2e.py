"""Tests for Stockfish UCI wrapper, mate PV caching, and 20-puzzle E2E benchmark."""

from __future__ import annotations

import threading

import chess
import pytest

from chess_solver.benchmark import run_synthetic_benchmark
from chess_solver.config import ENGINE_PRESETS, find_default_stockfish_path
from chess_solver.engine import StockfishEngine


def test_stockfish_mate_pv_cache_hit() -> None:
    sf_path = find_default_stockfish_path()
    assert sf_path, "Stockfish binary must be present in assets/stockfish/"

    # Forced Mate in 2: 1. Qe8+ Rxe8 2. Rxe8#
    board = chess.Board("3r2k1/5ppp/8/8/8/4Q3/5PPP/4R1K1 w - - 0 1")
    with StockfishEngine(sf_path, threads=2, hash_mb=64, use_mate_pv_cache=True) as engine:
        res1 = engine.analyze_best_move(board, ENGINE_PRESETS["balanced"])
        assert res1.move.uci() == "e3e8"
        assert res1.score_str == "#+2"
        assert not res1.from_cache

        board.push(res1.move)
        board.push_uci("d8e8")
        res2 = engine.analyze_best_move(board, ENGINE_PRESETS["balanced"])
        assert res2.move.uci() == "e1e8"
        assert res2.from_cache
        assert res2.elapsed_ms < 5.0


def test_synthetic_20_puzzle_benchmark_e2e() -> None:
    sf_path = find_default_stockfish_path()
    assert sf_path, "Stockfish binary must be present in assets/stockfish/"

    report = run_synthetic_benchmark(sf_path, preset=ENGINE_PRESETS["turbo"])
    assert report.detected_count == report.total_puzzles, report.failures
    assert report.fen_accuracy == 1.0, report.failures
    assert report.solved_count >= 19, report.failures


def test_stockfish_thread_safety_concurrent_calls() -> None:
    sf_path = find_default_stockfish_path()
    assert sf_path, "Stockfish binary must be present in assets/stockfish/"

    board = chess.Board("5rk1/5qp1/p1p1p1pp/8/P1pPpPQP/4P3/r4RP1/5RK1 w - - 0 1")
    errors: list[Exception] = []

    with StockfishEngine(sf_path, threads=2, hash_mb=64) as engine:
        def worker() -> None:
            try:
                for _ in range(15):
                    res = engine.analyze_best_move(board, ENGINE_PRESETS["turbo"])
                    assert res.move.uci() == "f2a2"
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    assert not errors


def test_stockfish_auto_restarts_after_engine_death() -> None:
    sf_path = find_default_stockfish_path()
    assert sf_path, "Stockfish binary must be present in assets/stockfish/"

    board = chess.Board("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1")
    with StockfishEngine(sf_path, threads=2, hash_mb=64) as engine:
        res1 = engine.analyze_best_move(board, ENGINE_PRESETS["turbo"])
        assert res1.move.uci() == "a1a8"

        # Simulate dead engine subprocess / event loop
        assert engine._engine is not None
        engine._engine.close()

        res2 = engine.analyze_best_move(board, ENGINE_PRESETS["turbo"])
        assert res2.move.uci() == "a1a8"


def test_stockfish_rejects_invalid_board_without_dying() -> None:
    sf_path = find_default_stockfish_path()
    assert sf_path, "Stockfish binary must be present in assets/stockfish/"

    bad_board = chess.Board("6k1/pppppppp/p7/8/8/8/5PPP/6K1 w - - 0 1")
    valid_board = chess.Board("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1")

    with StockfishEngine(sf_path, threads=2, hash_mb=64) as engine:
        with pytest.raises(ValueError, match="Invalid chess board"):
            engine.analyze_best_move(bad_board, ENGINE_PRESETS["turbo"])

        res = engine.analyze_best_move(valid_board, ENGINE_PRESETS["turbo"])
        assert res.move.uci() == "a1a8"


def test_stockfish_exclude_moves_returns_alternative() -> None:
    sf_path = find_default_stockfish_path()
    assert sf_path, "Stockfish binary must be present in assets/stockfish/"

    board = chess.Board("r2q1b1r/pp1b1kpp/n5n1/2P1Qp2/4pP2/BP2P3/P5PP/R3KBNR w KQ - 0 1")
    with StockfishEngine(sf_path, threads=2, hash_mb=64) as engine:
        first = engine.analyze_best_move(board, ENGINE_PRESETS["balanced"])
        second = engine.analyze_best_move(
            board, ENGINE_PRESETS["balanced"], exclude_moves={first.move}
        )
        assert second.move != first.move
        assert board.is_legal(second.move)

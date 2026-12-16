"""Tests for auto-loop own-move guard and multi-move puzzle continuity."""

from __future__ import annotations

import chess
import numpy as np

from chess_solver.board_detector import BoardPalette
from chess_solver.game_state import extract_game_state
from chess_solver.piece_classifier import ClassificationResult
from chess_solver.solver_loop import (
    _board_to_grid_signature,
    count_grid_diff,
    is_own_move_highlighted,
    needs_setup_highlight,
    orientation_contradicts_board,
)


def _grid_from_board(board: chess.Board, white_at_bottom: bool) -> list[list[str | None]]:
    sig = _board_to_grid_signature(board, white_at_bottom)
    return [list(row) for row in sig]


def test_is_own_move_still_highlighted_prevents_board_flip() -> None:
    board = chess.Board("r2q1b1r/pp1b1kpp/n5n1/2P1Qp2/4pP2/BP2P3/P5PP/R3KBNR w KQ - 0 1")
    move = chess.Move.from_uci("f1c4")
    board.push(move)

    grid = _grid_from_board(board, white_at_bottom=True)
    # Chess.com highlights f1 (row 7, col 5) and c4 (row 4, col 2)
    highlighted = [(7, 5), (4, 2)]

    assert is_own_move_highlighted(
        grid=grid,
        highlighted=highlighted,
        last_move=move,
        player_color=chess.WHITE,
        white_at_bottom=True,
    )


def test_multi_move_puzzle_preserves_orientation_after_opponent_reply() -> None:
    board = chess.Board("r2q1b1r/pp1b1kpp/n5n1/2P1Qp2/4pP2/BP2P3/P5PP/R3KBNR w KQ - 0 1")
    our_move = chess.Move.from_uci("f1c4")
    board.push(our_move)
    expected_post_grid = _board_to_grid_signature(board, white_at_bottom=True)

    # Opponent replies Be6 (d7e6)
    opp_move = chess.Move.from_uci("d7e6")
    board.push(opp_move)
    reply_grid = _grid_from_board(board, white_at_bottom=True)
    reply_sig = _board_to_grid_signature(board, white_at_bottom=True)

    # 2 squares changed (d7 and e6) -> same multi-move puzzle
    assert 1 <= count_grid_diff(reply_sig, expected_post_grid) <= 4
    assert not is_own_move_highlighted(
        grid=reply_grid,
        highlighted=[(1, 3), (2, 4)],
        last_move=our_move,
        player_color=chess.WHITE,
        white_at_bottom=True,
    )

    palette = BoardPalette(
        light_color=np.array([236.0, 236.0, 208.0], dtype=np.float32),
        dark_color=np.array([114.0, 149.0, 81.0], dtype=np.float32),
        light_is_even=True,
        inliers_light=32,
        inliers_dark=32,
    )
    bg_colors = np.zeros((8, 8, 3), dtype=np.float32)
    for r in range(8):
        for c in range(8):
            bg_colors[r, c] = palette.light_color if (r + c) % 2 == 0 else palette.dark_color
    # Highlight d7 (1,3), e6 (2,4) plus an extra stale green checkmark tint on c4 (4,2)
    for r, c in ((1, 3), (2, 4), (4, 2)):
        bg_colors[r, c] = np.array([240.0, 240.0, 110.0], dtype=np.float32)

    cls_res = ClassificationResult(
        grid=reply_grid,
        bg_colors=bg_colors,
        confidences=np.ones((8, 8), dtype=np.float32),
        elapsed_ms=1.0,
    )
    state = extract_game_state(
        cls_res,
        palette=palette,
        orientation_override="white",
        turn_hint=chess.WHITE,
    )
    assert state.valid and state.board is not None
    assert state.white_at_bottom is True
    assert state.board.turn == chess.WHITE
    assert state.board.board_fen() == board.board_fen()


def test_needs_setup_highlight_waits_for_new_puzzle_setup_move() -> None:
    # New puzzle before opponent's setup move animates (0 highlights) -> must wait
    assert needs_setup_highlight([], None, "auto", just_retried=False) is True
    assert needs_setup_highlight([(1, 4)], None, "auto", just_retried=False) is True

    # Setup move finished (2 highlights) -> ready to solve
    assert needs_setup_highlight([(1, 4), (2, 6)], None, "auto", just_retried=False) is False

    # Mid-puzzle (orientation locked) or right after clicking Retry -> ready without waiting
    assert needs_setup_highlight([], True, "auto", just_retried=False) is False
    assert needs_setup_highlight([], None, "auto", just_retried=True) is False


def test_orientation_contradicts_board_detects_stale_white_on_black_puzzle() -> None:
    board = chess.Board("r1bq2k1/pp3pp1/2p2n1p/3Pr3/7B/2PBP3/P4PPP/1R1Q1RK1 b - - 0 1")
    grid = _grid_from_board(board, white_at_bottom=False)
    # Highlights: c3 (row 2, col 5), c4 (row 3, col 5 empty), d5 (row 4, col 4)
    highlighted = [(2, 5), (3, 5), (4, 4)]

    # Stale White state from previous puzzle must be flagged immediately
    assert (
        orientation_contradicts_board(
            grid, highlighted, active_white_bottom=True, active_player_color=chess.WHITE
        )
        is True
    )
    # True Black-at-bottom state must NOT be flagged
    assert (
        orientation_contradicts_board(
            grid, highlighted, active_white_bottom=False, active_player_color=chess.BLACK
        )
        is False
    )


def test_orientation_contradicts_board_allows_valid_multi_move_reply() -> None:
    board = chess.Board("r2q1b1r/pp1b1kpp/n5n1/2P1Qp2/4pP2/BP2P3/P5PP/R3KBNR w KQ - 0 1")
    board.push_uci("f1c4")
    board.push_uci("d7e6")
    grid = _grid_from_board(board, white_at_bottom=True)
    highlighted = [(1, 3), (2, 4)]  # Black just played Be6

    assert (
        orientation_contradicts_board(
            grid, highlighted, active_white_bottom=True, active_player_color=chess.WHITE
        )
        is False
    )


def test_new_puzzle_detected_via_last_puzzle_grid_diff() -> None:
    prev_puzzle = chess.Board("r2q1b1r/pp1b1kpp/n5n1/2P1Qp2/4pP2/BP2P3/P5PP/R3KBNR w KQ - 0 1")
    next_puzzle = chess.Board("r1bq2k1/pp3pp1/2p2n1p/3Pr3/7B/2PBP3/P4PPP/1R1Q1RK1 b - - 0 1")

    sig_prev = _board_to_grid_signature(prev_puzzle, white_at_bottom=True)
    sig_next = _board_to_grid_signature(next_puzzle, white_at_bottom=False)
    assert count_grid_diff(sig_next, sig_prev) > 4

"""Tests for FEN extraction, highlight turn/orientation, en passant, and validation."""

from __future__ import annotations

import chess
import numpy as np

from chess_solver.benchmark import THEMES, load_template_sprites, render_board_image
from chess_solver.board_detector import BoardPalette, verify_board_region
from chess_solver.config import profiles_dir
from chess_solver.game_state import extract_game_state
from chess_solver.piece_classifier import ClassificationResult, PieceClassifier
from chess_solver.templates import ensure_builtin_staunton_profile


def test_en_passant_inferred_from_two_rank_highlight() -> None:
    profile_dir = ensure_builtin_staunton_profile(profiles_dir() / "staunton")
    sprites = load_template_sprites(profile_dir)
    classifier = PieceClassifier(profile_dir)

    board = chess.Board("6k1/4p2p/6p1/3P4/8/8/6PP/4R1K1 b - - 0 1")
    board.push_uci("e7e5")  # Creates ep square e6

    img = render_board_image(
        board=board,
        sprites=sprites,
        theme=THEMES["green"],
        size=640,
        white_at_bottom=True,
        highlight_squares=(chess.E7, chess.E5),
    )
    palette = verify_board_region(img)
    assert palette is not None
    cls_res = classifier.classify_board(img)
    state = extract_game_state(cls_res, palette=palette)

    assert state.valid and state.board is not None
    assert state.board.turn == chess.WHITE
    assert state.board.ep_square == chess.E6
    assert chess.Move.from_uci("d5e6") in state.board.legal_moves


def test_black_to_move_flipped_orientation_from_highlight() -> None:
    profile_dir = ensure_builtin_staunton_profile(profiles_dir() / "staunton")
    sprites = load_template_sprites(profile_dir)
    classifier = PieceClassifier(profile_dir)

    board = chess.Board("4r1k1/5ppp/8/8/8/4q3/5PPP/3RR1K1 b - - 0 1")
    img = render_board_image(
        board=board,
        sprites=sprites,
        theme=THEMES["brown"],
        size=640,
        white_at_bottom=False,
        highlight_squares=(chess.A1, chess.D1),
    )
    palette = verify_board_region(img)
    assert palette is not None
    cls_res = classifier.classify_board(img)
    state = extract_game_state(cls_res, palette=palette)

    assert state.valid and state.board is not None
    assert state.white_at_bottom is False
    assert state.board.turn == chess.BLACK
    assert state.board.board_fen() == board.board_fen()


def test_invalid_board_missing_king_rejected() -> None:
    profile_dir = ensure_builtin_staunton_profile(profiles_dir() / "staunton")
    sprites = load_template_sprites(profile_dir)
    classifier = PieceClassifier(profile_dir)

    bad_board = chess.Board.empty()
    bad_board.set_piece_at(chess.E1, chess.Piece(chess.KING, chess.WHITE))
    img = render_board_image(
        board=bad_board,
        sprites=sprites,
        theme=THEMES["blue"],
        size=480,
        white_at_bottom=True,
    )
    palette = verify_board_region(img)
    assert palette is not None
    cls_res = classifier.classify_board(img)
    state = extract_game_state(cls_res, palette=palette)

    assert not state.valid
    assert "Invalid king count" in state.error


def test_game_state_rejects_too_many_pawns() -> None:
    grid: list[list[str | None]] = [[None] * 8 for _ in range(8)]
    grid[0][6] = "bK"
    for c in range(8):
        grid[1][c] = "bP"
    grid[2][0] = "bP"  # 9th black pawn
    grid[7][6] = "wK"

    palette = BoardPalette(
        light_color=np.array([238.0, 238.0, 210.0], dtype=np.float32),
        dark_color=np.array([118.0, 150.0, 86.0], dtype=np.float32),
        light_is_even=True,
        inliers_light=32,
        inliers_dark=32,
    )
    bg_colors = np.zeros((8, 8, 3), dtype=np.float32)
    for r in range(8):
        for c in range(8):
            bg_colors[r, c] = palette.light_color if (r + c) % 2 == 0 else palette.dark_color

    cls_res = ClassificationResult(
        grid=grid,
        bg_colors=bg_colors,
        confidences=np.ones((8, 8), dtype=np.float32),
        elapsed_ms=1.0,
    )
    state = extract_game_state(cls_res, palette=palette)
    assert not state.valid
    assert "Invalid position" in state.error

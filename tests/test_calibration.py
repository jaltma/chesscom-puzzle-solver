"""Tests for 1-click starting-board calibration and cross-theme classification."""

from __future__ import annotations

import chess
import numpy as np
import pytest
from PIL import Image

from chess_solver.benchmark import THEMES, load_template_sprites, render_board_image
from chess_solver.board_detector import verify_board_region
from chess_solver.config import profiles_dir
from chess_solver.game_state import extract_game_state
from chess_solver.piece_classifier import PieceClassifier
from chess_solver.templates import (
    PIECE_CODES,
    calibrate_from_starting_board,
    ensure_builtin_staunton_profile,
)


def _assert_cross_theme_classification(tmp_path, white_at_bottom: bool) -> None:
    staunton_dir = ensure_builtin_staunton_profile(profiles_dir() / "staunton")
    sprites = load_template_sprites(staunton_dir)

    # Render starting position on GREEN theme with coordinate labels
    start_rgb = render_board_image(
        board=chess.Board(),
        sprites=sprites,
        theme=THEMES["green"],
        size=640,
        white_at_bottom=white_at_bottom,
        draw_coordinates=True,
    )
    calibrated_dir = calibrate_from_starting_board(
        start_rgb,
        profile_name="test_calibrated",
        profiles_root=tmp_path,
    )
    classifier = PieceClassifier(calibrated_dir)

    # Test midgame positions on DIFFERENT themes + yellow highlights
    test_fens = [
        ("r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7", "brown", (chess.C8, chess.G4)),
        ("r3k2r/pppq1ppp/2n1bn2/3pp3/3PP3/2N1BN2/PPPQ1PPP/R3K2R b KQkq - 4 8", "blue", (chess.D2, chess.D4)),
        ("4rrk1/1p3ppp/p1p5/3p4/3P4/1P3N2/P4PPP/2R1R1K1 w - - 0 18", "slate", (chess.A8, chess.E8)),
    ]

    for fen, theme_name, hl in test_fens:
        expected_board = chess.Board(fen)
        is_w_bottom = expected_board.turn == chess.WHITE
        test_rgb = render_board_image(
            board=expected_board,
            sprites=sprites,
            theme=THEMES[theme_name],
            size=600,
            white_at_bottom=is_w_bottom,
            highlight_squares=hl,
            draw_coordinates=True,
        )
        palette = verify_board_region(test_rgb)
        assert palette is not None
        cls_res = classifier.classify_board(test_rgb)
        state = extract_game_state(cls_res, palette=palette)
        assert state.valid and state.board is not None, f"Failed state: {state.error}"
        assert state.board.board_fen() == expected_board.board_fen()
        assert state.board.turn == expected_board.turn


def test_calibration_white_bottom_and_cross_theme(tmp_path) -> None:
    _assert_cross_theme_classification(tmp_path, white_at_bottom=True)


def test_calibration_black_bottom_and_cross_theme(tmp_path) -> None:
    _assert_cross_theme_classification(tmp_path, white_at_bottom=False)


def test_calibration_rejects_midgame_board(tmp_path) -> None:
    staunton_dir = ensure_builtin_staunton_profile(profiles_dir() / "staunton")
    sprites = load_template_sprites(staunton_dir)
    midgame_board = chess.Board("5rk1/5qp1/p1p1p1pp/8/P1pPpPQP/4P3/r4RP1/5RK1 w - - 0 1")
    midgame_rgb = render_board_image(
        board=midgame_board,
        sprites=sprites,
        theme=THEMES["green"],
        size=640,
    )
    with pytest.raises(ValueError, match="starting position"):
        calibrate_from_starting_board(
            midgame_rgb,
            profile_name="should_fail",
            profiles_root=tmp_path,
        )


def test_classifier_never_drops_high_fg_pieces_as_empty(tmp_path) -> None:
    staunton_dir = ensure_builtin_staunton_profile(profiles_dir() / "staunton")
    sprites = load_template_sprites(staunton_dir)

    # Create intentionally mismatched/empty-like noisy templates so template error is high
    bad_dir = tmp_path / "mismatched"
    bad_dir.mkdir(parents=True, exist_ok=True)
    for code in PIECE_CODES:
        arr = np.zeros((64, 64, 4), dtype=np.uint8)
        arr[12:52, 12:52, :3] = 20 if code.startswith("w") else 235
        arr[12:52, 12:52, 3] = 255
        Image.fromarray(arr, mode="RGBA").save(bad_dir / f"{code}.png")

    classifier = PieceClassifier(bad_dir)
    board = chess.Board("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1")
    board_rgb = render_board_image(
        board=board,
        sprites=sprites,
        theme=THEMES["green"],
        size=640,
    )
    res = classifier.classify_board(board_rgb)

    # Every occupied square on the board must remain non-empty
    occupied_count = sum(
        1 for r in range(8) for c in range(8) if res.grid[r][c] is not None
    )
    assert occupied_count == 9
    assert res.mean_piece_confidence < 0.55

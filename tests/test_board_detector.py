"""Tests for theme-agnostic 8x8 chessboard localization and occlusion checks."""

from __future__ import annotations

import chess
import numpy as np

from chess_solver.benchmark import (
    THEMES,
    BoardTheme,
    load_template_sprites,
    render_board_image,
    render_cluttered_desktop,
)
from chess_solver.board_detector import (
    detect_board,
    detect_next_puzzle_button,
    detect_retry_puzzle_button,
    verify_board_region,
)
from chess_solver.config import profiles_dir
from chess_solver.templates import ensure_builtin_staunton_profile


def test_detect_board_across_themes_within_1px() -> None:
    profile_dir = ensure_builtin_staunton_profile(profiles_dir() / "staunton")
    sprites = load_template_sprites(profile_dir)
    board = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")

    cases = [
        ("green", 640, (460, 180)),
        ("brown", 560, (320, 210)),
        ("blue", 720, (520, 120)),
        ("slate", 480, (610, 240)),
    ]

    for theme_name, size, (left, top) in cases:
        board_rgb = render_board_image(
            board=board,
            sprites=sprites,
            theme=THEMES[theme_name],
            size=size,
            white_at_bottom=True,
            highlight_squares=(chess.E2, chess.E4),
            draw_coordinates=True,
        )
        desktop = render_cluttered_desktop(
            board_rgb, board_left=left, board_top=top, screen_w=1920, screen_h=1080
        )
        det = detect_board(desktop, offset_x=-1920, offset_y=0)
        assert det is not None, f"Failed to detect {theme_name} board"
        assert abs(det.region.left - (left - 1920)) <= 1
        assert abs(det.region.top - top) <= 1
        assert abs(det.region.size - size) <= 2


def test_detect_large_1440p_board_with_dense_ui_clutter() -> None:
    profile_dir = ensure_builtin_staunton_profile(profiles_dir() / "staunton")
    sprites = load_template_sprites(profile_dir)
    board = chess.Board("r2q1rk1/ppp2ppp/2n1bn2/3pp3/3PP3/2N1BN2/PPPQ1PPP/R3K2R w KQ - 4 8")
    board_rgb = render_board_image(
        board=board,
        sprites=sprites,
        theme=THEMES["green"],
        size=1120,
        white_at_bottom=True,
        highlight_squares=(chess.E7, chess.E5),
        draw_coordinates=True,
    )
    desktop = render_cluttered_desktop(
        board_rgb, board_left=540, board_top=160, screen_w=2560, screen_h=1440
    ).copy()
    # Add dense vertical/horizontal UI grid lines around the board
    for x in range(40, 500, 36):
        desktop[100:1400, x] = (90, 92, 98)
    for y in range(100, 1400, 36):
        desktop[y, 1750:2500] = (90, 92, 98)

    det = detect_board(desktop)
    assert det is not None
    assert abs(det.region.left - 540) <= 2
    assert abs(det.region.top - 160) <= 2
    assert abs(det.region.size - 1120) <= 2


def test_detect_textured_wood_board() -> None:
    profile_dir = ensure_builtin_staunton_profile(profiles_dir() / "staunton")
    sprites = load_template_sprites(profile_dir)
    wood = BoardTheme(
        name="wood",
        light=(214, 182, 134),
        dark=(142, 96, 56),
        highlight_light=(235, 215, 110),
        highlight_dark=(186, 156, 62),
    )
    board_rgb = render_board_image(
        board=chess.Board("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/3P1N2/PPP2PPP/RNBQK2R w KQkq - 0 5"),
        sprites=sprites,
        theme=wood,
        size=640,
        highlight_squares=(chess.F8, chess.C5),
    )
    # Add realistic directional wood-grain noise (+-16)
    rng = np.random.default_rng(42)
    grain_row = rng.integers(-16, 17, size=(640, 1, 3), dtype=np.int16)
    grain_pix = rng.integers(-5, 6, size=(640, 640, 3), dtype=np.int16)
    textured = np.clip(board_rgb.astype(np.int16) + grain_row + grain_pix, 0, 255).astype(np.uint8)
    desktop = render_cluttered_desktop(textured, board_left=480, board_top=200)

    det = detect_board(desktop)
    assert det is not None
    assert abs(det.region.left - 480) <= 2
    assert abs(det.region.top - 200) <= 2
    assert abs(det.region.size - 640) <= 2


def test_detect_low_contrast_dark_theme_and_1px_borders() -> None:
    profile_dir = ensure_builtin_staunton_profile(profiles_dir() / "staunton")
    sprites = load_template_sprites(profile_dir)
    dark_theme = BoardTheme(
        name="dark_low",
        light=(68, 72, 78),
        dark=(48, 52, 58),
        highlight_light=(108, 112, 68),
        highlight_dark=(88, 92, 52),
    )
    board_rgb = render_board_image(
        board=chess.Board("4r1k1/5ppp/8/8/8/4Q3/5PPP/4R1K1 w - - 0 1"),
        sprites=sprites,
        theme=dark_theme,
        size=640,
        highlight_squares=(chess.A8, chess.E8),
    )
    # Draw crisp 1px grid lines between squares
    bordered = board_rgb.copy()
    for k in range(1, 8):
        pos = k * 80
        bordered[:, pos] = (32, 34, 38)
        bordered[pos, :] = (32, 34, 38)

    desktop = render_cluttered_desktop(bordered, board_left=420, board_top=180)
    det = detect_board(desktop)
    assert det is not None
    assert abs(det.region.left - 420) <= 2
    assert abs(det.region.top - 180) <= 2
    assert abs(det.region.size - 640) <= 2


def test_verify_board_region_rejects_popup_occlusion() -> None:
    profile_dir = ensure_builtin_staunton_profile(profiles_dir() / "staunton")
    sprites = load_template_sprites(profile_dir)
    board_rgb = render_board_image(
        board=chess.Board(),
        sprites=sprites,
        theme=THEMES["green"],
        size=640,
    )
    palette = verify_board_region(board_rgb)
    assert palette is not None

    # Simulate a Chess.com game-over modal covering the center 70% of the board
    occluded = board_rgb.copy()
    occluded[80:560, 80:560] = np.array([38, 36, 33], dtype=np.uint8)
    assert verify_board_region(occluded, expected_palette=palette) is None


def test_detect_next_puzzle_button_solved_vs_unsolved() -> None:
    from PIL import Image, ImageDraw

    # Dark gray unsolved panel footer (no green Next button)
    unsolved_roi = np.full((160, 320, 3), (38, 37, 35), dtype=np.uint8)
    unsolved_roi[60:95, 140:280] = (56, 54, 51)  # dark gray disabled button
    assert (
        detect_next_puzzle_button(unsolved_roi, offset_x=700, offset_y=500, board_size=640)
        is None
    )

    # Solved panel footer with bright Chess.com green `>` Next button
    pil_img = Image.new("RGB", (320, 160), (38, 37, 35))
    draw = ImageDraw.Draw(pil_img)
    draw.rounded_rectangle([140, 60, 280, 96], radius=6, fill=(118, 170, 78))
    # Draw white chevron arrow inside button
    draw.line([(205, 70), (215, 78), (205, 86)], fill=(255, 255, 255), width=3)
    solved_roi = np.asarray(pil_img, dtype=np.uint8)

    btn = detect_next_puzzle_button(solved_roi, offset_x=700, offset_y=500, board_size=640)
    assert btn is not None
    assert abs(btn[0] - (700 + 210)) <= 2
    assert abs(btn[1] - (500 + 78)) <= 2


def test_detect_retry_puzzle_button_failed_vs_solved() -> None:
    from PIL import Image, ImageDraw

    # Unsolved gray footer -> None
    unsolved_roi = np.full((160, 320, 3), (38, 37, 35), dtype=np.uint8)
    unsolved_roi[60:95, 20:80] = (56, 54, 51)
    assert (
        detect_retry_puzzle_button(unsolved_roi, offset_x=700, offset_y=500, board_size=640)
        is None
    )

    # Solved green footer -> None
    pil_solved = Image.new("RGB", (320, 160), (38, 37, 35))
    ImageDraw.Draw(pil_solved).rounded_rectangle(
        [140, 60, 280, 96], radius=6, fill=(118, 170, 78)
    )
    assert (
        detect_retry_puzzle_button(
            np.asarray(pil_solved, dtype=np.uint8), offset_x=700, offset_y=500, board_size=640
        )
        is None
    )

    # Failed footer with small red "-14" rating text AND red Retry button
    pil_failed = Image.new("RGB", (320, 160), (38, 37, 35))
    draw = ImageDraw.Draw(pil_failed)
    draw.text((28, 35), "-14", fill=(230, 60, 50))
    draw.rounded_rectangle([24, 72, 84, 98], radius=5, fill=(232, 58, 48))
    draw.arc([46, 77, 62, 93], start=40, end=310, fill=(255, 255, 255), width=2)
    failed_roi = np.asarray(pil_failed, dtype=np.uint8)

    retry_btn = detect_retry_puzzle_button(
        failed_roi, offset_x=700, offset_y=500, board_size=640
    )
    assert retry_btn is not None
    assert abs(retry_btn[0] - (700 + 54)) <= 2
    assert abs(retry_btn[1] - (500 + 85)) <= 2

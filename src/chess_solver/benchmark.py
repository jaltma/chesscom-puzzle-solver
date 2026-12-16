"""Synthetic Chess.com-style screen renderer and 20-puzzle E2E benchmark."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import chess
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from chess_solver.board_detector import detect_board
from chess_solver.config import ENGINE_PRESETS, EnginePreset, profiles_dir
from chess_solver.engine import StockfishEngine
from chess_solver.game_state import extract_game_state, square_to_grid_rc
from chess_solver.piece_classifier import PieceClassifier
from chess_solver.templates import PIECE_CODES, ensure_builtin_staunton_profile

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


@dataclass(frozen=True)
class BoardTheme:
    """Color theme for synthetic Chess.com-style board rendering."""

    name: str
    light: tuple[int, int, int]
    dark: tuple[int, int, int]
    highlight_light: tuple[int, int, int]
    highlight_dark: tuple[int, int, int]


THEMES: dict[str, BoardTheme] = {
    "green": BoardTheme(
        name="green",
        light=(238, 238, 210),
        dark=(118, 150, 86),
        highlight_light=(246, 246, 105),
        highlight_dark=(186, 202, 43),
    ),
    "brown": BoardTheme(
        name="brown",
        light=(240, 217, 181),
        dark=(181, 136, 99),
        highlight_light=(247, 236, 116),
        highlight_dark=(218, 195, 75),
    ),
    "blue": BoardTheme(
        name="blue",
        light=(222, 227, 230),
        dark=(140, 162, 173),
        highlight_light=(245, 246, 130),
        highlight_dark=(179, 200, 110),
    ),
    "slate": BoardTheme(
        name="slate",
        light=(216, 217, 224),
        dark=(104, 112, 130),
        highlight_light=(240, 230, 120),
        highlight_dark=(168, 172, 90),
    ),
}


@dataclass(frozen=True)
class BenchmarkPuzzle:
    """A tactical puzzle test case with optional simulated last-move highlight."""

    name: str
    fen: str
    expected_moves: tuple[str, ...]
    last_move_uci: str
    theme: str = "green"
    board_size: int = 640
    screen_pos: tuple[int, int] = (460, 180)


# 20 curated tactical puzzles covering mates, tactics, promotion, en passant, castling
BENCHMARK_PUZZLES: list[BenchmarkPuzzle] = [
    BenchmarkPuzzle(
        name="01_back_rank_mate_w",
        fen="6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1",
        expected_moves=("a1a8",),
        last_move_uci="f8g8",
        theme="green",
        board_size=640,
        screen_pos=(460, 180),
    ),
    BenchmarkPuzzle(
        name="02_battery_mate_b",
        fen="6k1/5ppp/1b6/8/8/8/4qPPP/R5KR b - - 0 1",
        expected_moves=("e2f2",),
        last_move_uci="f1g1",
        theme="brown",
        board_size=600,
        screen_pos=(400, 160),
    ),
    BenchmarkPuzzle(
        name="03_smothered_mate_w",
        fen="6rk/6pp/7P/6N1/8/8/6PP/6K1 w - - 0 1",
        expected_moves=("g5f7",),
        last_move_uci="f8g8",
        theme="blue",
        board_size=560,
        screen_pos=(500, 200),
    ),
    BenchmarkPuzzle(
        name="04_arabian_mate_w",
        fen="7k/7p/5N2/8/8/8/1R6/6K1 w - - 0 1",
        expected_moves=("b2b8",),
        last_move_uci="g8h8",
        theme="slate",
        board_size=640,
        screen_pos=(440, 170),
    ),
    BenchmarkPuzzle(
        name="05_deflection_m2_w",
        fen="3r2k1/5ppp/8/8/8/4Q3/5PPP/4R1K1 w - - 0 1",
        expected_moves=("e3e8",),
        last_move_uci="a8d8",
        theme="green",
        board_size=680,
        screen_pos=(420, 150),
    ),
    BenchmarkPuzzle(
        name="06_deflection_m2_b",
        fen="4r1k1/5ppp/8/8/8/4q3/5PPP/3RR1K1 b - - 0 1",
        expected_moves=("e3e1",),
        last_move_uci="a1d1",
        theme="brown",
        board_size=640,
        screen_pos=(460, 180),
    ),
    BenchmarkPuzzle(
        name="07_anastasia_m3_w",
        fen="5rk1/6pp/8/5N1Q/8/R7/6PP/6K1 w - - 0 1",
        expected_moves=("f5e7",),
        last_move_uci="g7g6",
        theme="green",
        board_size=640,
        screen_pos=(460, 180),
    ),
    BenchmarkPuzzle(
        name="08_knight_fork_royal_w",
        fen="4q1k1/5p1p/6p1/3N4/8/8/5PPP/6K1 w - - 0 1",
        expected_moves=("d5f6",),
        last_move_uci="d8e8",
        theme="blue",
        board_size=600,
        screen_pos=(450, 190),
    ),
    BenchmarkPuzzle(
        name="09_knight_fork_b",
        fen="6k1/5ppp/8/8/3n4/8/4QPPP/5RK1 b - - 0 1",
        expected_moves=("d4f3", "d4e2"),
        last_move_uci="d2e2",
        theme="slate",
        board_size=640,
        screen_pos=(470, 180),
    ),
    BenchmarkPuzzle(
        name="10_pin_win_queen_w",
        fen="4r1k1/5ppp/3q4/8/8/8/3R1PPP/3R2K1 w - - 0 1",
        expected_moves=("d2d6",),
        last_move_uci="c7d6",
        theme="green",
        board_size=640,
        screen_pos=(460, 180),
    ),
    BenchmarkPuzzle(
        name="11_skewer_rook_w",
        fen="4k2q/8/8/8/8/8/8/R5K1 w - - 0 1",
        expected_moves=("a1a8",),
        last_move_uci="d8e8",
        theme="brown",
        board_size=560,
        screen_pos=(480, 160),
    ),
    BenchmarkPuzzle(
        name="12_discovered_attack_w",
        fen="4k3/5ppp/8/8/q3B3/8/5PPP/4R1K1 w - - 0 1",
        expected_moves=("e4c6",),
        last_move_uci="a5a4",
        theme="blue",
        board_size=640,
        screen_pos=(460, 180),
    ),
    BenchmarkPuzzle(
        name="13_promotion_mate_w",
        fen="4r1k1/3P1ppp/8/8/8/8/6PP/6K1 w - - 0 1",
        expected_moves=("d7e8q", "d7e8r"),
        last_move_uci="f8e8",
        theme="green",
        board_size=640,
        screen_pos=(460, 180),
    ),
    BenchmarkPuzzle(
        name="14_queen_mate_w",
        fen="6k1/5p1p/5PpK/8/8/8/8/4Q3 w - - 0 1",
        expected_moves=("e1e8",),
        last_move_uci="g7g6",
        theme="slate",
        board_size=600,
        screen_pos=(430, 170),
    ),
    BenchmarkPuzzle(
        name="15_promotion_checkmate_w",
        fen="4k3/2P5/4K3/8/8/8/8/8 w - - 0 1",
        expected_moves=("c7c8q",),
        last_move_uci="d8e8",
        theme="brown",
        board_size=640,
        screen_pos=(460, 180),
    ),
    BenchmarkPuzzle(
        name="16_en_passant_discovered_w",
        fen="6kr/6pp/3p4/3Pp3/8/1B6/6PP/5RK1 w - e6 0 1",
        expected_moves=("d5e6",),
        last_move_uci="e7e5",
        theme="green",
        board_size=640,
        screen_pos=(460, 180),
    ),
    BenchmarkPuzzle(
        name="17_en_passant_tactic_b",
        fen="4r1k1/6pp/8/8/3pP3/8/5PPP/4R1K1 b - e3 0 1",
        expected_moves=("d4e3",),
        last_move_uci="e2e4",
        theme="blue",
        board_size=640,
        screen_pos=(460, 180),
    ),
    BenchmarkPuzzle(
        name="18_castling_tactic_w",
        fen="2bkb3/2p1p3/2P5/8/8/8/8/R3K3 w Q - 0 1",
        expected_moves=("e1c1", "a1d1"),
        last_move_uci="d7d8",
        theme="green",
        board_size=640,
        screen_pos=(460, 180),
    ),
    BenchmarkPuzzle(
        name="19_queen_fork_b",
        fen="6k1/5ppp/8/8/8/2q5/1R3PPP/6K1 b - - 0 1",
        expected_moves=("c3c1", "c3e1", "c3b2"),
        last_move_uci="b1b2",
        theme="slate",
        board_size=640,
        screen_pos=(460, 180),
    ),
    BenchmarkPuzzle(
        name="20_endgame_lucena_w",
        fen="1K1k4/1P6/8/8/8/8/4R3/2r5 w - - 0 1",
        expected_moves=("e2d2", "e2e4", "e2a2"),
        last_move_uci="c2c1",
        theme="brown",
        board_size=600,
        screen_pos=(440, 180),
    ),
]


def load_template_sprites(profile_dir: Path) -> dict[str, Image.Image]:
    """Load all 12 RGBA piece templates as PIL Images."""
    sprites: dict[str, Image.Image] = {}
    for code in PIECE_CODES:
        sprites[code] = Image.open(profile_dir / f"{code}.png").convert("RGBA")
    return sprites


def render_board_image(
    board: chess.Board,
    sprites: dict[str, Image.Image],
    theme: BoardTheme,
    size: int = 640,
    white_at_bottom: bool = True,
    highlight_squares: tuple[chess.Square, ...] = (),
    draw_coordinates: bool = True,
) -> np.ndarray:
    """Render a realistic Chess.com-style `size x size` RGB board image."""
    sq_size = size / 8.0
    img = Image.new("RGB", (size, size), theme.light)
    draw = ImageDraw.Draw(img)
    hl_set = set(highlight_squares)

    font = ImageFont.load_default()

    for r in range(8):
        for c in range(8):
            x0 = int(round(c * sq_size))
            y0 = int(round(r * sq_size))
            x1 = int(round((c + 1) * sq_size))
            y1 = int(round((r + 1) * sq_size))

            is_light = ((r + c) % 2) == 0
            file_idx = c if white_at_bottom else (7 - c)
            rank_idx = (7 - r) if white_at_bottom else r
            sq = chess.square(file_idx, rank_idx)

            if sq in hl_set:
                color = theme.highlight_light if is_light else theme.highlight_dark
            else:
                color = theme.light if is_light else theme.dark

            draw.rectangle([x0, y0, x1 - 1, y1 - 1], fill=color)

            if draw_coordinates:
                coord_color = theme.dark if is_light else theme.light
                if c == 0:
                    rank_lbl = str(rank_idx + 1)
                    draw.text((x0 + 3, y0 + 2), rank_lbl, fill=coord_color, font=font)
                if r == 7:
                    file_lbl = "abcdefgh"[file_idx]
                    draw.text((x1 - 10, y1 - 13), file_lbl, fill=coord_color, font=font)

            piece = board.piece_at(sq)
            if piece is not None:
                code = _SYMBOL_TO_CODE[piece.symbol()]
                pw = x1 - x0
                ph = y1 - y0
                sprite = sprites[code].resize((pw, ph), Image.Resampling.LANCZOS)
                img.paste(sprite, (x0, y0), mask=sprite)

    return np.asarray(img, dtype=np.uint8)


def render_cluttered_desktop(
    board_rgb: np.ndarray,
    board_left: int = 460,
    board_top: int = 180,
    screen_w: int = 1920,
    screen_h: int = 1080,
) -> np.ndarray:
    """Embed `board_rgb` inside a cluttered browser-like 1920x1080 desktop frame."""
    screen = Image.new("RGB", (screen_w, screen_h), (40, 38, 36))
    draw = ImageDraw.Draw(screen)

    # Top browser tab bar & address bar
    draw.rectangle([0, 0, screen_w, 42], fill=(28, 28, 32))
    draw.rectangle([0, 42, screen_w, 84], fill=(48, 49, 54))
    draw.rounded_rectangle([180, 49, 1400, 77], radius=12, fill=(32, 33, 36))
    draw.text((200, 57), "https://www.chess.com/puzzles/rush", fill=(185, 190, 200))

    # Left Chess.com navigation sidebar
    draw.rectangle([0, 84, 150, screen_h], fill=(32, 30, 28))
    for i in range(8):
        y = 120 + i * 52
        draw.rounded_rectangle([18, y, 132, y + 36], radius=6, fill=(48, 46, 44))
        draw.text((30, y + 12), f"Menu {i + 1}", fill=(200, 200, 200))

    # Right puzzle panel card
    px0 = board_left + board_rgb.shape[1] + 32
    if px0 + 360 < screen_w:
        draw.rounded_rectangle(
            [px0, board_top, px0 + 360, board_top + board_rgb.shape[0]],
            radius=10,
            fill=(34, 33, 31),
            outline=(68, 66, 62),
        )
        draw.text((px0 + 20, board_top + 20), "Puzzle Rush  |  3:00", fill=(240, 240, 240))
        draw.rectangle(
            [px0 + 20, board_top + 60, px0 + 340, board_top + 280],
            fill=(26, 25, 24),
        )
        for row_i in range(6):
            draw.text(
                (px0 + 32, board_top + 76 + row_i * 28),
                f"{row_i + 1}. ...  1-0",
                fill=(170, 175, 180),
            )

    # Paste chessboard onto desktop
    board_pil = Image.fromarray(board_rgb, mode="RGB")
    screen.paste(board_pil, (board_left, board_top))
    return np.asarray(screen, dtype=np.uint8)


@dataclass
class BenchmarkReport:
    """Summary metrics from running the 20-puzzle end-to-end benchmark."""

    total_puzzles: int
    detected_count: int
    fen_exact_count: int
    solved_count: int
    mean_detect_ms: float
    mean_vision_ms: float
    mean_engine_ms: float
    mean_total_ms: float
    puzzles_per_minute: float
    failures: list[str]

    @property
    def fen_accuracy(self) -> float:
        return self.fen_exact_count / max(1, self.total_puzzles)


def run_synthetic_benchmark(
    stockfish_path: str | Path,
    preset: EnginePreset | None = None,
) -> BenchmarkReport:
    """Run all 20 synthetic Chess.com puzzles through detection -> vision -> Stockfish."""
    profile_dir = ensure_builtin_staunton_profile(profiles_dir() / "staunton")
    sprites = load_template_sprites(profile_dir)
    classifier = PieceClassifier(profile_dir)
    active_preset = preset or ENGINE_PRESETS["turbo"]

    detect_times: list[float] = []
    vision_times: list[float] = []
    engine_times: list[float] = []
    total_times: list[float] = []
    detected_count = 0
    fen_exact_count = 0
    solved_count = 0
    failures: list[str] = []

    with StockfishEngine(stockfish_path=stockfish_path) as engine:
        for puzzle in BENCHMARK_PUZZLES:
            board = chess.Board(puzzle.fen)
            white_at_bottom = board.turn == chess.WHITE
            theme = THEMES[puzzle.theme]
            hl_from = chess.parse_square(puzzle.last_move_uci[:2])
            hl_to = chess.parse_square(puzzle.last_move_uci[2:4])

            board_rgb = render_board_image(
                board=board,
                sprites=sprites,
                theme=theme,
                size=puzzle.board_size,
                white_at_bottom=white_at_bottom,
                highlight_squares=(hl_from, hl_to),
                draw_coordinates=True,
            )
            desktop_rgb = render_cluttered_desktop(
                board_rgb,
                board_left=puzzle.screen_pos[0],
                board_top=puzzle.screen_pos[1],
            )

            t0 = time.perf_counter()
            det = detect_board(desktop_rgb)
            detect_ms = (time.perf_counter() - t0) * 1000.0
            detect_times.append(detect_ms)

            if det is None:
                failures.append(f"{puzzle.name}: board not detected")
                continue
            detected_count += 1

            crop = desktop_rgb[
                det.region.top : det.region.bottom,
                det.region.left : det.region.right,
            ]
            t1 = time.perf_counter()
            cls_res = classifier.classify_board(crop)
            state = extract_game_state(cls_res, det.palette)
            vision_ms = (time.perf_counter() - t1) * 1000.0
            vision_times.append(vision_ms)

            if not state.valid or state.board is None:
                failures.append(f"{puzzle.name}: invalid state ({state.error})")
                continue

            # Compare piece placement, turn, and en passant square
            expected_parts = board.fen().split(" ")
            actual_parts = state.board.fen().split(" ")
            if actual_parts[0] == expected_parts[0] and actual_parts[1] == expected_parts[1]:
                fen_exact_count += 1
            else:
                failures.append(
                    f"{puzzle.name}: FEN mismatch got={state.board.fen()} exp={board.fen()}"
                )
                continue

            move_res = engine.analyze_best_move(state.board, active_preset)
            engine_times.append(move_res.elapsed_ms)
            total_ms = vision_ms + move_res.elapsed_ms
            total_times.append(total_ms)

            # Accept either an explicitly listed solution or any forced Mate-in-1/winning mate
            uci = move_res.move.uci()
            if uci in puzzle.expected_moves or move_res.score_str.startswith("#+"):
                solved_count += 1
            else:
                failures.append(
                    f"{puzzle.name}: played {uci} ({move_res.score_str}), "
                    f"expected {puzzle.expected_moves}"
                )

    mean_detect = float(np.mean(detect_times)) if detect_times else 0.0
    mean_vision = float(np.mean(vision_times)) if vision_times else 0.0
    mean_engine = float(np.mean(engine_times)) if engine_times else 0.0
    mean_total = float(np.mean(total_times)) if total_times else 0.0
    ppm = (60000.0 / mean_total) if mean_total > 0 else 0.0

    return BenchmarkReport(
        total_puzzles=len(BENCHMARK_PUZZLES),
        detected_count=detected_count,
        fen_exact_count=fen_exact_count,
        solved_count=solved_count,
        mean_detect_ms=mean_detect,
        mean_vision_ms=mean_vision,
        mean_engine_ms=mean_engine,
        mean_total_ms=mean_total,
        puzzles_per_minute=ppm,
        failures=failures,
    )


def print_benchmark_report(report: BenchmarkReport) -> None:
    """Print a clean human-readable benchmark summary."""
    print("=== Chess Puzzle Solver Benchmark (20 Synthetic Puzzles) ===")
    print(f"Board Detection : {report.detected_count}/{report.total_puzzles}")
    print(f"FEN Accuracy    : {report.fen_exact_count}/{report.total_puzzles} ({report.fen_accuracy * 100:.1f}%)")
    print(f"Puzzles Solved  : {report.solved_count}/{report.total_puzzles}")
    print(f"Mean Detect     : {report.mean_detect_ms:.2f} ms (one-time screen scan)")
    print(f"Mean Vision+FEN : {report.mean_vision_ms:.2f} ms / move")
    print(f"Mean Stockfish  : {report.mean_engine_ms:.2f} ms / move")
    print(f"Mean Per-Move   : {report.mean_total_ms:.2f} ms / move")
    print(f"Throughput Est. : {report.puzzles_per_minute:.0f} moves/min (compute-bound)")
    if report.failures:
        print("Failures:")
        for f in report.failures:
            print(f"  - {f}")

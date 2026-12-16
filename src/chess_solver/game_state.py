"""Game state, last-move highlight, orientation, and FEN extraction."""

from __future__ import annotations

from dataclasses import dataclass

import chess
import numpy as np

from chess_solver.board_detector import BoardPalette
from chess_solver.piece_classifier import ClassificationResult

_CODE_TO_SYMBOL: dict[str, str] = {
    "wP": "P",
    "wN": "N",
    "wB": "B",
    "wR": "R",
    "wQ": "Q",
    "wK": "K",
    "bP": "p",
    "bN": "n",
    "bB": "b",
    "bR": "r",
    "bQ": "q",
    "bK": "k",
}


@dataclass
class GameState:
    """Extracted chess position and metadata from a classified board."""

    board: chess.Board | None
    fen: str
    white_at_bottom: bool
    highlighted_squares: list[tuple[int, int]]
    valid: bool
    error: str = ""


def grid_rc_to_square(row: int, col: int, white_at_bottom: bool) -> chess.Square:
    """Convert `(row, col)` (top-left = `(0, 0)`) to `chess.Square`."""
    if white_at_bottom:
        file_idx = col
        rank_idx = 7 - row
    else:
        file_idx = 7 - col
        rank_idx = row
    return chess.square(file_idx, rank_idx)


def square_to_grid_rc(square: chess.Square, white_at_bottom: bool) -> tuple[int, int]:
    """Convert `chess.Square` to `(row, col)` in display grid coordinates."""
    file_idx = chess.square_file(square)
    rank_idx = chess.square_rank(square)
    if white_at_bottom:
        return 7 - rank_idx, file_idx
    return rank_idx, 7 - file_idx


def detect_highlighted_squares(
    bg_colors: np.ndarray,
    palette: BoardPalette,
    threshold: float = 28.0,
) -> list[tuple[int, int]]:
    """Return `(row, col)` squares whose background deviates from the board palette."""
    highlighted: list[tuple[int, int]] = []
    for r in range(8):
        for c in range(8):
            is_even = ((r + c) % 2) == 0
            is_light = is_even if palette.light_is_even else (not is_even)
            expected = palette.light_color if is_light else palette.dark_color
            delta = float(np.abs(bg_colors[r, c] - expected).sum())
            if delta > threshold:
                highlighted.append((r, c))
    return highlighted


def _infer_turn_from_highlights(
    grid: list[list[str | None]],
    bg_colors: np.ndarray,
    highlighted: list[tuple[int, int]],
) -> chess.Color | None:
    """Infer side-to-move from highlighted squares (opponent just moved there)."""
    if len(highlighted) < 2:
        return None

    empty_hl = [(r, c) for r, c in highlighted if grid[r][c] is None]
    occ_hl = [(r, c, grid[r][c]) for r, c in highlighted if grid[r][c] is not None]

    if not empty_hl or not occ_hl:
        return None

    colors_in_occ = {code[0] for _, _, code in occ_hl if code is not None}
    if len(colors_in_occ) == 1:
        moved_color = chess.WHITE if next(iter(colors_in_occ)) == "w" else chess.BLACK
        return not moved_color

    # If a king is also highlighted red (in check), exclude red-hued squares when
    # identifying the yellow last-move target square.
    non_king_colors = {
        code[0] for _, _, code in occ_hl if code is not None and code[1] != "K"
    }
    if len(non_king_colors) == 1:
        moved_color = chess.WHITE if next(iter(non_king_colors)) == "w" else chess.BLACK
        return not moved_color

    # Mixed-color highlights (e.g., stale selected piece + opponent's last move):
    # prefer the color consistent with board orientation heuristic (top side just moved).
    inferred_w_bottom = _infer_white_at_bottom_heuristic(grid)
    expected_moved = "b" if inferred_w_bottom else "w"
    if expected_moved in colors_in_occ:
        moved_color = chess.BLACK if inferred_w_bottom else chess.WHITE
        return not moved_color

    ref_bg = np.mean([bg_colors[r, c] for r, c in empty_hl], axis=0)
    best_sq = min(
        occ_hl,
        key=lambda item: float(np.abs(bg_colors[item[0], item[1]] - ref_bg).sum()),
    )
    moved_color = chess.WHITE if best_sq[2][0] == "w" else chess.BLACK  # type: ignore[index]
    return not moved_color


def _infer_white_at_bottom_heuristic(grid: list[list[str | None]]) -> bool:
    """Infer board orientation from piece row positions when highlights are absent."""
    w_pawn_rows: list[int] = []
    b_pawn_rows: list[int] = []
    w_king_row: int | None = None
    b_king_row: int | None = None

    for r in range(8):
        for c in range(8):
            code = grid[r][c]
            if code == "wP":
                w_pawn_rows.append(r)
            elif code == "bP":
                b_pawn_rows.append(r)
            elif code == "wK":
                w_king_row = r
            elif code == "bK":
                b_king_row = r

    if w_pawn_rows and b_pawn_rows:
        return (sum(w_pawn_rows) / len(w_pawn_rows)) >= (sum(b_pawn_rows) / len(b_pawn_rows))
    if w_king_row is not None and b_king_row is not None:
        return w_king_row >= b_king_row
    return True


def _build_board_from_grid(
    grid: list[list[str | None]],
    white_at_bottom: bool,
    side_to_move: chess.Color,
    highlighted: list[tuple[int, int]],
) -> tuple[chess.Board | None, str, str]:
    """Construct and validate a `chess.Board` for a fixed orientation and turn."""
    # Check pawn placement on rank 1 or rank 8
    for r in (0, 7):
        for c in range(8):
            code = grid[r][c]
            if code in ("wP", "bP"):
                return None, "", "Pawn detected on back rank"

    board = chess.Board.empty()
    board.turn = side_to_move

    w_kings = 0
    b_kings = 0
    for r in range(8):
        for c in range(8):
            code = grid[r][c]
            if code is None:
                continue
            sq = grid_rc_to_square(r, c, white_at_bottom)
            piece = chess.Piece.from_symbol(_CODE_TO_SYMBOL[code])
            board.set_piece_at(sq, piece)
            if code == "wK":
                w_kings += 1
            elif code == "bK":
                b_kings += 1

    if w_kings != 1 or b_kings != 1:
        return None, "", f"Invalid king count (wK={w_kings}, bK={b_kings})"

    # Infer castling rights from king/rook home squares
    castling_fen = ""
    if board.piece_at(chess.E1) == chess.Piece(chess.KING, chess.WHITE):
        if board.piece_at(chess.H1) == chess.Piece(chess.ROOK, chess.WHITE):
            castling_fen += "K"
        if board.piece_at(chess.A1) == chess.Piece(chess.ROOK, chess.WHITE):
            castling_fen += "Q"
    if board.piece_at(chess.E8) == chess.Piece(chess.KING, chess.BLACK):
        if board.piece_at(chess.H8) == chess.Piece(chess.ROOK, chess.BLACK):
            castling_fen += "k"
        if board.piece_at(chess.A8) == chess.Piece(chess.ROOK, chess.BLACK):
            castling_fen += "q"
    board.set_castling_fen(castling_fen or "-")

    # Infer en passant square if highlights show a 2-rank opponent pawn push
    opp_pawn_code = "bP" if side_to_move == chess.WHITE else "wP"
    empty_hl = [(r, c) for r, c in highlighted if grid[r][c] is None]
    occ_opp_pawns = [(r, c) for r, c in highlighted if grid[r][c] == opp_pawn_code]
    if len(empty_hl) == 1 and len(occ_opp_pawns) == 1:
        from_sq = grid_rc_to_square(empty_hl[0][0], empty_hl[0][1], white_at_bottom)
        to_sq = grid_rc_to_square(occ_opp_pawns[0][0], occ_opp_pawns[0][1], white_at_bottom)
        from_rank = chess.square_rank(from_sq)
        to_rank = chess.square_rank(to_sq)
        expected_home = 6 if side_to_move == chess.WHITE else 1
        if (
            chess.square_file(from_sq) == chess.square_file(to_sq)
            and from_rank == expected_home
            and abs(to_rank - from_rank) == 2
        ):
            ep_rank = (from_rank + to_rank) // 2
            board.ep_square = chess.square(chess.square_file(to_sq), ep_rank)
            if board.status() & chess.STATUS_INVALID_EP_SQUARE:
                board.ep_square = None

    if board.was_into_check():
        return None, board.fen(), "Opponent king is already in check"
    if not any(board.legal_moves):
        return None, board.fen(), "No legal moves available"
    if not board.is_valid():
        status = board.status()
        status_label = status.name or str(int(status))
        return None, board.fen(), f"Invalid position ({status_label})"

    return board, board.fen(), ""


def extract_game_state(
    classification: ClassificationResult,
    palette: BoardPalette,
    orientation_override: str = "auto",
    turn_hint: chess.Color | None = None,
) -> GameState:
    """Convert classified 8x8 pieces + backgrounds into a validated `GameState`."""
    highlighted = detect_highlighted_squares(classification.bg_colors, palette)
    hl_turn = _infer_turn_from_highlights(
        classification.grid, classification.bg_colors, highlighted
    )

    if orientation_override == "white":
        white_at_bottom = True
    elif orientation_override == "black":
        white_at_bottom = False
    elif hl_turn is not None:
        # Chess.com puzzles orient the side-to-move at the bottom
        white_at_bottom = hl_turn == chess.WHITE
    else:
        white_at_bottom = _infer_white_at_bottom_heuristic(classification.grid)

    if turn_hint is not None:
        side_to_move = turn_hint
    elif hl_turn is not None:
        side_to_move = hl_turn
    else:
        side_to_move = chess.WHITE if white_at_bottom else chess.BLACK

    board, fen, error = _build_board_from_grid(
        classification.grid, white_at_bottom, side_to_move, highlighted
    )
    if board is not None:
        return GameState(
            board=board,
            fen=fen,
            white_at_bottom=white_at_bottom,
            highlighted_squares=highlighted,
            valid=True,
        )

    # If highlight was absent/ambiguous, try the alternate turn before failing
    if hl_turn is None and turn_hint is None:
        alt_board, alt_fen, alt_err = _build_board_from_grid(
            classification.grid, white_at_bottom, not side_to_move, highlighted
        )
        if alt_board is not None:
            return GameState(
                board=alt_board,
                fen=alt_fen,
                white_at_bottom=white_at_bottom,
                highlighted_squares=highlighted,
                valid=True,
            )
        error = f"{error}; alt turn: {alt_err}"

    return GameState(
        board=None,
        fen=fen,
        white_at_bottom=white_at_bottom,
        highlighted_squares=highlighted,
        valid=False,
        error=error,
    )

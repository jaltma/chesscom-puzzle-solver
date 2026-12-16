"""Vectorized background-invariant chess piece classifier."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from chess_solver.board_detector import sample_square_backgrounds
from chess_solver.templates import PIECE_CODES


@dataclass
class ClassificationResult:
    """Classified 8x8 piece grid, square backgrounds, and timing metrics."""

    grid: list[list[str | None]]  # 8x8 piece codes (e.g. 'wP', 'bK') or None
    bg_colors: np.ndarray  # (8, 8, 3) float32 RGB
    confidences: np.ndarray  # (8, 8) float32 in [0, 1]
    elapsed_ms: float
    mean_piece_confidence: float = 1.0


class PieceClassifier:
    """Fast vectorized alpha-composited template matcher for 64 board squares."""

    def __init__(self, profile_dir: Path, patch_size: int = 40) -> None:
        self.profile_dir = Path(profile_dir)
        self.patch_size = patch_size

        t_rgb = np.zeros((len(PIECE_CODES), patch_size, patch_size, 3), dtype=np.float32)
        t_alpha = np.zeros((len(PIECE_CODES), patch_size, patch_size, 1), dtype=np.float32)

        for idx, code in enumerate(PIECE_CODES):
            path = self.profile_dir / f"{code}.png"
            if not path.is_file():
                raise FileNotFoundError(f"Missing piece template: {path}")
            with Image.open(path) as img:
                rgba = np.asarray(img.convert("RGBA"), dtype=np.uint8)
            resized = cv2.resize(rgba, (patch_size, patch_size), interpolation=cv2.INTER_AREA)
            t_rgb[idx] = resized[:, :, :3].astype(np.float32)
            t_alpha[idx, :, :, 0] = resized[:, :, 3].astype(np.float32) / 255.0

        self._t_rgb = t_rgb
        self._t_alpha = t_alpha
        self._t_fg_mask = t_alpha[:, :, :, 0] > 0.08

        # Interior mask cropping outer 8% border to eliminate grid-line jitter
        margin = max(2, int(round(0.08 * patch_size)))
        inner = np.zeros((patch_size, patch_size), dtype=bool)
        inner[margin : patch_size - margin, margin : patch_size - margin] = True

        # Per-square masks ignoring rank/file coordinate label corners on edges
        sq_masks = np.broadcast_to(inner, (64, patch_size, patch_size)).copy()
        tl_cut = int(round(0.26 * patch_size))
        br_cut = int(round(0.74 * patch_size))
        for r in range(8):
            for c in range(8):
                sq_idx = r * 8 + c
                if c == 0:
                    sq_masks[sq_idx, :tl_cut, :tl_cut] = False
                if r == 7:
                    sq_masks[sq_idx, br_cut:, br_cut:] = False

        self._sq_masks = sq_masks  # (64, P, P)
        self._sq_mask_counts = sq_masks.sum(axis=(1, 2)).astype(np.float32)  # (64,)

    def _slice_squares(self, board_rgb: np.ndarray) -> np.ndarray:
        """Extract all 64 squares into `(64, P, P, 3)` float32 array."""
        h, w, _ = board_rgb.shape
        p = self.patch_size
        patches = np.empty((64, p, p, 3), dtype=np.float32)
        for r in range(8):
            y0 = int(round(r * h / 8.0))
            y1 = int(round((r + 1) * h / 8.0))
            for c in range(8):
                x0 = int(round(c * w / 8.0))
                x1 = int(round((c + 1) * w / 8.0))
                crop = board_rgb[y0:y1, x0:x1]
                patches[r * 8 + c] = cv2.resize(
                    crop, (p, p), interpolation=cv2.INTER_AREA
                ).astype(np.float32)
        return patches

    def _score_candidates(
        self,
        patches: np.ndarray,
        bgs: np.ndarray,
        s_masks: np.ndarray,
        s_fg: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute `(best_piece_idx, best_score, best_full_err)` for candidate squares."""
        # Composite all 12 piece templates onto each square's actual background
        # Shapes: alpha (1, 12, P, P, 1), rgb (1, 12, P, P, 3), bgs (K, 1, 1, 1, 3)
        alpha = self._t_alpha[None, ...]
        t_rgb = self._t_rgb[None, ...]
        comp = alpha * t_rgb + (1.0 - alpha) * bgs[:, None, None, None, :]

        # Channel-mean L1 error: (K, 12, P, P)
        abs_err = np.abs(patches[:, None, ...] - comp).mean(axis=4)

        mask_f = s_masks[:, None, :, :].astype(np.float32)  # (K, 1, P, P)
        full_denom = np.maximum(mask_f.sum(axis=(2, 3)), 1.0)
        full_err = (abs_err * mask_f).sum(axis=(2, 3)) / full_denom  # (K, 12)

        union_mask = s_masks[:, None, :, :] & (
            self._t_fg_mask[None, :, :, :] | s_fg[:, None, :, :]
        )
        union_f = union_mask.astype(np.float32)
        union_denom = np.maximum(union_f.sum(axis=(2, 3)), 1.0)
        union_err = (abs_err * union_f).sum(axis=(2, 3)) / union_denom  # (K, 12)

        combined = 0.55 * full_err + 0.45 * union_err
        best_idx = np.argmin(combined, axis=1)
        row_idx = np.arange(len(patches))
        return best_idx, combined[row_idx, best_idx], full_err[row_idx, best_idx]

    def classify_board(self, board_rgb: np.ndarray) -> ClassificationResult:
        """Classify all 64 squares of an RGB board crop."""
        t0 = time.perf_counter()

        bg_grid = sample_square_backgrounds(board_rgb)  # (8, 8, 3)
        bgs_flat = bg_grid.reshape(64, 3)
        patches = self._slice_squares(board_rgb)  # (64, P, P, 3)

        fg_diff = np.abs(patches - bgs_flat[:, None, None, :]).max(axis=3)  # (64, P, P)
        fg_mask = (fg_diff > 20.0) & self._sq_masks
        fg_frac = fg_mask.sum(axis=(1, 2)) / self._sq_mask_counts

        occ_indices = np.where(fg_frac >= 0.032)[0]
        grid: list[list[str | None]] = [[None] * 8 for _ in range(8)]
        confidences = np.ones((8, 8), dtype=np.float32)

        if len(occ_indices) > 0:
            s_patches = patches[occ_indices]
            s_bgs = bgs_flat[occ_indices]
            s_masks = self._sq_masks[occ_indices]
            s_fg = fg_mask[occ_indices]

            best_idx, best_score, best_full = self._score_candidates(
                s_patches, s_bgs, s_masks, s_fg
            )

            # Check ±1px shifts for any square whose match error is relatively high
            ambiguous = np.where(best_score > 16.0)[0]
            if len(ambiguous) > 0:
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    shifted = np.roll(s_patches[ambiguous], shift=(dy, dx), axis=(1, 2))
                    sh_idx, sh_score, sh_full = self._score_candidates(
                        shifted,
                        s_bgs[ambiguous],
                        s_masks[ambiguous],
                        s_fg[ambiguous],
                    )
                    improved = sh_score < best_score[ambiguous]
                    if np.any(improved):
                        upd = ambiguous[improved]
                        best_idx[upd] = sh_idx[improved]
                        best_score[upd] = sh_score[improved]
                        best_full[upd] = sh_full[improved]

            # Reject empty squares with small non-piece marks (e.g. legal move dots)
            empty_l1 = np.abs(s_patches - s_bgs[:, None, None, :]).mean(axis=3)
            empty_full = (empty_l1 * s_masks.astype(np.float32)).sum(axis=(1, 2)) / np.maximum(
                s_masks.sum(axis=(1, 2)).astype(np.float32), 1.0
            )

            piece_confs: list[float] = []
            for i, sq_idx in enumerate(occ_indices):
                r, c = divmod(int(sq_idx), 8)
                if fg_frac[sq_idx] < 0.14 and empty_full[i] < best_full[i] * 0.90:
                    grid[r][c] = None
                    confidences[r, c] = 0.95
                else:
                    conf = float(max(0.0, min(1.0, 1.0 - best_score[i] / 65.0)))
                    grid[r][c] = PIECE_CODES[int(best_idx[i])]
                    confidences[r, c] = conf
                    piece_confs.append(conf)
        else:
            piece_confs = []

        mean_piece_conf = (
            float(sum(piece_confs) / len(piece_confs)) if piece_confs else 1.0
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ClassificationResult(
            grid=grid,
            bg_colors=bg_grid,
            confidences=confidences,
            elapsed_ms=elapsed_ms,
            mean_piece_confidence=mean_piece_conf,
        )

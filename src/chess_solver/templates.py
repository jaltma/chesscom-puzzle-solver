"""Piece template management, built-in Staunton generator, and 1-click live calibration."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from chess_solver.board_detector import sample_square_backgrounds
from chess_solver.config import profiles_dir

PIECE_CODES: tuple[str, ...] = (
    "wP",
    "wN",
    "wB",
    "wR",
    "wQ",
    "wK",
    "bP",
    "bN",
    "bB",
    "bR",
    "bQ",
    "bK",
)


def _draw_staunton_piece(kind: str, is_white: bool, size: int = 128) -> Image.Image:
    """Render a crisp 2x-supersampled Staunton silhouette for offline/fallback use."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    fill = (246, 245, 240, 255) if is_white else (46, 44, 42, 255)
    outline = (34, 32, 30, 255) if is_white else (22, 20, 19, 255)
    detail = (52, 50, 48, 255) if is_white else (224, 222, 216, 255)
    sw = max(2, round(size * 0.032))
    dw = max(2, round(size * 0.025))

    def s(x: float, y: float) -> tuple[float, float]:
        return (x * size, y * size)

    def box(x0: float, y0: float, x1: float, y1: float) -> tuple[float, float, float, float]:
        return (x0 * size, y0 * size, x1 * size, y1 * size)

    def draw_base(top_y: float = 0.77, width_half: float = 0.28) -> None:
        cx = 0.5
        draw.rounded_rectangle(
            box(cx - width_half, top_y, cx + width_half, 0.85),
            radius=round(size * 0.03),
            fill=fill,
            outline=outline,
            width=sw,
        )
        draw.rounded_rectangle(
            box(cx - width_half - 0.04, 0.84, cx + width_half + 0.04, 0.91),
            radius=round(size * 0.025),
            fill=fill,
            outline=outline,
            width=sw,
        )

    if kind == "P":
        draw_base(top_y=0.75, width_half=0.24)
        # Neck & body taper
        draw.polygon(
            [s(0.36, 0.76), s(0.43, 0.44), s(0.57, 0.44), s(0.64, 0.76)],
            fill=fill,
            outline=outline,
        )
        draw.line([s(0.36, 0.76), s(0.43, 0.44)], fill=outline, width=sw)
        draw.line([s(0.64, 0.76), s(0.57, 0.44)], fill=outline, width=sw)
        # Collar
        draw.rounded_rectangle(
            box(0.36, 0.40, 0.64, 0.47),
            radius=round(size * 0.025),
            fill=fill,
            outline=outline,
            width=sw,
        )
        # Head
        draw.ellipse(box(0.35, 0.16, 0.65, 0.44), fill=fill, outline=outline, width=sw)
        if not is_white:
            draw.arc(box(0.40, 0.21, 0.60, 0.39), start=200, end=310, fill=detail, width=dw)

    elif kind == "R":
        draw_base(top_y=0.76, width_half=0.28)
        # Tower shaft
        draw.polygon(
            [s(0.30, 0.77), s(0.33, 0.34), s(0.67, 0.34), s(0.70, 0.77)],
            fill=fill,
            outline=outline,
        )
        draw.line([s(0.30, 0.77), s(0.33, 0.34)], fill=outline, width=sw)
        draw.line([s(0.70, 0.77), s(0.67, 0.34)], fill=outline, width=sw)
        # Battlements / crenellations
        battlements = [
            s(0.24, 0.36),
            s(0.24, 0.17),
            s(0.36, 0.17),
            s(0.36, 0.25),
            s(0.44, 0.25),
            s(0.44, 0.17),
            s(0.56, 0.17),
            s(0.56, 0.25),
            s(0.64, 0.25),
            s(0.64, 0.17),
            s(0.76, 0.17),
            s(0.76, 0.36),
        ]
        draw.polygon(battlements, fill=fill, outline=outline)
        draw.line(battlements + [battlements[0]], fill=outline, width=sw)
        # Horizontal detail bands
        draw.line([s(0.31, 0.40), s(0.69, 0.40)], fill=detail, width=dw)
        draw.line([s(0.30, 0.71), s(0.70, 0.71)], fill=detail, width=dw)

    elif kind == "N":
        draw_base(top_y=0.77, width_half=0.28)
        # Knight silhouette facing left
        pts = [
            s(0.30, 0.78),
            s(0.36, 0.62),
            s(0.48, 0.50),
            s(0.37, 0.46),
            s(0.24, 0.49),
            s(0.18, 0.42),
            s(0.26, 0.28),
            s(0.38, 0.18),
            s(0.43, 0.11),
            s(0.49, 0.17),
            s(0.60, 0.20),
            s(0.73, 0.32),
            s(0.77, 0.50),
            s(0.72, 0.78),
        ]
        draw.polygon(pts, fill=fill, outline=outline)
        draw.line(pts + [pts[0]], fill=outline, width=sw, joint="curve")
        # Eye & mane details
        draw.ellipse(box(0.31, 0.26, 0.37, 0.32), fill=detail)
        draw.line([s(0.60, 0.27), s(0.67, 0.42), s(0.64, 0.63)], fill=detail, width=dw)

    elif kind == "B":
        draw_base(top_y=0.77, width_half=0.27)
        # Finial ball
        draw.ellipse(box(0.44, 0.08, 0.56, 0.20), fill=fill, outline=outline, width=sw)
        # Mitre body
        mitre = [
            s(0.32, 0.77),
            s(0.36, 0.58),
            s(0.29, 0.42),
            s(0.36, 0.26),
            s(0.50, 0.18),
            s(0.64, 0.26),
            s(0.71, 0.42),
            s(0.64, 0.58),
            s(0.68, 0.77),
        ]
        draw.polygon(mitre, fill=fill, outline=outline)
        draw.line(mitre + [mitre[0]], fill=outline, width=sw, joint="curve")
        # Collar and diagonal slit
        draw.rounded_rectangle(
            box(0.33, 0.62, 0.67, 0.68),
            radius=round(size * 0.02),
            fill=fill,
            outline=outline,
            width=sw,
        )
        draw.line([s(0.43, 0.33), s(0.57, 0.47)], fill=detail, width=max(dw + 1, 3))
        draw.line([s(0.50, 0.30), s(0.50, 0.50)], fill=detail, width=dw)

    elif kind == "Q":
        draw_base(top_y=0.77, width_half=0.29)
        # Five crown spikes
        crown = [
            s(0.28, 0.77),
            s(0.16, 0.28),
            s(0.34, 0.48),
            s(0.34, 0.21),
            s(0.45, 0.46),
            s(0.50, 0.16),
            s(0.55, 0.46),
            s(0.66, 0.21),
            s(0.66, 0.48),
            s(0.84, 0.28),
            s(0.72, 0.77),
        ]
        draw.polygon(crown, fill=fill, outline=outline)
        draw.line(crown + [crown[0]], fill=outline, width=sw, joint="curve")
        # Crown tip orbs
        for cx, cy in ((0.16, 0.26), (0.34, 0.19), (0.50, 0.14), (0.66, 0.19), (0.84, 0.26)):
            r = 0.045
            draw.ellipse(box(cx - r, cy - r, cx + r, cy + r), fill=fill, outline=outline, width=sw)
        # Jewels / band
        draw.line([s(0.30, 0.68), s(0.70, 0.68)], fill=detail, width=dw)
        draw.ellipse(box(0.46, 0.54, 0.54, 0.62), fill=detail)

    elif kind == "K":
        draw_base(top_y=0.77, width_half=0.29)
        # Cross at top
        draw.rectangle(box(0.465, 0.08, 0.535, 0.28), fill=fill, outline=outline, width=sw)
        draw.rectangle(box(0.40, 0.135, 0.60, 0.205), fill=fill, outline=outline, width=sw)
        # Crowned shoulders / central dome
        body = [
            s(0.28, 0.77),
            s(0.18, 0.42),
            s(0.24, 0.28),
            s(0.39, 0.28),
            s(0.50, 0.36),
            s(0.61, 0.28),
            s(0.76, 0.28),
            s(0.82, 0.42),
            s(0.72, 0.77),
        ]
        draw.polygon(body, fill=fill, outline=outline)
        draw.line(body + [body[0]], fill=outline, width=sw, joint="curve")
        # Inner ribs
        draw.line([s(0.50, 0.36), s(0.50, 0.69)], fill=detail, width=dw)
        draw.line([s(0.30, 0.68), s(0.70, 0.68)], fill=detail, width=dw)
        draw.arc(box(0.23, 0.33, 0.46, 0.58), start=150, end=330, fill=detail, width=dw)
        draw.arc(box(0.54, 0.33, 0.77, 0.58), start=210, end=30, fill=detail, width=dw)

    return img


def ensure_builtin_staunton_profile(target_dir: Path | None = None) -> Path:
    """Create the built-in `staunton` RGBA template profile if missing."""
    profile_dir = target_dir or (profiles_dir() / "staunton")
    profile_dir.mkdir(parents=True, exist_ok=True)

    missing = [code for code in PIECE_CODES if not (profile_dir / f"{code}.png").is_file()]
    if missing:
        for code in PIECE_CODES:
            is_white = code[0] == "w"
            kind = code[1]
            hi_res = _draw_staunton_piece(kind, is_white=is_white, size=128)
            lo_res = hi_res.resize((64, 64), Image.Resampling.LANCZOS)
            lo_res.save(profile_dir / f"{code}.png")

        meta = {
            "name": profile_dir.name,
            "source": "builtin_staunton",
            "size": 64,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        (profile_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return profile_dir


def list_profiles(root: Path | None = None) -> list[str]:
    """Return available template profile names."""
    base = root or profiles_dir()
    ensure_builtin_staunton_profile(base / "staunton")
    names: list[str] = []
    if base.exists():
        for entry in sorted(base.iterdir()):
            if entry.is_dir() and all((entry / f"{c}.png").is_file() for c in PIECE_CODES):
                names.append(entry.name)
    return names


def _extract_square_patch(board_rgb: np.ndarray, row: int, col: int, out_size: int = 96) -> np.ndarray:
    """Extract square `(row, col)` resized to `out_size x out_size` float32 RGB."""
    h, w, _ = board_rgb.shape
    y0 = int(round(row * h / 8.0))
    y1 = int(round((row + 1) * h / 8.0))
    x0 = int(round(col * w / 8.0))
    x1 = int(round((col + 1) * w / 8.0))
    crop = board_rgb[y0:y1, x0:x1]
    resized = cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_AREA)
    return resized.astype(np.float32)


def _strip_corner_labels(alpha: np.ndarray) -> np.ndarray:
    """Remove disconnected coordinate label components (1-8 / a-h) in corners."""
    h, w = alpha.shape
    binary = (alpha > 0.12).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels <= 1:
        return alpha

    cleaned = alpha.copy()
    center_x0, center_x1 = int(0.28 * w), int(0.72 * w)
    center_y0, center_y1 = int(0.28 * h), int(0.72 * h)

    for lbl in range(1, num_labels):
        x, y, bw, bh, area = stats[lbl]
        cx = x + bw * 0.5
        cy = y + bh * 0.5
        # Keep any component intersecting the central piece region
        intersects_center = (x + bw > center_x0) and (x < center_x1) and (y + bh > center_y0) and (y < center_y1)
        if intersects_center:
            continue
        # Remove small components tucked in top-left or bottom-right corners (coordinate labels)
        in_tl = (x + bw < int(0.32 * w)) and (y + bh < int(0.32 * h))
        in_br = (x > int(0.68 * w)) and (y > int(0.68 * h))
        if in_tl or in_br or area < int(0.012 * h * w):
            cleaned[labels == lbl] = 0.0
        else:
            # Also ignore isolated fringe dots far from center
            if cx < 0.25 * w or cx > 0.75 * w or cy < 0.25 * h or cy > 0.75 * h:
                cleaned[labels == lbl] = 0.0
    return cleaned


def _matte_dual_background(
    patch_l: np.ndarray,
    bg_l: np.ndarray,
    patch_d: np.ndarray,
    bg_d: np.ndarray,
) -> np.ndarray:
    """Analytical two-background alpha matting returning `H x W x 4` uint8 RGBA."""
    delta_bg = bg_l - bg_d  # (3,)
    denom = float(np.dot(delta_bg, delta_bg))
    if denom < 100.0:
        # Fallback if backgrounds are unusually close
        return _matte_floodfill_single(patch_l, bg_l)

    diff_img = patch_l - patch_d  # (H, W, 3)
    dot_val = np.sum(diff_img * delta_bg[None, None, :], axis=2)
    alpha = np.clip(1.0 - dot_val / denom, 0.0, 1.0)

    # Suppress subtle compression/anti-aliasing background noise
    fg_mag = np.maximum(
        np.abs(patch_l - bg_l[None, None, :]).max(axis=2),
        np.abs(patch_d - bg_d[None, None, :]).max(axis=2),
    )
    alpha[fg_mag < 12.0] = 0.0
    alpha = _strip_corner_labels(alpha)

    safe_alpha = np.maximum(alpha[:, :, None], 1e-3)
    fg_l = (patch_l - (1.0 - alpha[:, :, None]) * bg_l[None, None, :]) / safe_alpha
    fg_d = (patch_d - (1.0 - alpha[:, :, None]) * bg_d[None, None, :]) / safe_alpha
    fg_rgb = np.clip(0.5 * (fg_l + fg_d), 0.0, 255.0)
    fg_rgb[alpha < 0.03] = 0.0

    rgba = np.zeros((*alpha.shape, 4), dtype=np.uint8)
    rgba[:, :, :3] = np.round(fg_rgb).astype(np.uint8)
    rgba[:, :, 3] = np.round(np.clip(alpha * 255.0, 0.0, 255.0)).astype(np.uint8)
    return rgba


def _matte_floodfill_single(patch: np.ndarray, bg: np.ndarray) -> np.ndarray:
    """Border-seeded flood-fill background matting for Q/K on single square color."""
    h, w, _ = patch.shape
    max_diff = np.abs(patch - bg[None, None, :]).max(axis=2)
    bg_cand = (max_diff < 22.0).astype(np.uint8)

    # Flood-fill exterior background from all 4 borders
    num_labels, labels = cv2.connectedComponents(bg_cand, connectivity=4)
    border_labels = set(np.unique(labels[0, :]).tolist())
    border_labels.update(np.unique(labels[-1, :]).tolist())
    border_labels.update(np.unique(labels[:, 0]).tolist())
    border_labels.update(np.unique(labels[:, -1]).tolist())
    border_labels.discard(0)

    exterior_mask = np.isin(labels, list(border_labels))
    alpha = np.where(exterior_mask, 0.0, 1.0).astype(np.float32)

    # Feather 1-2px transition ring outside solid interior
    fg_bin = (alpha > 0.5).astype(np.uint8)
    dilated = cv2.dilate(fg_bin, np.ones((3, 3), dtype=np.uint8), iterations=1)
    ring = (dilated > 0) & (fg_bin == 0)
    alpha[ring] = np.clip(max_diff[ring] / 40.0, 0.0, 1.0)
    alpha = _strip_corner_labels(alpha)

    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgb = np.clip(patch, 0.0, 255.0).astype(np.uint8)
    rgb[alpha < 0.03] = 0
    rgba[:, :, :3] = rgb
    rgba[:, :, 3] = np.round(np.clip(alpha * 255.0, 0.0, 255.0)).astype(np.uint8)
    return rgba


def calibrate_from_starting_board(
    board_rgb: np.ndarray,
    profile_name: str = "chesscom",
    profiles_root: Path | None = None,
) -> Path:
    """Extract all 12 RGBA piece sprites from a starting-position board screenshot.

    Auto-detects whether White or Black is at the bottom and saves `64x64` RGBA
    PNG templates into `assets/profiles/<profile_name>/`.
    """
    bgs = sample_square_backgrounds(board_rgb)  # (8, 8, 3)

    # Verify all 32 pieces are in starting rows (0, 1, 6, 7) and middle 4 rows are empty
    occ_outer = 0
    empty_mid = 0
    for r in range(8):
        for c in range(8):
            patch = _extract_square_patch(board_rgb, r, c, out_size=64)
            inner = patch[5:59, 5:59]
            bg = bgs[r, c]
            fg_frac = float((np.abs(inner - bg[None, None, :]).max(axis=2) > 22.0).mean())
            if r in (0, 1, 6, 7) and fg_frac >= 0.14:
                occ_outer += 1
            elif r in (2, 3, 4, 5) and fg_frac < 0.12:
                empty_mid += 1

    if occ_outer < 28 or empty_mid < 28:
        raise ValueError(
            "Board is not in the standard starting position. "
            "Open chess.com/analysis (all 32 pieces) and press F7."
        )

    # Detect orientation by foreground brightness of rows (6,7) vs rows (0,1)
    def side_luminance(rows: tuple[int, int]) -> float:
        lums = []
        for r in rows:
            for c in range(8):
                patch = _extract_square_patch(board_rgb, r, c, out_size=64)
                bg = bgs[r, c]
                fg_mask = np.abs(patch - bg[None, None, :]).max(axis=2) > 28.0
                if fg_mask.sum() > 40:
                    fg_pixels = patch[fg_mask]
                    lum = 0.2126 * fg_pixels[:, 0] + 0.7152 * fg_pixels[:, 1] + 0.0722 * fg_pixels[:, 2]
                    lums.append(float(np.mean(lum)))
        return float(np.mean(lums)) if lums else 0.0

    bottom_lum = side_luminance((6, 7))
    top_lum = side_luminance((0, 1))
    white_at_bottom = bottom_lum >= top_lum

    # Map piece codes to list of (row, col) squares on the starting board.
    # Avoid outer edge columns (0, 7) for dual-background pieces when interior squares exist.
    if white_at_bottom:
        dual_coords = {
            "wP": ((6, 2), (6, 3)),  # c2 (light), d2 (dark)
            "wN": ((7, 6), (7, 1)),  # g1 (light), b1 (dark)
            "wB": ((7, 2), (7, 5)),  # c1 (light), f1 (dark)
            "wR": ((7, 0), (7, 7)),  # a1 (dark), h1 (light) -> swapped order handled below
            "bP": ((1, 3), (1, 2)),  # d7 (light), c7 (dark)
            "bN": ((0, 1), (0, 6)),  # b8 (light), g8 (dark)
            "bB": ((0, 5), (0, 2)),  # f8 (light), c8 (dark)
            "bR": ((0, 0), (0, 7)),  # a8 (light), h8 (dark)
        }
        single_coords = {
            "wQ": (7, 3),  # d1 (light)
            "wK": (7, 4),  # e1 (dark)
            "bQ": (0, 3),  # d8 (dark)
            "bK": (0, 4),  # e8 (light)
        }
    else:
        # Flipped board: Black at bottom (row 7 = rank 8, col 0 = h-file)
        dual_coords = {
            "bP": ((6, 2), (6, 3)),  # f7 (light), e7 (dark)
            "bN": ((7, 6), (7, 1)),  # b8 (light), g8 (dark)
            "bB": ((7, 2), (7, 5)),  # f8 (light), c8 (dark)
            "bR": ((7, 7), (7, 0)),  # a8 (light), h8 (dark)
            "wP": ((1, 3), (1, 2)),  # e2 (light), f2 (dark)
            "wN": ((0, 1), (0, 6)),  # g1 (light), b1 (dark)
            "wB": ((0, 5), (0, 2)),  # c1 (light), f1 (dark)
            "wR": ((0, 7), (0, 0)),  # h1 (light), a1 (dark)
        }
        single_coords = {
            "bK": (7, 3),  # e8 (light)
            "bQ": (7, 4),  # d8 (dark)
            "wK": (0, 3),  # e1 (dark)
            "wQ": (0, 4),  # d1 (light)
        }

    root = profiles_root or profiles_dir()
    out_dir = root / profile_name
    out_dir.mkdir(parents=True, exist_ok=True)

    for code, ((r1, c1), (r2, c2)) in dual_coords.items():
        p1 = _extract_square_patch(board_rgb, r1, c1, out_size=96)
        p2 = _extract_square_patch(board_rgb, r2, c2, out_size=96)
        bg1 = bgs[r1, c1]
        bg2 = bgs[r2, c2]
        # Ensure first arg is lighter background
        lum1 = 0.2126 * bg1[0] + 0.7152 * bg1[1] + 0.0722 * bg1[2]
        lum2 = 0.2126 * bg2[0] + 0.7152 * bg2[1] + 0.0722 * bg2[2]
        if lum1 >= lum2:
            rgba_96 = _matte_dual_background(p1, bg1, p2, bg2)
        else:
            rgba_96 = _matte_dual_background(p2, bg2, p1, bg1)
        rgba_64 = cv2.resize(rgba_96, (64, 64), interpolation=cv2.INTER_AREA)
        Image.fromarray(rgba_64, mode="RGBA").save(out_dir / f"{code}.png")

    for code, (r, c) in single_coords.items():
        patch = _extract_square_patch(board_rgb, r, c, out_size=96)
        rgba_96 = _matte_floodfill_single(patch, bgs[r, c])
        rgba_64 = cv2.resize(rgba_96, (64, 64), interpolation=cv2.INTER_AREA)
        Image.fromarray(rgba_64, mode="RGBA").save(out_dir / f"{code}.png")

    meta = {
        "name": profile_name,
        "source": "live_starting_board",
        "white_at_bottom": white_at_bottom,
        "source_board_size": int(board_rgb.shape[0]),
        "size": 64,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out_dir

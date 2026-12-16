"""Theme-agnostic 8x8 chessboard localization and fast frame validation."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from chess_solver.config import BoardRegion


@dataclass(frozen=True)
class BoardPalette:
    """Measured light/dark square colors and parity of a detected board."""

    light_color: np.ndarray  # shape (3,), float32 RGB
    dark_color: np.ndarray  # shape (3,), float32 RGB
    light_is_even: bool  # True when (r + c) % 2 == 0 is light (standard chessboard)
    inliers_light: int
    inliers_dark: int


@dataclass(frozen=True)
class BoardDetection:
    """Detected chessboard region in screen coordinates with measured palette."""

    region: BoardRegion
    palette: BoardPalette
    confidence: float


def _luminance(rgb: np.ndarray) -> float:
    return float(0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2])


def sample_square_backgrounds(board_rgb: np.ndarray) -> np.ndarray:
    """Sample smoothed background RGB for all 64 squares using safe border/corner points.

    Uses a light box filter to suppress wood-grain texture and subpixel anti-aliasing,
    avoiding the center (pieces), top-left corner (rank numbers 1-8), and bottom-right
    corner (file letters a-h) by taking the median of four safe edge/corner samples.

    Returns an array of shape `(8, 8, 3)` with dtype `float32`.
    """
    h, w, _ = board_rgb.shape
    sq_h = h / 8.0
    sq_w = w / 8.0

    k = 5 if sq_h >= 60.0 else 3
    smoothed = cv2.boxFilter(board_rgb.astype(np.float32), -1, (k, k))

    # Relative (ry, rx) sample coordinates inside each square:
    # top-right, bottom-left, top-mid, bottom-mid
    rel_points = ((0.10, 0.90), (0.90, 0.10), (0.06, 0.50), (0.94, 0.50))

    r_idx = np.arange(8, dtype=np.float32)[:, None]
    c_idx = np.arange(8, dtype=np.float32)[None, :]

    samples = []
    for ry, rx in rel_points:
        ys = np.clip(np.round((r_idx + ry) * sq_h).astype(np.int32), 0, h - 1)
        xs = np.clip(np.round((c_idx + rx) * sq_w).astype(np.int32), 0, w - 1)
        samples.append(smoothed[ys, xs])  # (8, 8, 3)

    stacked = np.stack(samples, axis=0).astype(np.float32)  # (4, 8, 8, 3)
    return np.median(stacked, axis=0)


def verify_board_region(
    board_rgb: np.ndarray,
    expected_palette: BoardPalette | None = None,
    min_inliers_per_parity: int = 24,
) -> BoardPalette | None:
    """Verify that `board_rgb` displays a valid 8x8 checkerboard.

    Adapts inlier tolerances to the board's own light/dark color contrast so both
    textured themes (Wood, Walnut, Marble) and low-contrast dark themes validate
    reliably while still rejecting occluded boards or 1-square shifted regions.
    """
    h, w, _ = board_rgb.shape
    if h < 160 or w < 160 or abs(h - w) > 4:
        return None

    bgs = sample_square_backgrounds(board_rgb)  # (8, 8, 3)
    rr, cc = np.indices((8, 8))
    even_mask = ((rr + cc) % 2) == 0
    odd_mask = ~even_mask

    even_colors = bgs[even_mask]  # (32, 3)
    odd_colors = bgs[odd_mask]  # (32, 3)

    med_even = np.median(even_colors, axis=0)
    med_odd = np.median(odd_colors, axis=0)

    color_sep = float(np.abs(med_even - med_odd).sum())
    if color_sep < 18.0:
        return None

    light_is_even = _luminance(med_even) >= _luminance(med_odd)
    light_med = med_even if light_is_even else med_odd
    dark_med = med_odd if light_is_even else med_even
    light_sq = even_colors if light_is_even else odd_colors
    dark_sq = odd_colors if light_is_even else even_colors

    if expected_palette is not None:
        drift_tol = max(32.0, 0.35 * color_sep)
        if (
            np.abs(light_med - expected_palette.light_color).sum() > drift_tol
            or np.abs(dark_med - expected_palette.dark_color).sum() > drift_tol
        ):
            return None
        ref_light = expected_palette.light_color
        ref_dark = expected_palette.dark_color
    else:
        ref_light = light_med
        ref_dark = dark_med

    inlier_thresh = float(np.clip(0.40 * color_sep, 26.0, 62.0))
    inlier_mask_light = np.abs(light_sq - ref_light).sum(axis=1) < inlier_thresh
    inlier_mask_dark = np.abs(dark_sq - ref_dark).sum(axis=1) < inlier_thresh
    inliers_light = int(inlier_mask_light.sum())
    inliers_dark = int(inlier_mask_dark.sum())

    if inliers_light < min_inliers_per_parity or inliers_dark < min_inliers_per_parity:
        return None

    # Every row and column must contain valid checkerboard squares (rejects 1-square shifts)
    is_light_grid = even_mask if light_is_even else odd_mask
    ref_grid = np.where(is_light_grid[:, :, None], ref_light, ref_dark)
    sq_inliers = np.abs(bgs - ref_grid).sum(axis=2) < inlier_thresh
    if int(sq_inliers.sum(axis=1).min()) < 3 or int(sq_inliers.sum(axis=0).min()) < 3:
        return None

    return BoardPalette(
        light_color=light_med.astype(np.float32),
        dark_color=dark_med.astype(np.float32),
        light_is_even=light_is_even,
        inliers_light=inliers_light,
        inliers_dark=inliers_dark,
    )


def _extract_x_junction_peaks(image_rgb: np.ndarray) -> tuple[np.ndarray, int]:
    """Detect 2D checkerboard X-junction (saddle-point) corners.

    Returns `(peaks_xy_score, scale)` where `peaks_xy_score` has shape `(N, 3)`
    with columns `(x, y, response)` in downscaled `work` coordinates.
    """
    h, w, _ = image_rgb.shape
    scale = 2 if max(h, w) > 1400 else 1
    if scale > 1:
        work = cv2.resize(
            image_rgb, (w // scale, h // scale), interpolation=cv2.INTER_AREA
        )
    else:
        work = image_rgb

    wh, ww, _ = work.shape
    d = 3
    if wh <= 2 * d + 4 or ww <= 2 * d + 4:
        return np.empty((0, 3), dtype=np.float32), scale

    blur = cv2.boxFilter(work.astype(np.float32), -1, (3, 3))
    tl = blur[: -2 * d, : -2 * d]
    tr = blur[: -2 * d, 2 * d :]
    bl = blur[2 * d :, : -2 * d]
    br = blur[2 * d :, 2 * d :]

    same1 = np.abs(tl - br).sum(axis=2)
    same2 = np.abs(tr - bl).sum(axis=2)
    cross = np.abs(0.5 * (tl + br) - 0.5 * (tr + bl)).sum(axis=2)
    resp_inner = cross - 1.30 * np.maximum(same1, same2)

    resp = np.zeros((wh, ww), dtype=np.float32)
    resp[d:-d, d:-d] = resp_inner

    dil = cv2.dilate(resp, np.ones((7, 7), dtype=np.uint8))
    ys, xs = np.where((resp == dil) & (resp > 14.0))
    if len(xs) == 0:
        return np.empty((0, 3), dtype=np.float32), scale

    scores = resp[ys, xs]
    order = np.argsort(-scores)[:350]
    peaks = np.column_stack(
        [xs[order].astype(np.float32), ys[order].astype(np.float32), scores[order]]
    )
    return peaks, scale


def count_x_junction_peaks(image_rgb: np.ndarray) -> int:
    """Return the number of X-junction corner peaks detected (for diagnostics)."""
    peaks, _ = _extract_x_junction_peaks(image_rgb)
    return int(len(peaks))


def _detect_via_x_junctions(image_rgb: np.ndarray) -> list[tuple[int, int, int, float]]:
    """Propose candidate `(left, top, size, score)` boards from 2D X-junction lattices."""
    h, w, _ = image_rgb.shape
    peaks, scale = _extract_x_junction_peaks(image_rgb)
    if len(peaks) < 12:
        return []

    min_step = 24.0 / scale
    max_step = 220.0 / scale
    px = peaks[:, 0]
    py = peaks[:, 1]

    # Vote for candidate square sizes from axis-aligned peak pairs
    dx_mat = np.abs(px[:, None] - px[None, :])
    dy_mat = np.abs(py[:, None] - py[None, :])

    h_pairs = np.where((dy_mat <= 2.5) & (dx_mat >= min_step) & (dx_mat <= max_step * 2.0))
    v_pairs = np.where((dx_mat <= 2.5) & (dy_mat >= min_step) & (dy_mat <= max_step * 2.0))

    raw_steps: list[np.ndarray] = []
    if len(h_pairs[0]) > 0:
        diffs = dx_mat[h_pairs]
        raw_steps.append(diffs[(diffs >= min_step) & (diffs <= max_step)])
        half = diffs * 0.5
        raw_steps.append(half[(half >= min_step) & (half <= max_step)])
    if len(v_pairs[0]) > 0:
        diffs = dy_mat[v_pairs]
        raw_steps.append(diffs[(diffs >= min_step) & (diffs <= max_step)])
        half = diffs * 0.5
        raw_steps.append(half[(half >= min_step) & (half <= max_step)])

    if not raw_steps:
        return []
    all_steps = np.concatenate(raw_steps)
    if len(all_steps) == 0:
        return []

    # Histogram vote at 1px bin width
    bins = np.arange(np.floor(min_step), np.ceil(max_step) + 2.0, 1.0)
    hist, edges = np.histogram(all_steps, bins=bins)
    # Smooth histogram across adjacent bins (3-bin sum)
    smooth_hist = np.convolve(hist.astype(np.float32), np.array([0.5, 1.0, 0.5]), mode="same")
    top_bins = np.argsort(-smooth_hist)[:16]

    voted_steps: list[float] = []
    for b_idx in top_bins:
        if smooth_hist[b_idx] < 6.0:
            break
        center = 0.5 * (edges[b_idx] + edges[b_idx + 1])
        if not any(abs(center - s) <= 2.5 for s in voted_steps):
            voted_steps.append(float(center))
        if len(voted_steps) >= 8:
            break

    if not voted_steps:
        return []

    proposals: list[tuple[int, int, int, float]] = []
    num_anchors = min(60, len(peaks))

    for s_cand in voted_steps:
        tol = max(2.5, 0.05 * s_cand)
        for a_idx in range(num_anchors):
            ax = float(px[a_idx])
            ay = float(py[a_idx])
            rel_x = (px - ax) / s_cand
            rel_y = (py - ay) / s_cand
            ix = np.rint(rel_x).astype(np.int32)
            iy = np.rint(rel_y).astype(np.int32)

            err_x = np.abs(px - (ax + ix * s_cand))
            err_y = np.abs(py - (ay + iy * s_cand))
            valid = (
                (err_x <= tol)
                & (err_y <= tol)
                & (np.abs(ix) <= 7)
                & (np.abs(iy) <= 7)
            )
            idxs = np.where(valid)[0]
            if len(idxs) < 14:
                continue

            # Keep highest-scoring peak per unique lattice coordinate (ix, iy)
            cell_map: dict[tuple[int, int], tuple[float, float]] = {}
            for k in idxs:
                key = (int(ix[k]), int(iy[k]))
                if key not in cell_map:
                    cell_map[key] = (float(px[k]), float(py[k]))

            if len(cell_map) < 14:
                continue

            kx = np.array([k[0] for k in cell_map], dtype=np.float64)
            ky = np.array([k[1] for k in cell_map], dtype=np.float64)
            vx = np.array([v[0] for v in cell_map.values()], dtype=np.float64)
            vy = np.array([v[1] for v in cell_map.values()], dtype=np.float64)

            if len(np.unique(kx)) < 3 or len(np.unique(ky)) < 3:
                continue

            step_x, _ = np.polyfit(kx, vx, 1)
            step_y, _ = np.polyfit(ky, vy, 1)
            if abs(step_x - step_y) > max(2.5, 0.06 * s_cand):
                continue

            step = 0.5 * (step_x + step_y)
            if not (min_step <= step <= max_step):
                continue

            origin_x = float(np.median(vx - kx * step))
            origin_y = float(np.median(vy - ky * step))

            min_ix, max_ix = int(kx.min()), int(kx.max())
            min_iy, max_iy = int(ky.min()), int(ky.max())
            span_x = max_ix - min_ix
            span_y = max_iy - min_iy
            if span_x > 7 or span_y > 7 or span_x < 3 or span_y < 3:
                continue

            # 7x7 interior corners span 6 steps; allow 1-corner extra/missing tolerance
            shifts_x = [0] if span_x >= 6 else list(range(0, 7 - span_x))
            shifts_y = [0] if span_y >= 6 else list(range(0, 7 - span_y))
            size_px = int(round(8.0 * step * scale))
            if size_px < 192 or size_px > min(h, w) + 16:
                continue

            score = float(len(cell_map) * 3 + (span_x + span_y) * 2)
            for sx in shifts_x:
                for sy in shifts_y:
                    left_px = int(round((origin_x + (min_ix - 1 - sx) * step) * scale))
                    top_px = int(round((origin_y + (min_iy - 1 - sy) * step) * scale))
                    if left_px < -12 or top_px < -12 or left_px + size_px > w + 12 or top_px + size_px > h + 12:
                        continue
                    clamped_l = max(0, min(left_px, w - size_px))
                    clamped_t = max(0, min(top_px, h - size_px))
                    if clamped_l + size_px <= w and clamped_t + size_px <= h:
                        proposals.append((clamped_l, clamped_t, size_px, score))

    proposals.sort(key=lambda item: item[3], reverse=True)
    return proposals


def _cluster_1d_positions(positions: np.ndarray, tol: float = 2.0) -> list[float]:
    """Merge nearby 1D coordinates into cluster centroids."""
    if len(positions) == 0:
        return []
    sorted_pos = np.sort(positions.astype(np.float64))
    clusters: list[list[float]] = [[float(sorted_pos[0])]]
    for val in sorted_pos[1:]:
        if val - clusters[-1][-1] <= tol:
            clusters[-1].append(float(val))
        else:
            clusters.append([float(val)])
    return [sum(c) / len(c) for c in clusters]


def _extract_axis_lines(
    edge_mask: np.ndarray,
    vertical: bool,
    min_run: int,
    close_gap: int,
) -> list[tuple[float, int, int]]:
    """Extract straight line segments `(coord, span_start, span_end)` from an edge map."""
    if vertical:
        close_k = cv2.getStructuringElement(cv2.MORPH_RECT, (1, close_gap))
        open_k = cv2.getStructuringElement(cv2.MORPH_RECT, (1, min_run))
        closed = cv2.morphologyEx(edge_mask, cv2.MORPH_CLOSE, close_k)
        opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, open_k)
        col_hits = np.where(opened.sum(axis=0) >= min_run)[0]
        coords = _cluster_1d_positions(col_hits, tol=2.0)
        lines: list[tuple[float, int, int]] = []
        for cx in coords:
            ix = int(round(cx))
            x0 = max(0, ix - 1)
            x1 = min(opened.shape[1], ix + 2)
            ys = np.where(opened[:, x0:x1].max(axis=1) > 0)[0]
            if len(ys) >= min_run:
                lines.append((cx, int(ys[0]), int(ys[-1])))
        return lines
    else:
        close_k = cv2.getStructuringElement(cv2.MORPH_RECT, (close_gap, 1))
        open_k = cv2.getStructuringElement(cv2.MORPH_RECT, (min_run, 1))
        closed = cv2.morphologyEx(edge_mask, cv2.MORPH_CLOSE, close_k)
        opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, open_k)
        row_hits = np.where(opened.sum(axis=1) >= min_run)[0]
        coords = _cluster_1d_positions(row_hits, tol=2.0)
        lines = []
        for cy in coords:
            iy = int(round(cy))
            y0 = max(0, iy - 1)
            y1 = min(opened.shape[0], iy + 2)
            xs = np.where(opened[y0:y1, :].max(axis=0) > 0)[0]
            if len(xs) >= min_run:
                lines.append((cy, int(xs[0]), int(xs[-1])))
        return lines


def _find_grid_starts(
    lines: list[tuple[float, int, int]],
    min_step: float,
    max_step: float,
    tol: float = 2.5,
) -> list[tuple[float, float, int]]:
    """Find arithmetic progressions of grid lines returning `(board_start, step, hits)`."""
    if len(lines) < 5:
        return []

    coords = np.array([ln[0] for ln in lines], dtype=np.float64)
    seen: dict[tuple[int, int], tuple[float, float, int]] = {}

    for i in range(len(coords)):
        for j in range(i + 1, len(coords)):
            diff = coords[j] - coords[i]
            if diff < min_step or diff > max_step * 2.0:
                continue
            for div in (1, 2):
                step = diff / div
                if not (min_step <= step <= max_step):
                    continue
                for k_anchor in range(0, 5):
                    start = coords[i] - k_anchor * step
                    if start < -4.0:
                        continue
                    internal_hits = 0
                    outer_hits = 0
                    matched_offsets = []
                    for k in range(0, 9):
                        target = start + k * step
                        idx = int(np.argmin(np.abs(coords - target)))
                        err = coords[idx] - target
                        if abs(err) <= tol:
                            if 1 <= k <= 7:
                                internal_hits += 1
                                matched_offsets.append(err)
                            else:
                                outer_hits += 1
                    if internal_hits >= 5 and matched_offsets:
                        refined_start = start + (sum(matched_offsets) / len(matched_offsets))
                        score = internal_hits * 2 + outer_hits
                        key = (int(round(refined_start / 4.0)), int(round(step / 2.0)))
                        prev = seen.get(key)
                        if prev is None or score > prev[2]:
                            seen[key] = (refined_start, step, score)

    results = sorted(seen.values(), key=lambda x: x[2], reverse=True)
    return results


def _detect_via_line_grid(image_rgb: np.ndarray) -> list[tuple[int, int, int, float]]:
    """Fallback morphological line-grid candidate proposer."""
    h, w, _ = image_rgb.shape
    scale = 2 if max(h, w) > 1600 else 1
    if scale > 1:
        work = cv2.resize(
            image_rgb, (w // scale, h // scale), interpolation=cv2.INTER_AREA
        )
    else:
        work = image_rgb

    dx = (
        np.abs(work[:, 1:].astype(np.int16) - work[:, :-1].astype(np.int16)).max(axis=2)
        > 12
    ).astype(np.uint8)
    dy = (
        np.abs(work[1:, :].astype(np.int16) - work[:-1, :].astype(np.int16)).max(axis=2)
        > 12
    ).astype(np.uint8)

    min_run = max(14, 56 // scale)
    close_gap = max(5, 16 // scale)
    v_lines = _extract_axis_lines(dx, vertical=True, min_run=min_run, close_gap=close_gap)
    h_lines = _extract_axis_lines(dy, vertical=False, min_run=min_run, close_gap=close_gap)

    min_step = 24.0 / scale
    max_step = 220.0 / scale
    v_grids = _find_grid_starts(v_lines, min_step=min_step, max_step=max_step, tol=2.5)
    h_grids = _find_grid_starts(h_lines, min_step=min_step, max_step=max_step, tol=2.5)

    raw_candidates: list[tuple[int, int, int, float]] = []
    for x0, step_x, hits_x in v_grids[:24]:
        for y0, step_y, hits_y in h_grids[:24]:
            if abs(step_x - step_y) > 3.0:
                continue
            step = 0.5 * (step_x + step_y)
            left = int(round(x0 * scale))
            top = int(round(y0 * scale))
            size = int(round(8.0 * step * scale))
            if size < 192 or left < -8 or top < -8 or left + size > w + 8 or top + size > h + 8:
                continue
            left = max(0, min(left, w - size))
            top = max(0, min(top, h - size))
            raw_candidates.append((left, top, size, float(hits_x + hits_y)))

    return raw_candidates


def _refine_candidate_bounds(
    image_rgb: np.ndarray,
    left: int,
    top: int,
    size: int,
) -> tuple[int, int, int, float]:
    """Refine `(left, top, size)` to 1px precision using internal grid line edges."""
    h, w, _ = image_rgb.shape
    pad = 12
    x0 = max(0, left - pad)
    y0 = max(0, top - pad)
    x1 = min(w, left + size + pad)
    y1 = min(h, top + size + pad)
    crop = image_rgb[y0:y1, x0:x1].astype(np.int16)
    ch, cw, _ = crop.shape
    if ch < 160 or cw < 160:
        return left, top, size, 0.0

    dx_full = np.abs(crop[:, 1:] - crop[:, :-1]).max(axis=2)
    dy_full = np.abs(crop[1:, :] - crop[:-1, :]).max(axis=2)

    col_profile = np.mean(dx_full, axis=0)
    row_profile = np.mean(dy_full, axis=1)

    rel_l = left - x0
    rel_t = top - y0

    # First optimize size and left on vertical grid lines
    best_v_score = -1.0
    best_rel_l = rel_l
    best_s_v = size
    for ds in range(-6, 7):
        s_cand = size + ds
        if s_cand < 160:
            continue
        for dl in range(-5, 6):
            l_cand = rel_l + dl
            if l_cand < 0 or l_cand + s_cand > cw:
                continue
            xs = [int(round(l_cand + k * s_cand / 8.0)) - 1 for k in range(1, 8)]
            if min(xs) < 0 or max(xs) >= len(col_profile):
                continue
            score = float(col_profile[xs].sum())
            if l_cand > 0 and l_cand - 1 < len(col_profile):
                score += 0.35 * float(col_profile[l_cand - 1])
            if l_cand + s_cand - 1 < len(col_profile):
                score += 0.35 * float(col_profile[l_cand + s_cand - 1])
            if score > best_v_score:
                best_v_score = score
                best_rel_l = l_cand
                best_s_v = s_cand

    # Optimize top and check combined size
    best_h_score = -1.0
    best_rel_t = rel_t
    best_s_h = best_s_v
    for ds in range(-3, 4):
        s_cand = best_s_v + ds
        if s_cand < 160:
            continue
        for dt in range(-5, 6):
            t_cand = rel_t + dt
            if t_cand < 0 or t_cand + s_cand > ch:
                continue
            ys = [int(round(t_cand + k * s_cand / 8.0)) - 1 for k in range(1, 8)]
            if min(ys) < 0 or max(ys) >= len(row_profile):
                continue
            score = float(row_profile[ys].sum())
            if t_cand > 0 and t_cand - 1 < len(row_profile):
                score += 0.35 * float(row_profile[t_cand - 1])
            if t_cand + s_cand - 1 < len(row_profile):
                score += 0.35 * float(row_profile[t_cand + s_cand - 1])
            if score > best_h_score:
                best_h_score = score
                best_rel_t = t_cand
                best_s_h = s_cand

    best_l = x0 + best_rel_l
    best_t = y0 + best_rel_t
    best_s = int(round(0.5 * (best_s_v + best_s_h)))
    best_l = max(0, min(best_l, w - best_s))
    best_t = max(0, min(best_t, h - best_s))
    best_score = (best_v_score + best_h_score) / 14.0
    return best_l, best_t, best_s, best_score


def _contour_candidates(image_rgb: np.ndarray) -> list[tuple[int, int, int, float]]:
    """Fallback candidate generator looking for large square contours."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 35, 110)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    candidates: list[tuple[int, int, int, float]] = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w < 200 or h < 200:
            continue
        ratio = w / float(h)
        if 0.96 <= ratio <= 1.04:
            side = int(round(0.5 * (w + h)))
            candidates.append((x, y, side, 1.0))
    candidates.sort(key=lambda item: item[2], reverse=True)
    return candidates


def _evaluate_proposals(
    image_rgb: np.ndarray,
    proposals: list[tuple[int, int, int, float]],
    offset_x: int,
    offset_y: int,
    max_evals: int = 24,
) -> BoardDetection | None:
    """Deduplicate, refine, and verify candidate board boxes."""
    h, w, _ = image_rgb.shape
    unique: list[tuple[int, int, int, float]] = []
    for cand in proposals:
        if not any(
            abs(cand[0] - u[0]) <= 12
            and abs(cand[1] - u[1]) <= 12
            and abs(cand[2] - u[2]) <= 12
            for u in unique
        ):
            unique.append(cand)
        if len(unique) >= max_evals:
            break

    best: BoardDetection | None = None
    best_rank = -1.0

    for left, top, size, prop_score in unique:
        rl, rt, rs, edge_score = _refine_candidate_bounds(image_rgb, left, top, size)
        if rs < 192 or rl < 0 or rt < 0 or rl + rs > w or rt + rs > h:
            continue

        crop = image_rgb[rt : rt + rs, rl : rl + rs]
        palette = verify_board_region(crop, min_inliers_per_parity=25)
        if palette is None:
            continue

        inlier_score = (palette.inliers_light + palette.inliers_dark) / 64.0
        parity_bonus = 20.0 if palette.light_is_even else 0.0
        rank = (
            inlier_score * 100.0
            + parity_bonus
            + min(edge_score, 80.0)
            + min(prop_score, 120.0) * 0.5
            + rs * 0.01
        )
        if rank > best_rank:
            best_rank = rank
            confidence = min(1.0, inlier_score * (0.7 + 0.3 * min(1.0, edge_score / 30.0)))
            best = BoardDetection(
                region=BoardRegion(left=rl + offset_x, top=rt + offset_y, size=rs),
                palette=palette,
                confidence=confidence,
            )

    return best


def refine_and_verify_region(
    image_rgb: np.ndarray,
    left: int,
    top: int,
    size: int,
    offset_x: int = 0,
    offset_y: int = 0,
) -> BoardDetection | None:
    """Snap a user-selected `(left, top, size)` box to grid lines and verify palette."""
    h, w, _ = image_rgb.shape
    if size < 160 or left < 0 or top < 0 or left + size > w or top + size > h:
        return None
    rl, rt, rs, edge_score = _refine_candidate_bounds(image_rgb, left, top, size)
    crop = image_rgb[rt : rt + rs, rl : rl + rs]
    palette = verify_board_region(crop, min_inliers_per_parity=22)
    if palette is None:
        return None
    inlier_score = (palette.inliers_light + palette.inliers_dark) / 64.0
    confidence = min(1.0, inlier_score * (0.7 + 0.3 * min(1.0, edge_score / 30.0)))
    return BoardDetection(
        region=BoardRegion(left=rl + offset_x, top=rt + offset_y, size=rs),
        palette=palette,
        confidence=confidence,
    )


def detect_board(
    image_rgb: np.ndarray,
    offset_x: int = 0,
    offset_y: int = 0,
) -> BoardDetection | None:
    """Detect the primary 8x8 chessboard in an RGB screenshot.

    Uses a 3-stage cascade:
      1. 2D X-junction (saddle-point) lattice matching
      2. Morphological directional line-grid progression
      3. Square contour fallback
    """
    h, w, _ = image_rgb.shape
    if h < 200 or w < 200:
        return None

    # Stage 1: 2D X-junction lattice detection
    xj_proposals = _detect_via_x_junctions(image_rgb)
    if xj_proposals:
        det = _evaluate_proposals(
            image_rgb, xj_proposals, offset_x=offset_x, offset_y=offset_y, max_evals=24
        )
        if det is not None:
            return det

    # Stage 2: Morphological line-grid fallback
    line_proposals = _detect_via_line_grid(image_rgb)
    if line_proposals:
        det = _evaluate_proposals(
            image_rgb, line_proposals, offset_x=offset_x, offset_y=offset_y, max_evals=32
        )
        if det is not None:
            return det

    # Stage 3: Square contour fallback
    contour_proposals = _contour_candidates(image_rgb)
    if contour_proposals:
        det = _evaluate_proposals(
            image_rgb, contour_proposals, offset_x=offset_x, offset_y=offset_y, max_evals=24
        )
        if det is not None:
            return det

    return None


def next_button_roi(region: BoardRegion) -> tuple[int, int, int, int]:
    """Return `(left, top, width, height)` for Chess.com's right-panel Next button area."""
    return (
        int(region.right),
        int(region.top + int(0.78 * region.size)),
        int(0.52 * region.size),
        int(0.28 * region.size),
    )


def _find_largest_button_component(
    mask: np.ndarray,
    offset_x: int,
    offset_y: int,
    min_w: int,
    min_h: int,
    min_aspect: float,
    min_fill: float = 0.65,
) -> tuple[int, int] | None:
    """Return screen `(x, y)` center of the largest rectangular button mask component."""
    if int(mask.sum()) < 150:
        return None

    num_labels, _labels, stats, _centroids = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    best_area = 0
    best_center: tuple[int, int] | None = None

    for lbl in range(1, num_labels):
        x, y, bw, bh, area = stats[lbl]
        if bw < min_w or bh < min_h:
            continue
        if bw / float(bh) < min_aspect:
            continue
        fill_ratio = area / float(bw * bh)
        if fill_ratio < min_fill:
            continue
        if area > best_area:
            best_area = int(area)
            best_center = (int(offset_x + x + bw // 2), int(offset_y + y + bh // 2))

    return best_center


def detect_next_puzzle_button(
    roi_rgb: np.ndarray,
    offset_x: int,
    offset_y: int,
    board_size: int,
) -> tuple[int, int] | None:
    """Detect Chess.com's green `>` Next Puzzle button inside `roi_rgb`.

    Returns screen `(x, y)` center coordinates of the largest matching green
    button, or `None` if no solved-puzzle Next button is visible.
    """
    if roi_rgb.size == 0 or roi_rgb.shape[0] < 16 or roi_rgb.shape[1] < 40:
        return None

    rgb = roi_rgb.astype(np.int16)
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]

    mask = (
        (g > r + 22)
        & (g > b + 45)
        & (g > 130)
        & (r > 70)
        & (r < 175)
        & (b < 120)
    ).astype(np.uint8)

    return _find_largest_button_component(
        mask,
        offset_x=offset_x,
        offset_y=offset_y,
        min_w=max(45, int(0.10 * board_size)),
        min_h=max(16, int(0.025 * board_size)),
        min_aspect=1.8,
        min_fill=0.65,
    )


def detect_retry_puzzle_button(
    roi_rgb: np.ndarray,
    offset_x: int,
    offset_y: int,
    board_size: int,
) -> tuple[int, int] | None:
    """Detect Chess.com's red `Retry` button inside `roi_rgb`.

    Returns screen `(x, y)` center coordinates of the largest matching red
    button, or `None` if no failed-puzzle Retry button is visible.
    """
    if roi_rgb.size == 0 or roi_rgb.shape[0] < 14 or roi_rgb.shape[1] < 28:
        return None

    rgb = roi_rgb.astype(np.int16)
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]

    mask = (
        (r > g + 55)
        & (r > b + 55)
        & (r > 165)
        & (g < 120)
        & (b < 110)
    ).astype(np.uint8)

    return _find_largest_button_component(
        mask,
        offset_x=offset_x,
        offset_y=offset_y,
        min_w=max(28, int(0.06 * board_size)),
        min_h=max(14, int(0.025 * board_size)),
        min_aspect=1.2,
        min_fill=0.65,
    )

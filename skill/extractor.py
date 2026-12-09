#!/usr/bin/env python3
"""
CIE Lab perceptual color separation and dual-mode (line & vertical bar) data extraction engine.

Key features:
  - True CIE Lab (L* in [0,100], a*,b* in [-127,127]) nearest-target assignment
  - Competing background / gridline / neutral-text anchors prevent grid & axis contamination
  - Adaptive color prototype snapping (handles generic color names like 'blue'/'red' and JPEG shift)
  - Bidirectional momentum-guided line tracker with crossing & dashed-line gap bridging
  - Vertical bar extractor supporting single, grouped, and positive/negative bars with median interior height
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np

try:
    from scipy import ndimage as _ndi
except ImportError:  # pragma: no cover - pure-numpy fallback if scipy unavailable
    _ndi = None

from calibration import CalibrationResult
from meta_parser import PlotMeta, SeriesSpec


@dataclass
class ExtractedSeries:
    spec: SeriesSpec
    x: list[float] = field(default_factory=list)
    y: list[float] = field(default_factory=list)
    px: list[float] = field(default_factory=list)
    py: list[float] = field(default_factory=list)
    bar_widths_px: list[float] = field(default_factory=list)  # non-empty for bar series
    baseline_y_val: float = 0.0
    baseline_y_px: float = 0.0
    refined_rgb: tuple[int, int, int] = (0, 0, 0)
    delta_e_threshold: float = 28.0
    mask_pixel_count: int = 0
    pixel_rmse: float = 0.0
    coverage: float = 0.0
    precision: float = 0.0
    warnings: list[str] = field(default_factory=list)


def rgb_to_lab_image(rgb: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB image [H, W, 3] to float32 CIE Lab (D65; L:0..100, a,b:-128..127)."""
    c = rgb.astype(np.float32) / 255.0
    lin = np.where(c > 0.04045, np.power((c + 0.055) / 1.055, 2.4), c / 12.92)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    x = (0.412453 * r + 0.357580 * g + 0.180423 * b) / 0.950456
    y = 0.212671 * r + 0.715160 * g + 0.072169 * b
    z = (0.019334 * r + 0.119193 * g + 0.950227 * b) / 1.088754

    eps = 0.008856
    fx = np.where(x > eps, np.cbrt(np.maximum(x, 0.0)), 7.787 * x + 16.0 / 116.0)
    fy = np.where(y > eps, np.cbrt(np.maximum(y, 0.0)), 7.787 * y + 16.0 / 116.0)
    fz = np.where(z > eps, np.cbrt(np.maximum(z, 0.0)), 7.787 * z + 16.0 / 116.0)

    L = np.where(y > eps, 116.0 * fy - 16.0, 903.3 * y)
    a = 500.0 * (fx - fy)
    bb = 200.0 * (fy - fz)
    return np.stack([L, a, bb], axis=-1).astype(np.float32)


def rgb_tuple_to_lab(rgb: tuple[int, int, int]) -> np.ndarray:
    arr = np.array([[[rgb[0], rgb[1], rgb[2]]]], dtype=np.uint8)
    return rgb_to_lab_image(arr)[0, 0]


def lab_to_rgb_tuple(lab: np.ndarray) -> tuple[int, int, int]:
    L, a, bb = float(lab[0]), float(lab[1]), float(lab[2])
    fy = (L + 16.0) / 116.0
    fx = fy + a / 500.0
    fz = fy - bb / 200.0
    thr = 6.0 / 29.0
    x = 0.950456 * (fx**3 if fx > thr else (fx - 16.0 / 116.0) / 7.787)
    y = 1.0 * (fy**3 if fy > thr else (fy - 16.0 / 116.0) / 7.787)
    z = 1.088754 * (fz**3 if fz > thr else (fz - 16.0 / 116.0) / 7.787)
    r = 3.240479 * x - 1.537150 * y - 0.498535 * z
    g = -0.969256 * x + 1.875992 * y + 0.041556 * z
    b = 0.055648 * x - 0.204043 * y + 1.057311 * z

    def _to_srgb(v: float) -> int:
        v = max(0.0, min(1.0, v))
        s = 1.055 * (v ** (1.0 / 2.4)) - 0.055 if v > 0.0031308 else 12.92 * v
        return int(round(max(0.0, min(255.0, s * 255.0))))

    return (_to_srgb(r), _to_srgb(g), _to_srgb(b))


def _hue_diff_deg(a1: np.ndarray, b1: np.ndarray, a2: float, b2: float) -> np.ndarray:
    h1 = np.degrees(np.arctan2(b1, a1))
    h2 = math.degrees(math.atan2(b2, a2))
    diff = np.abs(h1 - h2) % 360.0
    return np.minimum(diff, 360.0 - diff)


def _build_roi_masks(
    rgb_shape: tuple[int, int],
    cal: CalibrationResult,
    inset_x: int = 2,
    inset_y: int = 2,
) -> tuple[int, int, int, int, np.ndarray]:
    """
    Build valid extraction ROI bounds (xl, xr, yt, yb) and boolean mask [H_roi, W_roi]
    excluding detected in-plot legend boxes.
    """
    h, w = rgb_shape
    pb = cal.plot_box
    xl = max(0, int(round(pb.x_left)) + inset_x)
    xr = min(w - 1, int(round(pb.x_right)) - inset_x)
    yt = max(0, int(round(pb.y_top)) + inset_y)
    yb = min(h - 1, int(round(pb.y_bottom)) - inset_y)
    if xr <= xl:
        xl, xr = max(0, int(round(pb.x_left))), min(w - 1, int(round(pb.x_right)))
    if yb <= yt:
        yt, yb = max(0, int(round(pb.y_top))), min(h - 1, int(round(pb.y_bottom)))

    valid = np.ones((yb - yt + 1, xr - xl + 1), dtype=bool)
    for bx0, by0, bx1, by1 in cal.legend_boxes:
        rx0 = max(0, bx0 - xl)
        ry0 = max(0, by0 - yt)
        rx1 = min(xr - xl + 1, bx1 - xl + 1)
        ry1 = min(yb - yt + 1, by1 - yt + 1)
        if rx1 > rx0 and ry1 > ry0:
            valid[ry0:ry1, rx0:rx1] = False
    return xl, xr, yt, yb, valid


def _refine_series_prototypes(
    lab_roi: np.ndarray,
    valid_roi: np.ndarray,
    series: list[SeriesSpec],
) -> list[np.ndarray]:
    """
    Adaptively snap nominal Lab prototypes to actual observed curve/bar pixel colors in the image.
    Handles generic color names ('blue', 'red') and JPEG compression color shifts cleanly.
    """
    nom_labs = [rgb_tuple_to_lab(s.color_rgb) for s in series]
    n_series = len(series)
    if n_series == 0:
        return []

    chroma_roi = np.sqrt(lab_roi[:, :, 1] ** 2 + lab_roi[:, :, 2] ** 2)
    # Compute distance of every ROI pixel to every nominal series Lab
    dists = np.stack(
        [np.linalg.norm(lab_roi - nl[None, None, :], axis=2) for nl in nom_labs], axis=2
    )  # [H, W, K]
    nearest_k = np.argmin(dists, axis=2)

    refined: list[np.ndarray] = []
    for k, spec in enumerate(series):
        nl = nom_labs[k]
        if spec.color_omitted:
            # Color was omitted in meta.json: auto-detect dominant non-background foreground color
            chrom_mask = valid_roi & (chroma_roi >= 20.0)
            if int(chrom_mask.sum()) >= 25:
                pts = lab_roi[chrom_mask]
                c_pts = chroma_roi[chrom_mask]
                hues = (np.degrees(np.arctan2(pts[:, 2], pts[:, 1])) + 360.0) % 360.0
                # Pick dominant 15-degree hue bin
                bins = np.floor(hues / 15.0).astype(int) % 24
                dom_bin = int(np.argmax(np.bincount(bins, minlength=24)))
                dom_hue = dom_bin * 15.0 + 7.5
                hdiff = np.abs(hues - dom_hue) % 360.0
                hdiff = np.minimum(hdiff, 360.0 - hdiff)
                cluster = pts[hdiff <= 22.0]
                c_cluster = c_pts[hdiff <= 22.0]
                if len(cluster) >= 15:
                    core = cluster[c_cluster >= np.percentile(c_cluster, 55)]
                    refined.append(np.median(core, axis=0).astype(np.float32))
                    continue
            # Fallback for achromatic (black/dark gray) single-series plots
            dark_mask = valid_roi & (chroma_roi < 15.0) & (lab_roi[:, :, 0] < 45.0)
            if int(dark_mask.sum()) >= 25:
                refined.append(np.median(lab_roi[dark_mask], axis=0).astype(np.float32))
            else:
                refined.append(nl.astype(np.float32))
            continue

        nom_c = float(math.hypot(float(nl[1]), float(nl[2])))
        if nom_c < 14.0:
            # Achromatic (black / gray): keep nominal or gently adapt dark neutral pixels
            if nl[0] < 35.0:
                cand = valid_roi & (chroma_roi < 12.0) & (lab_roi[:, :, 0] < 45.0)
                if int(cand.sum()) >= 30:
                    med = np.median(lab_roi[cand], axis=0)
                    refined.append(med.astype(np.float32))
                else:
                    refined.append(nl.astype(np.float32))
            else:
                refined.append(nl.astype(np.float32))
            continue

        # Chromatic series
        d_k = dists[:, :, k]
        strict_mask = valid_roi & (nearest_k == k) & (d_k <= 18.0) & (chroma_roi >= 15.0)
        strict_count = int(strict_mask.sum())

        if (not spec.is_named_color) and strict_count >= 40:
            # Exact hex matched well — refine slightly to core high-chroma median (absorbs JPEG shift)
            pts = lab_roi[strict_mask]
            c_pts = chroma_roi[strict_mask]
            core = pts[c_pts >= np.percentile(c_pts, 55)]
            refined.append(np.median(core, axis=0).astype(np.float32))
        else:
            # Generic color name (e.g. 'blue') or color shift — search broader hue cone
            hd = _hue_diff_deg(lab_roi[:, :, 1], lab_roi[:, :, 2], float(nl[1]), float(nl[2]))
            broad = (
                valid_roi
                & (nearest_k == k)
                & (chroma_roi >= 18.0)
                & (d_k <= 52.0)
                & (hd <= 38.0)
            )
            if int(broad.sum()) >= 25:
                pts = lab_roi[broad]
                c_pts = chroma_roi[broad]
                core = pts[c_pts >= np.percentile(c_pts, 60)]
                refined.append(np.median(core, axis=0).astype(np.float32))
            else:
                refined.append(nl.astype(np.float32))

    return refined


def segment_series_masks(
    lab_roi: np.ndarray,
    valid_roi: np.ndarray,
    series: list[SeriesSpec],
    prototypes: list[np.ndarray],
    bg_rgb: tuple[int, int, int],
    base_delta_e: float = 28.0,
) -> tuple[list[np.ndarray], list[np.ndarray], list[float]]:
    """
    Assign ROI pixels to series via CIE Lab Nearest-Target Assignment with competing background anchors.
    Returns (masks, delta_e_maps, thresholds) for each series.
    """
    h, w = lab_roi.shape[:2]
    k_count = len(series)
    if k_count == 0:
        return [], [], []

    bg_lab = rgb_tuple_to_lab(bg_rgb)

    # Check if any series is dark neutral (black/dark gray) or mid gray
    has_dark_neutral = any(
        math.hypot(float(p[1]), float(p[2])) < 14.0 and float(p[0]) < 45.0 for p in prototypes
    )
    has_mid_gray = any(
        math.hypot(float(p[1]), float(p[2])) < 14.0 and 45.0 <= float(p[0]) <= 82.0
        for p in prototypes
    )

    # Competing background & gridline anchors
    anchors: list[np.ndarray] = [bg_lab]
    # Light-gray gridline anchors
    for lum in (96.0, 91.0, 86.0, 80.0, 72.0):
        if has_mid_gray and lum <= 82.0:
            continue
        anchors.append(np.array([lum, 0.0, 0.0], dtype=np.float32))
    # Dark neutral anchors absorb black text, ticks, and zero-lines when NO series is black!
    if not has_dark_neutral:
        for lum in (0.0, 14.0, 28.0, 44.0, 58.0):
            if has_mid_gray and lum >= 44.0:
                continue
            anchors.append(np.array([lum, 0.0, 0.0], dtype=np.float32))

    all_targets = prototypes + anchors
    all_dists = np.stack(
        [np.linalg.norm(lab_roi - t[None, None, :], axis=2) for t in all_targets], axis=2
    )  # [H, W, K + A]

    nearest = np.argmin(all_dists, axis=2)
    min_anchor_dist = np.min(all_dists[:, :, k_count:], axis=2)

    masks: list[np.ndarray] = []
    de_maps: list[np.ndarray] = []
    thresholds: list[float] = []

    for k in range(k_count):
        pk = prototypes[k]
        # Adapt threshold if another series is close in Lab space
        tau = float(base_delta_e)
        for j in range(k_count):
            if j == k:
                continue
            inter_d = float(np.linalg.norm(pk - prototypes[j]))
            tau = min(tau, max(12.0, 0.58 * inter_d))

        # Tighter luminance gate for black series so medium-gray gridlines don't bleed in
        is_black = math.hypot(float(pk[1]), float(pk[2])) < 14.0 and float(pk[0]) < 35.0
        if is_black:
            tau = min(tau, 32.0)

        de_k = all_dists[:, :, k]
        # Pixel belongs to series k if it's nearest among all series+anchors AND within tau
        # Allow a tiny 2.0-unit advantage over background anchors for thin anti-aliased lines
        if is_black:
            mask_k = (
                valid_roi
                & (nearest == k)
                & (de_k <= tau)
                & (lab_roi[:, :, 0] <= 55.0)
            )
        else:
            # Must be closer to series k than any other series AND closer than bg anchors (+2 tolerance)
            other_series_min = (
                np.min(np.delete(all_dists[:, :, :k_count], k, axis=2), axis=2)
                if k_count > 1
                else np.full((h, w), 999.0, dtype=np.float32)
            )
            mask_k = (
                valid_roi
                & (de_k <= tau)
                & (de_k < other_series_min)
                & (de_k <= min_anchor_dist + 1.5)
            )

        masks.append(mask_k)
        de_maps.append(de_k)
        thresholds.append(tau)

    return masks, de_maps, thresholds


def _remove_small_specks(mask: np.ndarray, min_area: int = 5) -> np.ndarray:
    b = mask.astype(bool)
    if not b.any():
        return b
    if _ndi is not None:
        labels, n_fg = _ndi.label(b, structure=np.ones((3, 3), dtype=int))
        if n_fg <= 0:
            return b
        areas = np.bincount(labels.ravel())[1:]
        # Keep small dots if the entire series consists of tiny dotted markers
        if int(areas.max()) < 16:
            return b
        keep = np.zeros(n_fg + 1, dtype=bool)
        keep[1:] = areas >= min_area
        return keep[labels]
    return b


def _extract_column_runs(
    mask: np.ndarray,
    de_map: np.ndarray,
    tau: float,
) -> dict[int, list[tuple[float, int, float]]]:
    """
    For each column x with foreground pixels, return list of (y_center, height, quality_weight).
    """
    h, w = mask.shape
    col_runs: dict[int, list[tuple[float, int, float]]] = {}
    for x in range(w):
        ys = np.flatnonzero(mask[:, x])
        if len(ys) == 0:
            continue
        # Split into contiguous vertical runs (allow 1px gap inside anti-aliased thick stroke)
        splits = np.where(np.diff(ys) > 2)[0] + 1
        groups = np.split(ys, splits)
        runs: list[tuple[float, int, float]] = []
        for g in groups:
            y0, y1 = int(g[0]), int(g[-1])
            run_h = y1 - y0 + 1
            des = de_map[g, x]
            weights = np.maximum(0.05, tau - des)
            y_c = float((g.astype(np.float64) * weights).sum() / float(weights.sum()))
            qual = float(weights.mean())
            runs.append((y_c, run_h, qual))
        if runs:
            col_runs[x] = runs
    return col_runs


def _track_line_bidirectional(
    col_runs: dict[int, list[tuple[float, int, float]]],
    roi_h: int,
) -> list[tuple[int, float]]:
    """
    Track a single-valued curve y(x) cleanly across columns, handling multi-run noise
    and crossing/dashed gaps using bidirectional momentum from the strongest anchor run.
    """
    if not col_runs:
        return []

    xs_sorted = sorted(col_runs.keys())
    # Find the longest contiguous horizontal sequence of single-run columns as a rock-solid anchor
    best_seg: list[int] = []
    cur_seg: list[int] = []
    for x in xs_sorted:
        if len(col_runs[x]) == 1 and col_runs[x][0][1] <= max(14, int(0.08 * roi_h)):
            if not cur_seg or (
                x - cur_seg[-1] <= 3
                and abs(col_runs[x][0][0] - col_runs[cur_seg[-1]][0][0]) <= 12.0
            ):
                cur_seg.append(x)
            else:
                if len(cur_seg) > len(best_seg):
                    best_seg = cur_seg
                cur_seg = [x]
        else:
            if len(cur_seg) > len(best_seg):
                best_seg = cur_seg
            cur_seg = []
    if len(cur_seg) > len(best_seg):
        best_seg = cur_seg

    if not best_seg:
        # Fallback: pick highest-quality run in each column with median continuity
        anchor_x = xs_sorted[len(xs_sorted) // 2]
        anchor_y = max(col_runs[anchor_x], key=lambda r: r[2])[0]
        anchor_idx = xs_sorted.index(anchor_x)
        selected: dict[int, float] = {anchor_x: anchor_y}
        left_start_idx = anchor_idx - 1
        right_start_idx = anchor_idx + 1
    else:
        selected = {x: col_runs[x][0][0] for x in best_seg}
        left_start_idx = xs_sorted.index(best_seg[0]) - 1
        right_start_idx = xs_sorted.index(best_seg[-1]) + 1

    def estimate_slope(history: list[tuple[int, float]], direction: int) -> float:
        """Estimate local dy/dx from the last few accepted points (clamped)."""
        if len(history) < 3:
            return 0.0
        pts = history[-10:]
        hx = np.array([p[0] for p in pts], dtype=np.float64)
        hy = np.array([p[1] for p in pts], dtype=np.float64)
        dx = hx - hx.mean()
        denom = float((dx * dx).sum())
        if denom < 1e-6:
            return 0.0
        slope = float((dx * (hy - hy.mean())).sum() / denom)
        return max(-3.5, min(3.5, slope))

    def sweep(indices: list[int], initial_hist: list[tuple[int, float]], direction: int) -> None:
        hist = list(initial_hist)
        for idx in indices:
            x = xs_sorted[idx]
            runs = col_runs[x]
            last_x, last_y = hist[-1]
            dx = float(x - last_x)
            slope = estimate_slope(hist, direction)
            pred_y = last_y + slope * dx
            # Clamp prediction within plot ROI
            pred_y = max(0.0, min(float(roi_h - 1), pred_y))

            if len(runs) == 1:
                cand_y, run_h, _ = runs[0]
                # Reject impossible isolated wild jump if dx is small
                max_jump = max(18.0, abs(dx) * 4.5 + 12.0)
                if abs(cand_y - pred_y) <= max_jump or abs(dx) > 45:
                    selected[x] = cand_y
                    hist.append((x, cand_y))
            else:
                # Pick run closest to momentum prediction (slightly preferring thinner/higher-quality runs)
                best_r = min(runs, key=lambda r: abs(r[0] - pred_y) + 0.15 * max(0, r[1] - 8))
                max_jump = max(20.0, abs(dx) * 4.5 + 14.0)
                if abs(best_r[0] - pred_y) <= max_jump or abs(dx) > 45:
                    selected[x] = best_r[0]
                    hist.append((x, best_r[0]))

    # Sweep right
    if right_start_idx < len(xs_sorted):
        init_r = sorted(selected.items())[-10:]
        sweep(list(range(right_start_idx, len(xs_sorted))), init_r, direction=1)

    # Sweep left
    if left_start_idx >= 0:
        init_l = list(reversed(sorted(selected.items())[:10]))
        sweep(list(range(left_start_idx, -1, -1)), init_l, direction=-1)

    return sorted(selected.items(), key=lambda p: p[0])


def _hampel_filter_points(pts: list[tuple[int, float]], half_win: int = 4) -> list[tuple[int, float]]:
    """Remove isolated vertical spike outliers while preserving true peaks and edges."""
    n = len(pts)
    if n < 7:
        return pts
    ys = np.array([p[1] for p in pts], dtype=np.float64)
    xs = np.array([p[0] for p in pts], dtype=np.float64)
    keep = np.ones(n, dtype=bool)
    for i in range(1, n - 1):
        lo = max(0, i - half_win)
        hi = min(n, i + half_win + 1)
        # Only flag if both immediate neighbors are close in x
        if xs[i] - xs[i - 1] > 8 or xs[i + 1] - xs[i] > 8:
            continue
        nbrs = np.concatenate([ys[lo:i], ys[i + 1 : hi]])
        med = float(np.median(nbrs))
        mad = float(np.median(np.abs(nbrs - med)))
        thresh = max(6.0, 4.0 * mad)
        if abs(ys[i] - med) > thresh and abs(ys[i] - ys[i - 1]) > thresh and abs(ys[i] - ys[i + 1]) > thresh:
            keep[i] = False
    return [pts[i] for i in range(n) if keep[i]]


def _bridge_gaps_and_resample(
    pts: list[tuple[int, float]],
    roi_h: int,
    max_gap_px: int = 75,
    target_points: int = 180,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Bridge crossings / dashed-line / legend occlusion gaps smoothly and resample cleanly.
    Returns (px_roi_array, py_roi_array).
    """
    if len(pts) <= 2:
        xs = np.array([p[0] for p in pts], dtype=np.float64)
        ys = np.array([p[1] for p in pts], dtype=np.float64)
        return xs, ys

    xs_raw = np.array([p[0] for p in pts], dtype=np.float64)
    ys_raw = np.array([p[1] for p in pts], dtype=np.float64)

    # Build dense per-pixel array across [x_first, x_last]
    x_first = int(xs_raw[0])
    x_last = int(xs_raw[-1])
    span = x_last - x_first + 1
    if span <= 2:
        return xs_raw, ys_raw

    dense_x: list[float] = []
    dense_y: list[float] = []

    for i in range(len(xs_raw)):
        dense_x.append(float(xs_raw[i]))
        dense_y.append(float(ys_raw[i]))
        if i + 1 < len(xs_raw):
            x0, y0 = xs_raw[i], ys_raw[i]
            x1, y1 = xs_raw[i + 1], ys_raw[i + 1]
            gap = x1 - x0
            if 1.5 < gap <= max_gap_px:
                # Estimate left and right slopes from up to 6 nearby points
                l_idx = max(0, i - 6)
                r_idx = min(len(xs_raw) - 1, i + 1 + 6)
                s_l = (
                    float(np.polyfit(xs_raw[l_idx : i + 1], ys_raw[l_idx : i + 1], 1)[0])
                    if (i - l_idx) >= 2
                    else (y1 - y0) / gap
                )
                s_r = (
                    float(np.polyfit(xs_raw[i + 1 : r_idx + 1], ys_raw[i + 1 : r_idx + 1], 1)[0])
                    if (r_idx - (i + 1)) >= 2
                    else (y1 - y0) / gap
                )
                # Use cubic Hermite if slopes are reasonable, else linear
                steps = int(round(gap)) - 1
                t = np.linspace(1.0 / gap, (gap - 1.0) / gap, steps)
                h00 = 2 * t**3 - 3 * t**2 + 1
                h10 = t**3 - 2 * t**2 + t
                h01 = -2 * t**3 + 3 * t**2
                h11 = t**3 - t**2
                y_herm = h00 * y0 + h10 * gap * s_l + h01 * y1 + h11 * gap * s_r
                y_lin = y0 + (y1 - y0) * t
                # Blend/clamp Hermite to prevent wild overshoot
                y_lo = min(y0, y1) - 0.30 * abs(y1 - y0) - 8.0
                y_hi = max(y0, y1) + 0.30 * abs(y1 - y0) + 8.0
                if np.any(y_herm < y_lo) or np.any(y_herm > y_hi):
                    y_fill = y_lin
                else:
                    y_fill = np.clip(y_herm, 0.0, float(roi_h - 1))
                x_fill = x0 + t * gap
                dense_x.extend(x_fill.tolist())
                dense_y.extend(y_fill.tolist())

    dx_arr = np.array(dense_x, dtype=np.float64)
    dy_arr = np.array(dense_y, dtype=np.float64)

    # Gentle 3-point Savitzky-Golay / weighted smoothing on dense contiguous pixels (sub-pixel jitter reduction)
    if len(dy_arr) >= 5:
        smoothed = dy_arr.copy()
        for i in range(1, len(dy_arr) - 1):
            if dx_arr[i] - dx_arr[i - 1] <= 1.5 and dx_arr[i + 1] - dx_arr[i] <= 1.5:
                smoothed[i] = 0.25 * dy_arr[i - 1] + 0.50 * dy_arr[i] + 0.25 * dy_arr[i + 1]
        dy_arr = smoothed

    # Resample to clean output density (~target_points), keeping endpoints
    if len(dx_arr) <= target_points:
        return dx_arr, dy_arr

    idx = np.unique(np.round(np.linspace(0, len(dx_arr) - 1, target_points)).astype(int))
    return dx_arr[idx], dy_arr[idx]


def _extract_line_series(
    spec: SeriesSpec,
    mask: np.ndarray,
    de_map: np.ndarray,
    tau: float,
    xl: int,
    yt: int,
    cal: CalibrationResult,
    refined_rgb: tuple[int, int, int],
) -> ExtractedSeries:
    cleaned = _remove_small_specks(mask, min_area=5)
    col_runs = _extract_column_runs(cleaned, de_map, tau)
    tracked = _track_line_bidirectional(col_runs, roi_h=mask.shape[0])
    filtered = _hampel_filter_points(tracked)
    px_roi, py_roi = _bridge_gaps_and_resample(filtered, roi_h=mask.shape[0])

    res = ExtractedSeries(
        spec=spec,
        refined_rgb=refined_rgb,
        delta_e_threshold=tau,
        mask_pixel_count=int(cleaned.sum()),
    )
    if len(px_roi) == 0:
        res.warnings.append(f"No line pixels extracted for series '{spec.name}'")
        return res

    px_full = px_roi + float(xl)
    py_full = py_roi + float(yt)
    x_vals = cal.x_cal.px_to_val(px_full)
    y_vals = cal.y_cal.px_to_val(py_full)

    res.px = px_full.tolist()
    res.py = py_full.tolist()
    res.x = x_vals.tolist()
    res.y = y_vals.tolist()

    # Compute pixel-space self-consistency metrics against cleaned mask
    _compute_line_metrics(res, cleaned, xl, yt)
    return res


def _compute_line_metrics(
    res: ExtractedSeries,
    mask: np.ndarray,
    xl: int,
    yt: int,
) -> None:
    """Evaluate pixel-space RMSE, precision, and column coverage against foreground mask."""
    if not res.px or int(mask.sum()) == 0:
        res.pixel_rmse = 999.0
        res.coverage = 0.0
        res.precision = 0.0
        return

    # Distance transform from foreground mask pixels
    h, w = mask.shape
    if _ndi is not None:
        dist_map = _ndi.distance_transform_edt(~mask.astype(bool))
    else:
        # Pure-numpy fallback: compute exact distance to nearest foreground pixel per sampled point
        dist_map = None
        fg_ys, fg_xs = np.nonzero(mask)

    dists = []
    hits = 0
    for px, py in zip(res.px, res.py):
        rx = int(round(px - xl))
        ry = int(round(py - yt))
        if 0 <= rx < w and 0 <= ry < h:
            if dist_map is not None:
                d = float(dist_map[ry, rx])
            else:
                d = float(np.sqrt(np.min((fg_xs - rx) ** 2 + (fg_ys - ry) ** 2)))
            dists.append(d)
            if d <= 2.5:
                hits += 1

    if dists:
        res.pixel_rmse = float(np.sqrt(np.mean(np.square(dists))))
        res.precision = float(hits) / float(len(dists))

    # Column coverage: fraction of columns containing foreground pixels that fall within [min_px, max_px]
    fg_cols = np.flatnonzero(mask.any(axis=0))
    if len(fg_cols) > 0:
        min_rx = min(res.px) - xl - 1.0
        max_rx = max(res.px) - xl + 1.0
        covered = int(((fg_cols >= min_rx) & (fg_cols <= max_rx)).sum())
        res.coverage = float(covered) / float(len(fg_cols))


def _extract_bar_series(
    spec: SeriesSpec,
    mask: np.ndarray,
    de_map: np.ndarray,
    tau: float,
    xl: int,
    yt: int,
    cal: CalibrationResult,
    refined_rgb: tuple[int, int, int],
) -> ExtractedSeries:
    """
    Extract vertical bars for one series:
      - Locates zero baseline (or bottom spine for positive/log/height_ratio charts)
      - Segments individual bars horizontally (with splitting for touching same-color bars)
      - Computes sub-pixel bar height using interior-column median (immune to error bars & corner AA)
    """
    h, w = mask.shape
    pb = cal.plot_box
    y_cal = cal.y_cal

    if y_cal.mode == "linear" and y_cal.box_min <= 0.0 <= y_cal.box_max:
        base_val = 0.0
        base_py_full = float(np.clip(y_cal.val_to_px(0.0), pb.y_top, pb.y_bottom))
    else:
        base_val = float(y_cal.box_min)
        base_py_full = float(pb.y_bottom)

    base_ry = base_py_full - float(yt)

    res = ExtractedSeries(
        spec=spec,
        baseline_y_val=base_val,
        baseline_y_px=base_py_full,
        refined_rgb=refined_rgb,
        delta_e_threshold=tau,
        mask_pixel_count=int(mask.sum()),
    )

    if int(mask.sum()) < 10:
        res.warnings.append(f"No bar pixels extracted for series '{spec.name}'")
        return res

    # Clean tiny noise and close horizontal gridline gaps inside solid bars
    b_mask = mask.astype(bool)
    if _ndi is not None:
        clean = _ndi.binary_opening(b_mask, structure=np.ones((2, 2), dtype=bool))
        clean = _ndi.binary_closing(clean, structure=np.ones((3, 3), dtype=bool))
    else:
        clean = b_mask

    col_counts = clean.sum(axis=0)
    active = col_counts >= 3
    if not active.any():
        res.warnings.append(f"No tall bar columns found for series '{spec.name}'")
        return res

    # Segment contiguous horizontal intervals
    intervals: list[tuple[int, int]] = []
    x = 0
    while x < w:
        if active[x]:
            x0 = x
            while x < w and active[x]:
                x += 1
            x1 = x - 1
            if x1 - x0 + 1 >= 3:
                intervals.append((x0, x1))
        else:
            x += 1

    # Check if any wide interval is actually 2+ merged bars of the same color
    if len(intervals) >= 2:
        widths = [b - a + 1 for a, b in intervals]
        med_w = float(np.median(widths))
        split_intervals: list[tuple[int, int]] = []
        for x0, x1 in intervals:
            bw = x1 - x0 + 1
            if bw > 1.75 * med_w and med_w >= 6:
                n_sub = max(2, int(round(bw / med_w)))
                sub_w = bw / float(n_sub)
                for s_i in range(n_sub):
                    sx0 = int(round(x0 + s_i * sub_w))
                    sx1 = int(round(x0 + (s_i + 1) * sub_w)) - 1
                    if sx1 >= sx0:
                        split_intervals.append((sx0, sx1))
            else:
                split_intervals.append((x0, x1))
        intervals = split_intervals

    bar_px: list[float] = []
    bar_py: list[float] = []
    bar_w_px: list[float] = []

    for x0, x1 in intervals:
        bw = x1 - x0 + 1
        # Interior columns avoid anti-aliased side edges
        margin = max(1, int(round(0.15 * bw))) if bw >= 7 else 0
        ix0 = x0 + margin
        ix1 = max(ix0, x1 - margin)

        sub = clean[:, ix0 : ix1 + 1]
        ys_all, _ = np.nonzero(sub)
        if len(ys_all) == 0:
            continue

        above_cnt = int((ys_all < base_ry).sum())
        below_cnt = int((ys_all > base_ry).sum())
        is_positive = above_cnt >= below_cnt

        col_edges: list[float] = []
        base_gaps: list[float] = []
        fill_ratios: list[float] = []
        for cx in range(ix0, ix1 + 1):
            c_ys = np.flatnonzero(clean[:, cx])
            if len(c_ys) == 0:
                continue
            if is_positive:
                c_pos = c_ys[c_ys <= base_ry + 2]
                if len(c_pos) == 0:
                    continue
                ye = int(c_pos.min())
                y_near_base = int(c_pos.max())
                base_gaps.append(max(0.0, base_ry - float(y_near_base)))
                span_h = max(1.0, base_ry - float(ye))
                fill_ratios.append(float(len(c_pos)) / span_h)
                # Sub-pixel top edge refinement using fractional color match at ye - 1
                if ye > 0 and de_map[ye - 1, cx] < tau * 1.45:
                    frac = max(0.0, min(0.5, 0.5 * (1.0 - (de_map[ye - 1, cx] - de_map[ye, cx]) / max(10.0, tau))))
                    col_edges.append(float(ye) - frac)
                else:
                    col_edges.append(float(ye))
            else:
                c_neg = c_ys[c_ys >= base_ry - 2]
                if len(c_neg) == 0:
                    continue
                ye = int(c_neg.max())
                y_near_base = int(c_neg.min())
                base_gaps.append(max(0.0, float(y_near_base) - base_ry))
                span_h = max(1.0, float(ye) - base_ry)
                fill_ratios.append(float(len(c_neg)) / span_h)
                if ye + 1 < h and de_map[ye + 1, cx] < tau * 1.45:
                    frac = max(0.0, min(0.5, 0.5 * (1.0 - (de_map[ye + 1, cx] - de_map[ye, cx]) / max(10.0, tau))))
                    col_edges.append(float(ye) + frac)
                else:
                    col_edges.append(float(ye))

        if not col_edges:
            continue

        # Reject floating non-bar blobs (e.g., unmasked legend swatches) not anchored to baseline
        med_gap = float(np.median(base_gaps))
        med_fill = float(np.median(fill_ratios))
        if med_gap > max(8.0, 0.03 * h) or med_fill < 0.65:
            continue

        edge_ry = float(np.median(col_edges))
        center_rx = 0.5 * float(x0 + x1)
        bar_px.append(center_rx + float(xl))
        bar_py.append(edge_ry + float(yt))
        bar_w_px.append(float(bw))

    if not bar_px:
        res.warnings.append(f"No valid bars detected for series '{spec.name}'")
        return res

    px_arr = np.array(bar_px, dtype=np.float64)
    py_arr = np.array(bar_py, dtype=np.float64)
    res.px = px_arr.tolist()
    res.py = py_arr.tolist()
    res.x = cal.x_cal.px_to_val(px_arr).tolist()
    res.y = cal.y_cal.px_to_val(py_arr).tolist()
    res.bar_widths_px = bar_w_px

    # Evaluate bar mask reconstruction IoU / coverage
    recon = np.zeros_like(clean)
    for cx, cy, bw in zip(bar_px, bar_py, bar_w_px):
        rx0 = max(0, int(round(cx - xl - bw / 2.0)))
        rx1 = min(w, int(round(cx - xl + bw / 2.0)))
        ry_edge = int(round(cy - yt))
        ry_base = int(round(base_ry))
        y_lo = max(0, min(ry_edge, ry_base))
        y_hi = min(h, max(ry_edge, ry_base) + 1)
        recon[y_lo:y_hi, rx0:rx1] = True

    inter = int((recon & clean).sum())
    union = int((recon | clean).sum())
    clean_sum = int(clean.sum())
    recon_sum = int(recon.sum())
    res.coverage = float(inter) / float(max(1, clean_sum))
    res.precision = float(inter) / float(max(1, recon_sum))
    res.pixel_rmse = float(1.0 - (float(inter) / float(max(1, union)))) * 5.0
    return res


def extract_all_series(
    rgb: np.ndarray,
    meta: PlotMeta,
    cal: CalibrationResult,
    base_delta_e: float = 28.0,
) -> list[ExtractedSeries]:
    """
    Extract all series from the calibrated plot using CIE Lab separation and
    chart-type-specific (line / bar) engines.
    """
    has_bars = any(s.chart_type == "bar" for s in meta.series)
    inset_y = 1 if has_bars else 2
    xl, xr, yt, yb, valid_roi = _build_roi_masks(
        (rgb.shape[0], rgb.shape[1]), cal, inset_x=2, inset_y=inset_y
    )
    roi_rgb = rgb[yt : yb + 1, xl : xr + 1]
    lab_roi = rgb_to_lab_image(roi_rgb)

    prototypes = _refine_series_prototypes(lab_roi, valid_roi, meta.series)
    masks, de_maps, thresholds = segment_series_masks(
        lab_roi, valid_roi, meta.series, prototypes, cal.bg_rgb, base_delta_e=base_delta_e
    )

    results: list[ExtractedSeries] = []
    for k, spec in enumerate(meta.series):
        ref_rgb = lab_to_rgb_tuple(prototypes[k])
        if spec.chart_type == "bar":
            ext = _extract_bar_series(
                spec, masks[k], de_maps[k], thresholds[k], xl, yt, cal, ref_rgb
            )
        else:
            ext = _extract_line_series(
                spec, masks[k], de_maps[k], thresholds[k], xl, yt, cal, ref_rgb
            )
        results.append(ext)

    return results

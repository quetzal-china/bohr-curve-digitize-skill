#!/usr/bin/env python3
"""
CIE Lab + Background-Ray perceptual color separation and dual-mode (line & vertical bar/stick) extraction engine.

Key features:
  - True CIE Lab (L* in [0,100], a*,b* in [-127,127]) nearest-target assignment
  - Background-ray projection matching R_k(alpha) = W + alpha*(S_k - W) for 1px anti-aliased yellow/cyan/pastel lines
  - Competing background / gridline / neutral-text anchors prevent grid & axis contamination
  - Adaptive color prototype snapping (handles generic color names like 'blue'/'red' and JPEG shift)
  - Same-color multi-series safety, black-curve retry responsiveness, dotted-line speck preservation
  - Bidirectional momentum-guided line tracker with sharp-peak & legend/dashed gap bridging
  - Vertical bar & thin stick (1-3px) extractor supporting hollow/outlined bars, lollipop heads, and touching bars
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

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
    span_coverage: float = 0.0
    density_coverage: float = 0.0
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
    inset_x: int = 1,
    inset_y: int = 1,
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
    dists = np.stack(
        [np.linalg.norm(lab_roi - nl[None, None, :], axis=2) for nl in nom_labs], axis=2
    )  # [H, W, K]
    nearest_k = np.argmin(dists, axis=2)

    refined: list[np.ndarray] = []
    for k, spec in enumerate(series):
        nl = nom_labs[k]
        if spec.color_omitted:
            chrom_mask = valid_roi & (chroma_roi >= 20.0)
            if int(chrom_mask.sum()) >= 25:
                pts = lab_roi[chrom_mask]
                c_pts = chroma_roi[chrom_mask]
                hues = (np.degrees(np.arctan2(pts[:, 2], pts[:, 1])) + 360.0) % 360.0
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
            dark_mask = valid_roi & (chroma_roi < 15.0) & (lab_roi[:, :, 0] < 45.0)
            if int(dark_mask.sum()) >= 25:
                refined.append(np.median(lab_roi[dark_mask], axis=0).astype(np.float32))
            else:
                refined.append(nl.astype(np.float32))
            continue

        nom_c = float(math.hypot(float(nl[1]), float(nl[2])))
        if nom_c < 14.0:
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
            pts = lab_roi[strict_mask]
            c_pts = chroma_roi[strict_mask]
            core = pts[c_pts >= np.percentile(c_pts, 55)]
            refined.append(np.median(core, axis=0).astype(np.float32))
        elif not spec.is_named_color:
            # Exact hex/RGB provided (e.g. 1px yellow/cyan curve with few pure core pixels): trust exact prototype
            refined.append(nl.astype(np.float32))
        else:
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
    roi_rgb: np.ndarray,
    lab_roi: np.ndarray,
    valid_roi: np.ndarray,
    series: list[SeriesSpec],
    prototypes: list[np.ndarray],
    bg_rgb: tuple[int, int, int],
    base_delta_e: float = 28.0,
) -> tuple[list[np.ndarray], list[np.ndarray], list[float], list[list[str]]]:
    """
    Assign ROI pixels to series via CIE Lab Nearest-Target Assignment PLUS Background-Ray Projection
    (R_k(alpha) = W + alpha*(S_k - W)) so 1px anti-aliased yellow/cyan/pastel lines are not stolen
    by white/light-gray background anchors.
    Returns (masks, delta_e_maps, thresholds, per_series_warnings).
    """
    h, w = lab_roi.shape[:2]
    k_count = len(series)
    if k_count == 0:
        return [], [], [], []

    bg_lab = rgb_tuple_to_lab(bg_rgb)
    bg_rgb_f = np.array(bg_rgb, dtype=np.float32)
    rgb_f = roi_rgb.astype(np.float32)
    chroma_roi = np.sqrt(lab_roi[:, :, 1] ** 2 + lab_roi[:, :, 2] ** 2)

    has_dark_neutral = any(
        math.hypot(float(p[1]), float(p[2])) < 14.0 and float(p[0]) < 45.0 for p in prototypes
    )
    has_mid_gray = any(
        math.hypot(float(p[1]), float(p[2])) < 14.0 and 45.0 <= float(p[0]) <= 82.0
        for p in prototypes
    )

    anchors: list[np.ndarray] = [bg_lab]
    # Also add pure white anchor when background is tinted (e.g. seaborn darkgrid white gridlines!)
    if float(np.linalg.norm(bg_rgb_f - np.array([255.0, 255.0, 255.0], dtype=np.float32))) > 10.0:
        anchors.append(rgb_tuple_to_lab((255, 255, 255)))
    for lum in (96.0, 91.0, 86.0, 80.0, 72.0):
        if has_mid_gray and lum <= 82.0:
            continue
        anchors.append(np.array([lum, 0.0, 0.0], dtype=np.float32))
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

    # Precompute background-ray projections for chromatic series: R_k(alpha) = W + alpha*(S_k - W)
    # This recovers 1px anti-aliased yellow, cyan, and pastel lines that blend strongly with background W.
    ray_eperp: list[np.ndarray | None] = [None] * k_count
    ray_alpha: list[np.ndarray | None] = [None] * k_count
    ray_valid: list[np.ndarray | None] = [None] * k_count
    pw_diff = rgb_f - bg_rgb_f[None, None, :]  # [H, W, 3]

    for k in range(k_count):
        pk = prototypes[k]
        pk_chroma = math.hypot(float(pk[1]), float(pk[2]))
        if pk_chroma < 16.0:
            continue
        sk_rgb = np.array(lab_to_rgb_tuple(pk), dtype=np.float32)
        d_vec = sk_rgb - bg_rgb_f
        d_norm2 = float(np.dot(d_vec, d_vec))
        if d_norm2 < 400.0:
            continue
        d_norm = math.sqrt(d_norm2)
        alpha = np.tensordot(pw_diff, d_vec, axes=([-1], [0])) / d_norm2
        proj = alpha[:, :, None] * d_vec[None, None, :]
        eperp = np.linalg.norm(pw_diff - proj, axis=2)
        hd = _hue_diff_deg(lab_roi[:, :, 1], lab_roi[:, :, 2], float(pk[1]), float(pk[2]))
        eperp_tol = min(26.0, max(14.0, 0.14 * d_norm))
        r_ok = (
            valid_roi
            & (alpha >= 0.18)
            & (alpha <= 1.20)
            & (eperp <= eperp_tol)
            & (chroma_roi >= 8.0)
            & (hd <= 25.0)
        )
        ray_eperp[k] = eperp
        ray_alpha[k] = alpha
        ray_valid[k] = r_ok

    masks: list[np.ndarray] = []
    de_maps: list[np.ndarray] = []
    thresholds: list[float] = []
    warn_lists: list[list[str]] = [[] for _ in range(k_count)]

    for k in range(k_count):
        pk = prototypes[k]
        tau = float(base_delta_e)
        near_same_siblings: set[int] = set()
        for j in range(k_count):
            if j == k:
                continue
            inter_d = float(np.linalg.norm(pk - prototypes[j]))
            if inter_d < 8.0:
                # Same-color multi-series safety: do NOT clamp tau or empty both series!
                near_same_siblings.add(j)
            else:
                tau = min(tau, max(12.0, 0.58 * inter_d))

        if near_same_siblings:
            sib_names = ", ".join(f"'{series[j].name}'" for j in sorted(near_same_siblings))
            warn_lists[k].append(
                f"Series '{series[k].name}' has near-identical color to {sib_names}; shared color extraction used."
            )

        is_black = math.hypot(float(pk[1]), float(pk[2])) < 14.0 and float(pk[0]) < 35.0
        # Do NOT hard-cap is_black at tau <= 32.0 when base_delta_e > 32.0; relax L cap when base_delta_e >= 36.0
        de_k = all_dists[:, :, k].copy()

        # Competing distinct-color series distance (exclude near-identical color siblings)
        other_indices = [j for j in range(k_count) if j != k and j not in near_same_siblings]
        if other_indices:
            other_series_min = np.min(all_dists[:, :, other_indices], axis=2)
        else:
            other_series_min = np.full((h, w), 999.0, dtype=np.float32)

        if is_black:
            l_cap = 72.0 if base_delta_e >= 36.0 else 55.0
            if near_same_siblings:
                mask_k = (
                    valid_roi
                    & (de_k <= tau)
                    & (de_k <= other_series_min)
                    & (de_k <= min_anchor_dist + 1.5)
                    & (lab_roi[:, :, 0] <= l_cap)
                )
            else:
                mask_k = (
                    valid_roi
                    & (nearest == k)
                    & (de_k <= tau)
                    & (lab_roi[:, :, 0] <= l_cap)
                )
            # Keep 2px spine inset for dark-neutral/black series so dark plot spines don't bleed in
            if h > 4 and w > 4:
                mask_k[0, :] = False
                mask_k[-1, :] = False
                mask_k[:, 0] = False
                mask_k[:, -1] = False
        else:
            cmp_other = (de_k <= other_series_min) if near_same_siblings else (de_k < other_series_min)
            lab_match = (
                valid_roi
                & (de_k <= tau)
                & cmp_other
                & (de_k <= min_anchor_dist + 1.5)
            )
            mask_k = lab_match

            # Add background-ray projection match for chromatic series (recovers 1px AA yellow/cyan/pastel)
            if ray_valid[k] is not None and ray_eperp[k] is not None and ray_alpha[k] is not None:
                r_mask = ray_valid[k].copy()
                # Ensure pixel isn't a cleaner ray match for another distinct chromatic series
                for j in other_indices:
                    if ray_valid[j] is not None and ray_eperp[j] is not None:
                        r_mask &= (~ray_valid[j]) | (ray_eperp[k] < ray_eperp[j])
                # Also ensure pixel isn't much closer in Lab to another distinct series
                r_mask &= de_k <= other_series_min + 2.0
                ray_only = r_mask & (~lab_match)
                if ray_only.any():
                    mask_k = mask_k | ray_only
                    # Assign clean effective de_k for sub-pixel centroid weighting (core alpha~1 gets lowest de)
                    eff_de = np.clip(
                        (1.0 - np.clip(ray_alpha[k], 0.0, 1.0)) * tau * 0.75 + ray_eperp[k] * 0.35,
                        0.0,
                        tau * 0.95,
                    )
                    de_k = np.where(ray_only, np.minimum(de_k, eff_de), de_k)

        masks.append(mask_k)
        de_maps.append(de_k)
        thresholds.append(tau)

    return masks, de_maps, thresholds, warn_lists


def _remove_small_specks(mask: np.ndarray, min_area: int = 5) -> np.ndarray:
    """
    Remove isolated noise specks while preserving dotted / dash-dot curves.
    Small specks that have another foreground neighbor within dx <= 14, dy <= 8 are kept!
    """
    b = mask.astype(bool)
    if not b.any():
        return b
    if _ndi is not None:
        labels, n_fg = _ndi.label(b, structure=np.ones((3, 3), dtype=int))
        if n_fg <= 0:
            return b
        areas = np.bincount(labels.ravel())[1:]
        if int(areas.max()) < 16:
            return b

        keep = np.zeros(n_fg + 1, dtype=bool)
        keep[1:] = areas >= min_area

        # Check small components for horizontal neighbors within dx <= 14, dy <= 8 (dotted/dash-dot lines)
        small_ids = np.flatnonzero(areas < min_area) + 1
        if len(small_ids) > 0:
            slices = _ndi.find_objects(labels)
            h, w = b.shape
            for cid in small_ids.tolist():
                sl = slices[cid - 1]
                if sl is None:
                    continue
                sy, sx = sl
                y0 = max(0, sy.start - 8)
                y1 = min(h, sy.stop + 8)
                x0 = max(0, sx.start - 14)
                x1 = min(w, sx.stop + 14)
                patch = labels[y0:y1, x0:x1]
                if np.any((patch > 0) & (patch != cid)):
                    keep[cid] = True

        return keep[labels]
    return b


def _extract_column_runs(
    mask: np.ndarray,
    de_map: np.ndarray,
    tau: float,
) -> dict[int, list[tuple[float, int, float, int, int]]]:
    """
    For each column x with foreground pixels, return list of (y_center, height, quality_weight, y0, y1).
    """
    _, w = mask.shape
    col_runs: dict[int, list[tuple[float, int, float, int, int]]] = {}
    for x in range(w):
        ys = np.flatnonzero(mask[:, x])
        if len(ys) == 0:
            continue
        splits = np.where(np.diff(ys) > 2)[0] + 1
        groups = np.split(ys, splits)
        runs: list[tuple[float, int, float, int, int]] = []
        for g in groups:
            y0, y1 = int(g[0]), int(g[-1])
            run_h = y1 - y0 + 1
            des = de_map[g, x]
            weights = np.maximum(0.05, tau - des)
            y_c = float((g.astype(np.float64) * weights).sum() / float(weights.sum()))
            qual = float(weights.mean())
            runs.append((y_c, run_h, qual, y0, y1))
        if runs:
            col_runs[x] = runs
    return col_runs


def _track_line_bidirectional(
    col_runs: dict[int, list[tuple[float, int, float, int, int]]],
    roi_h: int,
) -> list[tuple[int, float]]:
    """
    Track a single-valued curve y(x) cleanly across columns, handling multi-run noise,
    steep spectroscopic/step peaks (via consecutive-column agreement), and crossing/dashed gaps.
    """
    if not col_runs:
        return []

    xs_sorted = sorted(col_runs.keys())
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

    def estimate_slope(history: list[tuple[int, float]]) -> float:
        if len(history) < 3:
            return 0.0
        pts = history[-8:]
        hx = np.array([p[0] for p in pts], dtype=np.float64)
        hy = np.array([p[1] for p in pts], dtype=np.float64)
        dx = hx - hx.mean()
        denom = float((dx * dx).sum())
        if denom < 1e-6:
            return 0.0
        slope = float((dx * (hy - hy.mean())).sum() / denom)
        return max(-6.0, min(6.0, slope))

    def _next_col_agrees(pos_in_indices: int, indices: list[int], cand_y: float, cand_y0: int, cand_y1: int, cur_x: int) -> bool:
        """Check whether the immediately following column agrees with cand_y (steep peak / step support)."""
        if pos_in_indices + 1 >= len(indices):
            return False
        nx = xs_sorted[indices[pos_in_indices + 1]]
        if abs(nx - cur_x) > 3:
            return False
        for nr in col_runs[nx]:
            ny_c, _, _, ny0, ny1 = nr
            if abs(cand_y - ny_c) <= 6.0:
                return True
            # Vertical intervals touch or overlap within 6px (steep peak flank)
            if ny0 <= cand_y1 + 6 and ny1 >= cand_y0 - 6:
                return True
        return False

    def sweep(indices: list[int], initial_hist: list[tuple[int, float]]) -> None:
        hist = list(initial_hist)
        for pos, idx in enumerate(indices):
            x = xs_sorted[idx]
            runs = col_runs[x]
            last_x, last_y = hist[-1]
            dx = float(x - last_x)
            slope = estimate_slope(hist)
            pred_y = max(0.0, min(float(roi_h - 1), last_y + slope * dx))

            if len(runs) == 1:
                cand_y, run_h, _, ry0, ry1 = runs[0]
                max_jump = max(18.0, abs(dx) * 4.5 + 12.0)
                # Accept if within momentum jump, OR vertical stroke touches last_y, OR consecutive columns agree (sharp peak!)
                touches_last = (ry0 - 6.0 <= last_y <= ry1 + 6.0) and abs(dx) <= 3.0
                steep_ok = abs(dx) <= 4.0 and _next_col_agrees(pos, indices, cand_y, ry0, ry1, x)
                if abs(cand_y - pred_y) <= max_jump or abs(dx) > 45 or touches_last or steep_ok:
                    selected[x] = cand_y
                    hist.append((x, cand_y))
            else:
                best_r = min(runs, key=lambda r: abs(r[0] - pred_y) + 0.15 * max(0, r[1] - 8))
                cand_y, _, _, ry0, ry1 = best_r
                max_jump = max(20.0, abs(dx) * 4.5 + 14.0)
                touches_last = (ry0 - 6.0 <= last_y <= ry1 + 6.0) and abs(dx) <= 3.0
                steep_ok = abs(dx) <= 4.0 and _next_col_agrees(pos, indices, cand_y, ry0, ry1, x)
                if abs(cand_y - pred_y) <= max_jump or abs(dx) > 45 or touches_last or steep_ok:
                    selected[x] = cand_y
                    hist.append((x, cand_y))

    if right_start_idx < len(xs_sorted):
        init_r = sorted(selected.items())[-10:]
        sweep(list(range(right_start_idx, len(xs_sorted))), init_r)

    if left_start_idx >= 0:
        init_l = list(reversed(sorted(selected.items())[:10]))
        sweep(list(range(left_start_idx, -1, -1)), init_l)

    return sorted(selected.items(), key=lambda p: p[0])


def _hampel_filter_points(pts: list[tuple[int, float]], half_win: int = 4) -> list[tuple[int, float]]:
    """Remove isolated 1-column vertical spike outliers while preserving true sharp peaks and edges."""
    n = len(pts)
    if n < 7:
        return pts
    ys = np.array([p[1] for p in pts], dtype=np.float64)
    xs = np.array([p[0] for p in pts], dtype=np.float64)
    keep = np.ones(n, dtype=bool)
    for i in range(1, n - 1):
        lo = max(0, i - half_win)
        hi = min(n, i + half_win + 1)
        if xs[i] - xs[i - 1] > 8 or xs[i + 1] - xs[i] > 8:
            continue
        nbrs = np.concatenate([ys[lo:i], ys[i + 1 : hi]])
        med = float(np.median(nbrs))
        mad = float(np.median(np.abs(nbrs - med)))
        thresh = max(8.0, 4.5 * mad)
        # Only drop isolated single-pixel spike where BOTH immediate neighbors sit flat near the local median
        # (preserves true sharp spectroscopic peaks whose shoulders already rise toward the apex!)
        if (
            abs(ys[i] - med) > thresh
            and abs(ys[i] - ys[i - 1]) > thresh
            and abs(ys[i] - ys[i + 1]) > thresh
            and abs(ys[i - 1] - med) <= 3.5
            and abs(ys[i + 1] - med) <= 3.5
        ):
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
                steps = int(round(gap)) - 1
                t = np.linspace(1.0 / gap, (gap - 1.0) / gap, steps)
                h00 = 2 * t**3 - 3 * t**2 + 1
                h10 = t**3 - 2 * t**2 + t
                h01 = -2 * t**3 + 3 * t**2
                h11 = t**3 - t**2
                y_herm = h00 * y0 + h10 * gap * s_l + h01 * y1 + h11 * gap * s_r
                y_lin = y0 + (y1 - y0) * t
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

    # Gentle 3-point smoothing ONLY on low-curvature segments so sharp narrow peaks aren't flattened!
    if len(dy_arr) >= 5:
        smoothed = dy_arr.copy()
        for i in range(1, len(dy_arr) - 1):
            if dx_arr[i] - dx_arr[i - 1] <= 1.5 and dx_arr[i + 1] - dx_arr[i] <= 1.5:
                curv = abs(dy_arr[i - 1] - 2.0 * dy_arr[i] + dy_arr[i + 1])
                if curv <= 4.0:
                    smoothed[i] = 0.25 * dy_arr[i - 1] + 0.50 * dy_arr[i] + 0.25 * dy_arr[i + 1]
        dy_arr = smoothed

    if len(dx_arr) <= target_points:
        return dx_arr, dy_arr

    # Always preserve sharpest local extrema (peaks/valleys) when subsampling!
    base_idx = set(np.round(np.linspace(0, len(dx_arr) - 1, target_points)).astype(int).tolist())
    if len(dy_arr) >= 5:
        d2 = np.abs(dy_arr[:-2] - 2.0 * dy_arr[1:-1] + dy_arr[2:])
        sharp = np.flatnonzero(d2 >= 3.0) + 1
        if len(sharp) <= 40:
            base_idx.update(sharp.tolist())
    idx = np.array(sorted(base_idx), dtype=int)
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
    extra_warnings: list[str] | None = None,
) -> ExtractedSeries:
    roi_h, roi_w = mask.shape
    cleaned = _remove_small_specks(mask, min_area=5)
    col_runs = _extract_column_runs(cleaned, de_map, tau)
    tracked = _track_line_bidirectional(col_runs, roi_h=roi_h)
    filtered = _hampel_filter_points(tracked)
    max_gap = max(120, int(0.35 * roi_w)) if cal.legend_boxes else max(85, int(0.18 * roi_w))
    px_roi, py_roi = _bridge_gaps_and_resample(filtered, roi_h=roi_h, max_gap_px=max_gap)

    res = ExtractedSeries(
        spec=spec,
        refined_rgb=refined_rgb,
        delta_e_threshold=tau,
        mask_pixel_count=int(cleaned.sum()),
        warnings=list(extra_warnings or []),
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

    tracked_cols = {int(p[0]) for p in filtered}
    _compute_line_metrics(res, cleaned, xl, yt, tracked_cols)
    return res


def _compute_line_metrics(
    res: ExtractedSeries,
    mask: np.ndarray,
    xl: int,
    yt: int,
    tracked_cols: set[int],
) -> None:
    """
    Evaluate honest pixel-space RMSE, precision, span_coverage, and density_coverage.
    Computes pixel_rmse and precision ONLY on columns where `mask` actually has foreground
    pixels (excluding bridged legend/dashed gaps).
    """
    if not res.px or int(mask.sum()) == 0:
        res.pixel_rmse = 999.0
        res.coverage = 0.0
        res.span_coverage = 0.0
        res.density_coverage = 0.0
        res.precision = 0.0
        return

    h, w = mask.shape
    col_has_fg = mask.any(axis=0)
    if _ndi is not None:
        dist_map = _ndi.distance_transform_edt(~mask.astype(bool))
    else:
        dist_map = None
        fg_ys, fg_xs = np.nonzero(mask)

    dists = []
    hits = 0
    for px, py in zip(res.px, res.py):
        rx = int(round(px - xl))
        ry = int(round(py - yt))
        if 0 <= rx < w and 0 <= ry < h:
            # Skip bridged gap columns (dashed/legend gaps) when evaluating pixel fidelity
            if not col_has_fg[rx]:
                continue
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
    else:
        res.pixel_rmse = 0.0
        res.precision = 1.0

    # True span_coverage = (max_rx - min_rx) / roi_width
    min_rx = min(res.px) - xl
    max_rx = max(res.px) - xl
    res.span_coverage = float(np.clip((max_rx - min_rx) / max(1.0, float(w - 1)), 0.0, 1.0))

    # True density_coverage = len(tracked_cols & fg_cols) / max(1, len(fg_cols))
    fg_cols = set(np.flatnonzero(col_has_fg).tolist())
    if fg_cols:
        res.density_coverage = float(len(tracked_cols & fg_cols)) / float(len(fg_cols))
    else:
        res.density_coverage = 0.0

    res.coverage = res.span_coverage


def _median_horizontal_run_width(mask: np.ndarray) -> float:
    """Compute median contiguous horizontal run width across foreground rows."""
    widths: list[int] = []
    rows = np.flatnonzero(mask.any(axis=1))
    # Subsample rows if very tall
    step = max(1, len(rows) // 120)
    for y in rows[::step]:
        xs = np.flatnonzero(mask[y, :])
        if len(xs) == 0:
            continue
        splits = np.where(np.diff(xs) > 1)[0] + 1
        for g in np.split(xs, splits):
            widths.append(int(g[-1] - g[0] + 1))
    return float(np.median(widths)) if widths else 0.0


def _split_touching_bar_interval(
    clean: np.ndarray,
    roi_gray: np.ndarray,
    x0: int,
    x1: int,
    base_ry: float,
    med_w: float,
) -> list[tuple[int, int]]:
    """
    Split a wide merged bar interval using:
      1) Vertical height valleys or sharp height steps, OR
      2) Dark internal vertical border lines between touching bars,
    falling back to uniform width splitting if needed.
    """
    bw = x1 - x0 + 1
    if bw <= max(10, int(round(1.65 * med_w))):
        return [(x0, x1)]

    # Compute per-column height from baseline
    heights = np.zeros(bw, dtype=np.float64)
    for i, cx in enumerate(range(x0, x1 + 1)):
        ys = np.flatnonzero(clean[:, cx])
        if len(ys) == 0:
            continue
        above = ys[ys <= base_ry + 2]
        below = ys[ys >= base_ry - 2]
        if len(above) >= len(below) and len(above) > 0:
            heights[i] = max(0.0, base_ry - float(above.min()))
        elif len(below) > 0:
            heights[i] = max(0.0, float(below.max()) - base_ry)

    max_h = float(heights.max())
    splits: list[int] = []

    if max_h >= 8.0:
        # 1) Look for dark internal vertical edges inside [x0+3 .. x1-3]
        bg_lum = float(np.percentile(roi_gray, 92))
        dark_map = np.maximum(0.0, bg_lum - roi_gray)
        edge_cols: list[int] = []
        for i in range(3, bw - 3):
            cx = x0 + i
            loc_h = min(heights[max(0, i - 2)], heights[min(bw - 1, i + 2)])
            if loc_h < 6.0:
                continue
            y_lo = max(0, int(round(base_ry - loc_h)))
            y_hi = min(clean.shape[0], int(round(base_ry)))
            if y_hi - y_lo < 5:
                continue
            col_dark_frac = float((dark_map[y_lo:y_hi, cx] >= 55.0).mean())
            if col_dark_frac >= 0.65:
                edge_cols.append(cx)
        # Cluster adjacent dark edge columns
        if edge_cols:
            grp = [edge_cols[0]]
            for c in edge_cols[1:]:
                if c - grp[-1] <= 3:
                    grp.append(c)
                else:
                    splits.append(int(round(np.mean(grp))))
                    grp = [c]
            splits.append(int(round(np.mean(grp))))

        # 2) If no dark internal edges, look for clear vertical height valleys
        if not splits:
            for i in range(3, bw - 3):
                left_max = float(heights[max(0, i - 4) : i].max())
                right_max = float(heights[i + 1 : min(bw, i + 5)].max())
                if heights[i] <= min(left_max, right_max) - max(5.0, 0.18 * max_h):
                    cx = x0 + i
                    if not splits or cx - splits[-1] >= max(5, int(0.45 * med_w)):
                        splits.append(cx)

    if splits:
        out: list[tuple[int, int]] = []
        cur = x0
        for sp in splits:
            if sp - 1 >= cur + 2:
                out.append((cur, sp - 1))
                cur = sp + 1
        if x1 >= cur + 2:
            out.append((cur, x1))
        if len(out) >= 2:
            return out

    # Fallback: uniform splitting when bw > 1.75 * med_w
    if bw > 1.75 * med_w and med_w >= 6:
        n_sub = max(2, int(round(bw / med_w)))
        sub_w = bw / float(n_sub)
        out = []
        for s_i in range(n_sub):
            sx0 = int(round(x0 + s_i * sub_w))
            sx1 = int(round(x0 + (s_i + 1) * sub_w)) - 1
            if sx1 >= sx0:
                out.append((sx0, sx1))
        return out

    return [(x0, x1)]


def _extract_bar_series(
    spec: SeriesSpec,
    mask: np.ndarray,
    de_map: np.ndarray,
    tau: float,
    xl: int,
    yt: int,
    cal: CalibrationResult,
    refined_rgb: tuple[int, int, int],
    roi_gray: np.ndarray,
    extra_warnings: list[str] | None = None,
) -> ExtractedSeries:
    """
    Extract vertical bars AND thin vertical sticks (1-3px, 竖棒图/stem/lollipop) for one series:
      - Conditional (2,2) opening ONLY when median horizontal run width >= 5px
      - Baseline-anchored narrow stick tracing (1-4px) with sub-pixel x_center/y_top and marker-head centroid
      - Hollow / outlined bar support (left+right baseline-anchored borders + top horizontal edge)
      - Touching same-color bar splitting via dark internal edges / height valleys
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

    base_ry = float(np.clip(base_py_full - float(yt), 0.0, float(h - 1)))

    res = ExtractedSeries(
        spec=spec,
        baseline_y_val=base_val,
        baseline_y_px=base_py_full,
        refined_rgb=refined_rgb,
        delta_e_threshold=tau,
        mask_pixel_count=int(mask.sum()),
        warnings=list(extra_warnings or []),
    )

    if int(mask.sum()) < 3:
        res.warnings.append(f"No bar pixels extracted for series '{spec.name}'")
        return res

    b_mask = mask.astype(bool)
    med_run_w = _median_horizontal_run_width(b_mask)
    if _ndi is not None and med_run_w >= 5.0:
        clean = _ndi.binary_opening(b_mask, structure=np.ones((2, 2), dtype=bool))
        clean = _ndi.binary_closing(clean, structure=np.ones((3, 3), dtype=bool))
    else:
        clean = b_mask

    col_counts = clean.sum(axis=0)
    # Allow col_counts >= 1 when anchored within <= 2px of base_ry (for short thin vertical sticks!)
    base_y0 = max(0, int(math.floor(base_ry)) - 3)
    base_y1 = min(h, int(math.ceil(base_ry)) + 4)
    anchored_near_base = clean[base_y0:base_y1, :].any(axis=0)
    active = (col_counts >= 3) | ((col_counts >= 1) & anchored_near_base)
    if not active.any():
        res.warnings.append(f"No bar/stick columns found for series '{spec.name}'")
        return res

    # Segment contiguous horizontal intervals (allow bw >= 1 for 1px vertical sticks!)
    intervals: list[tuple[int, int]] = []
    x = 0
    while x < w:
        if active[x]:
            x0 = x
            while x < w and active[x]:
                x += 1
            x1 = x - 1
            if x1 - x0 + 1 >= 1:
                intervals.append((x0, x1))
        else:
            x += 1

    # Split touching same-color bars using height valleys / dark internal vertical edges
    if len(intervals) >= 2:
        widths = [b - a + 1 for a, b in intervals]
        med_w = float(np.median(widths))
        if med_w >= 6.0:
            split_intervals: list[tuple[int, int]] = []
            for x0, x1 in intervals:
                split_intervals.extend(
                    _split_touching_bar_interval(clean, roi_gray, x0, x1, base_ry, med_w)
                )
            intervals = split_intervals

    bar_px: list[float] = []
    bar_py: list[float] = []
    bar_w_px: list[float] = []
    recon = np.zeros_like(clean)

    for x0, x1 in intervals:
        bw = x1 - x0 + 1

        # Case A: Narrow vertical stick (1 <= bw <= 4 px)
        if bw <= 4:
            sub = clean[:, x0 : x1 + 1]
            row_active = sub.any(axis=1)
            ys_all = np.flatnonzero(row_active)
            if len(ys_all) == 0:
                continue

            # Determine direction from baseline using pixels near baseline
            near_above = ys_all[(ys_all <= base_ry + 2.5) & (ys_all >= base_ry - 6.0)]
            near_below = ys_all[(ys_all >= base_ry - 2.5) & (ys_all <= base_ry + 6.0)]
            if len(near_above) == 0 and len(near_below) == 0:
                continue

            above_cnt = int((ys_all <= base_ry + 1.0).sum())
            below_cnt = int((ys_all >= base_ry - 1.0).sum())
            is_positive = (len(near_above) > 0 and above_cnt >= below_cnt) or len(near_below) == 0

            # Trace contiguous vertical run anchored within <= 3px of base_ry (allow gap <= 1px, never jumping to floating labels!)
            if is_positive:
                cand_ys = ys_all[ys_all <= base_ry + 2.5]
                if len(cand_ys) == 0 or (base_ry - float(cand_ys.max())) > 3.5:
                    continue
                # Walk upward from bottom-most anchored pixel
                traced_ys = [int(cand_ys[-1])]
                for y_cur in reversed(cand_ys[:-1].tolist()):
                    if traced_ys[-1] - y_cur <= 2:  # gap <= 1px
                        traced_ys.append(int(y_cur))
                    else:
                        break
                ye = min(traced_ys)
                y_lo_tr, y_hi_tr = ye, max(traced_ys)
            else:
                cand_ys = ys_all[ys_all >= base_ry - 2.5]
                if len(cand_ys) == 0 or (float(cand_ys.min()) - base_ry) > 3.5:
                    continue
                traced_ys = [int(cand_ys[0])]
                for y_cur in cand_ys[1:].tolist():
                    if y_cur - traced_ys[-1] <= 2:
                        traced_ys.append(int(y_cur))
                    else:
                        break
                ye = max(traced_ys)
                y_lo_tr, y_hi_tr = min(traced_ys), ye

            if len(traced_ys) < 2 and abs(float(ye) - base_ry) < 1.5:
                continue

            # Intensity-weighted sub-pixel x_center across traced stick pixels
            sub_tr = clean[y_lo_tr : y_hi_tr + 1, x0 : x1 + 1]
            sub_de = de_map[y_lo_tr : y_hi_tr + 1, x0 : x1 + 1]
            w_mat = np.where(sub_tr, np.maximum(0.05, tau - sub_de), 0.0)
            col_w = w_mat.sum(axis=0)
            x_coords = np.arange(x0, x1 + 1, dtype=np.float64)
            center_rx = (
                float((x_coords * col_w).sum() / float(col_w.sum()))
                if float(col_w.sum()) > 1e-6
                else 0.5 * float(x0 + x1)
            )

            # Sub-pixel y_top refinement
            edge_ry = float(ye)
            if is_positive and ye > 0:
                top_de_cur = float(np.min(de_map[ye, x0 : x1 + 1]))
                top_de_prev = float(np.min(de_map[ye - 1, x0 : x1 + 1]))
                if top_de_prev < tau * 1.45:
                    frac = max(0.0, min(0.5, 0.5 * (1.0 - (top_de_prev - top_de_cur) / max(10.0, tau))))
                    edge_ry = float(ye) - frac
            elif (not is_positive) and ye + 1 < h:
                bot_de_cur = float(np.min(de_map[ye, x0 : x1 + 1]))
                bot_de_next = float(np.min(de_map[ye + 1, x0 : x1 + 1]))
                if bot_de_next < tau * 1.45:
                    frac = max(0.0, min(0.5, 0.5 * (1.0 - (bot_de_next - bot_de_cur) / max(10.0, tau))))
                    edge_ry = float(ye) + frac

            # Lollipop marker-head check: if a wider marker head (width >= 4px) sits atop a 1-2px stem,
            # use the marker centroid as y_top rather than the top rim!
            if bw <= 2:
                hx0 = max(0, int(round(center_rx)) - 6)
                hx1 = min(w, int(round(center_rx)) + 7)
                hy0 = max(0, ye - 2)
                hy1 = min(h, ye + 8) if is_positive else min(h, ye + 3)
                if not is_positive:
                    hy0 = max(0, ye - 7)
                head_patch = clean[hy0:hy1, hx0:hx1]
                row_widths = head_patch.sum(axis=1)
                wide_rows = np.flatnonzero(row_widths >= 4)
                if len(wide_rows) >= 2:
                    hy_coords = (wide_rows + hy0).astype(np.float64)
                    hw_weights = row_widths[wide_rows].astype(np.float64)
                    edge_ry = float((hy_coords * hw_weights).sum() / float(hw_weights.sum()))

            bar_px.append(center_rx + float(xl))
            bar_py.append(edge_ry + float(yt))
            bar_w_px.append(float(bw))
            recon[y_lo_tr : y_hi_tr + 1, x0 : x1 + 1] = True
            continue

        # Case B: Wide bar (bw >= 5 px) — solid OR hollow/outlined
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

        med_gap = float(np.median(base_gaps))
        med_fill = float(np.median(fill_ratios))
        is_solid = (med_gap <= max(8.0, 0.03 * h)) and (med_fill >= 0.65)
        is_hollow = False

        if not is_solid:
            # Verify hollow/outlined bar: baseline-anchored left & right borders + consistent top horizontal edge!
            edge_ry_cand = float(np.median(col_edges))
            y_lo_b = max(0, int(round(min(edge_ry_cand, base_ry))))
            y_hi_b = min(h, int(round(max(edge_ry_cand, base_ry))) + 1)
            span_b = max(1, y_hi_b - y_lo_b)
            left_band = clean[y_lo_b:y_hi_b, x0 : min(w, x0 + 3)].any(axis=1)
            right_band = clean[y_lo_b:y_hi_b, max(0, x1 - 2) : x1 + 1].any(axis=1)
            left_cov = float(left_band.mean())
            right_cov = float(right_band.mean())
            # Top/bottom horizontal edge coverage across interior
            er_i = int(round(edge_ry_cand))
            top_band = clean[max(0, er_i - 2) : min(h, er_i + 3), ix0 : ix1 + 1].any(axis=0)
            top_cov = float(top_band.mean()) if top_band.size > 0 else 0.0
            # Check borders reach near baseline
            left_near_base = clean[base_y0:base_y1, x0 : min(w, x0 + 3)].any()
            right_near_base = clean[base_y0:base_y1, max(0, x1 - 2) : x1 + 1].any()
            if (
                span_b >= 4
                and left_cov >= 0.65
                and right_cov >= 0.65
                and top_cov >= 0.65
                and left_near_base
                and right_near_base
            ):
                is_hollow = True

        if not (is_solid or is_hollow):
            continue

        edge_ry = float(np.median(col_edges))
        center_rx = 0.5 * float(x0 + x1)
        bar_px.append(center_rx + float(xl))
        bar_py.append(edge_ry + float(yt))
        bar_w_px.append(float(bw))

        ry_edge = int(round(edge_ry))
        ry_base = int(round(base_ry))
        y_lo = max(0, min(ry_edge, ry_base))
        y_hi = min(h, max(ry_edge, ry_base) + 1)
        if is_hollow:
            # Reconstruct hollow outline for honest precision/coverage
            recon[y_lo:y_hi, x0 : min(w, x0 + 3)] = True
            recon[y_lo:y_hi, max(0, x1 - 2) : x1 + 1] = True
            recon[max(0, ry_edge - 1) : min(h, ry_edge + 2), x0 : x1 + 1] = True
            recon[max(0, ry_base - 1) : min(h, ry_base + 2), x0 : x1 + 1] = True
        else:
            recon[y_lo:y_hi, x0 : x1 + 1] = True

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

    inter = int((recon & clean).sum())
    union = int((recon | clean).sum())
    clean_sum = int(clean.sum())
    recon_sum = int(recon.sum())
    res.coverage = float(inter) / float(max(1, clean_sum))
    res.span_coverage = res.coverage
    res.density_coverage = res.coverage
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
    Extract all series from the calibrated plot using CIE Lab + Background-Ray separation and
    chart-type-specific (line / bar / stick) engines.
    """
    # Use inset=1 for chromatic curves/bars so curves touching plot bounds aren't clipped;
    # dark-neutral/black series automatically apply an extra 1px border trim inside segment_series_masks.
    xl, xr, yt, yb, valid_roi = _build_roi_masks(
        (rgb.shape[0], rgb.shape[1]), cal, inset_x=1, inset_y=1
    )
    roi_rgb = rgb[yt : yb + 1, xl : xr + 1]
    lab_roi = rgb_to_lab_image(roi_rgb)
    roi_gray = (
        0.299 * roi_rgb[:, :, 0].astype(np.float32)
        + 0.587 * roi_rgb[:, :, 1].astype(np.float32)
        + 0.114 * roi_rgb[:, :, 2].astype(np.float32)
    )

    prototypes = _refine_series_prototypes(lab_roi, valid_roi, meta.series)
    masks, de_maps, thresholds, warn_lists = segment_series_masks(
        roi_rgb, lab_roi, valid_roi, meta.series, prototypes, cal.bg_rgb, base_delta_e=base_delta_e
    )

    results: list[ExtractedSeries] = []
    for k, spec in enumerate(meta.series):
        ref_rgb = lab_to_rgb_tuple(prototypes[k])
        if spec.chart_type == "bar":
            ext = _extract_bar_series(
                spec,
                masks[k],
                de_maps[k],
                thresholds[k],
                xl,
                yt,
                cal,
                ref_rgb,
                roi_gray=roi_gray,
                extra_warnings=warn_lists[k],
            )
        else:
            ext = _extract_line_series(
                spec,
                masks[k],
                de_maps[k],
                thresholds[k],
                xl,
                yt,
                cal,
                ref_rgb,
                extra_warnings=warn_lists[k],
            )
        results.append(ext)

    return results

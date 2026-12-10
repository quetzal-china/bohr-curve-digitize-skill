#!/usr/bin/env python3
"""
Plot-box detection, legend masking, bidirectional tick-mark alignment, and 3-mode coordinate calibration.

Supports:
  - Closed 4-spine plot boxes, open L-frame (despined) axes, offset L-corners (Prism/seaborn),
    bottom-spine-only bar charts, and dark-background plots
  - Tinted panel backgrounds with white gridlines (e.g. seaborn darkgrid / ggplot2)
  - Automatic framed & frameless in-plot legend box detection with series-color & grid-cell guards
  - Bidirectional (outward + inward) tick-mark detection with dense log minor-tick peak splitting
  - X-axis linear calibration
  - Y-axis 3-mode calibration: linear, log10, and height_ratio (plot-box relative height)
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

from meta_parser import AxisSpec, PlotMeta


def _rgb_to_gray(rgb: np.ndarray) -> np.ndarray:
    """Convert RGB image [H, W, 3] to float32 luminance matching Rec.601 / OpenCV RGB2GRAY."""
    f = rgb.astype(np.float32)
    return 0.299 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.114 * f[:, :, 2]


def _rgb_to_lab_fast(rgb: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB array [..., 3] to float32 CIE Lab (D65)."""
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


def _binary_dilate_np(mask: np.ndarray, kh: int, kw: int) -> np.ndarray:
    """Pure-numpy separable rectangular binary dilation."""
    out = mask.astype(bool, copy=True)
    ph = kh // 2
    pw = kw // 2
    if ph > 0:
        padded = np.pad(out, ((ph, ph), (0, 0)), mode="constant", constant_values=False)
        acc = np.zeros_like(out)
        for dy in range(kh):
            acc |= padded[dy : dy + out.shape[0], :]
        out = acc
    if pw > 0:
        padded = np.pad(out, ((0, 0), (pw, pw)), mode="constant", constant_values=False)
        acc = np.zeros_like(out)
        for dx in range(kw):
            acc |= padded[:, dx : dx + out.shape[1]]
        out = acc
    return out


def _binary_erode_np(mask: np.ndarray, kh: int, kw: int) -> np.ndarray:
    """Pure-numpy separable rectangular binary erosion."""
    return ~_binary_dilate_np(~mask.astype(bool), kh, kw)


def _binary_dilate(mask: np.ndarray, kh: int, kw: int) -> np.ndarray:
    b = mask.astype(bool)
    if _ndi is not None:
        return _ndi.binary_dilation(b, structure=np.ones((kh, kw), dtype=bool))
    return _binary_dilate_np(b, kh, kw)


def _binary_close(mask: np.ndarray, kh: int, kw: int) -> np.ndarray:
    b = mask.astype(bool)
    if _ndi is not None:
        return _ndi.binary_closing(b, structure=np.ones((kh, kw), dtype=bool))
    return _binary_erode_np(_binary_dilate_np(b, kh, kw), kh, kw)


def _connected_components_stats(
    binary_mask: np.ndarray,
    connectivity: int = 8,
) -> tuple[int, np.ndarray, list[tuple[int, int, int, int, int]]]:
    """
    Label connected components in a 2D boolean/uint8 mask without OpenCV.
    Returns (num_labels_incl_bg, labeled_array, stats_list) where stats_list[i] = (x, y, w, h, area).
    """
    b = binary_mask.astype(bool)
    if not b.any():
        return 1, np.zeros(b.shape, dtype=np.int32), [(0, 0, b.shape[1], b.shape[0], b.size)]

    if _ndi is not None:
        struct = (
            np.ones((3, 3), dtype=int)
            if connectivity == 8
            else np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=int)
        )
        labeled, n_fg = _ndi.label(b, structure=struct)
        counts = np.bincount(labeled.ravel())
        slices = _ndi.find_objects(labeled)
        stats: list[tuple[int, int, int, int, int]] = [(0, 0, b.shape[1], b.shape[0], int(counts[0]))]
        for idx, sl in enumerate(slices, start=1):
            if sl is None:
                stats.append((0, 0, 0, 0, 0))
            else:
                sy, sx = sl
                stats.append(
                    (
                        int(sx.start),
                        int(sy.start),
                        int(sx.stop - sx.start),
                        int(sy.stop - sy.start),
                        int(counts[idx]),
                    )
                )
        return int(n_fg + 1), labeled, stats

    # Pure-Python/NumPy BFS fallback when scipy is unavailable
    h, w = b.shape
    labeled = np.zeros((h, w), dtype=np.int32)
    stats = [(0, 0, w, h, int((~b).sum()))]
    nbrs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if connectivity == 8:
        nbrs += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    cur_lbl = 0
    ys_fg, xs_fg = np.nonzero(b)
    for y0, x0 in zip(ys_fg.tolist(), xs_fg.tolist()):
        if labeled[y0, x0] != 0:
            continue
        cur_lbl += 1
        stack = [(y0, x0)]
        labeled[y0, x0] = cur_lbl
        min_x = max_x = x0
        min_y = max_y = y0
        area = 0
        while stack:
            cy, cx = stack.pop()
            area += 1
            if cx < min_x:
                min_x = cx
            if cx > max_x:
                max_x = cx
            if cy < min_y:
                min_y = cy
            if cy > max_y:
                max_y = cy
            for dy, dx in nbrs:
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < h and 0 <= nx < w and b[ny, nx] and labeled[ny, nx] == 0:
                    labeled[ny, nx] = cur_lbl
                    stack.append((ny, nx))
        stats.append((min_x, min_y, max_x - min_x + 1, max_y - min_y + 1, area))
    return cur_lbl + 1, labeled, stats


@dataclass
class PlotBox:
    x_left: float
    x_right: float
    y_top: float
    y_bottom: float
    has_top_spine: bool = True
    has_right_spine: bool = True
    method: str = "spine_detection"

    @property
    def width(self) -> float:
        return max(1.0, self.x_right - self.x_left)

    @property
    def height(self) -> float:
        return max(1.0, self.y_bottom - self.y_top)

    def as_dict(self) -> dict[str, Any]:
        return {
            "x_left": round(self.x_left, 2),
            "x_right": round(self.x_right, 2),
            "y_top": round(self.y_top, 2),
            "y_bottom": round(self.y_bottom, 2),
            "width": round(self.width, 2),
            "height": round(self.height, 2),
            "has_top_spine": self.has_top_spine,
            "has_right_spine": self.has_right_spine,
            "method": self.method,
        }


@dataclass
class AxisCalibration:
    mode: str  # "linear" | "log10" | "height_ratio"
    # Linear mapping in transformed space u(val):
    #   u = slope * px + intercept
    #   px = (u - intercept) / slope
    # where u(val) = val for linear/height_ratio, and u(val) = log10(val) for log10.
    slope: float
    intercept: float
    box_min: float
    box_max: float
    method: str = "box_limits"
    matched_ticks: int = 0
    tick_residual_px: float = 0.0
    tick_side: str = ""

    def px_to_val(self, px: float | np.ndarray) -> float | np.ndarray:
        u = self.slope * px + self.intercept
        if self.mode == "log10":
            return np.power(10.0, u) if isinstance(u, np.ndarray) else float(10.0 ** u)
        return u if isinstance(u, np.ndarray) else float(u)

    def val_to_px(self, val: float | np.ndarray) -> float | np.ndarray:
        if self.mode == "log10":
            if isinstance(val, np.ndarray):
                u = np.log10(np.maximum(val, 1e-300))
            else:
                u = math.log10(max(float(val), 1e-300))
        else:
            u = val
        denom = self.slope if abs(self.slope) > 1e-15 else 1e-15
        px = (u - self.intercept) / denom
        return px if isinstance(px, np.ndarray) else float(px)

    def as_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "mode": self.mode,
            "box_min": float(self.box_min),
            "box_max": float(self.box_max),
            "method": self.method,
            "matched_ticks": self.matched_ticks,
            "tick_residual_px": round(float(self.tick_residual_px), 3),
        }
        if self.tick_side:
            d["tick_side"] = self.tick_side
        return d


@dataclass
class CalibrationResult:
    plot_box: PlotBox
    x_cal: AxisCalibration
    y_cal: AxisCalibration
    legend_boxes: list[tuple[int, int, int, int]] = field(default_factory=list)  # (x0, y0, x1, y1)
    bg_rgb: tuple[int, int, int] = (255, 255, 255)
    x_peaks: list[float] = field(default_factory=list)
    y_peaks: list[float] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _longest_run_with_gaps(mask_1d: np.ndarray, max_gap: int = 3) -> tuple[int, int, int]:
    """
    Find longest contiguous True run in a 1D boolean array allowing tiny gaps <= max_gap.
    Returns (start_idx, end_idx_inclusive, true_count).
    """
    idx = np.flatnonzero(mask_1d)
    if len(idx) == 0:
        return 0, -1, 0

    best_start = int(idx[0])
    best_end = int(idx[0])
    best_count = 1

    cur_start = int(idx[0])
    cur_end = int(idx[0])
    cur_count = 1

    for pos in idx[1:]:
        p = int(pos)
        if p - cur_end <= max_gap + 1:
            cur_end = p
            cur_count += 1
        else:
            if (cur_end - cur_start) > (best_end - best_start):
                best_start, best_end, best_count = cur_start, cur_end, cur_count
            cur_start = cur_end = p
            cur_count = 1

    if (cur_end - cur_start) > (best_end - best_start):
        best_start, best_end, best_count = cur_start, cur_end, cur_count

    return best_start, best_end, best_count


def _estimate_border_bg_rgb(rgb: np.ndarray) -> tuple[int, int, int]:
    """Estimate outer image margin background color."""
    h, w = rgb.shape[:2]
    strips = np.concatenate(
        [
            rgb[: max(4, h // 20), :].reshape(-1, 3),
            rgb[h - max(4, h // 20) :, :].reshape(-1, 3),
            rgb[:, : max(4, w // 20)].reshape(-1, 3),
            rgb[:, w - max(4, w // 20) :].reshape(-1, 3),
        ],
        axis=0,
    )
    med = np.median(strips, axis=0)
    return (int(round(med[0])), int(round(med[1])), int(round(med[2])))


def _estimate_plot_interior_bg_rgb(rgb: np.ndarray, plot_box: PlotBox) -> tuple[int, int, int]:
    """
    Estimate background RGB W from the plot-box interior mode.
    Handles white (#ffffff), tinted (#eaeaf2 / #ebebeb), and dark panels accurately.
    """
    h, w = rgb.shape[:2]
    xl = max(0, int(round(plot_box.x_left)) + 4)
    xr = min(w, int(round(plot_box.x_right)) - 4)
    yt = max(0, int(round(plot_box.y_top)) + 4)
    yb = min(h, int(round(plot_box.y_bottom)) - 4)
    if xr - xl < 16 or yb - yt < 16:
        return _estimate_border_bg_rgb(rgb)

    roi = rgb[yt:yb, xl:xr]
    # Subsample if huge for speed
    step = max(1, int(math.sqrt(roi.shape[0] * roi.shape[1] / 25000.0)))
    pts = roi[::step, ::step, :].reshape(-1, 3)
    # Quantize to 4-unit bins to find dominant interior mode (resistant to JPEG noise)
    q = (pts.astype(np.int32) // 4)
    codes = q[:, 0] * 4096 + q[:, 1] * 64 + q[:, 2]
    uniq, counts = np.unique(codes, return_counts=True)
    if len(uniq) == 0:
        return _estimate_border_bg_rgb(rgb)
    dom_code = int(uniq[int(np.argmax(counts))])
    dom_pts = pts[codes == dom_code]
    med = np.median(dom_pts, axis=0)
    return (int(round(med[0])), int(round(med[1])), int(round(med[2])))


def _compute_bg_lum_and_contrast(gray: np.ndarray) -> tuple[float, np.ndarray, bool]:
    """
    Compute background luminance and contrast map.
    Supports both light backgrounds (bg_lum >= 128) and dark backgrounds (bg_lum < 128).
    Returns (bg_lum, contrast_map, is_dark_bg).
    """
    med_lum = float(np.median(gray))
    if med_lum < 128.0:
        bg_lum = float(np.percentile(gray, 8))
        return bg_lum, np.abs(gray - bg_lum), True
    bg_lum = float(np.percentile(gray, 95))
    return bg_lum, np.maximum(0.0, bg_lum - gray), False


def _refine_line_subpixel(contrast_map: np.ndarray, pos: int, span_a: int, span_b: int, horizontal: bool) -> float:
    """Contrast-weighted sub-pixel center of a 1-3px thick spine."""
    h, w = contrast_map.shape
    if horizontal:
        y0 = max(0, pos - 2)
        y1 = min(h, pos + 3)
        band = contrast_map[y0:y1, max(0, span_a) : min(w, span_b + 1)]
        weights = band.mean(axis=1)
        coords = np.arange(y0, y1, dtype=np.float64)
    else:
        x0 = max(0, pos - 2)
        x1 = min(w, pos + 3)
        band = contrast_map[max(0, span_a) : min(h, span_b + 1), x0:x1]
        weights = band.mean(axis=0)
        coords = np.arange(x0, x1, dtype=np.float64)

    w_adj = np.maximum(0.0, weights - np.min(weights))
    total = float(w_adj.sum())
    if total <= 1e-6:
        return float(pos)
    return float((coords * w_adj).sum() / total)


def detect_plot_box(rgb: np.ndarray, hint: tuple[float, float, float, float] | None = None) -> PlotBox:
    """
    Detect the main plot box (x_left, x_right, y_top, y_bottom) in pixel coordinates.
    Handles:
      - Closed 4-spine boxes, open L-frame axes, offset L-corners (Prism/seaborn)
      - Dark backgrounds with light spines
      - Bottom-spine-only bar charts
      - Tinted panel backgrounds with white gridlines (ggplot2/seaborn darkgrid)
    """
    h, w = rgb.shape[:2]
    if hint is not None:
        xl, xr, yt, yb = hint
        if 0 <= xl < xr <= w and 0 <= yt < yb <= h:
            return PlotBox(xl, xr, yt, yb, True, True, method="meta_hint")

    gray = _rgb_to_gray(rgb)
    rgb_f = rgb.astype(np.float32)
    chroma = rgb_f.max(axis=2) - rgb_f.min(axis=2)
    _, contrast, _ = _compute_bg_lum_and_contrast(gray)

    corner_tol = max(12, int(round(0.06 * min(w, h))))

    def cluster_lines(lines: list[tuple[int, int, int, float]]) -> list[tuple[int, int, int, float]]:
        if not lines:
            return []
        lines = sorted(lines, key=lambda t: t[0])
        groups: list[list[tuple[int, int, int, float]]] = [[lines[0]]]
        for item in lines[1:]:
            if item[0] - groups[-1][-1][0] <= 4:
                groups[-1].append(item)
            else:
                groups.append([item])
        merged = []
        for grp in groups:
            best = max(grp, key=lambda t: (t[2] - t[1]) * (0.5 + t[3] / 255.0))
            merged.append(best)
        return merged

    # Score candidate boxes GLOBALLY across thresholds (75, 45, 28) instead of returning immediately at d=75
    global_best_score = -1.0
    global_best_box: PlotBox | None = None
    best_bottom_only: tuple[float, PlotBox] | None = None

    for dark_thresh in (75.0, 45.0, 28.0):
        spine_mask = (contrast >= dark_thresh) & (chroma <= 45.0)
        h_lines: list[tuple[int, int, int, float]] = []
        min_h_len = int(0.35 * w)
        for y in range(max(2, int(0.01 * h)), min(h - 2, int(0.99 * h))):
            s, e, cnt = _longest_run_with_gaps(spine_mask[y, :], max_gap=10)
            span = e - s + 1
            if span >= min_h_len and cnt >= 0.72 * span:
                mean_d = float(contrast[y, s : e + 1].mean())
                h_lines.append((y, s, e, mean_d))

        v_lines: list[tuple[int, int, int, float]] = []
        min_v_len = int(0.30 * h)
        for x in range(max(2, int(0.01 * w)), min(w - 2, int(0.99 * w))):
            s, e, cnt = _longest_run_with_gaps(spine_mask[:, x], max_gap=10)
            span = e - s + 1
            if span >= min_v_len and cnt >= 0.72 * span:
                mean_d = float(contrast[s : e + 1, x].mean())
                v_lines.append((x, s, e, mean_d))

        h_cand = cluster_lines(h_lines)
        v_cand = cluster_lines(v_lines)

        left_cands = [v for v in v_cand if v[0] <= 0.45 * w]
        bottom_cands = [hl for hl in h_cand if hl[0] >= 0.50 * h]

        # Track bottom-spine-only candidate (for despined bar charts with no vertical left spine)
        if bottom_cands and not left_cands:
            for yb, bx0, bx1, bd in bottom_cands:
                if bx1 - bx0 < 0.40 * w:
                    continue
                # Infer y_top from upper horizontal gridlines or foreground data extent above yb
                upper_hs = [ht for ht in h_cand if ht[0] < yb - 0.25 * h and abs(ht[1] - bx0) <= corner_tol]
                if upper_hs:
                    yt_est = min(ht[0] for ht in upper_hs)
                else:
                    fg_above = (contrast[: max(1, yb - 4), bx0 : bx1 + 1] >= 25.0) | (
                        chroma[: max(1, yb - 4), bx0 : bx1 + 1] >= 25.0
                    )
                    fg_rows = np.flatnonzero(fg_above.any(axis=1))
                    # Exclude isolated top title text rows (top 12% of image with a blank vertical gap below)
                    if len(fg_rows) > 1:
                        title_band_lim = int(0.12 * h)
                        gap_min = max(8, int(0.02 * h))
                        diffs = np.diff(fg_rows)
                        gap_idxs = np.flatnonzero((diffs >= gap_min) & (fg_rows[:-1] <= title_band_lim))
                        if len(gap_idxs) > 0:
                            last_title_idx = int(gap_idxs[-1])
                            fg_rows = fg_rows[last_title_idx + 1 :]
                    yt_est = max(int(0.05 * h), int(fg_rows[0]) - 8) if len(fg_rows) > 0 else int(0.10 * h)
                if yb - yt_est >= 0.25 * h:
                    yb_f = _refine_line_subpixel(contrast, yb, bx0, bx1, horizontal=True)
                    cand_b = PlotBox(
                        x_left=float(bx0),
                        x_right=float(bx1),
                        y_top=float(yt_est),
                        y_bottom=yb_f,
                        has_top_spine=False,
                        has_right_spine=False,
                        method=f"bottom_spine_only_d{int(dark_thresh)}",
                    )
                    b_score = ((bx1 - bx0) / float(w)) * (bd / 255.0)
                    if best_bottom_only is None or b_score > best_bottom_only[0]:
                        best_bottom_only = (b_score, cand_b)

        if not left_cands or not bottom_cands:
            continue

        for vl in left_cands:
            xl, ly0, ly1, ld = vl
            for hb in bottom_cands:
                yb, bx0, bx1, bd = hb
                # Allow tight corners or slightly offset Prism/seaborn L-corners
                dx_c = abs(bx0 - xl)
                dy_c = abs(ly1 - yb)
                if dx_c > corner_tol or dy_c > corner_tol:
                    continue
                if bx1 - xl < 0.35 * w or yb - ly0 < 0.30 * h:
                    continue

                xr = bx1
                yt = ly0
                has_top = False
                has_right = False

                for ht in h_cand:
                    ty, tx0, tx1, td = ht
                    if ty < yb - 0.30 * h and abs(tx0 - xl) <= corner_tol and abs(tx1 - bx1) <= corner_tol:
                        if abs(ty - ly0) <= corner_tol or (not has_top and ty <= ly0 + 12):
                            yt = ty
                            has_top = True
                            break

                for vr in reversed(v_cand):
                    rx, ry0, ry1, rd = vr
                    if rx > xl + 0.35 * w and abs(ry1 - yb) <= corner_tol and abs(ry0 - yt) <= corner_tol:
                        if abs(rx - bx1) <= corner_tol or (not has_right and rx >= bx1 - 12):
                            xr = rx
                            has_right = True
                            break

                area_frac = ((xr - xl) * (yb - yt)) / float(w * h)
                spine_bonus = (1.0 if has_top else 0.0) + (1.0 if has_right else 0.0)
                border_penalty = 0.4 if (xl < 5 or yb > h - 5 or yt < 5 or xr > w - 5) else 1.0
                # Mild preference for tight corners over offset corners
                corner_bonus = 1.0 if (dx_c <= 12 and dy_c <= 12) else 0.88
                # Balance darkness and area so light-gray full spines beat tiny dark inner boxes
                contrast_factor = 0.35 + 0.65 * min(1.0, (ld + bd) / 360.0)
                score = (
                    border_penalty
                    * corner_bonus
                    * (0.25 + area_frac)
                    * (1.0 + 0.25 * spine_bonus)
                    * contrast_factor
                )
                if score > global_best_score:
                    global_best_score = score
                    xl_f = _refine_line_subpixel(contrast, xl, yt, yb, horizontal=False)
                    yb_f = _refine_line_subpixel(contrast, yb, xl, xr, horizontal=True)
                    xr_f = (
                        _refine_line_subpixel(contrast, xr, yt, yb, horizontal=False)
                        if has_right
                        else float(xr)
                    )
                    yt_f = (
                        _refine_line_subpixel(contrast, yt, xl, xr, horizontal=True)
                        if has_top
                        else float(yt)
                    )
                    global_best_box = PlotBox(
                        x_left=xl_f,
                        x_right=xr_f,
                        y_top=yt_f,
                        y_bottom=yb_f,
                        has_top_spine=has_top,
                        has_right_spine=has_right,
                        method=f"spine_detection_d{int(dark_thresh)}",
                    )

    if global_best_box is not None:
        return global_best_box

    # Fallback 1: tinted panel background detection (e.g. seaborn darkgrid / ggplot2 without spines)
    bg_rgb = np.array(_estimate_border_bg_rgb(rgb), dtype=np.float32)
    diff = np.linalg.norm(rgb_f - bg_rgb[None, None, :], axis=2)
    panel_mask = (diff >= 8.0) & (diff <= 65.0) & (chroma <= 28.0)
    # Close white gridlines so seaborn/ggplot2 panels are not shattered into grid cells
    panel_closed = _binary_close(panel_mask, 7, 7)
    num_lbl, _, stats = _connected_components_stats(panel_closed, connectivity=8)
    if num_lbl > 1:
        best_idx = max(range(1, num_lbl), key=lambda i: stats[i][4])
        px0, py0, pw, ph, area = stats[best_idx]
        if area >= 0.25 * w * h:
            return PlotBox(
                float(px0),
                float(px0 + pw - 1),
                float(py0),
                float(py0 + ph - 1),
                False,
                False,
                method="tinted_panel_fallback",
            )

    # Fallback 2: bottom-spine-only bar chart
    if best_bottom_only is not None:
        return best_bottom_only[1]

    # Last-resort margin fallback
    return PlotBox(
        x_left=0.12 * w,
        x_right=0.95 * w,
        y_top=0.08 * h,
        y_bottom=0.86 * h,
        has_top_spine=False,
        has_right_spine=False,
        method="default_margin_fallback",
    )


def _box_has_series_color(
    roi_lab: np.ndarray,
    series_labs: list[np.ndarray],
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    bg_lab: np.ndarray,
    delta_e_max: float = 42.0,
) -> bool:
    """
    Verify that a candidate legend box actually contains pixels matching at least one series color
    (within Delta-E <= delta_e_max, distinct from background), preventing text-only annotations
    or bar value labels from being falsely masked as legends.
    """
    if not series_labs:
        return True
    patch = roi_lab[y0:y1, x0:x1]
    if patch.size == 0:
        return False
    bg_dist = np.linalg.norm(patch - bg_lab[None, None, :], axis=2)
    non_bg = bg_dist >= 12.0
    if not non_bg.any():
        return False

    for s_lab in series_labs:
        is_neutral = math.hypot(float(s_lab[1]), float(s_lab[2])) < 14.0
        d = np.linalg.norm(patch - s_lab[None, None, :], axis=2)
        if is_neutral:
            # Neutral/black series: require a horizontal swatch-like run of dark neutral pixels
            m = non_bg & (d <= delta_e_max)
            if int(m.sum()) >= 12:
                return True
        else:
            m = non_bg & (d <= delta_e_max)
            if int(m.sum()) >= 6:
                return True
    return False


def detect_legend_boxes(
    rgb: np.ndarray,
    plot_box: PlotBox,
    series_rgbs: list[tuple[int, int, int]],
) -> list[tuple[int, int, int, int]]:
    """
    Detect in-plot legend boxes (both framed and frameless) so colored legend swatches
    are excluded from curve/bar extraction.
    Includes strict guards against grid-cell false positives and value-label annotations.
    """
    xl = int(round(plot_box.x_left)) + 4
    xr = int(round(plot_box.x_right)) - 4
    yt = int(round(plot_box.y_top)) + 4
    yb = int(round(plot_box.y_bottom)) - 4
    if xr - xl < 40 or yb - yt < 40:
        return []

    roi = rgb[yt:yb, xl:xr]
    rh, rw = roi.shape[:2]
    gray = _rgb_to_gray(roi)
    bg_lum, contrast, _ = _compute_bg_lum_and_contrast(gray)
    chroma = roi.astype(np.float32).max(axis=2) - roi.astype(np.float32).min(axis=2)

    # Precompute Lab ROI & series prototypes for series-color verification
    roi_lab = _rgb_to_lab_fast(roi)
    bg_rgb_est = _estimate_plot_interior_bg_rgb(rgb, plot_box)
    bg_lab = _rgb_to_lab_fast(np.array([[bg_rgb_est]], dtype=np.uint8))[0, 0]
    series_labs = [
        _rgb_to_lab_fast(np.array([[srgb]], dtype=np.uint8))[0, 0] for srgb in series_rgbs
    ]

    boxes: list[tuple[int, int, int, int]] = []

    # Precompute small text-glyph mask once
    dark_text = (contrast >= 65.0) & (chroma <= 38.0)
    n_cc, cc_lbl, cc_stats = _connected_components_stats(dark_text, connectivity=8)
    glyph_mask = np.zeros(dark_text.shape, dtype=bool)
    glyph_centers: list[tuple[int, int]] = []
    for i in range(1, n_cc):
        cx, cy, cw, ch, ca = cc_stats[i]
        if 2 <= cw <= 24 and 5 <= ch <= 24 and 4 <= ca <= 260:
            glyph_mask[cc_lbl == i] = True
            glyph_centers.append((int(cx + cw // 2), int(cy + ch // 2)))

    # 1) Framed legend box detection via neutral rectangular borders inside plot ROI
    border_mask = (contrast >= 18.0) & (chroma <= 30.0)
    # Identify full-span gridline rows/cols (>75% of ROI span) so grid cells are never mistaken for legend frames
    full_span_rows = border_mask.mean(axis=1) > 0.75
    full_span_cols = border_mask.mean(axis=0) > 0.75

    closed = _binary_close(border_mask, 3, 3)

    cand_rects: list[tuple[int, int, int, int]] = []
    n_fg, _, fg_stats = _connected_components_stats(closed, connectivity=8)
    for i in range(1, n_fg):
        x, y, bw, bh, _ = fg_stats[i]
        if bw > int(0.75 * rw) or bh > int(0.75 * rh):
            continue
        cand_rects.append((x, y, bw, bh))
    n_bg, _, bg_stats = _connected_components_stats(~closed, connectivity=4)
    for i in range(1, n_bg):
        hx, hy, hbw, hbh, _ = bg_stats[i]
        if hbw > int(0.75 * rw) or hbh > int(0.75 * rh):
            continue
        ex = max(0, hx - 1)
        ey = max(0, hy - 1)
        ex1 = min(rw, hx + hbw + 1)
        ey1 = min(rh, hy + hbh + 1)
        cand_rects.append((ex, ey, ex1 - ex, ey1 - ey))

    for x, y, bw, bh in cand_rects:
        if bw < max(45, int(0.08 * rw)) or bw > int(0.55 * rw):
            continue
        if bh < max(18, int(0.05 * rh)) or bh > int(0.45 * rh):
            continue

        # Reject grid cells bounded by full-span gridlines on >= 2 sides
        grid_sides = 0
        if full_span_rows[y : min(rh, y + 3)].any():
            grid_sides += 1
        if full_span_rows[max(0, y + bh - 3) : y + bh].any():
            grid_sides += 1
        if full_span_cols[x : min(rw, x + 3)].any():
            grid_sides += 1
        if full_span_cols[max(0, x + bw - 3) : x + bw].any():
            grid_sides += 1
        if grid_sides >= 2:
            continue

        top_edge = border_mask[y : min(rh, y + 3), x : x + bw].any(axis=0)
        bot_edge = border_mask[max(0, y + bh - 3) : y + bh, x : x + bw].any(axis=0)
        lft_edge = border_mask[y : y + bh, x : min(rw, x + 3)].any(axis=1)
        rgt_edge = border_mask[y : y + bh, max(0, x + bw - 3) : x + bw].any(axis=1)

        edge_cov = (
            float(top_edge.mean())
            + float(bot_edge.mean())
            + float(lft_edge.mean())
            + float(rgt_edge.mean())
        ) / 4.0
        if edge_cov < 0.72:
            continue

        glyphs_inside = sum(
            1 for gx, gy in glyph_centers if (x + 3 <= gx <= x + bw - 3 and y + 3 <= gy <= y + bh - 3)
        )
        if glyphs_inside < 3:
            continue

        # Must contain pixels matching at least one series color (within Delta-E <= 42)
        if not _box_has_series_color(roi_lab, series_labs, x + 2, y + 2, x + bw - 2, y + bh - 2, bg_lab):
            continue

        inner = contrast[y + 3 : y + bh - 3, x + 3 : x + bw - 3]
        if inner.size == 0:
            continue
        bg_frac = float((inner <= 25.0).mean())
        dark_text_frac = float((inner >= 50.0).mean())
        if bg_frac >= 0.50 and 0.015 <= dark_text_frac <= 0.45:
            bx0 = max(xl, xl + x - 3)
            by0 = max(yt, yt + y - 3)
            bx1 = min(xr, xl + x + bw + 3)
            by1 = min(yb, yt + y + bh + 3)
            boxes.append((bx0, by0, bx1, by1))

    if boxes:
        boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
        merged_boxes: list[tuple[int, int, int, int]] = []
        for b in boxes:
            if not any(
                b[0] >= m[0] - 4 and b[1] >= m[1] - 4 and b[2] <= m[2] + 4 and b[3] <= m[3] + 4
                for m in merged_boxes
            ):
                merged_boxes.append(b)
        return merged_boxes

    # 2) Frameless legend fallback: look near corners for short horizontal swatch + dark text cluster
    text_lines = _binary_dilate(glyph_mask, 5, 19)
    n_tl, _, tl_stats = _connected_components_stats(text_lines, connectivity=8)

    corner_margin_x = int(0.38 * rw)
    corner_margin_y = int(0.35 * rh)
    swatch_lookback = max(68, int(0.11 * rw))
    text_rects = []
    for i in range(1, n_tl):
        tx, ty, tw, th, _ = tl_stats[i]
        if tw < 24 or th < 7 or th > 38:
            continue
        in_y_edge = (ty < corner_margin_y) or (ty + th > rh - corner_margin_y)
        in_x_edge = (tx < corner_margin_x) or (tx + tw > rw - corner_margin_x)
        if not (in_y_edge and in_x_edge):
            continue
        sx0 = max(0, tx - swatch_lookback)
        sx1 = max(0, tx - 2)
        if sx1 - sx0 < 12:
            continue
        swatch_dark = contrast[ty : ty + th, sx0:sx1]
        swatch_chroma = chroma[ty : ty + th, sx0:sx1]
        swatch_fg = (swatch_dark >= 35.0) | (swatch_chroma >= 30.0)
        fg_frac = float(swatch_fg.mean())
        if 0.03 <= fg_frac <= 0.70:
            # Verify the swatch strip actually matches at least one series color!
            if not _box_has_series_color(roi_lab, series_labs, sx0, ty, sx1, ty + th, bg_lab):
                continue
            fg_cols = np.flatnonzero(swatch_fg.any(axis=0))
            actual_sx0 = max(0, sx0 + int(fg_cols[0]) - 6) if len(fg_cols) > 0 else sx0
            text_rects.append((actual_sx0, max(0, ty - 5), min(rw, tx + tw + 6), min(rh, ty + th + 5)))

    if text_rects:
        xs0 = min(r[0] for r in text_rects)
        ys0 = min(r[1] for r in text_rects)
        xs1 = max(r[2] for r in text_rects)
        ys1 = max(r[3] for r in text_rects)
        if (xs1 - xs0) <= 0.48 * rw and (ys1 - ys0) <= 0.38 * rh:
            boxes.append((xl + xs0, yt + ys0, xl + xs1, yt + ys1))

    return boxes


def _extract_tick_peaks_from_strip(
    strip_mask: np.ndarray,
    strip_contrast: np.ndarray,
    offset: int,
    horizontal_axis: bool,
) -> list[tuple[float, float]]:
    """
    Extract sub-pixel tick peaks as (position_px, strength) from a narrow strip adjacent to a spine.
    `strength` in (0, 1] measures how far the tick extends across the strip (distinguishing longer
    major ticks from shorter minor ticks on dense log axes!).
    Automatically skips rows/cols that belong to the spine itself (mean >= 0.55)
    and splits wide active runs (width 5..16, e.g. dense log minor ticks) via local maxima.
    """
    if strip_mask.size == 0:
        return []

    if horizontal_axis:
        keep_rows = strip_mask.mean(axis=1) < 0.55
        if not keep_rows.any():
            return []
        m_sub = strip_mask[keep_rows, :]
        c_sub = strip_contrast[keep_rows, :]
        prof = m_sub.mean(axis=0)
        c_prof = c_sub.mean(axis=0)
    else:
        keep_cols = strip_mask.mean(axis=0) < 0.55
        if not keep_cols.any():
            return []
        m_sub = strip_mask[:, keep_cols]
        c_sub = strip_contrast[:, keep_cols]
        prof = m_sub.mean(axis=1)
        c_prof = c_sub.mean(axis=1)

    active = prof >= 0.30
    peaks: list[tuple[float, float]] = []
    i = 0
    n = len(active)
    while i < n:
        if active[i]:
            j = i
            while j < n and active[j]:
                j += 1
            width = j - i
            if 1 <= width <= 4:
                w_seg = np.maximum(prof[i:j], 0.05) * (0.2 + c_prof[i:j] / 255.0)
                coords = np.arange(i, j, dtype=np.float64) + offset
                pos = float((coords * w_seg).sum() / max(1e-6, float(w_seg.sum())))
                strength = float(np.max(prof[i:j])) * (0.5 + 0.5 * float(np.max(c_prof[i:j])) / 255.0)
                peaks.append((pos, strength))
            elif 5 <= width <= 16:
                seg = c_prof[i:j]
                p_seg = prof[i:j]
                local_max_found = False
                for k in range(len(seg)):
                    left_ok = (k == 0) or (seg[k] >= seg[k - 1])
                    right_ok = (k == len(seg) - 1) or (seg[k] >= seg[k + 1])
                    strict_ok = (k == 0 or seg[k] > seg[k - 1]) or (k == len(seg) - 1 or seg[k] > seg[k + 1])
                    if left_ok and right_ok and strict_ok and seg[k] >= 28.0:
                        lo_k = max(0, k - 1)
                        hi_k = min(len(seg), k + 2)
                        w_loc = np.maximum(seg[lo_k:hi_k], 1.0)
                        c_loc = np.arange(i + lo_k, i + hi_k, dtype=np.float64) + offset
                        pk = float((c_loc * w_loc).sum() / float(w_loc.sum()))
                        st = float(np.max(p_seg[lo_k:hi_k])) * (0.5 + 0.5 * float(seg[k]) / 255.0)
                        if not peaks or abs(pk - peaks[-1][0]) >= 2.0:
                            peaks.append((pk, st))
                            local_max_found = True
                if not local_max_found and width <= 12:
                    w_seg = np.maximum(c_prof[i:j], 1.0)
                    coords = np.arange(i, j, dtype=np.float64) + offset
                    pos = float((coords * w_seg).sum() / float(w_seg.sum()))
                    strength = float(np.max(p_seg)) * (0.5 + 0.5 * float(np.max(seg)) / 255.0)
                    peaks.append((pos, strength))
            i = j
        else:
            i += 1
    return peaks


def _detect_spine_ticks_bidirectional(
    contrast: np.ndarray,
    chroma: np.ndarray,
    plot_box: PlotBox,
    axis: str,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """
    Detect tick mark (position_px, strength) pairs on BOTH outward and inward sides of the spine.
    Returns (outward_peaks, inward_peaks).
    """
    h, w = contrast.shape
    neutral_dark = (contrast >= 32.0) & (chroma <= 45.0)

    if axis == "x":
        x0 = max(0, int(math.floor(plot_box.x_left)) - 3)
        x1 = min(w, int(math.ceil(plot_box.x_right)) + 4)
        yb = int(round(plot_box.y_bottom))
        # Outward ticks: rows [yb + 1 .. yb + 7]
        out_y0 = min(h, yb + 1)
        out_y1 = min(h, yb + 7)
        out_peaks = (
            _extract_tick_peaks_from_strip(
                neutral_dark[out_y0:out_y1, x0:x1],
                contrast[out_y0:out_y1, x0:x1],
                x0,
                horizontal_axis=True,
            )
            if out_y1 > out_y0
            else []
        )
        # Inward ticks: rows [yb - 7 .. yb - 1]
        in_y0 = max(0, yb - 7)
        in_y1 = max(0, yb - 1)
        in_peaks = (
            _extract_tick_peaks_from_strip(
                neutral_dark[in_y0:in_y1, x0:x1],
                contrast[in_y0:in_y1, x0:x1],
                x0,
                horizontal_axis=True,
            )
            if in_y1 > in_y0
            else []
        )
        return out_peaks, in_peaks
    else:
        y0 = max(0, int(math.floor(plot_box.y_top)) - 3)
        y1 = min(h, int(math.ceil(plot_box.y_bottom)) + 4)
        xl = int(round(plot_box.x_left))
        # Outward ticks: cols [xl - 7 .. xl - 1]
        out_x0 = max(0, xl - 7)
        out_x1 = max(0, xl - 1)
        out_peaks = (
            _extract_tick_peaks_from_strip(
                neutral_dark[y0:y1, out_x0:out_x1],
                contrast[y0:y1, out_x0:out_x1],
                y0,
                horizontal_axis=False,
            )
            if out_x1 > out_x0
            else []
        )
        # Inward ticks: cols [xl + 1 .. xl + 7]
        in_x0 = min(w, xl + 1)
        in_x1 = min(w, xl + 7)
        in_peaks = (
            _extract_tick_peaks_from_strip(
                neutral_dark[y0:y1, in_x0:in_x1],
                contrast[y0:y1, in_x0:in_x1],
                y0,
                horizontal_axis=False,
            )
            if in_x1 > in_x0
            else []
        )
        return out_peaks, in_peaks


def _fit_ticks_to_peaks(
    tick_vals: list[float],
    peaks: list[tuple[float, float]],
    p_low: float,
    p_high: float,
    mode: str,
    descending_px: bool,
    is_categorical: bool = False,
) -> tuple[float, float, int, float, float] | None:
    """
    Match expected tick values to detected (position_px, strength) peaks using RANSAC-style pair hypothesis.
    Prefers higher match count, stronger (longer) major ticks over shorter minor ticks, and lower RMS.
    Returns (slope, intercept, n_matched, rms_residual_px, mean_strength) for u = slope * px + intercept, or None.
    """
    min_req = 2
    if len(tick_vals) < min_req or len(peaks) < min_req:
        return None

    if mode == "log10":
        valid_ticks = [t for t in tick_vals if t > 0]
        if len(valid_ticks) < 2:
            return None
        u_vals = np.array([math.log10(t) for t in sorted(valid_ticks)], dtype=np.float64)
    else:
        u_vals = np.array(sorted(tick_vals), dtype=np.float64)

    n = len(u_vals)
    u_span = float(u_vals[-1] - u_vals[0])
    if u_span <= 1e-12:
        return None

    box_span = abs(p_high - p_low)
    lo_b = min(p_low, p_high) - 3.0
    hi_b = max(p_low, p_high) + 3.0
    filtered = sorted((p for p in peaks if lo_b <= p[0] <= hi_b), key=lambda t: t[0])
    if len(filtered) < min_req:
        return None

    # For log10 (especially 2-tick padded axes), filter out shorter minor ticks (2e^k..9e^k)
    # so they cannot hijack the major-tick fit!
    if mode == "log10" and len(filtered) > n:
        max_st = max(p[1] for p in filtered)
        major_only = [p for p in filtered if p[1] >= 0.72 * max_st]
        if len(major_only) >= min_req:
            filtered = major_only

    peaks_arr = np.array([p[0] for p in filtered], dtype=np.float64)
    strengths_arr = np.array([p[1] for p in filtered], dtype=np.float64)

    best: tuple[int, float, float, float, float, float] | None = None
    two_log_ticks = mode == "log10" and n == 2
    min_span_frac = 0.38 if (is_categorical or two_log_ticks) else 0.55
    max_margin_frac = 1.0 - min_span_frac if two_log_ticks else (0.32 if is_categorical else 0.25)

    for p0 in peaks_arr:
        for p1 in peaks_arr:
            if not descending_px:
                if p1 <= p0 + min_span_frac * box_span:
                    continue
                if p0 > p_low + max_margin_frac * box_span or p1 < p_high - max_margin_frac * box_span:
                    continue
            else:
                if p0 <= p1 + min_span_frac * box_span:
                    continue
                if p0 < p_high - max_margin_frac * box_span or p1 > p_low + max_margin_frac * box_span:
                    continue

            pred_px = p0 + (p1 - p0) * (u_vals - u_vals[0]) / u_span
            dists = np.min(np.abs(peaks_arr[:, None] - pred_px[None, :]), axis=0)
            matched_mask = dists <= 2.4
            n_match = int(matched_mask.sum())
            if n_match < max(min_req, int(math.ceil(0.8 * n))):
                continue

            matched_u = u_vals[matched_mask]
            matched_idx = [int(np.argmin(np.abs(peaks_arr - pp))) for pp in pred_px[matched_mask]]
            matched_px = peaks_arr[matched_idx]
            mean_strength = float(np.mean(strengths_arr[matched_idx]))

            A = np.vstack([matched_px, np.ones_like(matched_px)]).T
            slope, intercept = np.linalg.lstsq(A, matched_u, rcond=None)[0]
            if abs(slope) < 1e-15:
                continue
            refit_px = (matched_u - intercept) / slope
            rms = float(np.sqrt(np.mean((refit_px - matched_px) ** 2)))
            if rms > 1.6:
                continue

            if n == 2 and not is_categorical:
                if min(matched_px) < lo_b + 1.0 or max(matched_px) > hi_b - 1.0:
                    continue

            # Rank by: match count first, then major-tick strength (bin by 0.08 to beat minor-tick combs), then lowest RMS
            strength_tier = round(mean_strength / 0.08) * 0.08
            cand = (n_match, strength_tier, -rms, float(slope), float(intercept), mean_strength)
            if best is None or cand[:3] > best[:3]:
                best = cand

    if best is None:
        return None
    n_match, _, neg_rms, slope, intercept, mean_strength = best
    return slope, intercept, n_match, -neg_rms, mean_strength


def _calibrate_single_axis(
    axis_spec: AxisSpec,
    p_start: float,
    p_end: float,
    out_peaks: list[tuple[float, float]],
    in_peaks: list[tuple[float, float]],
    descending_px: bool,
    warnings: list[str] | None = None,
) -> tuple[AxisCalibration, list[float]]:
    """
    Calibrate one axis, evaluating BOTH outward and inward tick strips and picking the best fit.
    Respects reversed monotonic axes (e.g. decreasing FTIR X-axis or top-down Y-axis).
    Returns (AxisCalibration, chosen_peak_positions).
    """
    mode = axis_spec.mode
    if axis_spec.limits is None:
        v_min, v_max = (0.0, 1.0)
    else:
        v_min, v_max = axis_spec.limits

    chosen_peaks = [p[0] for p in (out_peaks if len(out_peaks) >= len(in_peaks) else in_peaks)]

    if mode == "log10":
        nonpos_ticks = [t for t in axis_spec.ticks if t <= 0]
        if nonpos_ticks and warnings is not None:
            warnings.append(f"Excluded nonpositive tick(s) {nonpos_ticks} on log10 axis '{axis_spec.name}'.")

    # Case 0: explicit pixel_ticks provided in meta.json
    if len(axis_spec.pixel_ticks) >= 2:
        pts = [(pt[0], pt[1]) for pt in axis_spec.pixel_ticks if (mode != "log10" or pt[1] > 0)]
        if len(pts) >= 2:
            pxs = np.array([pt[0] for pt in pts], dtype=np.float64)
            vals = np.array([pt[1] for pt in pts], dtype=np.float64)
            u_vals = np.log10(vals) if mode == "log10" else vals
            A = np.vstack([pxs, np.ones_like(pxs)]).T
            slope, intercept = np.linalg.lstsq(A, u_vals, rcond=None)[0]
            cal = AxisCalibration(
                mode=mode,
                slope=float(slope),
                intercept=float(intercept),
                box_min=0.0,
                box_max=1.0,
                method="meta_pixel_ticks",
                matched_ticks=len(pxs),
            )
            cal.box_min = float(cal.px_to_val(p_start))
            cal.box_max = float(cal.px_to_val(p_end))
            return cal, chosen_peaks

    denom = p_end - p_start
    if abs(denom) < 1e-6:
        denom = -1.0 if descending_px else 1.0

    # Case 1: height_ratio mode ALWAYS maps directly against the plot box edges
    if mode == "height_ratio":
        slope = (v_max - v_min) / denom
        intercept = v_min - slope * p_start
        return (
            AxisCalibration(
                mode="height_ratio",
                slope=float(slope),
                intercept=float(intercept),
                box_min=float(v_min),
                box_max=float(v_max),
                method="box_height_ratio",
            ),
            chosen_peaks,
        )

    # Case 2: if explicit_limits is False (meta.json only gave ticks), try bidirectional tick-mark regression!
    eff_descending_px = descending_px ^ axis_spec.is_reversed
    valid_fit_ticks = [t for t in axis_spec.ticks if t > 0] if mode == "log10" else axis_spec.ticks
    if not axis_spec.explicit_limits and len(valid_fit_ticks) >= 2:
        p_low = min(p_start, p_end)
        p_high = max(p_start, p_end)

        fit_out = _fit_ticks_to_peaks(
            valid_fit_ticks,
            out_peaks,
            p_low=p_low,
            p_high=p_high,
            mode=mode,
            descending_px=eff_descending_px,
            is_categorical=axis_spec.is_categorical,
        )
        fit_in = _fit_ticks_to_peaks(
            valid_fit_ticks,
            in_peaks,
            p_low=p_low,
            p_high=p_high,
            mode=mode,
            descending_px=eff_descending_px,
            is_categorical=axis_spec.is_categorical,
        )

        best_fit: tuple[float, float, int, float, float] | None = None
        best_side = ""
        if fit_out is not None and fit_in is not None:
            # Prefer higher match count, stronger major-tick strength, then lower RMS residual
            key_out = (fit_out[2], round(fit_out[4] / 0.08), -fit_out[3])
            key_in = (fit_in[2], round(fit_in[4] / 0.08), -fit_in[3])
            inward_frame_corners = False
            if mode == "log10" and len(valid_fit_ticks) == 2:
                # The perpendicular frame spines can appear as two very strong
                # inward marks. A separately detected outward pair is better evidence.
                slope_in, intercept_in = fit_in[:2]
                fitted_px = sorted((math.log10(t) - intercept_in) / slope_in for t in valid_fit_ticks)
                inward_frame_corners = abs(fitted_px[0] - p_low) <= 2.0 and abs(fitted_px[1] - p_high) <= 2.0
            if key_in > key_out and not inward_frame_corners:
                best_fit, best_side, chosen_peaks = fit_in, "inward", [p[0] for p in in_peaks]
            else:
                best_fit, best_side, chosen_peaks = fit_out, "outward", [p[0] for p in out_peaks]
        elif fit_out is not None:
            best_fit, best_side, chosen_peaks = fit_out, "outward", [p[0] for p in out_peaks]
        elif fit_in is not None:
            best_fit, best_side, chosen_peaks = fit_in, "inward", [p[0] for p in in_peaks]

        if best_fit is not None:
            slope, intercept, n_match, rms, _ = best_fit
            cal = AxisCalibration(
                mode=mode,
                slope=slope,
                intercept=intercept,
                box_min=0.0,
                box_max=1.0,
                method="spine_tick_regression",
                matched_ticks=n_match,
                tick_residual_px=rms,
                tick_side=best_side,
            )
            cal.box_min = float(cal.px_to_val(p_start))
            cal.box_max = float(cal.px_to_val(p_end))
            return cal, chosen_peaks

    # Case 3: explicit limits (or fallback when tick detection isn't conclusive) -> map directly to plot box edges
    if axis_spec.is_categorical and not axis_spec.explicit_limits and len(axis_spec.ticks) >= 2:
        v_min = float(axis_spec.ticks[0]) - 0.5
        v_max = float(axis_spec.ticks[-1]) + 0.5

    if mode == "log10":
        if (v_min <= 0 or v_max <= 0) and warnings is not None:
            warnings.append(
                f"Invalid nonpositive bound(s) ({v_min}, {v_max}) on log10 axis '{axis_spec.name}'; clamped to positive fallback."
            )
        if v_min <= 0 and valid_fit_ticks:
            v_min = min(valid_fit_ticks)
        if v_max <= 0 and valid_fit_ticks:
            v_max = max(valid_fit_ticks)
        u_min = math.log10(max(v_min, 1e-300))
        u_max = math.log10(max(v_max, 1e-300))
    else:
        u_min = float(v_min)
        u_max = float(v_max)

    slope = (u_max - u_min) / denom
    intercept = u_min - slope * p_start
    return (
        AxisCalibration(
            mode=mode,
            slope=float(slope),
            intercept=float(intercept),
            box_min=float(v_min),
            box_max=float(v_max),
            method=(
                "box_explicit_limits"
                if axis_spec.explicit_limits
                else ("categorical_half_pad" if axis_spec.is_categorical else "box_tick_bounds")
            ),
        ),
        chosen_peaks,
    )


def calibrate_plot(
    rgb: np.ndarray,
    meta: PlotMeta,
    plot_box_override: tuple[float, float, float, float] | None = None,
) -> CalibrationResult:
    """Run full plot-box detection, legend masking, and bidirectional X/Y axis calibration."""
    hint = plot_box_override if plot_box_override is not None else meta.plot_box_hint
    plot_box = detect_plot_box(rgb, hint=hint)
    bg_rgb = _estimate_plot_interior_bg_rgb(rgb, plot_box)

    warnings: list[str] = []
    if plot_box.method == "default_margin_fallback":
        warnings.append(
            "Plot-box detector fell back to default_margin_fallback; consider passing --plot-box x_left,x_right,y_top,y_bottom."
        )

    gray = _rgb_to_gray(rgb)
    _, contrast, _ = _compute_bg_lum_and_contrast(gray)
    chroma = rgb.astype(np.float32).max(axis=2) - rgb.astype(np.float32).min(axis=2)

    x_out_peaks, x_in_peaks = _detect_spine_ticks_bidirectional(contrast, chroma, plot_box, axis="x")
    y_out_peaks, y_in_peaks = _detect_spine_ticks_bidirectional(contrast, chroma, plot_box, axis="y")

    x_cal, x_peaks = _calibrate_single_axis(
        meta.x_axis,
        p_start=plot_box.x_left,
        p_end=plot_box.x_right,
        out_peaks=x_out_peaks,
        in_peaks=x_in_peaks,
        descending_px=False,
        warnings=warnings,
    )
    y_cal, y_peaks = _calibrate_single_axis(
        meta.y_axis,
        p_start=plot_box.y_bottom,
        p_end=plot_box.y_top,
        out_peaks=y_out_peaks,
        in_peaks=y_in_peaks,
        descending_px=True,
        warnings=warnings,
    )

    legend_boxes = detect_legend_boxes(
        rgb, plot_box, [s.color_rgb for s in meta.series]
    )

    return CalibrationResult(
        plot_box=plot_box,
        x_cal=x_cal,
        y_cal=y_cal,
        legend_boxes=legend_boxes,
        bg_rgb=bg_rgb,
        x_peaks=x_peaks,
        y_peaks=y_peaks,
        warnings=warnings,
    )

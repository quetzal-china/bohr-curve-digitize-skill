#!/usr/bin/env python3
"""
Plot-box detection, legend masking, tick-mark alignment, and 3-mode coordinate calibration.

Supports:
  - Closed 4-spine plot boxes AND open L-frame (despined) axes
  - Tinted panel backgrounds (fallback when spines are absent)
  - Automatic framed & frameless in-plot legend box detection
  - Outward/inward tick-mark detection for inset axis margins (e.g. matplotlib 5% default padding)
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
        struct = np.ones((3, 3), dtype=int) if connectivity == 8 else np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=int)
        labeled, n_fg = _ndi.label(b, structure=struct)
        counts = np.bincount(labeled.ravel())
        slices = _ndi.find_objects(labeled)
        stats: list[tuple[int, int, int, int, int]] = [(0, 0, b.shape[1], b.shape[0], int(counts[0]))]
        for idx, sl in enumerate(slices, start=1):
            if sl is None:
                stats.append((0, 0, 0, 0, 0))
            else:
                sy, sx = sl
                stats.append((int(sx.start), int(sy.start), int(sx.stop - sx.start), int(sy.stop - sy.start), int(counts[idx])))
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
        return {
            "mode": self.mode,
            "box_min": float(self.box_min),
            "box_max": float(self.box_max),
            "method": self.method,
            "matched_ticks": self.matched_ticks,
            "tick_residual_px": round(float(self.tick_residual_px), 3),
        }


@dataclass
class CalibrationResult:
    plot_box: PlotBox
    x_cal: AxisCalibration
    y_cal: AxisCalibration
    legend_boxes: list[tuple[int, int, int, int]] = field(default_factory=list)  # (x0, y0, x1, y1)
    bg_rgb: tuple[int, int, int] = (255, 255, 255)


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


def _estimate_background_rgb(rgb: np.ndarray) -> tuple[int, int, int]:
    """Estimate background color from bright border/interior median."""
    h, w = rgb.shape[:2]
    # Sample image corners & margins + interior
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


def _refine_line_subpixel(dark_map: np.ndarray, pos: int, span_a: int, span_b: int, horizontal: bool) -> float:
    """Darkness-weighted sub-pixel center of a 1-3px thick spine."""
    h, w = dark_map.shape
    if horizontal:
        y0 = max(0, pos - 2)
        y1 = min(h, pos + 3)
        band = dark_map[y0:y1, max(0, span_a) : min(w, span_b + 1)]
        weights = band.mean(axis=1)
        coords = np.arange(y0, y1, dtype=np.float64)
    else:
        x0 = max(0, pos - 2)
        x1 = min(w, pos + 3)
        band = dark_map[max(0, span_a) : min(h, span_b + 1), x0:x1]
        weights = band.mean(axis=0)
        coords = np.arange(x0, x1, dtype=np.float64)

    # Subtract local baseline so background doesn't pull centroid
    w_adj = np.maximum(0.0, weights - np.min(weights))
    total = float(w_adj.sum())
    if total <= 1e-6:
        return float(pos)
    return float((coords * w_adj).sum() / total)


def detect_plot_box(rgb: np.ndarray, hint: tuple[float, float, float, float] | None = None) -> PlotBox:
    """
    Detect the main plot box (x_left, x_right, y_top, y_bottom) in pixel coordinates.
    Handles closed 4-spine boxes, open L-frame axes, and gray/dark spines.
    """
    h, w = rgb.shape[:2]
    if hint is not None:
        xl, xr, yt, yb = hint
        if 0 <= xl < xr <= w and 0 <= yt < yb <= h:
            return PlotBox(xl, xr, yt, yb, True, True, method="meta_hint")

    gray = _rgb_to_gray(rgb)
    # Neutrality mask: spines are near-achromatic (low saturation / channel spread)
    rgb_f = rgb.astype(np.float32)
    chroma = rgb_f.max(axis=2) - rgb_f.min(axis=2)
    bg_lum = float(np.percentile(gray, 95))
    darkness = np.maximum(0.0, bg_lum - gray)

    # Spine pixel candidate: darker than background by >= 35 AND near-neutral (chroma <= 45)
    # Try strict threshold first (ignores faint gridlines), relax if needed
    best_box: PlotBox | None = None
    for dark_thresh in (75.0, 45.0, 28.0):
        spine_mask = (darkness >= dark_thresh) & (chroma <= 45.0)
        # Allow tiny 1px dilation across width to merge anti-aliased thin lines? No, scan 1px + 3px max
        # Scan horizontal line candidates
        h_lines: list[tuple[int, int, int, float]] = []  # (y, x0, x1, darkness_score)
        min_h_len = int(0.35 * w)
        for y in range(max(2, int(0.01 * h)), min(h - 2, int(0.99 * h))):
            # Check row y (or max of y-1..y+1? keep exact row to avoid blurring, use small gap)
            s, e, cnt = _longest_run_with_gaps(spine_mask[y, :], max_gap=4)
            span = e - s + 1
            if span >= min_h_len and cnt >= 0.72 * span:
                mean_d = float(darkness[y, s : e + 1].mean())
                h_lines.append((y, s, e, mean_d))

        # Scan vertical line candidates
        v_lines: list[tuple[int, int, int, float]] = []  # (x, y0, y1, darkness_score)
        min_v_len = int(0.30 * h)
        for x in range(max(2, int(0.01 * w)), min(w - 2, int(0.99 * w))):
            s, e, cnt = _longest_run_with_gaps(spine_mask[:, x], max_gap=4)
            span = e - s + 1
            if span >= min_v_len and cnt >= 0.72 * span:
                mean_d = float(darkness[s : e + 1, x].mean())
                v_lines.append((x, s, e, mean_d))

        # Cluster adjacent duplicate rows/cols (from 2-3px thick spines)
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
                # Pick sharpest / darkest line in cluster, with widest span
                best = max(grp, key=lambda t: (t[2] - t[1]) * (0.5 + t[3] / 255.0))
                merged.append(best)
            return merged

        h_cand = cluster_lines(h_lines)
        v_cand = cluster_lines(v_lines)

        if not h_cand or not v_cand:
            continue

        # Find best bottom-left L-junction (x_left in left half, y_bottom in lower half)
        left_cands = [v for v in v_cand if v[0] <= 0.45 * w]
        bottom_cands = [hl for hl in h_cand if hl[0] >= 0.50 * h]

        best_score = -1.0
        for vl in left_cands:
            xl, ly0, ly1, ld = vl
            for hb in bottom_cands:
                yb, bx0, bx1, bd = hb
                # Check if they form a corner near (xl, yb)
                if abs(bx0 - xl) > 12 or abs(ly1 - yb) > 12:
                    continue
                if bx1 - xl < 0.35 * w or yb - ly0 < 0.30 * h:
                    continue

                # Look for matching top spine near ly0 and right spine near bx1
                xr = bx1
                yt = ly0
                has_top = False
                has_right = False

                for ht in h_cand:
                    ty, tx0, tx1, td = ht
                    if ty < yb - 0.30 * h and abs(tx0 - xl) <= 12 and abs(tx1 - bx1) <= 12:
                        if abs(ty - ly0) <= 12 or (not has_top and ty <= ly0 + 12):
                            yt = ty
                            has_top = True
                            break

                for vr in reversed(v_cand):
                    rx, ry0, ry1, rd = vr
                    if rx > xl + 0.35 * w and abs(ry1 - yb) <= 12 and abs(ry0 - yt) <= 12:
                        if abs(rx - bx1) <= 12 or (not has_right and rx >= bx1 - 12):
                            xr = rx
                            has_right = True
                            break

                area_frac = ((xr - xl) * (yb - yt)) / float(w * h)
                # Prefer full 4-spine box, strong darkness, and realistic plot area (0.25..0.88)
                spine_bonus = (1.0 if has_top else 0.0) + (1.0 if has_right else 0.0)
                # Slightly penalize outer image frame very close to border (< 5px)
                border_penalty = 0.4 if (xl < 5 or yb > h - 5 or yt < 5 or xr > w - 5) else 1.0
                score = (
                    border_penalty
                    * (0.4 + area_frac)
                    * (1.0 + 0.25 * spine_bonus)
                    * ((ld + bd) / 255.0)
                )
                if score > best_score:
                    best_score = score
                    xl_f = _refine_line_subpixel(darkness, xl, yt, yb, horizontal=False)
                    yb_f = _refine_line_subpixel(darkness, yb, xl, xr, horizontal=True)
                    xr_f = (
                        _refine_line_subpixel(darkness, xr, yt, yb, horizontal=False)
                        if has_right
                        else float(xr)
                    )
                    yt_f = (
                        _refine_line_subpixel(darkness, yt, xl, xr, horizontal=True)
                        if has_top
                        else float(yt)
                    )
                    best_box = PlotBox(
                        x_left=xl_f,
                        x_right=xr_f,
                        y_top=yt_f,
                        y_bottom=yb_f,
                        has_top_spine=has_top,
                        has_right_spine=has_right,
                        method=f"spine_detection_d{int(dark_thresh)}",
                    )
        if best_box is not None:
            return best_box

    # Fallback: tinted panel background detection (e.g. seaborn / ggplot2 without spines)
    bg_rgb = np.array(_estimate_background_rgb(rgb), dtype=np.float32)
    diff = np.linalg.norm(rgb_f - bg_rgb[None, None, :], axis=2)
    panel_mask = (diff >= 8.0) & (diff <= 60.0) & (chroma <= 25.0)
    num_lbl, _, stats = _connected_components_stats(panel_mask, connectivity=8)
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


def detect_legend_boxes(
    rgb: np.ndarray,
    plot_box: PlotBox,
    series_rgbs: list[tuple[int, int, int]],
) -> list[tuple[int, int, int, int]]:
    """
    Detect in-plot legend boxes (both framed and frameless) so colored legend swatches
    are excluded from curve/bar extraction.
    Returns list of (x0, y0, x1, y1) rectangles in full-image pixel coordinates.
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
    bg_lum = float(np.percentile(gray, 92))
    darkness = np.maximum(0.0, bg_lum - gray)
    chroma = roi.astype(np.float32).max(axis=2) - roi.astype(np.float32).min(axis=2)

    boxes: list[tuple[int, int, int, int]] = []

    # Precompute small text-glyph mask once (used to distinguish real legend boxes from empty/curve grid cells)
    dark_text = (darkness >= 70.0) & (chroma <= 35.0)
    n_cc, cc_lbl, cc_stats = _connected_components_stats(dark_text, connectivity=8)
    glyph_mask = np.zeros(dark_text.shape, dtype=bool)
    glyph_centers: list[tuple[int, int]] = []
    for i in range(1, n_cc):
        cx, cy, cw, ch, ca = cc_stats[i]
        if 2 <= cw <= 24 and 5 <= ch <= 24 and 4 <= ca <= 260:
            glyph_mask[cc_lbl == i] = True
            glyph_centers.append((int(cx + cw // 2), int(cy + ch // 2)))

    # 1) Framed legend box detection via neutral rectangular borders inside plot ROI
    border_mask = (darkness >= 18.0) & (chroma <= 30.0)
    # Close small 1-2px gaps in rounded legend borders
    closed = _binary_close(border_mask, 3, 3)

    # Gather candidate bounding rects from BOTH foreground border components AND enclosed background holes
    # (equivalent to OpenCV RETR_LIST so legend frames touched by gridlines/curves remain detectable).
    cand_rects: list[tuple[int, int, int, int]] = []
    n_fg, _, fg_stats = _connected_components_stats(closed, connectivity=8)
    for i in range(1, n_fg):
        x, y, bw, bh, _ = fg_stats[i]
        cand_rects.append((x, y, bw, bh))
    n_bg, _, bg_stats = _connected_components_stats(~closed, connectivity=4)
    for i in range(1, n_bg):
        hx, hy, hbw, hbh, _ = bg_stats[i]
        # Expand enclosed hole by 1px on each side to include its surrounding border
        ex = max(0, hx - 1)
        ey = max(0, hy - 1)
        ex1 = min(rw, hx + hbw + 1)
        ey1 = min(rh, hy + hbh + 1)
        cand_rects.append((ex, ey, ex1 - ex, ey1 - ey))

    for x, y, bw, bh in cand_rects:
        # Legend box size constraints
        if bw < max(45, int(0.08 * rw)) or bw > int(0.55 * rw):
            continue
        if bh < max(18, int(0.05 * rh)) or bh > int(0.45 * rh):
            continue
        # Verify rectangularity: perimeter pixels along all 4 edges of the bounding rect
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

        # Must actually contain text glyphs inside (never match empty grid cells or curves)
        glyphs_inside = sum(
            1 for gx, gy in glyph_centers if (x + 3 <= gx <= x + bw - 3 and y + 3 <= gy <= y + bh - 3)
        )
        if glyphs_inside < 3:
            continue

        # Check interior: mostly bright background (>50%) AND reasonable dark text density
        inner = gray[y + 3 : y + bh - 3, x + 3 : x + bw - 3]
        if inner.size == 0:
            continue
        bright_frac = float((inner >= bg_lum - 25.0).mean())
        dark_text_frac = float((inner < bg_lum - 50.0).mean())
        if bright_frac >= 0.50 and 0.015 <= dark_text_frac <= 0.45:
            # Pad slightly by 3px to cover the legend border & anti-aliasing
            bx0 = max(xl, xl + x - 3)
            by0 = max(yt, yt + y - 3)
            bx1 = min(xr, xl + x + bw + 3)
            by1 = min(yb, yt + y + bh + 3)
            boxes.append((bx0, by0, bx1, by1))

    if boxes:
        # Keep non-duplicate outermost legend box(es)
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
    # Dilate horizontally (5 rows x 19 cols) to group glyphs into text lines (words/legend labels)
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
        # Scan left of text for legend handle/swatch (wide enough for 150-300dpi handles)
        sx0 = max(0, tx - swatch_lookback)
        sx1 = max(0, tx - 2)
        if sx1 - sx0 < 12:
            continue
        swatch_dark = darkness[ty : ty + th, sx0:sx1]
        swatch_chroma = chroma[ty : ty + th, sx0:sx1]
        swatch_fg = (swatch_dark >= 35.0) | (swatch_chroma >= 30.0)
        fg_frac = float(swatch_fg.mean())
        if 0.03 <= fg_frac <= 0.70:
            # Find actual leftmost swatch column inside the lookback strip + generous padding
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


def _detect_spine_ticks(
    darkness: np.ndarray,
    chroma: np.ndarray,
    plot_box: PlotBox,
    axis: str,
) -> list[float]:
    """
    Detect tick mark pixel coordinates along the bottom spine (axis='x')
    or left spine (axis='y'), checking outward ticks first, then inward ticks.
    """
    h, w = darkness.shape
    neutral_dark = (darkness >= 50.0) & (chroma <= 40.0)

    def extract_peaks(profile: np.ndarray, offset: int) -> list[float]:
        # Tick marks are narrow (1-4px wide) peaks
        active = profile >= 0.5
        peaks: list[float] = []
        i = 0
        n = len(active)
        while i < n:
            if active[i]:
                j = i
                while j < n and active[j]:
                    j += 1
                width = j - i
                if 1 <= width <= 6:
                    # Darkness-weighted subpixel peak
                    w_seg = profile[i:j]
                    coords = np.arange(i, j, dtype=np.float64) + offset
                    peaks.append(float((coords * w_seg).sum() / max(1e-6, float(w_seg.sum()))))
                i = j
            else:
                i += 1
        return peaks

    if axis == "x":
        x0 = max(0, int(math.floor(plot_box.x_left)) - 3)
        x1 = min(w, int(math.ceil(plot_box.x_right)) + 4)
        yb = int(round(plot_box.y_bottom))
        # Outward ticks: rows [yb + 2 .. yb + 6]
        out_y0 = min(h - 1, yb + 2)
        out_y1 = min(h, yb + 6)
        if out_y1 > out_y0:
            prof = neutral_dark[out_y0:out_y1, x0:x1].mean(axis=0)
            peaks = extract_peaks(prof, x0)
            if len(peaks) >= 2:
                return peaks
        # Inward ticks: rows [yb - 6 .. yb - 2]
        in_y0 = max(0, yb - 6)
        in_y1 = max(0, yb - 2)
        if in_y1 > in_y0:
            prof = neutral_dark[in_y0:in_y1, x0:x1].mean(axis=0)
            return extract_peaks(prof, x0)
        return []
    else:
        y0 = max(0, int(math.floor(plot_box.y_top)) - 3)
        y1 = min(h, int(math.ceil(plot_box.y_bottom)) + 4)
        xl = int(round(plot_box.x_left))
        # Outward ticks: cols [xl - 6 .. xl - 2]
        out_x0 = max(0, xl - 6)
        out_x1 = max(0, xl - 2)
        if out_x1 > out_x0:
            prof = neutral_dark[y0:y1, out_x0:out_x1].mean(axis=1)
            peaks = extract_peaks(prof, y0)
            if len(peaks) >= 2:
                return peaks
        # Inward ticks: cols [xl + 2 .. xl + 6]
        in_x0 = min(w - 1, xl + 2)
        in_x1 = min(w, xl + 6)
        if in_x1 > in_x0:
            prof = neutral_dark[y0:y1, in_x0:in_x1].mean(axis=1)
            return extract_peaks(prof, y0)
        return []


def _fit_ticks_to_peaks(
    tick_vals: list[float],
    peaks: list[float],
    p_low: float,
    p_high: float,
    mode: str,
    descending_px: bool,
    is_categorical: bool = False,
) -> tuple[float, float, int, float] | None:
    """
    Match expected tick values to detected tick-mark pixel positions using RANSAC-style pair hypothesis.
    Returns (slope, intercept, n_matched, rms_residual_px) for u = slope * px + intercept, or None.
    """
    min_req = 2 if is_categorical else 3
    if len(tick_vals) < min_req or len(peaks) < min_req:
        return None

    if mode == "log10":
        valid_ticks = [t for t in tick_vals if t > 0]
        if len(valid_ticks) < 3:
            return None
        u_vals = np.array([math.log10(t) for t in sorted(valid_ticks)], dtype=np.float64)
    else:
        u_vals = np.array(sorted(tick_vals), dtype=np.float64)

    n = len(u_vals)
    u_span = float(u_vals[-1] - u_vals[0])
    if u_span <= 1e-12:
        return None

    box_span = abs(p_high - p_low)
    peaks_arr = np.array(sorted(peaks), dtype=np.float64)

    # Filter peaks within plot box (small 3px tolerance)
    lo_b = min(p_low, p_high) - 3.0
    hi_b = max(p_low, p_high) + 3.0
    peaks_arr = peaks_arr[(peaks_arr >= lo_b) & (peaks_arr <= hi_b)]
    if len(peaks_arr) < min_req:
        return None

    # Candidate pairs: match u_vals[0] to a peak near start, and u_vals[-1] to a peak near end
    best: tuple[int, float, float, float] | None = None  # (matched, -rms, slope, intercept)
    min_span_frac = 0.38 if is_categorical else 0.55
    max_margin_frac = 0.32 if is_categorical else 0.25

    # For X axis (ascending px): u_vals[0] near p_low (left), u_vals[-1] near p_high (right)
    # For Y axis (descending px): u_vals[0] near p_high (bottom), u_vals[-1] near p_low (top)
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

            # Hypothesized mapping: px(u) = p0 + (p1 - p0) * (u - u0) / u_span
            pred_px = p0 + (p1 - p0) * (u_vals - u_vals[0]) / u_span
            # Find nearest detected peak for each predicted tick
            dists = np.min(np.abs(peaks_arr[:, None] - pred_px[None, :]), axis=0)
            matched_mask = dists <= 2.2
            n_match = int(matched_mask.sum())
            if n_match < max(min_req, int(math.ceil(0.8 * n))):
                continue

            # Refine linear fit using matched peaks
            matched_u = u_vals[matched_mask]
            matched_px = np.array(
                [peaks_arr[int(np.argmin(np.abs(peaks_arr - pp)))] for pp in pred_px[matched_mask]],
                dtype=np.float64,
            )
            # Fit u = slope * px + intercept
            A = np.vstack([matched_px, np.ones_like(matched_px)]).T
            slope, intercept = np.linalg.lstsq(A, matched_u, rcond=None)[0]
            if abs(slope) < 1e-15:
                continue
            refit_px = (matched_u - intercept) / slope
            rms = float(np.sqrt(np.mean((refit_px - matched_px) ** 2)))
            if rms > 1.5:
                continue

            cand = (n_match, -rms, float(slope), float(intercept))
            if best is None or cand[:2] > best[:2]:
                best = cand

    if best is None:
        return None
    n_match, neg_rms, slope, intercept = best
    return slope, intercept, n_match, -neg_rms


def _calibrate_single_axis(
    axis_spec: AxisSpec,
    p_start: float,
    p_end: float,
    peaks: list[float],
    descending_px: bool,
) -> AxisCalibration:
    """
    Calibrate one axis (X: p_start=x_left, p_end=x_right, descending_px=False;
                        Y: p_start=y_bottom, p_end=y_top, descending_px=True).
    """
    mode = axis_spec.mode
    if axis_spec.limits is None:
        v_min, v_max = (0.0, 1.0)
    else:
        v_min, v_max = axis_spec.limits

    # Case 0: explicit pixel_ticks provided in meta.json
    if len(axis_spec.pixel_ticks) >= 2:
        pxs = np.array([pt[0] for pt in axis_spec.pixel_ticks], dtype=np.float64)
        vals = np.array([pt[1] for pt in axis_spec.pixel_ticks], dtype=np.float64)
        u_vals = np.log10(np.maximum(vals, 1e-300)) if mode == "log10" else vals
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
        return cal

    # Case 1: height_ratio mode ALWAYS maps directly against the plot box edges
    denom = p_end - p_start
    if abs(denom) < 1e-6:
        denom = -1.0 if descending_px else 1.0

    if mode == "height_ratio":
        slope = (v_max - v_min) / denom
        intercept = v_min - slope * p_start
        return AxisCalibration(
            mode="height_ratio",
            slope=float(slope),
            intercept=float(intercept),
            box_min=float(v_min),
            box_max=float(v_max),
            method="box_height_ratio",
        )

    # Case 2: if explicit_limits is False (meta.json only gave ticks), try tick-mark detection first!
    # This accurately captures matplotlib's default 5% axis padding and categorical bar inset margins.
    min_ticks_for_fit = 2 if axis_spec.is_categorical else 3
    if not axis_spec.explicit_limits and len(axis_spec.ticks) >= min_ticks_for_fit:
        p_low = min(p_start, p_end)
        p_high = max(p_start, p_end)
        fit = _fit_ticks_to_peaks(
            axis_spec.ticks,
            peaks,
            p_low=p_low,
            p_high=p_high,
            mode=mode,
            descending_px=descending_px,
            is_categorical=axis_spec.is_categorical,
        )
        if fit is not None:
            slope, intercept, n_match, rms = fit
            cal = AxisCalibration(
                mode=mode,
                slope=slope,
                intercept=intercept,
                box_min=0.0,
                box_max=1.0,
                method="spine_tick_regression",
                matched_ticks=n_match,
                tick_residual_px=rms,
            )
            cal.box_min = float(cal.px_to_val(p_start))
            cal.box_max = float(cal.px_to_val(p_end))
            return cal

    # Case 3: explicit limits (or fallback when tick detection isn't conclusive) -> map directly to plot box edges
    if axis_spec.is_categorical and not axis_spec.explicit_limits and len(axis_spec.ticks) >= 2:
        # Standard categorical bar-chart padding: half-category margin on both sides
        v_min = float(axis_spec.ticks[0]) - 0.5
        v_max = float(axis_spec.ticks[-1]) + 0.5

    if mode == "log10":
        u_min = math.log10(max(v_min, 1e-300))
        u_max = math.log10(max(v_max, 1e-300))
    else:
        u_min = float(v_min)
        u_max = float(v_max)

    slope = (u_max - u_min) / denom
    intercept = u_min - slope * p_start
    return AxisCalibration(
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
    )


def calibrate_plot(
    rgb: np.ndarray,
    meta: PlotMeta,
    plot_box_override: tuple[float, float, float, float] | None = None,
) -> CalibrationResult:
    """Run full plot-box detection, legend masking, and X/Y axis calibration."""
    hint = plot_box_override if plot_box_override is not None else meta.plot_box_hint
    plot_box = detect_plot_box(rgb, hint=hint)
    bg_rgb = _estimate_background_rgb(rgb)

    gray = _rgb_to_gray(rgb)
    bg_lum = float(np.percentile(gray, 95))
    darkness = np.maximum(0.0, bg_lum - gray)
    chroma = rgb.astype(np.float32).max(axis=2) - rgb.astype(np.float32).min(axis=2)

    x_peaks = _detect_spine_ticks(darkness, chroma, plot_box, axis="x")
    y_peaks = _detect_spine_ticks(darkness, chroma, plot_box, axis="y")

    x_cal = _calibrate_single_axis(
        meta.x_axis,
        p_start=plot_box.x_left,
        p_end=plot_box.x_right,
        peaks=x_peaks,
        descending_px=False,
    )
    y_cal = _calibrate_single_axis(
        meta.y_axis,
        p_start=plot_box.y_bottom,
        p_end=plot_box.y_top,
        peaks=y_peaks,
        descending_px=True,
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
    )

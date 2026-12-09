#!/usr/bin/env python3
"""
Pure-Python editable native SVG renderer, XML compliance validator, and visual overlay verifier.

Guarantees:
  - 100% real editable SVG <text> elements (never converted to glyph <path> outlines)
  - 100% real SVG vector data primitives (<path> for line series, <rect> for vertical bar series)
  - Zero <image> elements (strictly no embedded raster bitmap)
  - Full CJK + Latin font-family fallback stack
  - Accurate correspondence with original axes, ticks, scale (linear / log10 / height_ratio),
    axis titles, series colors, and legend
"""

from __future__ import annotations

import math
from pathlib import Path
import re
from typing import Any
from xml.sax.saxutils import escape
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw

from calibration import AxisCalibration, CalibrationResult
from extractor import ExtractedSeries
from meta_parser import AxisSpec, PlotMeta, rgb_to_hex


FONT_STACK = (
    "Noto Sans CJK SC, PingFang SC, Microsoft YaHei, SimHei, "
    "DejaVu Sans, Helvetica, Arial, sans-serif"
)


def _fmt_num(val: float) -> str:
    if abs(val) < 1e-12:
        return "0"
    if abs(val) >= 1e5 or (0 < abs(val) < 1e-3):
        exp = int(math.floor(math.log10(abs(val))))
        mant = val / (10.0 ** exp)
        if abs(mant - 1.0) < 1e-6:
            return f"1e{exp}"
        return f"{mant:.3g}e{exp}"
    return f"{val:.6g}"


def _resolve_ticks(axis_spec: AxisSpec, cal: AxisCalibration) -> list[tuple[float, str]]:
    """Determine (value, label) pairs for SVG tick rendering."""
    if axis_spec.ticks:
        pairs = []
        lo, hi = min(cal.box_min, cal.box_max), max(cal.box_min, cal.box_max)
        for idx, tv in enumerate(axis_spec.ticks):
            if cal.mode == "log10" and tv <= 0:
                continue
            # Include ticks within box bounds (small tolerance)
            if cal.mode == "log10":
                if math.log10(tv) < math.log10(max(lo, 1e-300)) - 0.05 or math.log10(tv) > math.log10(max(hi, 1e-300)) + 0.05:
                    continue
            else:
                span = max(1e-12, hi - lo)
                if tv < lo - 0.02 * span or tv > hi + 0.02 * span:
                    continue
            lbl = axis_spec.tick_labels[idx] if idx < len(axis_spec.tick_labels) else _fmt_num(tv)
            pairs.append((tv, lbl))
        if pairs:
            return pairs

    # Generate sensible automatic ticks if none provided in meta.json
    lo, hi = min(cal.box_min, cal.box_max), max(cal.box_min, cal.box_max)
    if cal.mode == "log10":
        e_lo = int(math.ceil(math.log10(max(lo, 1e-300)) - 1e-6))
        e_hi = int(math.floor(math.log10(max(hi, 1e-300)) + 1e-6))
        if e_hi >= e_lo:
            exps = range(e_hi, e_lo - 1, -1) if cal.box_min > cal.box_max else range(e_lo, e_hi + 1)
            return [(10.0 ** e, f"1e{e}" if abs(e) >= 3 else _fmt_num(10.0 ** e)) for e in exps]
        return [(cal.box_min, _fmt_num(cal.box_min)), (cal.box_max, _fmt_num(cal.box_max))]

    # Linear or height_ratio: 5 evenly spaced ticks (preserving direction)
    vals = np.linspace(cal.box_min, cal.box_max, 5)
    return [(float(v), _fmt_num(float(v))) for v in vals]


def _choose_legend_position(
    cal: CalibrationResult,
    series_list: list[ExtractedSeries],
    plot_x: float,
    plot_y: float,
    plot_w: float,
    plot_h: float,
    leg_w: float,
    leg_h: float,
) -> tuple[float, float]:
    """
    Place legend inside the plot frame, preferring the original detected legend location
    if available, otherwise picking the least crowded corner.
    """
    pad = 12.0
    pb = cal.plot_box

    if cal.legend_boxes:
        bx0, by0, bx1, by1 = cal.legend_boxes[0]
        cx_frac = (0.5 * (bx0 + bx1) - pb.x_left) / pb.width
        cy_frac = (0.5 * (by0 + by1) - pb.y_top) / pb.height
        lx = plot_x + cx_frac * plot_w - 0.5 * leg_w
        ly = plot_y + cy_frac * plot_h - 0.5 * leg_h
        lx = max(plot_x + pad, min(plot_x + plot_w - leg_w - pad, lx))
        ly = max(plot_y + pad, min(plot_y + plot_h - leg_h - pad, ly))
        return lx, ly

    # Evaluate 4 corners by counting extracted points overlapping each candidate rect
    candidates = [
        (plot_x + plot_w - leg_w - pad, plot_y + pad),  # upper right
        (plot_x + pad, plot_y + pad),  # upper left
        (plot_x + plot_w - leg_w - pad, plot_y + plot_h - leg_h - pad),  # lower right
        (plot_x + pad, plot_y + plot_h - leg_h - pad),  # lower left
    ]

    # Map all extracted points into SVG plot coordinates
    svg_pts: list[tuple[float, float]] = []
    for s in series_list:
        for px, py in zip(s.px, s.py):
            sx = plot_x + ((px - pb.x_left) / pb.width) * plot_w
            sy = plot_y + ((py - pb.y_top) / pb.height) * plot_h
            svg_pts.append((sx, sy))

    def overlap_count(cx: float, cy: float) -> int:
        cnt = 0
        for sx, sy in svg_pts:
            if cx - 4 <= sx <= cx + leg_w + 4 and cy - 4 <= sy <= cy + leg_h + 4:
                cnt += 1
        return cnt

    return min(candidates, key=lambda c: overlap_count(c[0], c[1]))


def _esc_attr(text: str) -> str:
    """Escape XML attribute value including double and single quotes."""
    return escape(text, {'"': "&quot;", "'": "&apos;"})


def _dash_attr_for_linestyle(linestyle: str) -> str:
    ls = linestyle.lower()
    if "dashdot" in ls or "-." in ls:
        return ' stroke-dasharray="8,3,2,3"'
    if "dash" in ls or "--" in ls:
        return ' stroke-dasharray="8,5"'
    if "dot" in ls or ":" in ls:
        return ' stroke-dasharray="2,4"'
    return ""


def _axis_label_with_unit(axis_spec: AxisSpec) -> str:
    lbl = axis_spec.name.strip()
    unit = axis_spec.unit.strip()
    if not lbl:
        return f"({unit})" if unit else ""
    if unit and unit not in lbl:
        return f"{lbl} ({unit})"
    return lbl


def _safe_id(text: str, idx: int) -> str:
    clean = "".join(ch if (ch.isalnum() or ch in "-_") else "-" for ch in text).strip("-")
    return f"series-{idx + 1}-{clean[:32]}" if clean else f"series-{idx + 1}"


def render_editable_svg(
    meta: PlotMeta,
    cal: CalibrationResult,
    series_list: list[ExtractedSeries],
    out_svg_path: str | Path,
    img_shape: tuple[int, int] | None = None,
) -> Path:
    """
    Generate a clean, publication-quality, fully editable native SVG figure.
    """
    # Choose crisp SVG canvas size preserving original plot aspect ratio
    if img_shape is not None and img_shape[0] > 0 and img_shape[1] > 0:
        aspect = float(img_shape[1]) / float(img_shape[0])
        aspect = max(0.5, min(2.2, aspect))
    else:
        aspect = 1.5

    svg_w = 840.0
    svg_h = round(svg_w / aspect, 1)

    margin_l = 88.0
    margin_r = 36.0
    margin_t = 52.0 if meta.title else 28.0
    margin_b = 68.0
    plot_x = margin_l
    plot_y = margin_t
    plot_w = svg_w - margin_l - margin_r
    plot_h = svg_h - margin_t - margin_b

    pb = cal.plot_box

    def map_x_val(x_val: float) -> float:
        px = float(cal.x_cal.val_to_px(x_val))
        return plot_x + ((px - pb.x_left) / pb.width) * plot_w

    def map_y_val(y_val: float) -> float:
        py = float(cal.y_cal.val_to_px(y_val))
        return plot_y + ((py - pb.y_top) / pb.height) * plot_h

    x_ticks = _resolve_ticks(meta.x_axis, cal.x_cal)
    y_ticks = _resolve_ticks(meta.y_axis, cal.y_cal)

    lines: list[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" '
            f'width="{svg_w:.1f}" height="{svg_h:.1f}" '
            f'viewBox="0 0 {svg_w:.1f} {svg_h:.1f}">'
        ),
        "  <defs>",
        '    <clipPath id="plot-clip">',
        f'      <rect x="{plot_x:.2f}" y="{plot_y:.2f}" width="{plot_w:.2f}" height="{plot_h:.2f}"/>',
        "    </clipPath>",
        "  </defs>",
        f'  <rect id="background" x="0" y="0" width="{svg_w:.1f}" height="{svg_h:.1f}" fill="#ffffff"/>',
    ]

    # Gridlines group
    lines.append('  <g id="grid" stroke="#e2e6ea" stroke-width="0.9" stroke-dasharray="4,3">')
    for xv, _ in x_ticks:
        sx = map_x_val(xv)
        if plot_x + 1.0 < sx < plot_x + plot_w - 1.0:
            lines.append(
                f'    <line x1="{sx:.2f}" y1="{plot_y:.2f}" x2="{sx:.2f}" y2="{plot_y + plot_h:.2f}"/>'
            )
    for yv, _ in y_ticks:
        sy = map_y_val(yv)
        if plot_y + 1.0 < sy < plot_y + plot_h - 1.0:
            lines.append(
                f'    <line x1="{plot_x:.2f}" y1="{sy:.2f}" x2="{plot_x + plot_w:.2f}" y2="{sy:.2f}"/>'
            )
    lines.append("  </g>")

    # Zero baseline for bar charts spanning positive & negative values
    has_neg_bars = any(
        s.spec.chart_type == "bar" and any(v < 0 for v in s.y) for s in series_list
    )
    if (
        has_neg_bars
        and cal.y_cal.mode == "linear"
        and min(cal.y_cal.box_min, cal.y_cal.box_max) < 0 < max(cal.y_cal.box_min, cal.y_cal.box_max)
    ):
        y0_svg = map_y_val(0.0)
        lines.append(
            f'  <line id="zero-baseline" x1="{plot_x:.2f}" y1="{y0_svg:.2f}" '
            f'x2="{plot_x + plot_w:.2f}" y2="{y0_svg:.2f}" stroke="#444444" stroke-width="1.1"/>'
        )

    # Data series group (strictly vector <path> and <rect> primitives)
    lines.append('  <g id="data-series" clip-path="url(#plot-clip)">')
    for idx, s in enumerate(series_list):
        gid = _safe_id(s.spec.name, idx)
        # Use meta hex if explicitly provided, or refined observed hex if generic named color was used
        color_hex = rgb_to_hex(s.refined_rgb) if s.spec.is_named_color else s.spec.color_hex
        name_attr = _esc_attr(s.spec.name)
        lines.append(
            f'    <g id="{gid}" data-series="{name_attr}" data-type="{s.spec.chart_type}">'
        )
        if s.spec.chart_type == "bar":
            y_base_svg = map_y_val(s.baseline_y_val)
            y_base_svg = max(plot_y, min(plot_y + plot_h, y_base_svg))
            scale_x = plot_w / pb.width
            for i, (xv, yv) in enumerate(zip(s.x, s.y)):
                if not (math.isfinite(xv) and math.isfinite(yv)):
                    continue
                cx = map_x_val(xv)
                cy = map_y_val(yv)
                bw_px = s.bar_widths_px[i] if i < len(s.bar_widths_px) else 20.0
                min_w = 1.6 if bw_px <= 4.0 else 3.0
                bw_svg = max(min_w, bw_px * scale_x)
                rx = cx - 0.5 * bw_svg
                ry = min(cy, y_base_svg)
                rh = max(0.5, abs(y_base_svg - cy))
                lines.append(
                    f'      <rect x="{rx:.2f}" y="{ry:.2f}" width="{bw_svg:.2f}" '
                    f'height="{rh:.2f}" fill="{color_hex}" stroke="none"/>'
                )
        else:
            coords = []
            for xv, yv in zip(s.x, s.y):
                if not (math.isfinite(xv) and math.isfinite(yv)):
                    continue
                sx = map_x_val(xv)
                sy = map_y_val(yv)
                if math.isfinite(sx) and math.isfinite(sy):
                    coords.append((sx, sy))
            if coords:
                d_parts = [f"M {coords[0][0]:.2f},{coords[0][1]:.2f}"]
                if len(coords) == 1:
                    d_parts.append(f"L {coords[0][0] + 0.1:.2f},{coords[0][1]:.2f}")
                else:
                    d_parts.extend(f"L {cx:.2f},{cy:.2f}" for cx, cy in coords[1:])
                d_str = " ".join(d_parts)
                dash_attr = _dash_attr_for_linestyle(s.spec.linestyle)
                lines.append(
                    f'      <path d="{d_str}" fill="none" stroke="{color_hex}" '
                    f'stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"{dash_attr}/>'
                )
        lines.append("    </g>")
    lines.append("  </g>")

    # Axes spines group
    lines.append('  <g id="axes" stroke="#1f2328" stroke-width="1.4" fill="none">')
    if pb.has_top_spine and pb.has_right_spine:
        lines.append(
            f'    <rect x="{plot_x:.2f}" y="{plot_y:.2f}" width="{plot_w:.2f}" height="{plot_h:.2f}"/>'
        )
    else:
        # Open L-frame axes
        lines.append(
            f'    <line x1="{plot_x:.2f}" y1="{plot_y:.2f}" x2="{plot_x:.2f}" y2="{plot_y + plot_h:.2f}"/>'
        )
        lines.append(
            f'    <line x1="{plot_x:.2f}" y1="{plot_y + plot_h:.2f}" x2="{plot_x + plot_w:.2f}" y2="{plot_y + plot_h:.2f}"/>'
        )
        if pb.has_top_spine:
            lines.append(
                f'    <line x1="{plot_x:.2f}" y1="{plot_y:.2f}" x2="{plot_x + plot_w:.2f}" y2="{plot_y:.2f}"/>'
            )
        if pb.has_right_spine:
            lines.append(
                f'    <line x1="{plot_x + plot_w:.2f}" y1="{plot_y:.2f}" x2="{plot_x + plot_w:.2f}" y2="{plot_y + plot_h:.2f}"/>'
            )
    lines.append("  </g>")

    # Ticks & editable tick labels
    lines.append(f'  <g id="ticks" font-family="{FONT_STACK}" font-size="12" fill="#24292f">')
    for xv, lbl in x_ticks:
        sx = map_x_val(xv)
        if plot_x - 2.0 <= sx <= plot_x + plot_w + 2.0:
            lines.append(
                f'    <line x1="{sx:.2f}" y1="{plot_y + plot_h:.2f}" '
                f'x2="{sx:.2f}" y2="{plot_y + plot_h + 6.0:.2f}" stroke="#1f2328" stroke-width="1.2"/>'
            )
            lines.append(
                f'    <text x="{sx:.2f}" y="{plot_y + plot_h + 21.0:.2f}" '
                f'text-anchor="middle">{escape(lbl)}</text>'
            )

    # Render Y ticks: if height_ratio had no ticks declared in meta.json, emit subtle tick marks
    # without inventing conflicting scale numbers (while keeping the editable Y-axis label).
    y_unticked_ratio = (meta.y_axis.mode == "height_ratio") and (not meta.y_axis.ticks)
    for yv, lbl in y_ticks:
        sy = map_y_val(yv)
        if plot_y - 2.0 <= sy <= plot_y + plot_h + 2.0:
            if y_unticked_ratio:
                lines.append(
                    f'    <line x1="{plot_x - 4.0:.2f}" y1="{sy:.2f}" '
                    f'x2="{plot_x:.2f}" y2="{sy:.2f}" stroke="#8c959f" stroke-width="0.9"/>'
                )
            else:
                lines.append(
                    f'    <line x1="{plot_x - 6.0:.2f}" y1="{sy:.2f}" '
                    f'x2="{plot_x:.2f}" y2="{sy:.2f}" stroke="#1f2328" stroke-width="1.2"/>'
                )
                lines.append(
                    f'    <text x="{plot_x - 10.0:.2f}" y="{sy + 4.0:.2f}" '
                    f'text-anchor="end">{escape(lbl)}</text>'
                )
    lines.append("  </g>")

    # Axis labels & chart title (all real editable <text> elements)
    lines.append(f'  <g id="labels" font-family="{FONT_STACK}" fill="#1f2328">')
    if meta.title:
        lines.append(
            f'    <text id="chart-title" x="{plot_x + 0.5 * plot_w:.2f}" y="{margin_t - 18.0:.2f}" '
            f'text-anchor="middle" font-size="16" font-weight="600">{escape(meta.title)}</text>'
        )
    x_label_full = _axis_label_with_unit(meta.x_axis)
    y_label_full = _axis_label_with_unit(meta.y_axis)
    if x_label_full:
        lines.append(
            f'    <text id="x-axis-label" x="{plot_x + 0.5 * plot_w:.2f}" y="{svg_h - 16.0:.2f}" '
            f'text-anchor="middle" font-size="14" font-weight="500">{escape(x_label_full)}</text>'
        )
    if y_label_full:
        yx = 24.0
        yy = plot_y + 0.5 * plot_h
        lines.append(
            f'    <text id="y-axis-label" x="{yx:.2f}" y="{yy:.2f}" '
            f'text-anchor="middle" font-size="14" font-weight="500" '
            f'transform="rotate(-90 {yx:.2f} {yy:.2f})">{escape(y_label_full)}</text>'
        )
    lines.append("  </g>")

    # Editable Legend
    if series_list:
        def _est_text_px(txt: str) -> float:
            return sum(13.0 if ord(ch) > 127 else 7.6 for ch in txt)

        est_text_w = max(65.0, min(plot_w * 0.55, max(_est_text_px(s.spec.name) for s in series_list) + 12.0))
        leg_w = 46.0 + est_text_w
        row_h = 22.0
        leg_h = 14.0 + row_h * len(series_list)
        lx, ly = _choose_legend_position(
            cal, series_list, plot_x, plot_y, plot_w, plot_h, leg_w, leg_h
        )
        lines.append(f'  <g id="legend" font-family="{FONT_STACK}" font-size="12.5" fill="#24292f">')
        lines.append(
            f'    <rect x="{lx:.2f}" y="{ly:.2f}" width="{leg_w:.2f}" height="{leg_h:.2f}" '
            f'rx="4" ry="4" fill="#ffffff" fill-opacity="0.92" stroke="#d0d7de" stroke-width="1.0"/>'
        )
        for idx, s in enumerate(series_list):
            color_hex = rgb_to_hex(s.refined_rgb) if s.spec.is_named_color else s.spec.color_hex
            ry_mid = ly + 17.0 + idx * row_h
            if s.spec.chart_type == "bar":
                lines.append(
                    f'    <rect x="{lx + 10.0:.2f}" y="{ry_mid - 6.0:.2f}" width="18.0" height="11.0" '
                    f'fill="{color_hex}"/>'
                )
            else:
                dash_attr = _dash_attr_for_linestyle(s.spec.linestyle)
                lines.append(
                    f'    <line x1="{lx + 10.0:.2f}" y1="{ry_mid:.2f}" x2="{lx + 30.0:.2f}" '
                    f'y2="{ry_mid:.2f}" stroke="{color_hex}" stroke-width="2.6" stroke-linecap="round"{dash_attr}/>'
                )
            lines.append(
                f'    <text x="{lx + 38.0:.2f}" y="{ry_mid + 4.5:.2f}">{escape(s.spec.name)}</text>'
            )
        lines.append("  </g>")

    lines.append("</svg>")

    out_path = Path(out_svg_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def validate_svg(
    svg_path: str | Path,
    expected_series: list[str] | None = None,
) -> dict[str, Any]:
    """
    Parse generated SVG XML and verify strict compliance:
      - Valid XML
      - Zero <image> elements (no embedded raster)
      - Editable <text> elements present
      - Real vector primitives (<path> / <rect>) inside data-series group
      - Per-series primitive presence (every expected non-empty series has >= 1 vector primitive)
      - No NaN / Inf coordinates
    """
    text = Path(svg_path).read_text(encoding="utf-8")
    root = ET.fromstring(text)

    def strip_ns(tag: str) -> str:
        return tag.split("}", 1)[-1] if "}" in tag else tag

    geom_attrs = {
        "x", "y", "x1", "y1", "x2", "y2", "width", "height",
        "d", "viewBox", "cx", "cy", "r", "rx", "ry", "points",
    }
    nan_inf_re = re.compile(r"(?<![a-zA-Z0-9_])(?:nan|inf)(?![a-zA-Z0-9_])", re.IGNORECASE)
    has_nan_inf = False

    image_count = 0
    text_count = 0
    data_path_count = 0
    data_rect_count = 0
    series_primitives: dict[str, int] = {}

    for elem in root.iter():
        t = strip_ns(elem.tag)
        if t == "image":
            image_count += 1
        elif t == "text":
            if (elem.text or "").strip():
                text_count += 1
        for k, v in elem.attrib.items():
            if k in geom_attrs and nan_inf_re.search(v):
                has_nan_inf = True

    # Count vector primitives overall and per-series inside id="data-series"
    for elem in root.iter():
        if elem.attrib.get("id") == "data-series":
            for child in elem:
                if strip_ns(child.tag) == "g" and "data-series" in child.attrib:
                    s_name = child.attrib["data-series"]
                    s_cnt = 0
                    for prim in child.iter():
                        pt = strip_ns(prim.tag)
                        if pt == "path" and prim.attrib.get("d"):
                            data_path_count += 1
                            s_cnt += 1
                        elif pt == "rect":
                            data_rect_count += 1
                            s_cnt += 1
                    series_primitives[s_name] = s_cnt
            break

    missing_series: list[str] = []
    if expected_series is not None:
        for s_name in expected_series:
            if series_primitives.get(s_name, 0) < 1:
                missing_series.append(s_name)

    data_prim_count = data_path_count + data_rect_count
    valid = (
        (image_count == 0)
        and (text_count > 0)
        and (data_prim_count > 0)
        and (not has_nan_inf)
        and (len(missing_series) == 0)
    )

    return {
        "valid_xml": True,
        "compliant": valid,
        "image_count": image_count,
        "text_count": text_count,
        "data_path_count": data_path_count,
        "data_rect_count": data_rect_count,
        "data_primitive_count": data_prim_count,
        "series_primitives": series_primitives,
        "missing_series": missing_series,
        "has_nan_inf": has_nan_inf,
    }


def render_verify_overlay(
    rgb: np.ndarray,
    cal: CalibrationResult,
    series_list: list[ExtractedSeries],
    out_png_path: str | Path,
) -> Path:
    """
    Render a visual diagnostic overlay onto the original image showing:
      - Detected plot box (cyan rectangle)
      - Detected/masked legend boxes (amber rectangle)
      - Re-projected extracted curves (bright magenta/lime outline) & bars (outlined boxes)
    Pure PIL implementation (zero OpenCV dependency).
    """
    im = Image.fromarray(np.ascontiguousarray(rgb, dtype=np.uint8), mode="RGB")
    draw = ImageDraw.Draw(im)
    pb = cal.plot_box

    # Draw plot box in cyan (RGB)
    draw.rectangle(
        [
            int(round(pb.x_left)),
            int(round(pb.y_top)),
            int(round(pb.x_right)),
            int(round(pb.y_bottom)),
        ],
        outline=(0, 220, 255),
        width=2,
    )

    # Draw masked legend boxes in amber/orange (RGB)
    for bx0, by0, bx1, by1 in cal.legend_boxes:
        draw.rectangle([int(bx0), int(by0), int(bx1), int(by1)], outline=(255, 180, 0), width=2)

    # Overlay extracted series (RGB colors)
    overlay_colors = [
        (255, 0, 255),  # magenta
        (0, 220, 0),    # bright green
        (0, 140, 255),  # deep sky blue
        (255, 255, 0),  # yellow
        (255, 0, 180),  # pink
    ]
    for idx, s in enumerate(series_list):
        col = overlay_colors[idx % len(overlay_colors)]
        if s.spec.chart_type == "bar":
            yb = int(round(s.baseline_y_px))
            for i, (cx, cy) in enumerate(zip(s.px, s.py)):
                bw = s.bar_widths_px[i] if i < len(s.bar_widths_px) else 12.0
                x0 = int(round(cx - 0.5 * bw))
                x1 = int(round(cx + 0.5 * bw))
                y0 = int(round(min(cy, yb)))
                y1 = int(round(max(cy, yb)))
                draw.rectangle([x0, y0, x1, y1], outline=col, width=2)
                icx, icy = int(round(cx)), int(round(cy))
                draw.ellipse([icx - 4, icy - 4, icx + 4, icy + 4], fill=(0, 0, 0))
                draw.ellipse([icx - 2, icy - 2, icx + 2, icy + 2], fill=col)
        else:
            pts = [(int(round(x)), int(round(y))) for x, y in zip(s.px, s.py)]
            if len(pts) >= 2:
                draw.line(pts, fill=(0, 0, 0), width=3)
                draw.line(pts, fill=col, width=1)

    out_p = Path(out_png_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_p, format="PNG")
    return out_p

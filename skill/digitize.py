#!/usr/bin/env python3
"""
S05 Curve Image Digitization & Editable Vector Redrawing CLI.

Usage:
    digitize.py <image> <meta.json> <output_dir> [options]

Outputs written to <output_dir>:
    - data.csv     (fixed header: series,x,y)
    - figure.svg   (editable SVG with real <text> and vector <path>/<rect>, zero <image>)
    - result.json  (structured calibration, series metrics, and validation summary)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
from PIL import Image

# Ensure sibling modules in skill/ are importable regardless of current working directory
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from calibration import CalibrationResult, calibrate_plot
from extractor import ExtractedSeries, extract_all_series
from meta_parser import PlotMeta, load_meta, rgb_to_hex
from svg_renderer import render_editable_svg, render_verify_overlay, validate_svg


def load_image_rgb(image_path: str | Path) -> np.ndarray:
    """Load PNG/JPG/RGBA image safely on any OS/Unicode path, compositing alpha onto white."""
    with Image.open(image_path) as im:
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            composited = Image.alpha_composite(white_bg, rgba).convert("RGB")
            return np.asarray(composited, dtype=np.uint8)
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def _parse_plot_box_arg(val: str | None) -> tuple[float, float, float, float] | None:
    if not val:
        return None
    parts = [float(p.strip()) for p in val.split(",")]
    if len(parts) != 4:
        raise ValueError("--plot-box must have 4 comma-separated floats: x_left,x_right,y_top,y_bottom")
    return (parts[0], parts[1], parts[2], parts[3])


def _series_quality_score(s: ExtractedSeries) -> float:
    if not s.x:
        return -1.0
    pts_bonus = min(1.0, len(s.x) / (3.0 if s.spec.chart_type == "bar" else 20.0))
    rmse_penalty = min(1.0, s.pixel_rmse / 10.0)
    cov_term = 0.5 * s.span_coverage + 0.5 * s.density_coverage
    return 0.45 * cov_term + 0.35 * s.precision + 0.20 * pts_bonus - 0.30 * rmse_penalty


def _legend_overlaps_missing_x(s: ExtractedSeries, cal: CalibrationResult) -> bool:
    """Check whether any detected legend box overlaps an x-region missing from extracted series `s`."""
    if not cal.legend_boxes:
        return False
    if not s.px:
        return True
    pb = cal.plot_box
    s_min_x = min(s.px)
    s_max_x = max(s.px)
    xs_sorted = sorted(s.px)
    for bx0, _, bx1, _ in cal.legend_boxes:
        # Legend overlaps left/right missing edge
        if bx0 < s_min_x - 4.0 or bx1 > s_max_x + 4.0:
            return True
        # Or legend sits over a large internal gap in extracted x
        for i in range(len(xs_sorted) - 1):
            if xs_sorted[i + 1] - xs_sorted[i] > max(20.0, 0.08 * pb.width):
                if bx1 >= xs_sorted[i] and bx0 <= xs_sorted[i + 1]:
                    return True
    return False


def _write_data_csv(series_list: list[ExtractedSeries], csv_path: Path) -> int:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    row_count = 0
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["series", "x", "y"])
        for s in series_list:
            for xv, yv in zip(s.x, s.y):
                if math.isfinite(xv) and math.isfinite(yv):
                    writer.writerow([s.spec.name, f"{xv:.8g}", f"{yv:.8g}"])
                    row_count += 1
    return row_count


def _detect_case_id(
    meta_path: Path,
    explicit_case_id: str | None = None,
    raw_meta: dict[str, Any] | None = None,
) -> str | None:
    """Resolve case_id from CLI flag, nearby case.json (parent, parent.parent, /input/case.json), or meta.json."""
    if explicit_case_id and explicit_case_id.strip():
        return explicit_case_id.strip()
    candidates = [
        meta_path.parent / "case.json",
        meta_path.parent.parent / "case.json",
        Path("/input/case.json"),
    ]
    for cand in candidates:
        if cand.is_file():
            try:
                case_data = json.loads(cand.read_text(encoding="utf-8-sig"))
                if isinstance(case_data, dict):
                    for key in ("case_id", "id", "task_id"):
                        val = case_data.get(key)
                        if isinstance(val, str) and val.strip():
                            return val.strip()
            except Exception:
                pass
    if isinstance(raw_meta, dict):
        for key in ("case_id", "task_id"):
            val = raw_meta.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return None


def build_ascii_diagnostics(
    meta: PlotMeta,
    cal: CalibrationResult,
    series_list: list[ExtractedSeries],
    warnings: list[str],
    grid_w: int = 60,
    grid_h: int = 22,
) -> str:
    """
    Build a compact text-terminal diagnostic report (including a 60x22 ASCII plot preview)
    so text-only agents can inspect plot-box, legend masks, ticks, and extracted curves/bars.
    """
    pb = cal.plot_box
    lines: list[str] = [
        "=== S05 DIGITIZE DIAGNOSTICS ===",
        f"PlotMeta: chart_type={meta.chart_type} | title={meta.title!r}",
        (
            f"  X-axis: mode={meta.x_axis.mode} limits={meta.x_axis.limits} "
            f"explicit={meta.x_axis.explicit_limits} cat={meta.x_axis.is_categorical} "
            f"ticks={meta.x_axis.ticks[:10]}"
        ),
        (
            f"  Y-axis: mode={meta.y_axis.mode} limits={meta.y_axis.limits} "
            f"explicit={meta.y_axis.explicit_limits} cat={meta.y_axis.is_categorical} "
            f"ticks={meta.y_axis.ticks[:10]}"
        ),
        f"  Unparsed meta keys: {meta.unparsed_keys if meta.unparsed_keys else '[]'}",
        (
            f"PlotBox: method={pb.method} | xl={pb.x_left:.1f} xr={pb.x_right:.1f} "
            f"yt={pb.y_top:.1f} yb={pb.y_bottom:.1f} ({pb.width:.1f}x{pb.height:.1f}) "
            f"bg_rgb={cal.bg_rgb}"
        ),
        (
            f"X-Cal: method={cal.x_cal.method} side={cal.x_cal.tick_side or '-'} "
            f"matched={cal.x_cal.matched_ticks} rms={cal.x_cal.tick_residual_px:.2f}px "
            f"box=[{cal.x_cal.box_min:.4g}, {cal.x_cal.box_max:.4g}]"
        ),
        (
            f"  X detected peaks ({len(cal.x_peaks)}): "
            f"{[round(p, 1) for p in cal.x_peaks[:12]]}"
        ),
        (
            f"  X fitted ticks  : "
            f"{[round(float(cal.x_cal.val_to_px(t)), 1) for t in meta.x_axis.ticks[:12]]}"
        ),
        (
            f"Y-Cal: method={cal.y_cal.method} side={cal.y_cal.tick_side or '-'} "
            f"matched={cal.y_cal.matched_ticks} rms={cal.y_cal.tick_residual_px:.2f}px "
            f"box=[{cal.y_cal.box_min:.4g}, {cal.y_cal.box_max:.4g}]"
        ),
        (
            f"  Y detected peaks ({len(cal.y_peaks)}): "
            f"{[round(p, 1) for p in cal.y_peaks[:12]]}"
        ),
        (
            f"  Y fitted ticks  : "
            f"{[round(float(cal.y_cal.val_to_px(t)), 1) for t in meta.y_axis.ticks[:12] if (cal.y_cal.mode != 'log10' or t > 0)]}"
        ),
        f"Legend boxes masked ({len(cal.legend_boxes)}): {cal.legend_boxes}",
    ]

    for idx, s in enumerate(series_list):
        sym = str((idx + 1) % 10)
        lines.append(
            f"  [{sym}] {s.spec.name!r} ({s.spec.chart_type}, meta={s.spec.color_hex}, obs={rgb_to_hex(s.refined_rgb)}): "
            f"n={len(s.x)} rmse={s.pixel_rmse:.2f}px span={s.span_coverage:.2f} "
            f"dens={s.density_coverage:.2f} prec={s.precision:.2f}"
        )

    # Render 60x22 ASCII plot preview
    canvas = [[" " for _ in range(grid_w)] for _ in range(grid_h)]

    # Mark legend boxes with 'L'
    for bx0, by0, bx1, by1 in cal.legend_boxes:
        c0 = max(0, min(grid_w - 1, int(round((bx0 - pb.x_left) / pb.width * (grid_w - 1)))))
        c1 = max(0, min(grid_w - 1, int(round((bx1 - pb.x_left) / pb.width * (grid_w - 1)))))
        r0 = max(0, min(grid_h - 1, int(round((by0 - pb.y_top) / pb.height * (grid_h - 1)))))
        r1 = max(0, min(grid_h - 1, int(round((by1 - pb.y_top) / pb.height * (grid_h - 1)))))
        for rr in range(r0, r1 + 1):
            for cc in range(c0, c1 + 1):
                canvas[rr][cc] = "L"

    # Plot extracted series points
    for idx, s in enumerate(series_list):
        sym = str((idx + 1) % 10)
        if s.spec.chart_type == "bar":
            r_base = max(0, min(grid_h - 1, int(round((s.baseline_y_px - pb.y_top) / pb.height * (grid_h - 1)))))
            for px, py in zip(s.px, s.py):
                cc = max(0, min(grid_w - 1, int(round((px - pb.x_left) / pb.width * (grid_w - 1)))))
                rr = max(0, min(grid_h - 1, int(round((py - pb.y_top) / pb.height * (grid_h - 1)))))
                for r_step in range(min(rr, r_base), max(rr, r_base) + 1):
                    cur = canvas[r_step][cc]
                    canvas[r_step][cc] = sym if cur in (" ", "L") else ("*" if cur != sym else sym)
        else:
            for px, py in zip(s.px, s.py):
                cc = max(0, min(grid_w - 1, int(round((px - pb.x_left) / pb.width * (grid_w - 1)))))
                rr = max(0, min(grid_h - 1, int(round((py - pb.y_top) / pb.height * (grid_h - 1)))))
                cur = canvas[rr][cc]
                canvas[rr][cc] = sym if cur in (" ", "L") else ("*" if cur != sym else sym)

    lines.append(f"ASCII Preview ({grid_w}x{grid_h}, L=legend, 1..9=series, *=overlap):")
    y_top_str = f"{cal.y_cal.box_max:.3g}"
    y_bot_str = f"{cal.y_cal.box_min:.3g}"
    lines.append(f"{y_top_str:>8s} +" + "-" * grid_w + "+")
    for r_i, row in enumerate(canvas):
        prefix = f"{y_bot_str:>8s}" if r_i == grid_h - 1 else " " * 8
        lines.append(f"{prefix} |" + "".join(row) + "|")
    lines.append(" " * 9 + "+" + "-" * grid_w + "+")
    x_lbl_line = f"{cal.x_cal.box_min:.4g}" + " " * max(1, grid_w - 16) + f"{cal.x_cal.box_max:.4g}"
    lines.append(" " * 10 + x_lbl_line)

    if warnings:
        lines.append("Warnings:")
        for w_msg in warnings:
            lines.append(f"  - {w_msg}")

    return "\n".join(lines) + "\n"


def run_pipeline(
    image_path: Path,
    meta_path: Path,
    output_dir: Path,
    base_delta_e: float = 28.0,
    plot_box_override: tuple[float, float, float, float] | None = None,
    disable_legend_mask: bool = False,
    debug_dir: Path | None = None,
    case_id: str | None = None,
    diagnose: bool = False,
) -> dict[str, Any]:
    rgb = load_image_rgb(image_path)
    meta = load_meta(meta_path)
    resolved_case_id = _detect_case_id(meta_path, explicit_case_id=case_id, raw_meta=meta.raw)
    cal = calibrate_plot(rgb, meta, plot_box_override=plot_box_override)
    if disable_legend_mask:
        cal.legend_boxes = []

    # Primary extraction pass
    best_series = extract_all_series(rgb, meta, cal, base_delta_e=base_delta_e)

    # Self-check & adaptive retries:
    # 1) Relax Delta-E when empty, low density_coverage (<0.65), or low span_coverage (<0.50)
    retries_used: list[str] = []
    needs_relax = lambda s: (len(s.x) == 0 or s.density_coverage < 0.65 or s.span_coverage < 0.50)
    if any(needs_relax(s) for s in best_series):
        for alt_de in (base_delta_e + 10.0, base_delta_e + 20.0):
            alt_series = extract_all_series(rgb, meta, cal, base_delta_e=alt_de)
            for idx in range(len(best_series)):
                cur = best_series[idx]
                cand = alt_series[idx]
                if needs_relax(cur) and _series_quality_score(cand) > _series_quality_score(cur) + 0.05:
                    best_series[idx] = cand
                    retries_used.append(f"{cand.spec.name}@dE={alt_de:.1f}")

    # 2) Tighten Delta-E to 18.0 when precision < 0.60 (e.g. color bleed from close series or grid)
    if any((len(s.x) > 0 and s.precision < 0.60) for s in best_series) and base_delta_e > 18.0:
        tight_series = extract_all_series(rgb, meta, cal, base_delta_e=18.0)
        for idx in range(len(best_series)):
            cur = best_series[idx]
            cand = tight_series[idx]
            if len(cur.x) > 0 and cur.precision < 0.60 and _series_quality_score(cand) > _series_quality_score(cur) + 0.05:
                best_series[idx] = cand
                retries_used.append(f"{cand.spec.name}@dE=18.0")

    # 3) Retry without legend mask if span_coverage < 0.80 (or empty) AND a legend box overlaps missing x-range
    if cal.legend_boxes and any(
        (len(s.x) == 0 or s.span_coverage < 0.80) and _legend_overlaps_missing_x(s, cal)
        for s in best_series
    ):
        saved_boxes = cal.legend_boxes
        cal.legend_boxes = []
        alt_series = extract_all_series(rgb, meta, cal, base_delta_e=base_delta_e + 6.0)
        cal.legend_boxes = saved_boxes
        for idx in range(len(best_series)):
            cur = best_series[idx]
            cand = alt_series[idx]
            if (len(cur.x) == 0 and len(cand.x) > 0) or (
                cur.span_coverage < 0.80
                and _legend_overlaps_missing_x(cur, cal)
                and _series_quality_score(cand) > _series_quality_score(cur) + 0.08
            ):
                best_series[idx] = cand
                retries_used.append(f"{cand.spec.name}@no_legend_mask")

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "data.csv"
    svg_path = output_dir / "figure.svg"
    res_path = output_dir / "result.json"

    total_rows = _write_data_csv(best_series, csv_path)
    render_editable_svg(meta, cal, best_series, svg_path, img_shape=(rgb.shape[0], rgb.shape[1]))
    svg_val = validate_svg(
        svg_path,
        expected_series=[s.spec.name for s in best_series if len(s.x) > 0],
    )

    warnings: list[str] = list(cal.warnings)
    if meta.unparsed_keys:
        warnings.append(f"Unparsed meta.json keys: {meta.unparsed_keys}")
    if not svg_val["compliant"]:
        warnings.append(f"SVG validation failed: {svg_val}")
    for i in range(len(best_series)):
        si = best_series[i]
        for j in range(i + 1, len(best_series)):
            sj = best_series[j]
            if (
                len(si.x) > 0
                and len(si.x) == len(sj.x)
                and np.allclose(si.x, sj.x, rtol=1e-5, atol=1e-7)
                and np.allclose(si.y, sj.y, rtol=1e-5, atol=1e-7)
            ):
                warnings.append(
                    f"Series '{si.spec.name}' and '{sj.spec.name}' have identical extracted coordinates; verify color/linestyle separation."
                )
    for s in best_series:
        warnings.extend(s.warnings)
        if len(s.x) == 0:
            warnings.append(f"Series '{s.spec.name}' produced 0 data points.")
        elif s.pixel_rmse > 4.0:
            warnings.append(
                f"Series '{s.spec.name}' has elevated pixel RMSE ({s.pixel_rmse:.2f} px); manual check advised."
            )

    diag_text = build_ascii_diagnostics(meta, cal, best_series, warnings)

    overlay_path_str: str | None = None
    if debug_dir is not None:
        overlay_p = render_verify_overlay(rgb, cal, best_series, debug_dir / "verify_overlay.png")
        overlay_path_str = str(overlay_p)
        (debug_dir / "diagnostics.txt").write_text(diag_text, encoding="utf-8")

    if diagnose:
        print(diag_text, file=sys.stderr)

    series_summary = []
    for s in best_series:
        series_summary.append(
            {
                "name": s.spec.name,
                "type": s.spec.chart_type,
                "color_meta": s.spec.color_hex,
                "color_observed": rgb_to_hex(s.refined_rgb),
                "num_points": len(s.x),
                "x_min": round(min(s.x), 6) if s.x else None,
                "x_max": round(max(s.x), 6) if s.x else None,
                "y_min": round(min(s.y), 6) if s.y else None,
                "y_max": round(max(s.y), 6) if s.y else None,
                "pixel_rmse": round(float(s.pixel_rmse), 3),
                "coverage": round(float(s.coverage), 3),
                "span_coverage": round(float(s.span_coverage), 3),
                "density_coverage": round(float(s.density_coverage), 3),
                "precision": round(float(s.precision), 3),
                "delta_e_threshold": round(float(s.delta_e_threshold), 2),
            }
        )

    result: dict[str, Any] = {
        "status": "ok" if (svg_val["compliant"] and all(len(s.x) > 0 for s in best_series)) else "partial",
        "input_image": str(image_path),
        "meta_file": str(meta_path),
        "image_size": {"width": int(rgb.shape[1]), "height": int(rgb.shape[0])},
        "chart_type": meta.chart_type,
        "outputs": {
            "data_csv": "data.csv",
            "figure_svg": "figure.svg",
            "result_json": "result.json",
        },
        "total_csv_rows": total_rows,
        "plot_box": cal.plot_box.as_dict(),
        "legend_boxes_masked": [list(b) for b in cal.legend_boxes],
        "axes": {
            "x": {
                "label": meta.x_axis.name,
                **cal.x_cal.as_dict(),
                "ticks": meta.x_axis.ticks,
                "tick_labels": meta.x_axis.tick_labels,
                "is_categorical": meta.x_axis.is_categorical,
                "is_reversed": meta.x_axis.is_reversed,
            },
            "y": {
                "label": meta.y_axis.name,
                **cal.y_cal.as_dict(),
                "ticks": meta.y_axis.ticks,
                "tick_labels": meta.y_axis.tick_labels,
                "is_categorical": meta.y_axis.is_categorical,
                "is_reversed": meta.y_axis.is_reversed,
            },
        },
        "series": series_summary,
        "svg_validation": svg_val,
        "unparsed_meta_keys": meta.unparsed_keys,
        "retries_used": retries_used,
        "warnings": warnings,
    }
    if resolved_case_id is not None:
        result = {"case_id": resolved_case_id, **result}
    if overlay_path_str:
        result["verify_overlay"] = overlay_path_str

    res_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Digitize scientific line/bar/stick plot images into data.csv, editable figure.svg, and result.json."
    )
    parser.add_argument("image", type=Path, help="Input curve image (PNG or JPG)")
    parser.add_argument("meta", type=Path, help="Companion meta.json file")
    parser.add_argument("output_dir", type=Path, help="Output directory for data.csv, figure.svg, result.json")
    parser.add_argument("--delta-e", type=float, default=28.0, help="Base CIE Lab Delta-E threshold (default: 28.0)")
    parser.add_argument(
        "--plot-box",
        type=str,
        default=None,
        help="Optional manual plot box override: x_left,x_right,y_top,y_bottom",
    )
    parser.add_argument(
        "--no-legend-mask",
        action="store_true",
        help="Disable automatic in-plot legend box masking",
    )
    parser.add_argument(
        "--debug-dir",
        type=Path,
        default=None,
        help="Optional directory to save verify_overlay.png and diagnostics.txt",
    )
    parser.add_argument(
        "--case-id",
        type=str,
        default=None,
        help="Optional case_id to record in result.json (auto-detected from nearby case.json if omitted)",
    )
    parser.add_argument(
        "--diagnose",
        action="store_true",
        help="Print text-terminal ASCII plot preview, tick alignment, and unparsed meta keys to stderr",
    )

    args = parser.parse_args(argv)
    box_override = _parse_plot_box_arg(args.plot_box)
    result = run_pipeline(
        image_path=args.image,
        meta_path=args.meta,
        output_dir=args.output_dir,
        base_delta_e=args.delta_e,
        plot_box_override=box_override,
        disable_legend_mask=args.no_legend_mask,
        debug_dir=args.debug_dir,
        case_id=args.case_id,
        diagnose=args.diagnose,
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "total_csv_rows": result["total_csv_rows"],
                "plot_box": result["plot_box"],
                "svg_compliant": result["svg_validation"]["compliant"],
                "unparsed_meta_keys": result["unparsed_meta_keys"],
                "series": [
                    {
                        "name": s["name"],
                        "n": s["num_points"],
                        "px_rmse": s["pixel_rmse"],
                        "span": s["span_coverage"],
                        "dens": s["density_coverage"],
                        "prec": s["precision"],
                    }
                    for s in result["series"]
                ],
                "warnings": result["warnings"],
            },
            ensure_ascii=False,
        )
    )
    return 0 if result["svg_validation"]["compliant"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

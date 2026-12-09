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

from calibration import calibrate_plot
from extractor import ExtractedSeries, extract_all_series
from meta_parser import load_meta, rgb_to_hex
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
    # Reward coverage and precision, penalize high pixel RMSE
    pts_bonus = min(1.0, len(s.x) / (3.0 if s.spec.chart_type == "bar" else 20.0))
    rmse_penalty = min(1.0, s.pixel_rmse / 10.0)
    return 0.45 * s.coverage + 0.35 * s.precision + 0.20 * pts_bonus - 0.30 * rmse_penalty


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
    """Resolve case_id from CLI flag, sibling case.json, or meta.json."""
    if explicit_case_id and explicit_case_id.strip():
        return explicit_case_id.strip()
    sibling_case = meta_path.parent / "case.json"
    if sibling_case.is_file():
        try:
            case_data = json.loads(sibling_case.read_text(encoding="utf-8-sig"))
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


def run_pipeline(
    image_path: Path,
    meta_path: Path,
    output_dir: Path,
    base_delta_e: float = 28.0,
    plot_box_override: tuple[float, float, float, float] | None = None,
    disable_legend_mask: bool = False,
    debug_dir: Path | None = None,
    case_id: str | None = None,
) -> dict[str, Any]:
    rgb = load_image_rgb(image_path)
    meta = load_meta(meta_path)
    resolved_case_id = _detect_case_id(meta_path, explicit_case_id=case_id, raw_meta=meta.raw)
    cal = calibrate_plot(rgb, meta, plot_box_override=plot_box_override)
    if disable_legend_mask:
        cal.legend_boxes = []

    # Primary extraction pass
    best_series = extract_all_series(rgb, meta, cal, base_delta_e=base_delta_e)

    # Self-check & adaptive retry for any series with zero points or poor coverage
    retry_deltas = [base_delta_e + 10.0, base_delta_e + 20.0]
    retries_used: list[str] = []
    if any((len(s.x) == 0 or s.coverage < 0.35) for s in best_series):
        for alt_de in retry_deltas:
            alt_series = extract_all_series(rgb, meta, cal, base_delta_e=alt_de)
            for idx in range(len(best_series)):
                cur = best_series[idx]
                cand = alt_series[idx]
                if (len(cur.x) == 0 or cur.coverage < 0.35) and _series_quality_score(cand) > _series_quality_score(cur) + 0.05:
                    best_series[idx] = cand
                    retries_used.append(f"{cand.spec.name}@dE={alt_de:.1f}")

    # Secondary fallback: if any series STILL has 0 points or very low coverage and legend masking was active,
    # retry that series without legend mask
    if cal.legend_boxes and any((len(s.x) == 0 or s.coverage < 0.35) for s in best_series):
        saved_boxes = cal.legend_boxes
        cal.legend_boxes = []
        alt_series = extract_all_series(rgb, meta, cal, base_delta_e=base_delta_e + 10.0)
        cal.legend_boxes = saved_boxes
        for idx in range(len(best_series)):
            cur = best_series[idx]
            cand = alt_series[idx]
            if (len(cur.x) == 0 and len(cand.x) > 0) or (
                cur.coverage < 0.35 and _series_quality_score(cand) > _series_quality_score(cur) + 0.10
            ):
                best_series[idx] = cand
                retries_used.append(f"{cand.spec.name}@no_legend_mask")

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "data.csv"
    svg_path = output_dir / "figure.svg"
    res_path = output_dir / "result.json"

    total_rows = _write_data_csv(best_series, csv_path)
    render_editable_svg(meta, cal, best_series, svg_path, img_shape=(rgb.shape[0], rgb.shape[1]))
    svg_val = validate_svg(svg_path)

    overlay_path_str: str | None = None
    if debug_dir is not None:
        overlay_p = render_verify_overlay(rgb, cal, best_series, debug_dir / "verify_overlay.png")
        overlay_path_str = str(overlay_p)

    warnings: list[str] = []
    if not svg_val["compliant"]:
        warnings.append(f"SVG validation failed: {svg_val}")
    for s in best_series:
        warnings.extend(s.warnings)
        if len(s.x) == 0:
            warnings.append(f"Series '{s.spec.name}' produced 0 data points.")
        elif s.pixel_rmse > 4.0:
            warnings.append(
                f"Series '{s.spec.name}' has elevated pixel RMSE ({s.pixel_rmse:.2f} px); manual check advised."
            )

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
            },
            "y": {
                "label": meta.y_axis.name,
                **cal.y_cal.as_dict(),
                "ticks": meta.y_axis.ticks,
                "tick_labels": meta.y_axis.tick_labels,
                "is_categorical": meta.y_axis.is_categorical,
            },
        },
        "series": series_summary,
        "svg_validation": svg_val,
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
        description="Digitize scientific line/bar plot images into data.csv, editable figure.svg, and result.json."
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
        help="Optional directory to save verify_overlay.png diagnostic image",
    )
    parser.add_argument(
        "--case-id",
        type=str,
        default=None,
        help="Optional case_id to record in result.json (auto-detected from sibling case.json if omitted)",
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
    )
    print(json.dumps({
        "status": result["status"],
        "total_csv_rows": result["total_csv_rows"],
        "plot_box": result["plot_box"],
        "svg_compliant": result["svg_validation"]["compliant"],
        "series": [
            {
                "name": s["name"],
                "n": s["num_points"],
                "px_rmse": s["pixel_rmse"],
                "cov": s["coverage"],
            }
            for s in result["series"]
        ],
        "warnings": result["warnings"],
    }, ensure_ascii=False))
    return 0 if result["svg_validation"]["compliant"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

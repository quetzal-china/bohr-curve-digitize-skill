#!/usr/bin/env python3
"""
Comprehensive automated benchmark & unit test suite for S05 curve digitization.
Evaluates MAE, RMSE, Pearson r, bar accuracy, SVG editability/vector assertions,
and meta.json schema resilience across all 8 synthetic Ground-Truth test cases.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
SKILL_DIR = ROOT / "skill"
CASES_DIR = ROOT / "tests" / "cases"
OUT_DIR = ROOT / "tests" / "out"

if str(SKILL_DIR) not in sys.path:
    sys.path.insert(0, str(SKILL_DIR))

from meta_parser import load_meta, parse_color, parse_numeric_token
from svg_renderer import validate_svg


def _load_csv_by_series(csv_path: Path) -> tuple[list[str], dict[str, tuple[np.ndarray, np.ndarray]]]:
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        grouped: dict[str, list[tuple[float, float]]] = {}
        for row in reader:
            assert len(row) == 3, f"Bad CSV row: {row}"
            s_name, xv, yv = row[0], float(row[1]), float(row[2])
            assert math.isfinite(xv) and math.isfinite(yv)
            grouped.setdefault(s_name, []).append((xv, yv))
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for k, pts in grouped.items():
        pts.sort(key=lambda p: p[0])
        out[k] = (
            np.array([p[0] for p in pts], dtype=np.float64),
            np.array([p[1] for p in pts], dtype=np.float64),
        )
    return header, out


def _eval_line_series(
    gt_x: np.ndarray,
    gt_y: np.ndarray,
    ext_x: np.ndarray,
    ext_y: np.ndarray,
    y_mode: str,
) -> dict[str, float]:
    gt_span_x = max(1e-12, float(gt_x.max() - gt_x.min()))
    lo_x = max(float(gt_x.min()), float(ext_x.min()))
    hi_x = min(float(gt_x.max()), float(ext_x.max()))
    x_cov = max(0.0, (hi_x - lo_x) / gt_span_x)

    # Evaluate on GT x grid inside overlap
    mask = (gt_x >= lo_x) & (gt_x <= hi_x)
    eval_x = gt_x[mask]
    eval_gt_y = gt_y[mask]
    pred_y = np.interp(eval_x, ext_x, ext_y)

    if y_mode == "log10":
        a = np.log10(np.maximum(eval_gt_y, 1e-12))
        b = np.log10(np.maximum(pred_y, 1e-12))
        span_u = max(1e-6, float(np.log10(gt_y.max()) - np.log10(gt_y.min())))
    else:
        a = eval_gt_y
        b = pred_y
        span_u = max(1e-6, float(gt_y.max() - gt_y.min()))

    mae = float(np.mean(np.abs(a - b)))
    rmse = float(np.sqrt(np.mean((a - b) ** 2)))
    nrmse = rmse / span_u
    nmae = mae / span_u
    corr = float(np.corrcoef(a, b)[0, 1]) if len(a) >= 3 and np.std(a) > 1e-12 and np.std(b) > 1e-12 else 1.0
    return {
        "x_coverage": x_cov,
        "mae": mae,
        "rmse": rmse,
        "nmae": nmae,
        "nrmse": nrmse,
        "pearson_r": corr,
    }


def _eval_bar_series(
    gt_x: np.ndarray,
    gt_y: np.ndarray,
    ext_x: np.ndarray,
    ext_y: np.ndarray,
) -> dict[str, float]:
    assert len(ext_x) == len(gt_x), f"Expected {len(gt_x)} bars, got {len(ext_x)}"
    order_gt = np.argsort(gt_x)
    order_ext = np.argsort(ext_x)
    gx, gy = gt_x[order_gt], gt_y[order_gt]
    ex, ey = ext_x[order_ext], ext_y[order_ext]

    span_x = max(1e-6, float(gx.max() - gx.min()))
    span_y = max(1e-6, float(max(abs(gy.max()), abs(gy.min()), gy.max() - gy.min())))
    mae_x = float(np.mean(np.abs(gx - ex)))
    mae_y = float(np.mean(np.abs(gy - ey)))
    rmse_y = float(np.sqrt(np.mean((gy - ey) ** 2)))
    corr = float(np.corrcoef(gy, ey)[0, 1]) if len(gy) >= 3 else 1.0
    return {
        "bar_count_match": 1.0,
        "mae_x": mae_x,
        "nmae_x": mae_x / span_x,
        "mae_y": mae_y,
        "nmae_y": mae_y / span_y,
        "nrmse_y": rmse_y / span_y,
        "pearson_r": corr,
    }


def _ensure_cases_generated() -> list[Path]:
    if not CASES_DIR.exists() or len(list(CASES_DIR.glob("*/ground_truth.json"))) < 8:
        from synth_bench import generate_all

        generate_all(CASES_DIR)
    return sorted([p.parent for p in CASES_DIR.glob("*/ground_truth.json")])


CASE_DIRS = _ensure_cases_generated()


@pytest.mark.parametrize("case_dir", CASE_DIRS, ids=lambda p: p.name)
def test_benchmark_case(case_dir: Path) -> None:
    gt = json.loads((case_dir / "ground_truth.json").read_text(encoding="utf-8"))
    img_candidates = list(case_dir.glob("figure.*"))
    assert img_candidates, f"No figure image in {case_dir}"
    img_path = img_candidates[0]
    meta_path = case_dir / "meta.json"

    out_case = OUT_DIR / case_dir.name
    debug_case = out_case / "debug"
    out_case.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        str(SKILL_DIR / "digitize.py"),
        str(img_path),
        str(meta_path),
        str(out_case),
        "--debug-dir",
        str(debug_case),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"digitize.py failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"

    # 1. Verify required output artifacts exist
    csv_path = out_case / "data.csv"
    svg_path = out_case / "figure.svg"
    res_path = out_case / "result.json"
    assert csv_path.exists()
    assert svg_path.exists()
    assert res_path.exists()
    assert (debug_case / "verify_overlay.png").exists()

    # 2. Verify CSV header and extracted data against Ground Truth
    header, extracted = _load_csv_by_series(csv_path)
    assert header == ["series", "x", "y"]

    metrics_report: dict[str, dict[str, float]] = {}
    for s_name, s_gt in gt["series"].items():
        assert s_name in extracted, f"Missing series '{s_name}' in data.csv (got {list(extracted.keys())})"
        ext_x, ext_y = extracted[s_name]
        gt_x = np.array(s_gt["x"], dtype=np.float64)
        gt_y = np.array(s_gt["y"], dtype=np.float64)

        if gt["chart_type"] == "bar":
            m = _eval_bar_series(gt_x, gt_y, ext_x, ext_y)
            metrics_report[s_name] = m
            assert m["nmae_x"] < 0.02, f"{case_dir.name}/{s_name} bar X error too high: {m}"
            assert m["nmae_y"] < 0.025, f"{case_dir.name}/{s_name} bar Y error too high: {m}"
            assert m["pearson_r"] > 0.99, f"{case_dir.name}/{s_name} bar corr too low: {m}"
        else:
            m = _eval_line_series(gt_x, gt_y, ext_x, ext_y, gt["y_mode"])
            metrics_report[s_name] = m
            assert m["x_coverage"] > 0.94, f"{case_dir.name}/{s_name} x coverage too low: {m}"
            assert m["nrmse"] < 0.03, f"{case_dir.name}/{s_name} line nRMSE too high: {m}"
            assert m["pearson_r"] > 0.99, f"{case_dir.name}/{s_name} line corr too low: {m}"

    # 3. Verify SVG strict editability & real vector primitives
    svg_val = validate_svg(svg_path)
    assert svg_val["compliant"] is True, f"SVG not compliant: {svg_val}"
    assert svg_val["image_count"] == 0
    assert svg_val["text_count"] >= 4
    if gt["chart_type"] == "bar":
        assert svg_val["data_rect_count"] >= sum(len(v["x"]) for v in gt["series"].values())
    else:
        assert svg_val["data_path_count"] == len(gt["series"])

    # Verify all series names exist as real editable <text> nodes inside figure.svg
    svg_root = ET.fromstring(svg_path.read_text(encoding="utf-8"))
    all_texts = [
        (el.text or "").strip()
        for el in svg_root.iter()
        if (el.tag.split("}", 1)[-1] == "text") and (el.text or "").strip()
    ]
    for s_name in gt["series"]:
        assert s_name in all_texts, f"Series label '{s_name}' missing from editable SVG <text>: {all_texts}"

    # Save per-case benchmark evaluation report
    (out_case / "bench_eval.json").write_text(
        json.dumps(metrics_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\n[PASS] {case_dir.name}: {json.dumps(metrics_report, ensure_ascii=False)}")


def test_meta_parser_schema_variations(tmp_path: Path) -> None:
    """Test diverse color formats, scientific tokens, and nested/dict/Chinese meta.json schemas."""
    assert parse_color("#1f77b4")[0] == (31, 119, 180)
    assert parse_color("rgb(255, 128, 0)")[0] == (255, 128, 0)
    assert parse_color([0.0, 0.5, 1.0])[0] == (0, 128, 255)
    assert parse_color("红色")[2] is True
    assert parse_numeric_token("10^-2") == pytest.approx(0.01)
    assert parse_numeric_token("10^{3}") == pytest.approx(1000.0)
    assert parse_numeric_token("50%") == pytest.approx(50.0)

    meta_file = tmp_path / "weird_meta.json"
    meta_file.write_text(
        json.dumps(
            {
                "caption": "Dict Series Test",
                "x_label": "X",
                "x_ticks": [0, 5, 10],
                "y_label": "Normalized Height",
                "y_scale": "box_height_ratio",
                "y_unit": "%",
                "series": {
                    "Curve One": {"colour": [200, 30, 30], "kind": "curve"},
                    "Curve Two": "蓝色",
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    m = load_meta(meta_file)
    assert m.y_axis.mode == "height_ratio"
    assert m.y_axis.limits == (0.0, 100.0)
    assert len(m.series) == 2
    assert m.series[0].name == "Curve One"
    assert m.series[1].is_named_color is True

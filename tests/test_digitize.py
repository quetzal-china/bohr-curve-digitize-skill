#!/usr/bin/env python3
"""
Comprehensive automated benchmark & unit test suite for S05 curve digitization.
Evaluates MAE, RMSE, Pearson r, bar accuracy, SVG editability/vector assertions,
and meta.json schema resilience across all 8 synthetic Ground-Truth test cases.
"""

from __future__ import annotations

import csv
import importlib
import json
import math
from pathlib import Path
import shutil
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
    if not CASES_DIR.exists() or len(list(CASES_DIR.glob("*/ground_truth.json"))) < 19:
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
        "--diagnose",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"digitize.py failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    assert "=== S05 DIGITIZE DIAGNOSTICS ===" in proc.stderr
    assert "ASCII Preview" in proc.stderr

    # 1. Verify required output artifacts exist
    csv_path = out_case / "data.csv"
    svg_path = out_case / "figure.svg"
    res_path = out_case / "result.json"
    assert csv_path.exists()
    assert svg_path.exists()
    assert res_path.exists()
    assert (debug_case / "verify_overlay.png").exists()
    assert (debug_case / "diagnostics.txt").exists()

    res_json = json.loads(res_path.read_text(encoding="utf-8"))
    for s_entry in res_json["series"]:
        assert "span_coverage" in s_entry
        assert "density_coverage" in s_entry
    if case_dir.name == "08_black_and_dashed_lines":
        for s_entry in res_json["series"]:
            assert s_entry["pixel_rmse"] < 3.5, f"False elevated pixel_rmse on dashed curve: {s_entry}"
    if case_dir.name == "15_reversed_x_ftir":
        assert res_json["axes"]["x"]["is_reversed"] is True
        assert res_json["axes"]["x"]["method"] == "spine_tick_regression"
    if case_dir.name == "17_two_tick_log_padded":
        assert res_json["axes"]["y"]["method"] == "spine_tick_regression"
        assert res_json["axes"]["y"]["matched_ticks"] == 2
    if case_dir.name == "19_percent_height_ratio_no_ticks":
        assert res_json["axes"]["y"]["mode"] == "height_ratio"
        assert res_json["axes"]["y"]["box_max"] == pytest.approx(100.0)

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
    svg_val = validate_svg(svg_path, expected_series=list(gt["series"].keys()))
    assert svg_val["compliant"] is True, f"SVG not compliant: {svg_val}"
    assert svg_val["missing_series"] == []
    assert svg_val["image_count"] == 0
    assert svg_val["text_count"] >= 4
    if gt["chart_type"] == "bar":
        assert svg_val["data_rect_count"] >= sum(len(v["x"]) for v in gt["series"].values())
    else:
        assert svg_val["data_path_count"] == len(gt["series"])

    # Verify all series names exist as real editable <text> nodes inside figure.svg
    svg_root = ET.fromstring(svg_path.read_text(encoding="utf-8"))
    if case_dir.name == "15_reversed_x_ftir":
        tick_x_pos = {
            (el.text or "").strip(): float(el.attrib["x"])
            for el in svg_root.iter()
            if (el.tag.split("}", 1)[-1] == "text") and "x" in el.attrib
        }
        assert tick_x_pos["4000"] < tick_x_pos["400"], f"Reversed FTIR ticks not decreasing left-to-right: {tick_x_pos}"
    if case_dir.name == "16_same_color_solid_dashed":
        sx1, sy1 = extracted["Solid Black"]
        sx2, sy2 = extracted["Dashed Black"]
        assert not (len(sx1) == len(sx2) and np.allclose(sy1, sy2)), "Same-color curves produced duplicate coordinates!"
    all_texts = [
        (el.text or "").strip()
        for el in svg_root.iter()
        if (el.tag.split("}", 1)[-1] == "text") and (el.text or "").strip()
    ]
    for s_name in gt["series"]:
        assert s_name in all_texts, f"Series label '{s_name}' missing from editable SVG <text>: {all_texts}"
    for cat_lbl in gt.get("expected_x_tick_labels", []):
        assert cat_lbl in all_texts, f"Categorical X tick label '{cat_lbl}' missing from editable SVG <text>: {all_texts}"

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
    assert parse_color([1.0, 0.0, 0.0])[0] == (255, 0, 0)
    assert parse_color([0.0, 0.0, 1.0])[0] == (0, 0, 255)
    assert parse_color([0, 0, 0])[0] == (0, 0, 0)
    assert parse_color("红色")[2] is True
    assert parse_color("品红")[0][0] > 180
    assert parse_color("草绿")[0][1] > 140
    assert parse_color("湖蓝")[0][2] > 150
    assert parse_color("亮黄")[0][0] > 200
    assert parse_numeric_token("10^-2") == pytest.approx(0.01)
    assert parse_numeric_token("10^{3}") == pytest.approx(1000.0)
    assert parse_numeric_token("$10^{-2}$") == pytest.approx(0.01)
    assert parse_numeric_token("10⁻¹") == pytest.approx(0.1)
    assert parse_numeric_token("-10^3") == pytest.approx(-1000.0)
    assert parse_numeric_token(r"2.5 \times 10^{3}") == pytest.approx(2500.0)
    assert parse_numeric_token("−12.5") == pytest.approx(-12.5)
    assert parse_numeric_token("50%") == pytest.approx(50.0)

    meta_file = tmp_path / "weird_meta.json"
    meta_file.write_text(
        json.dumps(
            {
                "caption": "Dict Series Test",
                "x_label": "X",
                "x_ticks": [0, 5, 10, "weird_one"],
                "y_label": "Normalized Height (%)",
                "y_scale": "box_height_ratio",
                "y_unit": "%",
                "y_ticks": [0, 20, 40, 60, 80],
                "mystery_field": 123,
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
    assert m.x_axis.is_categorical is False
    assert m.x_axis.ticks == [0.0, 5.0, 10.0]
    assert m.y_axis.mode == "height_ratio"
    # Percent-cued height_ratio with interior ticks in [0, 100] and no explicit limits maps to (0.0, 100.0)
    assert m.y_axis.limits == (0.0, 100.0)
    assert "mystery_field" in m.unparsed_keys
    assert len(m.series) == 2
    assert m.series[0].name == "Curve One"
    assert m.series[1].is_named_color is True

    # Reversed ticks (FTIR) + unticked type="percent" height_ratio
    meta_file_rev = tmp_path / "rev_pct_meta.json"
    meta_file_rev.write_text(
        json.dumps(
            {
                "x_axis": {"ticks": [4000, 3000, 2000, 1000, 400]},
                "y_axis": {"type": "percent"},
                "series": [{"name": "Spec", "color": "#1f77b4"}],
            }
        ),
        encoding="utf-8",
    )
    m_rev = load_meta(meta_file_rev)
    assert m_rev.x_axis.is_reversed is True
    assert m_rev.x_axis.ticks == [4000.0, 3000.0, 2000.0, 1000.0, 400.0]
    assert m_rev.x_axis.limits == (4000.0, 400.0)
    assert m_rev.y_axis.mode == "height_ratio"
    assert m_rev.y_axis.limits == (0.0, 100.0)

    # Parallel dict series + nested style + auto omitted color
    meta_file2 = tmp_path / "parallel_meta.json"
    meta_file2.write_text(
        json.dumps(
            {
                "meta": {
                    "chart_type": "lollipop",
                    "series": {"labels": ["S1", "S2"], "colors": ["auto", "dodgerblue"]},
                }
            }
        ),
        encoding="utf-8",
    )
    m2 = load_meta(meta_file2)
    assert m2.chart_type == "bar"
    assert m2.series[0].color_omitted is True
    assert m2.series[1].color_omitted is False
    assert m2.series[1].color_rgb == (30, 144, 255)


def test_zero_cv2_dependency(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Explicitly block cv2 in sys.modules and run the full pipeline end-to-end to prove zero cv2 dependency."""
    monkeypatch.setitem(sys.modules, "cv2", None)
    # Remove any cached skill modules so imports are re-executed with cv2 blocked
    for mod_name in ("meta_parser", "calibration", "extractor", "svg_renderer", "digitize"):
        sys.modules.pop(mod_name, None)

    digitize_mod = importlib.import_module("digitize")
    assert sys.modules.get("cv2") is None

    # Verify multi-curve, categorical bar, thin vertical sticks, and tinted darkgrid run cleanly without cv2
    for case_name in (
        "01_linear_multi_crossing",
        "09_categorical_bar_chart",
        "10_thin_vertical_sticks",
        "13_tinted_grid_and_float_colors",
    ):
        case_dir = CASES_DIR / case_name
        img_path = next(case_dir.glob("figure.*"))
        meta_path = case_dir / "meta.json"
        out_dir = tmp_path / case_name
        dbg_dir = tmp_path / f"{case_name}_debug"

        res = digitize_mod.run_pipeline(
            image_path=img_path,
            meta_path=meta_path,
            output_dir=out_dir,
            debug_dir=dbg_dir,
        )
        assert res["status"] == "ok", f"Pipeline failed without cv2 on {case_name}: {res}"
        assert res["svg_validation"]["compliant"] is True
        assert (out_dir / "data.csv").is_file()
        assert (out_dir / "figure.svg").is_file()
        assert (out_dir / "result.json").is_file()
        assert (dbg_dir / "verify_overlay.png").is_file()


def test_case_id_autodetect_and_omitted_color(tmp_path: Path) -> None:
    """Verify sibling case.json auto-detection, --case-id override, and omitted-color green bar extraction."""
    src_case = CASES_DIR / "05_single_bar_negative_despined"
    work_in = tmp_path / "in_case"
    work_in.mkdir()
    img_dst = work_in / "figure.png"
    shutil.copy2(src_case / "figure.png", img_dst)

    # Strip series color from meta.json (actual bars are green #31a354, NOT default blue!)
    raw_meta = json.loads((src_case / "meta.json").read_text(encoding="utf-8"))
    raw_meta["series"] = [{"name": "Delta Score", "type": "bar"}]
    meta_dst = work_in / "meta.json"
    meta_dst.write_text(json.dumps(raw_meta, indent=2), encoding="utf-8")

    # Add sibling case.json as in Harbor runtime
    (work_in / "case.json").write_text(
        json.dumps({"case_id": "harbor-s05-case-05", "task": "digitize"}),
        encoding="utf-8",
    )

    out_dir = tmp_path / "out_auto"
    proc = subprocess.run(
        [sys.executable, str(SKILL_DIR / "digitize.py"), str(img_dst), str(meta_dst), str(out_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    res = json.loads((out_dir / "result.json").read_text(encoding="utf-8"))
    assert res["case_id"] == "harbor-s05-case-05"
    assert res["status"] == "ok"
    assert res["series"][0]["num_points"] == 6

    # Verify explicit --case-id overrides sibling case.json
    out_override = tmp_path / "out_override"
    proc2 = subprocess.run(
        [
            sys.executable,
            str(SKILL_DIR / "digitize.py"),
            str(img_dst),
            str(meta_dst),
            str(out_override),
            "--case-id",
            "explicit-override-99",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc2.returncode == 0, f"STDOUT: {proc2.stdout}\nSTDERR: {proc2.stderr}"
    res2 = json.loads((out_override / "result.json").read_text(encoding="utf-8"))
    assert res2["case_id"] == "explicit-override-99"


@pytest.mark.parametrize(
    ("ticks", "scale"),
    [([0.25, 0.5, 0.75], 1.0), (["25%", "50%", "75%"], 100.0)],
    ids=["fraction", "percent-labels"],
)
def test_height_ratio_interior_ticks_use_full_frame(
    tmp_path: Path, ticks: list[float] | list[str], scale: float
) -> None:
    from digitize import run_pipeline
    from PIL import Image, ImageDraw

    x = np.linspace(0, 1, 321)
    fractions = 0.17 + 0.68 * np.sin(np.pi * x)
    image = Image.new("RGB", (400, 260), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((40, 20, 360, 220), outline="black")
    for fraction in (0.25, 0.5, 0.75):
        row = 220 - round(200 * fraction)
        draw.line((35, row, 40, row), fill="black")
    draw.line(
        [(40 + round(320 * xv), 220 - round(200 * yv)) for xv, yv in zip(x, fractions)],
        fill="#0072b2",
        width=3,
    )
    image_path = tmp_path / "chart.png"
    image.save(image_path)
    meta_path = tmp_path / "meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "x_axis": {"type": "linear", "limits": [0, 1]},
                "y_axis": {"type": "height_ratio", "ticks": ticks},
                "series": [{"name": "Curve", "color": "#0072b2", "type": "line"}],
            }
        ),
        encoding="utf-8",
    )

    out = tmp_path / "out"
    result = run_pipeline(image_path, meta_path, out)
    _, curves = _load_csv_by_series(out / "data.csv")
    xp, yp = curves["Curve"]
    error = np.sqrt(np.mean((yp / scale - np.interp(xp, x, fractions)) ** 2))
    print(f"frame-normalized RMSE={error:.6f}, Y={result['axes']['y']['box_min']}..{result['axes']['y']['box_max']}")
    assert error < 0.01
    assert result["axes"]["y"]["box_min"] == pytest.approx(0)
    assert result["axes"]["y"]["box_max"] == pytest.approx(scale)
    assert result["status"] == "ok"

    ns = {"svg": "http://www.w3.org/2000/svg"}
    root = ET.parse(out / "figure.svg").getroot()
    frame = root.find(".//svg:clipPath[@id='plot-clip']/svg:rect", ns)
    assert frame is not None
    top, height = float(frame.attrib["y"]), float(frame.attrib["height"])
    grid = root.findall("./svg:g[@id='grid']/svg:line", ns)
    horizontal_positions = [
        (float(line.attrib["y1"]) - top) / height
        for line in grid
        if line.attrib["y1"] == line.attrib["y2"]
    ]
    assert sorted(horizontal_positions) == pytest.approx([0.25, 0.5, 0.75], abs=1e-4)


def test_padded_log_ticks_are_not_replaced_by_inward_frame_corners() -> None:
    from calibration import _calibrate_single_axis
    from meta_parser import AxisSpec

    axis = AxisSpec(name="Signal", mode="log10", ticks=[1.0, 10.0], limits=(1.0, 10.0))
    outward = [(141.0, 0.62), (291.0, 0.61)]
    inward = [(20.0, 1.0), *outward, (320.0, 1.0)]
    calibrated, _ = _calibrate_single_axis(
        axis, 320.0, 20.0, outward, inward, descending_px=True
    )

    assert calibrated.tick_side == "outward"
    assert calibrated.px_to_val(141.0) == pytest.approx(10.0)
    assert calibrated.px_to_val(291.0) == pytest.approx(1.0)

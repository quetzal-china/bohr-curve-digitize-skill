#!/usr/bin/env python3
"""
Synthetic Ground-Truth Benchmark Generator for S05 Curve Digitization.

Generates 9 diverse, realistic scientific plot test cases (PNG/JPG + meta.json + ground_truth.json):
  1. linear_multi_crossing   : 3-series linear line chart with crossings, gridlines, inside legend (matplotlib default margins)
  2. semilog_y_multi         : 2-series semi-log Y (log10) line chart spanning 4 orders of magnitude, explicit limits
  3. height_ratio_y          : 2-series line chart with Y-axis expressed as plot-box height ratio [0, 1]
  4. grouped_bar_chart       : 2-series grouped vertical bar chart with numeric x positions
  5. single_bar_negative     : 1-series vertical bar chart with positive & negative bars + L-frame (despined) axes
  6. jpeg_noisy_close_colors : JPEG-compressed low-res line chart with similar colors & generic color names in meta.json
  7. chinese_labels_mixed    : Chinese axis labels/legend + height-ratio percentage [0, 100] + flat/Chinese meta.json schema
  8. black_and_dashed_lines  : Black curve + colored dashed curve (tests black spine vs black curve separation & dashed bridging)
  9. categorical_bar_chart   : Single-series vertical bar chart with categorical string X ticks (["Ctrl", "Low", "Mid", "High"])
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def _configure_fonts() -> None:
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "DejaVu Sans",
        "Arial",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def _save_case(
    case_dir: Path,
    fig: plt.Figure,
    meta: dict[str, Any],
    gt: dict[str, Any],
    ext: str = "png",
    dpi: int = 150,
    jpeg_quality: int = 65,
) -> Path:
    case_dir.mkdir(parents=True, exist_ok=True)
    img_path = case_dir / f"figure.{ext}"
    if ext.lower() in ("jpg", "jpeg"):
        tmp_png = case_dir / "_tmp.png"
        fig.savefig(tmp_png, dpi=dpi, facecolor="white")
        im = Image.open(tmp_png).convert("RGB")
        im.save(img_path, format="JPEG", quality=jpeg_quality)
        tmp_png.unlink()
    else:
        fig.savefig(img_path, dpi=dpi, facecolor="white")
    plt.close(fig)

    (case_dir / "meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (case_dir / "ground_truth.json").write_text(
        json.dumps(gt, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return case_dir


def gen_case_01_linear_multi_crossing(out_root: Path) -> Path:
    """3-series linear line chart with crossings, gridlines, inside legend, inset ticks (matplotlib default margins)."""
    _configure_fonts()
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    x = np.linspace(0.0, 100.0, 250)
    y1 = 20.0 + 60.0 * np.exp(-((x - 35.0) / 18.0) ** 2) + 8.0 * np.sin(x / 12.0)
    y2 = 15.0 + 0.65 * x + 5.0 * np.cos(x / 10.0)
    y3 = 82.0 - 0.55 * x + 7.0 * np.sin(x / 15.0)

    ax.plot(x, y1, color="#1f77b4", lw=2.2, label="Sample A")
    ax.plot(x, y2, color="#d62728", lw=2.2, label="Sample B")
    ax.plot(x, y3, color="#2ca02c", lw=2.2, label="Sample C")

    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Temperature (K)")
    ax.set_ylabel("Intensity (a.u.)")
    ax.set_title("Multi-Series Crossing Curves")
    ax.grid(True, linestyle="--", alpha=0.45, color="#b0b0b0")
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cccccc")
    fig.tight_layout()

    # Note: meta intentionally omits explicit limits (only gives ticks) to test inset tick detection!
    meta = {
        "title": "Multi-Series Crossing Curves",
        "chart_type": "line",
        "x_axis": {
            "label": "Temperature (K)",
            "type": "linear",
            "ticks": [0, 20, 40, 60, 80, 100],
        },
        "y_axis": {
            "label": "Intensity (a.u.)",
            "type": "linear",
            "ticks": [0, 20, 40, 60, 80, 100],
        },
        "series": [
            {"name": "Sample A", "color": "#1f77b4", "type": "line"},
            {"name": "Sample B", "color": "#d62728", "type": "line"},
            {"name": "Sample C", "color": "#2ca02c", "type": "line"},
        ],
    }
    gt = {
        "case": "01_linear_multi_crossing",
        "chart_type": "line",
        "y_mode": "linear",
        "series": {
            "Sample A": {"x": x.tolist(), "y": y1.tolist()},
            "Sample B": {"x": x.tolist(), "y": y2.tolist()},
            "Sample C": {"x": x.tolist(), "y": y3.tolist()},
        },
    }
    return _save_case(out_root / "01_linear_multi_crossing", fig, meta, gt, ext="png", dpi=150)


def gen_case_02_semilog_y_multi(out_root: Path) -> Path:
    """2-series semi-log Y (log10) line chart spanning 1e-2 to 1e2 with explicit limits."""
    _configure_fonts()
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    x = np.linspace(0.0, 50.0, 200)
    y1 = 0.05 * np.exp(0.14 * x)
    y2 = 45.0 * np.exp(-0.12 * x) + 0.08

    ax.semilogy(x, y1, color="#e6550d", lw=2.3, label="Forward Bias")
    ax.semilogy(x, y2, color="#6a51a3", lw=2.3, label="Reverse Decay")

    ax.set_xlim(0.0, 50.0)
    ax.set_ylim(1e-2, 1e2)
    ax.set_xticks([0, 10, 20, 30, 40, 50])
    ax.set_yticks([1e-2, 1e-1, 1e0, 1e1, 1e2])
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Current Density (mA/cm2)")
    ax.set_title("Logarithmic Decay & Growth")
    ax.grid(True, which="major", color="#cccccc", lw=0.8)
    ax.legend(loc="lower center", frameon=True)
    fig.tight_layout()

    meta = {
        "title": "Logarithmic Decay & Growth",
        "axes": {
            "x": {
                "name": "Time (s)",
                "scale": "linear",
                "range": [0, 50],
                "ticks": [0, 10, 20, 30, 40, 50],
            },
            "y": {
                "name": "Current Density (mA/cm2)",
                "scale": "log10",
                "range": [0.01, 100.0],
                "ticks": [0.01, 0.1, 1, 10, 100],
            },
        },
        "series": [
            {"label": "Forward Bias", "color": "#e6550d", "chart_type": "line"},
            {"label": "Reverse Decay", "color": "#6a51a3", "chart_type": "line"},
        ],
    }
    gt = {
        "case": "02_semilog_y_multi",
        "chart_type": "line",
        "y_mode": "log10",
        "series": {
            "Forward Bias": {"x": x.tolist(), "y": y1.tolist()},
            "Reverse Decay": {"x": x.tolist(), "y": y2.tolist()},
        },
    }
    return _save_case(out_root / "02_semilog_y_multi", fig, meta, gt, ext="png", dpi=150)


def gen_case_03_height_ratio_y(out_root: Path) -> Path:
    """2-series line chart where Y-axis is represented as plot-box height ratio [0, 1] without numeric Y ticks."""
    _configure_fonts()
    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    x = np.linspace(400.0, 800.0, 220)
    y1 = 0.15 + 0.72 * np.exp(-((x - 530.0) / 45.0) ** 2) + 0.12 * np.exp(-((x - 670.0) / 35.0) ** 2)
    y2 = 0.10 + 0.65 * np.exp(-((x - 620.0) / 55.0) ** 2)

    ax.plot(x, y1, color="#0072b2", lw=2.4, label="Spectrum 1")
    ax.plot(x, y2, color="#d55e00", lw=2.4, label="Spectrum 2")

    ax.set_xlim(400.0, 800.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks([400, 500, 600, 700, 800])
    ax.set_yticks([])  # No numeric Y ticks — pure plot-box height ratio!
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Normalized Intensity (box height ratio)")
    ax.set_title("Normalized Optical Spectra")
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()

    meta = {
        "title": "Normalized Optical Spectra",
        "chart_type": "line",
        "x_axis": {
            "label": "Wavelength (nm)",
            "type": "linear",
            "limits": [400, 800],
            "ticks": [400, 500, 600, 700, 800],
        },
        "y_axis": {
            "label": "Normalized Intensity (box height ratio)",
            "type": "height_ratio",
            "range": [0.0, 1.0],
        },
        "series": [
            {"name": "Spectrum 1", "color": "#0072b2", "type": "line"},
            {"name": "Spectrum 2", "color": "#d55e00", "type": "line"},
        ],
    }
    gt = {
        "case": "03_height_ratio_y",
        "chart_type": "line",
        "y_mode": "height_ratio",
        "series": {
            "Spectrum 1": {"x": x.tolist(), "y": y1.tolist()},
            "Spectrum 2": {"x": x.tolist(), "y": y2.tolist()},
        },
    }
    return _save_case(out_root / "03_height_ratio_y", fig, meta, gt, ext="png", dpi=150)


def gen_case_04_grouped_bar_chart(out_root: Path) -> Path:
    """2-series grouped vertical bar chart with numeric x ticks."""
    _configure_fonts()
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    groups = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    width = 0.34
    h1 = np.array([28.5, 46.0, 63.5, 52.0, 79.0])
    h2 = np.array([35.0, 41.5, 55.0, 71.0, 64.5])

    x1 = groups - width / 2.0
    x2 = groups + width / 2.0
    ax.bar(x1, h1, width=width, color="#2b8cbe", label="Control")
    ax.bar(x2, h2, width=width, color="#e34a33", label="Treated")

    ax.set_xlim(0.3, 5.7)
    ax.set_ylim(0.0, 100.0)
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Condition Index")
    ax.set_ylabel("Yield (%)")
    ax.set_title("Grouped Bar Comparison")
    ax.grid(axis="y", linestyle=":", alpha=0.55, color="#aaaaaa")
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()

    meta = {
        "title": "Grouped Bar Comparison",
        "chart_type": "bar",
        "x_axis": {
            "label": "Condition Index",
            "type": "linear",
            "limits": [0.3, 5.7],
            "ticks": [1, 2, 3, 4, 5],
        },
        "y_axis": {
            "label": "Yield (%)",
            "type": "linear",
            "limits": [0, 100],
            "ticks": [0, 20, 40, 60, 80, 100],
        },
        "series": [
            {"name": "Control", "color": "#2b8cbe", "type": "bar"},
            {"name": "Treated", "color": "#e34a33", "type": "bar"},
        ],
    }
    gt = {
        "case": "04_grouped_bar_chart",
        "chart_type": "bar",
        "y_mode": "linear",
        "series": {
            "Control": {"x": x1.tolist(), "y": h1.tolist()},
            "Treated": {"x": x2.tolist(), "y": h2.tolist()},
        },
    }
    return _save_case(out_root / "04_grouped_bar_chart", fig, meta, gt, ext="png", dpi=150)


def gen_case_05_single_bar_negative_despined(out_root: Path) -> Path:
    """Single-series vertical bar chart with positive & negative values + open L-frame axes (no top/right spines)."""
    _configure_fonts()
    fig, ax = plt.subplots(figsize=(6.8, 4.5))
    xs = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
    ys = np.array([18.0, 34.0, -14.0, -26.0, 29.0, 41.0])

    ax.bar(xs, ys, width=5.5, color="#31a354", label="Delta Score")
    ax.axhline(0.0, color="#333333", lw=1.0)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlim(2.0, 68.0)
    ax.set_ylim(-40.0, 50.0)
    ax.set_xticks([10, 20, 30, 40, 50, 60])
    ax.set_yticks([-40, -20, 0, 20, 40])
    ax.set_xlabel("Dose (mg)")
    ax.set_ylabel("Change (units)")
    ax.set_title("Despined Positive/Negative Bars")
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()

    meta = {
        "title": "Despined Positive/Negative Bars",
        "chart_type": "vertical_bar",
        "x_axis": {
            "label": "Dose (mg)",
            "type": "linear",
            "range": [2, 68],
            "ticks": [10, 20, 30, 40, 50, 60],
        },
        "y_axis": {
            "label": "Change (units)",
            "type": "linear",
            "range": [-40, 50],
            "ticks": [-40, -20, 0, 20, 40],
        },
        "series": [
            {"name": "Delta Score", "color": "#31a354", "type": "bar"},
        ],
    }
    gt = {
        "case": "05_single_bar_negative_despined",
        "chart_type": "bar",
        "y_mode": "linear",
        "series": {
            "Delta Score": {"x": xs.tolist(), "y": ys.tolist()},
        },
    }
    return _save_case(out_root / "05_single_bar_negative_despined", fig, meta, gt, ext="png", dpi=150)


def gen_case_06_jpeg_noisy_close_colors(out_root: Path) -> Path:
    """Low-res JPEG with compression artifacts, similar colors, and generic named colors in meta.json."""
    _configure_fonts()
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    x = np.linspace(0.0, 10.0, 160)
    y1 = 0.8 * x + 1.5 * np.sin(1.2 * x) + 1.0
    y2 = 0.5 * x + 2.0 * np.cos(0.9 * x) + 3.0

    # Rendered colors are muted matplotlib colors, while meta.json uses generic names "blue" / "red"
    ax.plot(x, y1, color="#1f77b4", lw=2.2, label="Model Blue")
    ax.plot(x, y2, color="#d62728", lw=2.2, label="Model Red")

    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 12.0)
    ax.set_xticks([0, 2, 4, 6, 8, 10])
    ax.set_yticks([0, 3, 6, 9, 12])
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Metric")
    ax.set_title("JPEG Artifacts & Generic Color Names")
    ax.grid(True, alpha=0.4)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()

    meta = {
        "title": "JPEG Artifacts & Generic Color Names",
        "x_label": "Epoch",
        "y_label": "Metric",
        "x_type": "linear",
        "y_type": "linear",
        "x_ticks": [0, 2, 4, 6, 8, 10],
        "y_ticks": [0, 3, 6, 9, 12],
        "x_range": [0, 10],
        "y_range": [0, 12],
        "series": [
            {"name": "Model Blue", "color": "blue", "type": "line"},
            {"name": "Model Red", "color": "red", "type": "line"},
        ],
    }
    gt = {
        "case": "06_jpeg_noisy_close_colors",
        "chart_type": "line",
        "y_mode": "linear",
        "series": {
            "Model Blue": {"x": x.tolist(), "y": y1.tolist()},
            "Model Red": {"x": x.tolist(), "y": y2.tolist()},
        },
    }
    return _save_case(
        out_root / "06_jpeg_noisy_close_colors",
        fig,
        meta,
        gt,
        ext="jpg",
        dpi=110,
        jpeg_quality=55,
    )


def gen_case_07_chinese_height_ratio_percent(out_root: Path) -> Path:
    """Chinese labels/legend, height-ratio in [0, 100]%, Chinese meta.json keys."""
    _configure_fonts()
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    x = np.linspace(20.0, 80.0, 200)
    y1 = 15.0 + 70.0 / (1.0 + np.exp(-0.12 * (x - 45.0)))
    y2 = 80.0 - 65.0 / (1.0 + np.exp(-0.10 * (x - 55.0)))

    ax.plot(x, y1, color="#009e73", lw=2.3, label="吸附率")
    ax.plot(x, y2, color="#cc79a7", lw=2.3, label="脱附率")

    ax.set_xlim(20.0, 80.0)
    ax.set_ylim(0.0, 100.0)
    ax.set_xticks([20, 35, 50, 65, 80])
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("温度 (℃)")
    ax.set_ylabel("相对高度比例 (%)")
    ax.set_title("温控吸附与脱附曲线")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="center right", frameon=True)
    fig.tight_layout()

    meta = {
        "标题": "温控吸附与脱附曲线",
        "图表类型": "折线图",
        "横轴": {
            "名称": "温度 (℃)",
            "类型": "线性轴",
            "范围": [20, 80],
            "刻度": [20, 35, 50, 65, 80],
        },
        "纵轴": {
            "名称": "相对高度比例 (%)",
            "类型": "坐标框高度比例",
            "范围": [0, 100],
            "刻度": [0, 25, 50, 75, 100],
        },
        "系列": [
            {"名称": "吸附率", "颜色": "#009e73", "类型": "折线"},
            {"名称": "脱附率", "颜色": "#cc79a7", "类型": "折线"},
        ],
    }
    gt = {
        "case": "07_chinese_height_ratio_percent",
        "chart_type": "line",
        "y_mode": "height_ratio",
        "series": {
            "吸附率": {"x": x.tolist(), "y": y1.tolist()},
            "脱附率": {"x": x.tolist(), "y": y2.tolist()},
        },
    }
    return _save_case(out_root / "07_chinese_height_ratio_percent", fig, meta, gt, ext="png", dpi=150)


def gen_case_08_black_and_dashed_lines(out_root: Path) -> Path:
    """Black solid curve + crimson dashed curve — tests black curve vs black spines & dashed gap bridging."""
    _configure_fonts()
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    x = np.linspace(0.0, 12.0, 220)
    y1 = 3.0 + 4.0 * np.sin(0.55 * x) + 0.25 * x
    y2 = 8.5 - 3.0 * np.cos(0.45 * x) - 0.15 * x

    ax.plot(x, y1, color="#111111", lw=2.3, linestyle="-", label="Baseline (Black)")
    ax.plot(x, y2, color="#c0392b", lw=2.3, linestyle="--", dashes=(6, 4), label="Fit (Dashed Red)")

    ax.set_xlim(0.0, 12.0)
    ax.set_ylim(0.0, 14.0)
    ax.set_xticks([0, 2, 4, 6, 8, 10, 12])
    ax.set_yticks([0, 2, 4, 6, 8, 10, 12, 14])
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Amplitude")
    ax.set_title("Black Curve & Dashed Curve")
    ax.grid(True, color="#d8d8d8", lw=0.7)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()

    meta = {
        "title": "Black Curve & Dashed Curve",
        "chart_type": "line",
        "x_axis": {
            "label": "Frequency (Hz)",
            "type": "linear",
            "limits": [0, 12],
            "ticks": [0, 2, 4, 6, 8, 10, 12],
        },
        "y_axis": {
            "label": "Amplitude",
            "type": "linear",
            "limits": [0, 14],
            "ticks": [0, 2, 4, 6, 8, 10, 12, 14],
        },
        "series": [
            {"name": "Baseline (Black)", "color": "black", "type": "line"},
            {"name": "Fit (Dashed Red)", "color": "#c0392b", "type": "line"},
        ],
    }
    gt = {
        "case": "08_black_and_dashed_lines",
        "chart_type": "line",
        "y_mode": "linear",
        "series": {
            "Baseline (Black)": {"x": x.tolist(), "y": y1.tolist()},
            "Fit (Dashed Red)": {"x": x.tolist(), "y": y2.tolist()},
        },
    }
    return _save_case(out_root / "08_black_and_dashed_lines", fig, meta, gt, ext="png", dpi=150)


def gen_case_09_categorical_bar_chart(out_root: Path) -> Path:
    """Vertical bar chart with categorical string X ticks (['Ctrl', 'Low', 'Mid', 'High']) and no explicit x_limits."""
    _configure_fonts()
    fig, ax = plt.subplots(figsize=(6.8, 4.5))
    cats = ["Ctrl", "Low", "Mid", "High"]
    xs = np.arange(len(cats), dtype=np.float64)
    ys = np.array([24.5, 48.0, 76.5, 61.0])

    ax.bar(cats, ys, width=0.52, color="#3b7dd8", label="Nanoparticle Uptake")
    ax.set_ylim(0.0, 100.0)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Treatment Group")
    ax.set_ylabel("Uptake (%)")
    ax.set_title("Gold Nanoparticle Uptake by Dose")
    ax.grid(axis="y", linestyle="--", alpha=0.4, color="#bbbbbb")
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()

    # Intentionally omit x limits and series color to test categorical tick regression + dominant-color fallback!
    meta = {
        "title": "Gold Nanoparticle Uptake by Dose",
        "chart_type": "bar",
        "x_axis": {
            "label": "Treatment Group",
            "ticks": ["Ctrl", "Low", "Mid", "High"],
        },
        "y_axis": {
            "label": "Uptake (%)",
            "type": "linear",
            "limits": [0, 100],
            "ticks": [0, 20, 40, 60, 80, 100],
        },
        "series": [
            {"name": "Nanoparticle Uptake", "type": "bar"},
        ],
    }
    gt = {
        "case": "09_categorical_bar_chart",
        "chart_type": "bar",
        "y_mode": "linear",
        "expected_x_tick_labels": ["Ctrl", "Low", "Mid", "High"],
        "series": {
            "Nanoparticle Uptake": {"x": xs.tolist(), "y": ys.tolist()},
        },
    }
    return _save_case(out_root / "09_categorical_bar_chart", fig, meta, gt, ext="png", dpi=150)


def generate_all(out_root: Path) -> list[Path]:
    generators = [
        gen_case_01_linear_multi_crossing,
        gen_case_02_semilog_y_multi,
        gen_case_03_height_ratio_y,
        gen_case_04_grouped_bar_chart,
        gen_case_05_single_bar_negative_despined,
        gen_case_06_jpeg_noisy_close_colors,
        gen_case_07_chinese_height_ratio_percent,
        gen_case_08_black_and_dashed_lines,
        gen_case_09_categorical_bar_chart,
    ]
    paths = []
    for gen in generators:
        p = gen(out_root)
        paths.append(p)
        print(f"[synth_bench] Generated {p.name}")
    return paths


if __name__ == "__main__":
    root = Path(__file__).resolve().parent / "cases"
    generate_all(root)

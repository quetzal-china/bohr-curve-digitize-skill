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


def gen_case_10_thin_vertical_sticks(out_root: Path) -> Path:
    """1-2px wide vertical stick/stem plot (竖棒图) with 12 XRD/spectrum sticks of varying heights."""
    _configure_fonts()
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    xs = np.array([15.0, 21.5, 28.0, 33.5, 39.0, 44.5, 51.0, 57.5, 64.0, 71.0, 78.5, 86.0])
    ys = np.array([18.0, 45.0, 92.0, 28.0, 64.0, 12.0, 81.0, 36.0, 55.0, 22.0, 73.0, 31.0])

    ax.vlines(xs, 0.0, ys, colors="#c0392b", linewidth=0.9, label="XRD Peaks")
    ax.set_xlim(10.0, 95.0)
    ax.set_ylim(0.0, 100.0)
    ax.set_xticks([10, 30, 50, 70, 90])
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("2-Theta (deg)")
    ax.set_ylabel("Relative Intensity (%)")
    ax.set_title("Thin Vertical Stick Spectrum (XRD)")
    ax.grid(axis="y", linestyle="--", alpha=0.4, color="#cccccc")
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()

    meta = {
        "标题": "Thin Vertical Stick Spectrum (XRD)",
        "图表类型": "竖棒图",
        "横轴名称": "2-Theta (deg)",
        "横轴范围": [10, 95],
        "横轴刻度": [10, 30, 50, 70, 90],
        "纵轴名称": "Relative Intensity (%)",
        "纵轴范围": [0, 100],
        "纵轴刻度": [0, 20, 40, 60, 80, 100],
        "竖棒": [
            {"名称": "XRD Peaks", "颜色": "#c0392b", "类型": "竖棒"},
        ],
    }
    gt = {
        "case": "10_thin_vertical_sticks",
        "chart_type": "bar",
        "y_mode": "linear",
        "series": {
            "XRD Peaks": {"x": xs.tolist(), "y": ys.tolist()},
        },
    }
    return _save_case(out_root / "10_thin_vertical_sticks", fig, meta, gt, ext="png", dpi=150)


def gen_case_11_inward_ticks_and_log_minor(out_root: Path) -> Path:
    """Origin/MATLAB style inward ticks + semi-log Y axis with dense minor ticks + Unicode/LaTeX ticks in meta.json."""
    from matplotlib.ticker import LogLocator

    _configure_fonts()
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    x = np.linspace(0.0, 50.0, 220)
    y1 = 0.04 * np.exp(0.13 * x)
    y2 = 60.0 * np.exp(-0.11 * x) + 0.05

    ax.semilogy(x, y1, color="#1b9e77", lw=2.2, label="Forward")
    ax.semilogy(x, y2, color="#d95f02", lw=2.2, label="Reverse")

    # Deliberately add slight padding around major ticks so inward tick regression MUST work!
    ax.set_xlim(-4.0, 54.0)
    ax.set_ylim(5e-3, 2.2e2)
    ax.set_xticks([0, 10, 20, 30, 40, 50])
    ax.set_yticks([1e-2, 1e-1, 1e0, 1e1, 1e2])
    ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=40))
    ax.tick_params(which="major", direction="in", length=6, width=1.1, top=True, right=True)
    ax.tick_params(which="minor", direction="in", length=3, width=0.8, top=True, right=True)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Conductivity (S/m)")
    ax.set_title("Inward Ticks & Semi-Log Minor Ticks")
    ax.legend(loc="lower center", frameon=True)
    fig.tight_layout()

    # Omit explicit limits; supply LaTeX + Unicode superscript/minus ticks!
    meta = {
        "title": "Inward Ticks & Semi-Log Minor Ticks",
        "chart_type": "line",
        "x_axis": {
            "label": "Time (s)",
            "type": "linear",
            "ticks": ["0", "10", "20", "30", "40", "50"],
        },
        "y_axis": {
            "label": "Conductivity (S/m)",
            "type": "log10",
            "ticks": ["$10^{-2}$", "10⁻¹", "10⁰", "10¹", "$10^{2}$"],
        },
        "series": [
            {"name": "Forward", "color": "#1b9e77", "type": "line"},
            {"name": "Reverse", "color": "#d95f02", "type": "line"},
        ],
    }
    gt = {
        "case": "11_inward_ticks_and_log_minor",
        "chart_type": "line",
        "y_mode": "log10",
        "series": {
            "Forward": {"x": x.tolist(), "y": y1.tolist()},
            "Reverse": {"x": x.tolist(), "y": y2.tolist()},
        },
    }
    return _save_case(out_root / "11_inward_ticks_and_log_minor", fig, meta, gt, ext="png", dpi=150)


def gen_case_12_thin_yellow_1px_and_sharp_peak(out_root: Path) -> Path:
    """1px anti-aliased yellow + cyan curves with a sharp narrow spectroscopic peak."""
    _configure_fonts()
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    x = np.linspace(0.0, 100.0, 400)
    # Sharp narrow spectroscopic peak + gentle baseline
    y_yellow = 14.0 + 72.0 * np.exp(-((x - 42.0) / 2.2) ** 2) + 28.0 * np.exp(-((x - 75.0) / 4.0) ** 2)
    y_cyan = 22.0 + 55.0 * np.exp(-((x - 60.0) / 3.0) ** 2) + 0.15 * x

    ax.plot(x, y_yellow, color="#e6b800", lw=0.75, label="Yellow Peak")
    ax.plot(x, y_cyan, color="#00bcd4", lw=0.75, label="Cyan Peak")

    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 100.0)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Raman Shift (cm-1)")
    ax.set_ylabel("Counts")
    ax.set_title("1px Yellow & Cyan Sharp Spectroscopic Peaks")
    ax.grid(True, linestyle=":", alpha=0.45, color="#c8c8c8")
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()

    meta = {
        "title": "1px Yellow & Cyan Sharp Spectroscopic Peaks",
        "chart_type": "line",
        "x_axis": {"label": "Raman Shift (cm-1)", "limits": [0, 100], "ticks": [0, 20, 40, 60, 80, 100]},
        "y_axis": {"label": "Counts", "limits": [0, 100], "ticks": [0, 20, 40, 60, 80, 100]},
        "series": [
            {"name": "Yellow Peak", "color": "#e6b800", "type": "line"},
            {"name": "Cyan Peak", "color": "#00bcd4", "type": "line"},
        ],
    }
    gt = {
        "case": "12_thin_yellow_1px_and_sharp_peak",
        "chart_type": "line",
        "y_mode": "linear",
        "series": {
            "Yellow Peak": {"x": x.tolist(), "y": y_yellow.tolist()},
            "Cyan Peak": {"x": x.tolist(), "y": y_cyan.tolist()},
        },
    }
    return _save_case(out_root / "12_thin_yellow_1px_and_sharp_peak", fig, meta, gt, ext="png", dpi=150)


def gen_case_13_tinted_grid_and_float_colors(out_root: Path) -> Path:
    """Seaborn darkgrid-style tinted panel (#eaeaf2) with white gridlines, [0..1] float RGB colors, and quoted series names."""
    _configure_fonts()
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    ax.set_facecolor("#eaeaf2")
    for sp in ax.spines.values():
        sp.set_visible(False)

    x = np.linspace(0.0, 20.0, 200)
    y1 = 10.0 + 3.2 * x + 6.0 * np.sin(0.5 * x)
    y2 = 75.0 - 2.4 * x + 5.0 * np.cos(0.6 * x)

    ax.plot(x, y1, color=(1.0, 0.0, 0.0), lw=2.3, label='Sample "A"')
    ax.plot(x, y2, color=(0.0, 0.0, 1.0), lw=2.3, label='Sample "B"')

    ax.set_xlim(0.0, 20.0)
    ax.set_ylim(0.0, 100.0)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.tick_params(length=0)
    ax.grid(True, color="white", lw=1.4)
    ax.set_axisbelow(True)
    ax.set_xlabel("Cycle")
    ax.set_ylabel("Retention (%)")
    ax.set_title("Tinted Darkgrid Panel & Float RGB")
    ax.legend(loc="lower center", frameon=True, facecolor="white", edgecolor="#cccccc")
    fig.tight_layout()

    # Wrapped root + list axes + float [0..1] RGB + double-quoted series names!
    meta = {
        "chart": {
            "title": "Tinted Darkgrid Panel & Float RGB",
            "chart_type": "line",
            "axes": [
                {"axis": "x", "label": "Cycle", "limits": [0, 20], "ticks": [0, 5, 10, 15, 20]},
                {"axis": "y", "label": "Retention", "unit": "%", "limits": [0, 100], "ticks": [0, 25, 50, 75, 100]},
            ],
            "datasets": [
                {"name": 'Sample "A"', "color": [1.0, 0.0, 0.0], "type": "line"},
                {"name": 'Sample "B"', "color": [0.0, 0.0, 1.0], "type": "line"},
            ],
        }
    }
    gt = {
        "case": "13_tinted_grid_and_float_colors",
        "chart_type": "line",
        "y_mode": "linear",
        "series": {
            'Sample "A"': {"x": x.tolist(), "y": y1.tolist()},
            'Sample "B"': {"x": x.tolist(), "y": y2.tolist()},
        },
    }
    return _save_case(out_root / "13_tinted_grid_and_float_colors", fig, meta, gt, ext="png", dpi=150)


def gen_case_14_hollow_bars_and_value_labels(out_root: Path) -> Path:
    """Outlined/hollow bars + numeric value labels inside grid cells (verifying legend masker ignores value-labeled grid cells)."""
    _configure_fonts()
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    xs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    ys = np.array([28.5, 52.0, 74.5, 41.0, 66.0])

    ax.bar(xs, ys, width=0.52, facecolor="none", edgecolor="#1f77b4", linewidth=2.2, label="Hollow Bars")
    for xv, yv in zip(xs, ys):
        ax.text(xv, yv + 2.5, f"{yv:.1f}", ha="center", va="bottom", fontsize=9.5, color="#222222")

    ax.set_xlim(0.2, 5.8)
    ax.set_ylim(0.0, 100.0)
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Group")
    ax.set_ylabel("Score")
    ax.set_title("Hollow Outlined Bars with Value Labels")
    ax.grid(True, color="#cccccc", lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()

    meta = {
        "title": "Hollow Outlined Bars with Value Labels",
        "chart_type": "bar",
        "x_axis": {"label": "Group", "limits": [0.2, 5.8], "ticks": [1, 2, 3, 4, 5]},
        "y_axis": {"label": "Score", "limits": [0, 100], "ticks": [0, 20, 40, 60, 80, 100]},
        "series": [
            {"name": "Hollow Bars", "color": "#1f77b4", "type": "bar"},
        ],
    }
    gt = {
        "case": "14_hollow_bars_and_value_labels",
        "chart_type": "bar",
        "y_mode": "linear",
        "series": {
            "Hollow Bars": {"x": xs.tolist(), "y": ys.tolist()},
        },
    }
    return _save_case(out_root / "14_hollow_bars_and_value_labels", fig, meta, gt, ext="png", dpi=150)


def gen_case_15_reversed_x_ftir(out_root: Path) -> Path:
    """Decreasing FTIR X-axis (4000 -> 400 cm^-1, ticks-only with padding) and asymmetric peaks at 3400 & 1650."""
    _configure_fonts()
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    x = np.linspace(400.0, 4000.0, 360)
    # Asymmetric transmittance spectrum: broad O-H dip at 3400, sharp C=O dip at 1650, minor C-O dip at 1080
    y = (
        92.0
        - 58.0 * np.exp(-((x - 3400.0) / 170.0) ** 2)
        - 74.0 * np.exp(-((x - 1650.0) / 65.0) ** 2)
        - 32.0 * np.exp(-((x - 1080.0) / 90.0) ** 2)
    )

    ax.plot(x, y, color="#1f77b4", lw=2.2, label="FTIR Spectrum")
    ax.set_xlim(4200.0, 250.0)  # Reversed & padded so ticks-only regression MUST preserve decreasing order!
    ax.set_ylim(0.0, 100.0)
    ax.set_xticks([4000, 3000, 2000, 1000, 400])
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Wavenumber (cm-1)")
    ax.set_ylabel("Transmittance (%)")
    ax.set_title("Reversed-X FTIR Spectrum")
    ax.grid(True, linestyle="--", alpha=0.4, color="#cccccc")
    ax.legend(loc="lower left", frameon=True)
    fig.tight_layout()

    meta = {
        "title": "Reversed-X FTIR Spectrum",
        "chart_type": "line",
        "x_axis": {
            "label": "Wavenumber (cm-1)",
            "type": "linear",
            "ticks": [4000, 3000, 2000, 1000, 400],
        },
        "y_axis": {
            "label": "Transmittance (%)",
            "type": "linear",
            "limits": [0, 100],
            "ticks": [0, 25, 50, 75, 100],
        },
        "series": [
            {"name": "FTIR Spectrum", "color": "#1f77b4", "type": "line"},
        ],
    }
    gt = {
        "case": "15_reversed_x_ftir",
        "chart_type": "line",
        "y_mode": "linear",
        "series": {
            "FTIR Spectrum": {"x": x.tolist(), "y": y.tolist()},
        },
    }
    return _save_case(out_root / "15_reversed_x_ftir", fig, meta, gt, ext="png", dpi=150)


def gen_case_16_same_color_solid_dashed(out_root: Path) -> Path:
    """Two identical black (#000000) curves — one solid, one dashed — crossing each other."""
    _configure_fonts()
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    x = np.linspace(0.0, 10.0, 240)
    y_solid = 2.0 + 0.72 * x + 0.9 * np.sin(0.8 * x)
    y_dashed = 9.2 - 0.62 * x + 0.8 * np.cos(0.7 * x)

    ax.plot(x, y_solid, color="#000000", lw=2.2, linestyle="-", label="Solid Black")
    ax.plot(x, y_dashed, color="#000000", lw=2.2, linestyle="--", dashes=(6, 5), label="Dashed Black")

    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 12.0)
    ax.set_xticks([0, 2, 4, 6, 8, 10])
    ax.set_yticks([0, 3, 6, 9, 12])
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("Signal (V)")
    ax.set_title("Same-Color Solid vs Dashed Crossing Curves")
    ax.grid(True, linestyle=":", alpha=0.45, color="#c8c8c8")
    ax.legend(loc="upper center", frameon=True)
    fig.tight_layout()

    meta = {
        "title": "Same-Color Solid vs Dashed Crossing Curves",
        "chart_type": "line",
        "x_axis": {"label": "Time (min)", "limits": [0, 10], "ticks": [0, 2, 4, 6, 8, 10]},
        "y_axis": {"label": "Signal (V)", "limits": [0, 12], "ticks": [0, 3, 6, 9, 12]},
        "series": [
            {"name": "Solid Black", "color": "#000000", "type": "line", "linestyle": "solid"},
            {"name": "Dashed Black", "color": "#000000", "type": "line", "linestyle": "dashed"},
        ],
    }
    gt = {
        "case": "16_same_color_solid_dashed",
        "chart_type": "line",
        "y_mode": "linear",
        "series": {
            "Solid Black": {"x": x.tolist(), "y": y_solid.tolist()},
            "Dashed Black": {"x": x.tolist(), "y": y_dashed.tolist()},
        },
    }
    return _save_case(out_root / "16_same_color_solid_dashed", fig, meta, gt, ext="png", dpi=150)


def gen_case_17_two_tick_log_padded(out_root: Path) -> Path:
    """Semi-log Y axis with true limits [0.5, 20] and only 2 interior labeled major ticks [1, 10] + minor ticks."""
    from matplotlib.ticker import LogLocator

    _configure_fonts()
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    x = np.linspace(0.0, 40.0, 220)
    y1 = 0.75 * np.exp(0.072 * x)
    y2 = 14.0 * np.exp(-0.068 * x) + 0.45

    ax.semilogy(x, y1, color="#1f77b4", lw=2.2, label="Growth")
    ax.semilogy(x, y2, color="#d62728", lw=2.2, label="Decay")

    ax.set_xlim(0.0, 40.0)
    ax.set_ylim(0.5, 20.0)
    ax.set_xticks([0, 10, 20, 30, 40])
    ax.set_yticks([1.0, 10.0])
    ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=40))
    ax.tick_params(axis="y", which="major", length=6, width=1.2)
    ax.tick_params(axis="y", which="minor", length=3, width=0.8)
    ax.set_xlabel("Dose (Gy)")
    ax.set_ylabel("Response (a.u.)")
    ax.set_title("2-Tick Padded Semi-Log Y Axis")
    ax.legend(loc="lower center", frameon=True)
    fig.tight_layout()

    # Intentionally omit y_axis limits and give only 2 interior major ticks [1, 10]!
    meta = {
        "title": "2-Tick Padded Semi-Log Y Axis",
        "chart_type": "line",
        "x_axis": {"label": "Dose (Gy)", "limits": [0, 40], "ticks": [0, 10, 20, 30, 40]},
        "y_axis": {"label": "Response (a.u.)", "type": "log10", "ticks": [1, 10]},
        "series": [
            {"name": "Growth", "color": "#1f77b4", "type": "line"},
            {"name": "Decay", "color": "#d62728", "type": "line"},
        ],
    }
    gt = {
        "case": "17_two_tick_log_padded",
        "chart_type": "line",
        "y_mode": "log10",
        "series": {
            "Growth": {"x": x.tolist(), "y": y1.tolist()},
            "Decay": {"x": x.tolist(), "y": y2.tolist()},
        },
    }
    return _save_case(out_root / "17_two_tick_log_padded", fig, meta, gt, ext="png", dpi=150)


def gen_case_18_touching_bars_and_lollipop_stem(out_root: Path) -> Path:
    """Touching same-color bars (width=1.0, 1 merged horizontal interval, 5 heights) + plt.stem lollipop sticks with circular heads."""
    _configure_fonts()
    fig, ax = plt.subplots(figsize=(7.6, 4.6))

    # Sub-check (a): 5 touching same-color bars with width=1.0 (1 merged horizontal interval)
    bx = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    by = np.array([24.0, 52.0, 78.0, 41.0, 66.0])
    ax.bar(bx, by, width=1.0, color="#2b8cbe", edgecolor="none", label="Touching Bars")

    # Sub-check (b): 5 plt.stem lollipop sticks with circular marker heads
    sx = np.array([7.0, 8.0, 9.0, 10.0, 11.0])
    sy = np.array([32.0, 68.0, 48.0, 84.0, 56.0])
    markerline, stemlines, _ = ax.stem(sx, sy, linefmt="-", markerfmt="o", basefmt=" ", label="Lollipop Stems")
    plt.setp(stemlines, color="#d62728", linewidth=1.6)
    plt.setp(markerline, color="#d62728", markersize=7.0)

    ax.set_xlim(0.0, 12.0)
    ax.set_ylim(0.0, 100.0)
    ax.set_xticks([1, 3, 5, 7, 9, 11])
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Channel Index")
    ax.set_ylabel("Amplitude")
    ax.set_title("Touching Bars & Lollipop Stems")
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#cccccc")
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()

    meta = {
        "title": "Touching Bars & Lollipop Stems",
        "chart_type": "bar",
        "x_axis": {"label": "Channel Index", "limits": [0, 12], "ticks": [1, 3, 5, 7, 9, 11]},
        "y_axis": {"label": "Amplitude", "limits": [0, 100], "ticks": [0, 20, 40, 60, 80, 100]},
        "series": [
            {"name": "Touching Bars", "color": "#2b8cbe", "type": "bar"},
            {"name": "Lollipop Stems", "color": "#d62728", "type": "stem"},
        ],
    }
    gt = {
        "case": "18_touching_bars_and_lollipop_stem",
        "chart_type": "bar",
        "y_mode": "linear",
        "series": {
            "Touching Bars": {"x": bx.tolist(), "y": by.tolist()},
            "Lollipop Stems": {"x": sx.tolist(), "y": sy.tolist()},
        },
    }
    return _save_case(out_root / "18_touching_bars_and_lollipop_stem", fig, meta, gt, ext="png", dpi=150)


def gen_case_19_percent_height_ratio_no_ticks(out_root: Path) -> Path:
    """Height-ratio Y-axis with type='percent', NO ticks, and empty label/unit — must recover [0, 100] scale."""
    _configure_fonts()
    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    x = np.linspace(0.0, 100.0, 220)
    y1 = 18.0 + 64.0 * np.exp(-((x - 38.0) / 18.0) ** 2) + 10.0 * np.sin(x / 16.0)
    y2 = 22.0 + 55.0 * np.exp(-((x - 68.0) / 20.0) ** 2)

    ax.plot(x, y1, color="#0072b2", lw=2.3, label="Curve Alpha")
    ax.plot(x, y2, color="#e69f00", lw=2.3, label="Curve Beta")

    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 100.0)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_yticks([])  # No Y ticks
    ax.set_xlabel("Position (mm)")
    ax.set_title("Unticked Percent Height-Ratio Plot")
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()

    # Deliberately type="percent", NO ticks, empty label, empty unit!
    meta = {
        "title": "Unticked Percent Height-Ratio Plot",
        "chart_type": "line",
        "x_axis": {"label": "Position (mm)", "limits": [0, 100], "ticks": [0, 25, 50, 75, 100]},
        "y_axis": {"type": "percent"},
        "series": [
            {"name": "Curve Alpha", "color": "#0072b2", "type": "line"},
            {"name": "Curve Beta", "color": "#e69f00", "type": "line"},
        ],
    }
    gt = {
        "case": "19_percent_height_ratio_no_ticks",
        "chart_type": "line",
        "y_mode": "height_ratio",
        "series": {
            "Curve Alpha": {"x": x.tolist(), "y": y1.tolist()},
            "Curve Beta": {"x": x.tolist(), "y": y2.tolist()},
        },
    }
    return _save_case(out_root / "19_percent_height_ratio_no_ticks", fig, meta, gt, ext="png", dpi=150)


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
        gen_case_10_thin_vertical_sticks,
        gen_case_11_inward_ticks_and_log_minor,
        gen_case_12_thin_yellow_1px_and_sharp_peak,
        gen_case_13_tinted_grid_and_float_colors,
        gen_case_14_hollow_bars_and_value_labels,
        gen_case_15_reversed_x_ftir,
        gen_case_16_same_color_solid_dashed,
        gen_case_17_two_tick_log_padded,
        gen_case_18_touching_bars_and_lollipop_stem,
        gen_case_19_percent_height_ratio_no_ticks,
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

#!/usr/bin/env python3
"""
Defensive schema-agnostic parser for S05 meta.json files.

Handles diverse English/Chinese field names, nested or flat axis layouts,
hex/RGB/CSS/matplotlib/Chinese color specifications, and linear/log/height_ratio
axis modes without hardcoding a single rigid schema.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
from typing import Any


# Extended color name table (CSS / matplotlib / common Chinese color names)
NAMED_COLORS: dict[str, tuple[int, int, int]] = {
    # Standard / matplotlib basic
    "black": (0, 0, 0),
    "k": (0, 0, 0),
    "white": (255, 255, 255),
    "w": (255, 255, 255),
    "red": (220, 38, 38),
    "r": (220, 38, 38),
    "blue": (31, 119, 180),
    "b": (31, 119, 180),
    "green": (44, 160, 44),
    "g": (44, 160, 44),
    "cyan": (23, 190, 207),
    "c": (23, 190, 207),
    "magenta": (227, 119, 194),
    "m": (227, 119, 194),
    "yellow": (230, 195, 0),
    "y": (230, 195, 0),
    "orange": (255, 127, 14),
    "purple": (148, 103, 189),
    "violet": (148, 103, 189),
    "brown": (140, 86, 75),
    "pink": (227, 119, 194),
    "gray": (127, 127, 127),
    "grey": (127, 127, 127),
    "darkgray": (70, 70, 70),
    "darkgrey": (70, 70, 70),
    "lightgray": (185, 185, 185),
    "lightgrey": (185, 185, 185),
    "navy": (0, 0, 128),
    "darkblue": (0, 51, 128),
    "lightblue": (100, 175, 230),
    "skyblue": (110, 185, 235),
    "steelblue": (70, 130, 180),
    "royalblue": (65, 105, 225),
    "teal": (0, 128, 128),
    "darkgreen": (0, 100, 0),
    "lightgreen": (120, 200, 120),
    "lime": (50, 205, 50),
    "olive": (128, 128, 0),
    "darkred": (139, 0, 0),
    "crimson": (220, 20, 60),
    "firebrick": (178, 34, 34),
    "coral": (255, 127, 80),
    "salmon": (250, 128, 114),
    "tomato": (255, 99, 71),
    "darkorange": (255, 140, 0),
    "gold": (235, 185, 0),
    "indigo": (75, 0, 130),
    "maroon": (128, 0, 0),
    "turquoise": (64, 224, 208),
    "aqua": (0, 200, 215),
    "chocolate": (210, 105, 30),
    "sienna": (160, 82, 45),
    "plum": (180, 110, 180),
    "orchid": (218, 112, 214),
    # matplotlib tab / C0-C9
    "tab:blue": (31, 119, 180),
    "c0": (31, 119, 180),
    "tab:orange": (255, 127, 14),
    "c1": (255, 127, 14),
    "tab:green": (44, 160, 44),
    "c2": (44, 160, 44),
    "tab:red": (214, 39, 40),
    "c3": (214, 39, 40),
    "tab:purple": (148, 103, 189),
    "c4": (148, 103, 189),
    "tab:brown": (140, 86, 75),
    "c5": (140, 86, 75),
    "tab:pink": (227, 119, 194),
    "c6": (227, 119, 194),
    "tab:gray": (127, 127, 127),
    "c7": (127, 127, 127),
    "tab:olive": (188, 189, 34),
    "c8": (188, 189, 34),
    "tab:cyan": (23, 190, 207),
    "c9": (23, 190, 207),
    # Chinese color names
    "红": (220, 38, 38),
    "红色": (220, 38, 38),
    "深红": (150, 20, 30),
    "暗红": (150, 20, 30),
    "酒红": (140, 20, 45),
    "粉": (227, 119, 194),
    "粉色": (227, 119, 194),
    "粉红": (235, 120, 165),
    "蓝": (31, 119, 180),
    "蓝色": (31, 119, 180),
    "深蓝": (15, 60, 140),
    "浅蓝": (100, 175, 230),
    "天蓝": (80, 170, 230),
    "青": (23, 190, 207),
    "青色": (23, 190, 207),
    "绿": (44, 160, 44),
    "绿色": (44, 160, 44),
    "深绿": (15, 110, 45),
    "浅绿": (110, 200, 110),
    "橙": (255, 127, 14),
    "橙色": (255, 127, 14),
    "橘": (255, 127, 14),
    "橘色": (255, 127, 14),
    "黄": (230, 195, 0),
    "黄色": (230, 195, 0),
    "金": (220, 175, 20),
    "金色": (220, 175, 20),
    "紫": (148, 103, 189),
    "紫色": (148, 103, 189),
    "深紫": (95, 50, 145),
    "棕": (140, 86, 75),
    "棕色": (140, 86, 75),
    "褐": (140, 86, 75),
    "褐色": (140, 86, 75),
    "黑": (0, 0, 0),
    "黑色": (0, 0, 0),
    "灰": (127, 127, 127),
    "灰色": (127, 127, 127),
    "深灰": (70, 70, 70),
    "浅灰": (180, 180, 180),
}


@dataclass
class AxisSpec:
    name: str = ""
    mode: str = "linear"  # "linear" | "log10" | "height_ratio"
    ticks: list[float] = field(default_factory=list)
    tick_labels: list[str] = field(default_factory=list)
    limits: tuple[float, float] | None = None
    explicit_limits: bool = False
    unit: str = ""
    pixel_ticks: list[tuple[float, float]] = field(default_factory=list)  # optional (pixel, value) hints
    is_categorical: bool = False


@dataclass
class SeriesSpec:
    name: str
    color_rgb: tuple[int, int, int]
    color_hex: str
    color_raw: str
    is_named_color: bool = False
    color_omitted: bool = False
    chart_type: str = "line"  # "line" | "bar"
    linestyle: str = "solid"


@dataclass
class PlotMeta:
    title: str = ""
    chart_type: str = "line"  # "line" | "bar" | "mixed"
    x_axis: AxisSpec = field(default_factory=AxisSpec)
    y_axis: AxisSpec = field(default_factory=AxisSpec)
    series: list[SeriesSpec] = field(default_factory=list)
    plot_box_hint: tuple[float, float, float, float] | None = None  # (x_left, x_right, y_top, y_bottom)
    raw: dict[str, Any] = field(default_factory=dict)


def rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    r, g, b = (max(0, min(255, int(round(c)))) for c in rgb)
    return f"#{r:02x}{g:02x}{b:02x}"


def parse_color(val: Any) -> tuple[tuple[int, int, int], str, bool]:
    """
    Parse hex, RGB tuple/list, rgb(...) string, CSS/matplotlib/Chinese color name.
    Returns (rgb_tuple, hex_str, is_generic_named_color).
    """
    if isinstance(val, (list, tuple)) and len(val) >= 3:
        nums = [float(v) for v in val[:3]]
        if all(0.0 <= n <= 1.0 for n in nums) and any(0.0 < n < 1.0 for n in nums):
            rgb = tuple(int(round(n * 255)) for n in nums)
        else:
            rgb = tuple(int(round(max(0, min(255, n)))) for n in nums)
        return (rgb[0], rgb[1], rgb[2]), rgb_to_hex(rgb), False

    if isinstance(val, dict):
        if all(k in val for k in ("r", "g", "b")):
            return parse_color([val["r"], val["g"], val["b"]])
        for k in ("hex", "color", "value", "rgb"):
            if k in val:
                return parse_color(val[k])

    s = str(val or "").strip()
    if not s:
        return (31, 119, 180), "#1f77b4", True

    # rgb(r, g, b) or rgba(...)
    m_rgb = re.match(
        r"rgba?\s*\(\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)", s, flags=re.IGNORECASE
    )
    if m_rgb:
        return parse_color([float(m_rgb.group(1)), float(m_rgb.group(2)), float(m_rgb.group(3))])

    # Hex string: #rrggbb, rrggbb, #rgb, #rrggbbaa
    s_hex = s[1:] if s.startswith("#") else s
    if re.fullmatch(r"[0-9a-fA-F]{6}", s_hex):
        rgb = (int(s_hex[0:2], 16), int(s_hex[2:4], 16), int(s_hex[4:6], 16))
        return rgb, rgb_to_hex(rgb), False
    if re.fullmatch(r"[0-9a-fA-F]{8}", s_hex):
        rgb = (int(s_hex[0:2], 16), int(s_hex[2:4], 16), int(s_hex[4:6], 16))
        return rgb, rgb_to_hex(rgb), False
    if re.fullmatch(r"[0-9a-fA-F]{3}", s_hex):
        rgb = (int(s_hex[0] * 2, 16), int(s_hex[1] * 2, 16), int(s_hex[2] * 2, 16))
        return rgb, rgb_to_hex(rgb), False

    # Lookup named color (exact or cleaned)
    key = s.lower().replace("_", "").replace("-", "").replace(" ", "")
    if s.lower() in NAMED_COLORS:
        rgb = NAMED_COLORS[s.lower()]
        return rgb, rgb_to_hex(rgb), True
    if key in NAMED_COLORS:
        rgb = NAMED_COLORS[key]
        return rgb, rgb_to_hex(rgb), True
    if s in NAMED_COLORS:
        rgb = NAMED_COLORS[s]
        return rgb, rgb_to_hex(rgb), True

    # Fallback via matplotlib.colors if installed
    try:
        import matplotlib.colors as mcolors

        rgba = mcolors.to_rgba(s)
        rgb = (int(round(rgba[0] * 255)), int(round(rgba[1] * 255)), int(round(rgba[2] * 255)))
        return rgb, rgb_to_hex(rgb), True
    except Exception:
        pass

    # Substring match on Chinese/English named colors
    for cname, rgb in sorted(NAMED_COLORS.items(), key=lambda kv: -len(kv[0])):
        if len(cname) >= 2 and cname in key:
            return rgb, rgb_to_hex(rgb), True

    return (31, 119, 180), "#1f77b4", True


def parse_numeric_token(tok: Any) -> float | None:
    """Parse numeric tick value from number, '10^2', '10^{-2}', '1e-3', '50%', etc."""
    if isinstance(tok, (int, float)) and not isinstance(tok, bool):
        val = float(tok)
        return val if math.isfinite(val) else None
    if isinstance(tok, dict):
        for k in ("value", "val", "num", "coord", "v", "label"):
            if k in tok:
                res = parse_numeric_token(tok[k])
                if res is not None:
                    return res
        return None
    s = str(tok or "").strip()
    if not s:
        return None
    # Handle unicode minus and spaces
    s = s.replace("\u2212", "-").replace("−", "-").replace(",", "").strip()
    # Handle 10^k or 10^{k} or 10**k
    m_pow = re.fullmatch(r"10\s*(?:\^|\*\*)\s*\{?\s*([+-]?\d+(?:\.\d+)?)\s*\}?", s)
    if m_pow:
        return 10.0 ** float(m_pow.group(1))
    # Handle a x 10^k
    m_sci = re.fullmatch(
        r"([+-]?\d+(?:\.\d+)?)\s*[x×*]\s*10\s*(?:\^|\*\*)\s*\{?\s*([+-]?\d+)\s*\}?",
        s,
        flags=re.IGNORECASE,
    )
    if m_sci:
        return float(m_sci.group(1)) * (10.0 ** float(m_sci.group(2)))
    # Strip trailing % if numeric
    s_clean = s[:-1].strip() if s.endswith("%") else s
    try:
        val = float(s_clean)
        return val if math.isfinite(val) else None
    except ValueError:
        return None


def normalize_axis_mode(val: Any, label: str = "", ticks: list[float] | None = None) -> str:
    s = str(val or "").strip().lower()
    if any(
        k in s
        for k in (
            "ratio",
            "relative",
            "height",
            "norm",
            "fraction",
            "proportion",
            "percent",
            "frame",
            "box",
            "比例",
            "高度",
            "相对",
            "归一",
            "百分",
        )
    ):
        return "height_ratio"
    if any(k in s for k in ("log", "对数")):
        return "log10"
    if any(k in s for k in ("lin", "线性", "normal", "numeric", "scalar")):
        return "linear"

    # Heuristic fallback if mode omitted: check label for height ratio keywords
    lbl = label.lower()
    if any(k in lbl for k in ("height ratio", "box height", "高度比例", "坐标框高度")):
        return "height_ratio"
    # Check if ticks are strictly positive geometric powers of 10 (e.g. 0.01, 0.1, 1, 10, 100)
    if ticks and len(ticks) >= 4 and all(t > 0 for t in ticks):
        sorted_t = sorted(ticks)
        ratios = [sorted_t[i + 1] / sorted_t[i] for i in range(len(sorted_t) - 1)]
        if all(abs(r - 10.0) < 0.05 for r in ratios):
            return "log10"
    return "linear"


def normalize_chart_type(val: Any) -> str:
    s = str(val or "").strip().lower()
    if any(
        k in s
        for k in (
            "bar",
            "column",
            "hist",
            "stem",
            "stick",
            "vbar",
            "竖棒",
            "柱",
            "条形",
        )
    ):
        return "bar"
    if any(k in s for k in ("line", "curve", "折线", "曲线", "scatter", "plot")):
        return "line"
    return "line"


def _first_present(d: dict[str, Any], keys: tuple[str, ...], default: Any = None) -> Any:
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    # Case-insensitive fallback
    lower_map = {str(k).lower(): v for k, v in d.items() if v is not None}
    for k in keys:
        if k.lower() in lower_map:
            return lower_map[k.lower()]
    return default


def _parse_axis(raw: dict[str, Any], axis_char: str) -> AxisSpec:
    ax_upper = axis_char.upper()
    ax_lower = axis_char.lower()
    zh_names = ("横轴", "x轴", "X轴") if ax_lower == "x" else ("纵轴", "y轴", "Y轴")

    # Find nested axis dict if present
    sub: dict[str, Any] = {}
    candidate_keys = (
        f"{ax_lower}_axis",
        f"{ax_lower}axis",
        f"axis_{ax_lower}",
        ax_lower,
        ax_upper,
        *zh_names,
    )
    for parent in (raw, raw.get("axes", {}) if isinstance(raw.get("axes"), dict) else {}):
        if not isinstance(parent, dict):
            continue
        found = _first_present(parent, candidate_keys)
        if isinstance(found, dict):
            sub = found
            break

    # Helper that checks nested axis dict first, then flat top-level prefixed keys
    def get_ax(sub_keys: tuple[str, ...], flat_suffixes: tuple[str, ...], default: Any = None) -> Any:
        if sub:
            val = _first_present(sub, sub_keys)
            if val is not None:
                return val
        flat_keys = tuple(f"{ax_lower}_{sfx}" for sfx in flat_suffixes) + tuple(
            f"{ax_lower}{sfx}" for sfx in flat_suffixes
        )
        return _first_present(raw, flat_keys, default)

    label = str(
        get_ax(("label", "name", "title", "text", "名称", "轴名称", "标签"), ("label", "name", "title"), "")
        or ""
    ).strip()
    unit = str(get_ax(("unit", "units", "单位"), ("unit",), "") or "").strip()

    # Ticks (numeric or categorical string labels)
    raw_ticks = get_ax(
        ("ticks", "tick_values", "major_ticks", "values", "categories", "刻度", "坐标刻度", "类别"),
        ("ticks", "tick_values", "categories"),
        [],
    )
    raw_tick_labels = get_ax(
        ("tick_labels", "ticklabels", "labels", "category_labels", "刻度标签", "类别标签"),
        ("tick_labels", "labels", "categories"),
        [],
    )

    ticks: list[float] = []
    tick_labels: list[str] = []
    pixel_ticks: list[tuple[float, float]] = []
    is_categorical = False

    if isinstance(raw_ticks, list) and len(raw_ticks) > 0:
        parsed_nums = [parse_numeric_token(item) for item in raw_ticks]
        non_numeric_count = sum(1 for n in parsed_nums if n is None)
        if non_numeric_count > 0:
            # Categorical string ticks (e.g. ["Ctrl", "Low", "Mid", "High"])
            is_categorical = True
            for idx, item in enumerate(raw_ticks):
                ticks.append(float(idx))
                if isinstance(raw_tick_labels, list) and idx < len(raw_tick_labels):
                    tick_labels.append(str(raw_tick_labels[idx]))
                elif isinstance(item, dict) and "label" in item:
                    tick_labels.append(str(item["label"]))
                else:
                    tick_labels.append(str(item))
                if isinstance(item, dict):
                    px = _first_present(item, ("pixel", "px", "pos", "position", ax_lower))
                    if px is not None and parse_numeric_token(px) is not None:
                        pixel_ticks.append((float(parse_numeric_token(px)), float(idx)))
        else:
            for idx, (item, num) in enumerate(zip(raw_ticks, parsed_nums)):
                assert num is not None
                ticks.append(num)
                if isinstance(raw_tick_labels, list) and idx < len(raw_tick_labels):
                    lbl = str(raw_tick_labels[idx])
                    tick_labels.append(lbl)
                    if parse_numeric_token(lbl) is None and lbl.strip():
                        is_categorical = True
                elif isinstance(item, dict) and "label" in item:
                    lbl = str(item["label"])
                    tick_labels.append(lbl)
                    if parse_numeric_token(lbl) is None and lbl.strip():
                        is_categorical = True
                else:
                    tick_labels.append(str(item) if not isinstance(item, dict) else f"{num:g}")
                if isinstance(item, dict):
                    px = _first_present(item, ("pixel", "px", "pos", "position", ax_lower))
                    if px is not None and parse_numeric_token(px) is not None:
                        pixel_ticks.append((float(parse_numeric_token(px)), num))
    elif isinstance(raw_tick_labels, list) and len(raw_tick_labels) > 0:
        is_categorical = True
        for idx, lbl in enumerate(raw_tick_labels):
            ticks.append(float(idx))
            tick_labels.append(str(lbl))

    # Mode
    raw_mode = get_ax(
        ("type", "scale", "mode", "axis_type", "kind", "类型", "轴类型", "尺度"),
        ("type", "scale", "mode", "axis_type"),
        "",
    )
    mode = normalize_axis_mode(raw_mode, label=label, ticks=ticks)
    if ax_lower == "x":
        # Task spec states X-axis is linear
        mode = "linear"

    # Explicit limits / range
    limits: tuple[float, float] | None = None
    explicit_limits = False
    raw_range = get_ax(
        ("limits", "range", "lim", "bounds", "domain", "span", "范围", "区间"),
        ("limits", "range", "lim", "bounds"),
        None,
    )
    if isinstance(raw_range, (list, tuple)) and len(raw_range) >= 2:
        lo = parse_numeric_token(raw_range[0])
        hi = parse_numeric_token(raw_range[1])
        if lo is not None and hi is not None and lo != hi:
            limits = (lo, hi)
            explicit_limits = True
    elif isinstance(raw_range, dict):
        lo = parse_numeric_token(_first_present(raw_range, ("min", "low", "start", "from", "最小")))
        hi = parse_numeric_token(_first_present(raw_range, ("max", "high", "end", "to", "最大")))
        if lo is not None and hi is not None and lo != hi:
            limits = (lo, hi)
            explicit_limits = True
    else:
        lo = parse_numeric_token(get_ax(("min", "low", "start", "vmin", "最小", "最小值"), ("min", "low", "start")))
        hi = parse_numeric_token(get_ax(("max", "high", "end", "vmax", "最大", "最大值"), ("max", "high", "end")))
        if lo is not None and hi is not None and lo != hi:
            limits = (lo, hi)
            explicit_limits = True

    # Fallback limits for height_ratio or from ticks
    if limits is None:
        if mode == "height_ratio":
            if "%" in unit or "%" in label or "percent" in label.lower() or "百分" in label:
                limits = (0.0, 100.0)
            elif ticks and len(ticks) >= 2:
                limits = (min(ticks), max(ticks))
            else:
                limits = (0.0, 1.0)
            explicit_limits = True
        elif len(ticks) >= 2:
            limits = (min(ticks), max(ticks))
            explicit_limits = False
        else:
            limits = (0.0, 1.0)
            explicit_limits = False

    # Ensure ticks are sorted ascending if present
    if ticks:
        paired = sorted(zip(ticks, tick_labels), key=lambda p: p[0])
        ticks = [p[0] for p in paired]
        tick_labels = [p[1] for p in paired]

    return AxisSpec(
        name=label,
        mode=mode,
        ticks=ticks,
        tick_labels=tick_labels,
        limits=limits,
        explicit_limits=explicit_limits,
        unit=unit,
        pixel_ticks=pixel_ticks,
        is_categorical=is_categorical,
    )


def _parse_series(raw: dict[str, Any], default_chart_type: str) -> list[SeriesSpec]:
    raw_series = _first_present(
        raw,
        ("series", "curves", "data_series", "lines", "bars", "items", "legend", "系列", "数据系列"),
        [],
    )
    default_palette = [
        "#1f77b4",
        "#d62728",
        "#2ca02c",
        "#ff7f0e",
        "#9467bd",
        "#8c564b",
        "#e377c2",
        "#17becf",
    ]
    specs: list[SeriesSpec] = []

    if isinstance(raw_series, dict):
        items = []
        for k, v in raw_series.items():
            if isinstance(v, dict):
                entry = dict(v)
                entry.setdefault("name", k)
                items.append(entry)
            else:
                items.append({"name": k, "color": v})
        raw_series = items

    if not isinstance(raw_series, list):
        raw_series = []

    for idx, item in enumerate(raw_series):
        if isinstance(item, str):
            rgb, hx, _ = parse_color(default_palette[idx % len(default_palette)])
            specs.append(
                SeriesSpec(
                    name=item,
                    color_rgb=rgb,
                    color_hex=hx,
                    color_raw="",
                    is_named_color=True,
                    color_omitted=True,
                    chart_type=default_chart_type,
                )
            )
            continue
        if not isinstance(item, dict):
            continue

        name = str(
            _first_present(item, ("name", "label", "series", "id", "title", "名称", "系列名称"), f"series_{idx + 1}")
        ).strip()
        color_raw_val = _first_present(
            item,
            ("color", "hex", "rgb", "colour", "stroke", "fill", "line_color", "bar_color", "颜色"),
            None,
        )
        color_omitted = color_raw_val is None or (isinstance(color_raw_val, str) and not color_raw_val.strip())
        if color_omitted:
            rgb, hx, _ = parse_color(default_palette[idx % len(default_palette)])
            is_named = True
            color_raw_str = ""
        else:
            rgb, hx, is_named = parse_color(color_raw_val)
            color_raw_str = str(color_raw_val)
        s_type_raw = _first_present(
            item,
            ("type", "chart_type", "kind", "plot_type", "geom", "类型", "图表类型"),
            default_chart_type,
        )
        s_type = normalize_chart_type(s_type_raw) if s_type_raw else default_chart_type
        linestyle = str(_first_present(item, ("linestyle", "line_style", "style", "dash", "线型"), "solid") or "solid")
        specs.append(
            SeriesSpec(
                name=name,
                color_rgb=rgb,
                color_hex=hx,
                color_raw=color_raw_str,
                is_named_color=is_named,
                color_omitted=color_omitted,
                chart_type=s_type,
                linestyle=linestyle,
            )
        )

    if not specs:
        rgb, hx, _ = parse_color(default_palette[0])
        specs.append(
            SeriesSpec(
                name="series_1",
                color_rgb=rgb,
                color_hex=hx,
                color_raw="",
                is_named_color=True,
                color_omitted=True,
                chart_type=default_chart_type,
            )
        )
    return specs


def _parse_plot_box_hint(raw: dict[str, Any]) -> tuple[float, float, float, float] | None:
    box = _first_present(raw, ("plot_box", "axes_bbox", "plot_area", "bbox", "frame_box"), None)
    if isinstance(box, dict):
        xl = parse_numeric_token(_first_present(box, ("x_left", "left", "x0", "xmin")))
        xr = parse_numeric_token(_first_present(box, ("x_right", "right", "x1", "xmax")))
        yt = parse_numeric_token(_first_present(box, ("y_top", "top", "y0", "ymin")))
        yb = parse_numeric_token(_first_present(box, ("y_bottom", "bottom", "y1", "ymax")))
        if None not in (xl, xr, yt, yb):
            return (float(xl), float(xr), float(yt), float(yb))
    elif isinstance(box, (list, tuple)) and len(box) == 4:
        vals = [parse_numeric_token(v) for v in box]
        if all(v is not None for v in vals):
            # Assume [x_left, y_top, x_right, y_bottom] or check ordering
            a, b, c, d = (float(v) for v in vals)
            if c > a and d > b:
                return (a, c, b, d)
    return None


def load_meta(meta_path: str | Path) -> PlotMeta:
    raw = json.loads(Path(meta_path).read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict):
        raise ValueError(f"meta.json root must be an object, got {type(raw).__name__}")

    title = str(_first_present(raw, ("title", "caption", "name", "标题", "图名"), "") or "").strip()
    top_type_raw = _first_present(
        raw, ("chart_type", "plot_type", "type", "kind", "chart", "图表类型", "类型"), "line"
    )
    default_chart_type = normalize_chart_type(top_type_raw)

    x_axis = _parse_axis(raw, "x")
    y_axis = _parse_axis(raw, "y")
    series = _parse_series(raw, default_chart_type)

    types_present = {s.chart_type for s in series}
    if len(types_present) > 1:
        chart_type = "mixed"
    elif len(types_present) == 1:
        chart_type = next(iter(types_present))
    else:
        chart_type = default_chart_type

    return PlotMeta(
        title=title,
        chart_type=chart_type,
        x_axis=x_axis,
        y_axis=y_axis,
        series=series,
        plot_box_hint=_parse_plot_box_hint(raw),
        raw=raw,
    )

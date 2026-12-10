#!/usr/bin/env python3
"""
Defensive schema-agnostic parser for S05 meta.json files.

Handles diverse English/Chinese field names, wrapped root objects, list/dict/flat
axis layouts, hex/RGB(0..255 or 0..1)/CSS/matplotlib/Chinese color specifications,
LaTeX/Unicode scientific notation ticks, linear/log/height_ratio axis modes, and
tracks unparsed keys for runtime diagnostics.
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
    "fuchsia": (255, 0, 255),
    "yellow": (230, 195, 0),
    "y": (230, 195, 0),
    "orange": (255, 127, 14),
    "orangered": (255, 69, 0),
    "purple": (148, 103, 189),
    "rebeccapurple": (102, 51, 153),
    "violet": (148, 103, 189),
    "blueviolet": (138, 43, 226),
    "darkviolet": (148, 0, 211),
    "mediumpurple": (147, 112, 219),
    "slateblue": (106, 90, 205),
    "brown": (140, 86, 75),
    "pink": (227, 119, 194),
    "deeppink": (255, 20, 147),
    "hotpink": (255, 105, 180),
    "mediumvioletred": (199, 21, 133),
    "gray": (127, 127, 127),
    "grey": (127, 127, 127),
    "darkgray": (70, 70, 70),
    "darkgrey": (70, 70, 70),
    "dimgray": (105, 105, 105),
    "dimgrey": (105, 105, 105),
    "lightgray": (185, 185, 185),
    "lightgrey": (185, 185, 185),
    "silver": (192, 192, 192),
    "slategray": (112, 128, 144),
    "slategrey": (112, 128, 144),
    "navy": (0, 0, 128),
    "darkblue": (0, 51, 128),
    "mediumblue": (0, 0, 205),
    "midnightblue": (25, 25, 112),
    "dodgerblue": (30, 144, 255),
    "deepskyblue": (0, 191, 255),
    "cornflowerblue": (100, 149, 237),
    "lightblue": (100, 175, 230),
    "skyblue": (110, 185, 235),
    "steelblue": (70, 130, 180),
    "royalblue": (65, 105, 225),
    "teal": (0, 128, 128),
    "darkcyan": (0, 139, 139),
    "darkgreen": (0, 100, 0),
    "forestgreen": (34, 139, 34),
    "seagreen": (46, 139, 87),
    "mediumseagreen": (60, 179, 113),
    "lightgreen": (120, 200, 120),
    "lime": (50, 205, 50),
    "limegreen": (50, 205, 50),
    "springgreen": (0, 255, 127),
    "yellowgreen": (154, 205, 50),
    "olive": (128, 128, 0),
    "darkred": (139, 0, 0),
    "crimson": (220, 20, 60),
    "firebrick": (178, 34, 34),
    "indianred": (205, 92, 92),
    "coral": (255, 127, 80),
    "salmon": (250, 128, 114),
    "tomato": (255, 99, 71),
    "darkorange": (255, 140, 0),
    "gold": (235, 185, 0),
    "goldenrod": (218, 165, 32),
    "darkgoldenrod": (184, 134, 11),
    "khaki": (240, 230, 140),
    "indigo": (75, 0, 130),
    "maroon": (128, 0, 0),
    "turquoise": (64, 224, 208),
    "aqua": (0, 200, 215),
    "chocolate": (210, 105, 30),
    "sienna": (160, 82, 45),
    "peru": (205, 133, 63),
    "sandybrown": (244, 164, 96),
    "tan": (210, 180, 140),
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
    "品红": (220, 30, 140),
    "玫红": (225, 45, 130),
    "紫红": (185, 35, 135),
    "绯红": (220, 20, 60),
    "粉": (227, 119, 194),
    "粉色": (227, 119, 194),
    "粉红": (235, 120, 165),
    "蓝": (31, 119, 180),
    "蓝色": (31, 119, 180),
    "深蓝": (15, 60, 140),
    "宝蓝": (30, 80, 200),
    "藏青": (20, 40, 95),
    "浅蓝": (100, 175, 230),
    "淡蓝": (115, 185, 235),
    "天蓝": (80, 170, 230),
    "湖蓝": (30, 165, 210),
    "青": (23, 190, 207),
    "青色": (23, 190, 207),
    "绿": (44, 160, 44),
    "绿色": (44, 160, 44),
    "深绿": (15, 110, 45),
    "墨绿": (15, 90, 45),
    "草绿": (105, 185, 55),
    "翠绿": (30, 175, 95),
    "浅绿": (110, 200, 110),
    "淡绿": (125, 205, 125),
    "橙": (255, 127, 14),
    "橙色": (255, 127, 14),
    "橘": (255, 127, 14),
    "橘色": (255, 127, 14),
    "黄": (230, 195, 0),
    "黄色": (230, 195, 0),
    "亮黄": (245, 215, 0),
    "鹅黄": (245, 215, 70),
    "土黄": (195, 155, 45),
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
    "银灰": (192, 192, 192),
}

_OMITTED_COLOR_TOKENS = {"", "auto", "unknown", "none", "null", "default", "n/a", "na"}

_SUPERSCRIPT_MAP = str.maketrans({
    "⁰": "0",
    "¹": "1",
    "²": "2",
    "³": "3",
    "⁴": "4",
    "⁵": "5",
    "⁶": "6",
    "⁷": "7",
    "⁸": "8",
    "⁹": "9",
    "⁻": "-",
    "⁺": "+",
})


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
    is_reversed: bool = False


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
    unparsed_keys: list[str] = field(default_factory=list)


def rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    r, g, b = (max(0, min(255, int(round(c)))) for c in rgb)
    return f"#{r:02x}{g:02x}{b:02x}"


def parse_color(val: Any) -> tuple[tuple[int, int, int], str, bool]:
    """
    Parse hex, RGB tuple/list ([0..255] or [0..1]), rgb(...) string, CSS/matplotlib/Chinese color name.
    Returns (rgb_tuple, hex_str, is_generic_named_color).
    """
    if isinstance(val, (list, tuple)) and len(val) >= 3:
        nums = [float(v) for v in val[:3]]
        is_unit_scale = all(0.0 <= n <= 1.0 for n in nums) and (
            any(isinstance(v, float) for v in val[:3]) or (0.0 < max(nums) <= 1.0)
        )
        if is_unit_scale:
            rgb = tuple(int(round(n * 255.0)) for n in nums)
        else:
            rgb = tuple(int(round(max(0.0, min(255.0, n)))) for n in nums)
        return (rgb[0], rgb[1], rgb[2]), rgb_to_hex(rgb), False

    if isinstance(val, dict):
        if all(k in val for k in ("r", "g", "b")):
            return parse_color([val["r"], val["g"], val["b"]])
        for k in ("hex", "color", "value", "rgb"):
            if k in val:
                return parse_color(val[k])

    s = str(val or "").strip()
    if not s or s.lower() in _OMITTED_COLOR_TOKENS:
        return (31, 119, 180), "#1f77b4", True

    # rgb(r, g, b) or rgba(...)
    m_rgb = re.match(
        r"rgba?\s*\(\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)", s, flags=re.IGNORECASE
    )
    if m_rgb:
        raw_parts = [m_rgb.group(1), m_rgb.group(2), m_rgb.group(3)]
        parsed_parts: list[int | float] = [
            float(p) if "." in p else int(p) for p in raw_parts
        ]
        return parse_color(parsed_parts)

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

    # Substring match on Chinese/English named colors:
    # Skip only 1-char ASCII (e.g. 'r','g','b','k','w','c','m','y'), KEEP 1-char CJK colors (红/蓝/绿/黄/...)
    for cname, rgb in sorted(NAMED_COLORS.items(), key=lambda kv: -len(kv[0])):
        if len(cname) == 1 and cname.isascii():
            continue
        if cname in key or cname in s:
            return rgb, rgb_to_hex(rgb), True

    return (31, 119, 180), "#1f77b4", True


def _normalize_numeric_str(s: str) -> str:
    """Clean LaTeX math wrappers, Unicode superscripts, and Unicode minus/dashes."""
    s = s.strip()
    # Strip enclosing $ ... $
    if s.startswith("$") and s.endswith("$") and len(s) >= 2:
        s = s[1:-1].strip()
    s = s.replace("$", "")
    # Unwrap \mathdefault{...}, \mathrm{...}, \text{...}, \mathbf{...}, \mathsf{...}
    for _ in range(3):
        new_s = re.sub(
            r"\\(?:mathdefault|mathrm|text|mathbf|mathsf|mathit)\s*\{([^{}]*)\}",
            r"\1",
            s,
        )
        if new_s == s:
            break
        s = new_s
    # Normalize LaTeX multiplication commands
    s = re.sub(r"\\(?:times|cdot)\b", "x", s)
    # Convert contiguous Unicode superscript runs (e.g. 10⁻² -> 10^{-2})
    s = re.sub(
        r"([⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+)",
        lambda m: "^{" + m.group(1).translate(_SUPERSCRIPT_MAP) + "}",
        s,
    )
    # Normalize Unicode minus, en-dash, em-dash, and commas
    s = re.sub(r"[\u2212\u2013\u2014−–—]", "-", s)
    s = s.replace(",", "").strip()
    return s


def parse_numeric_token(tok: Any) -> float | None:
    """Parse numeric tick value from number, '10^2', '$10^{-2}$', '10⁻²', '-10^3', '1e-3', '50%', etc."""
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
    s = _normalize_numeric_str(str(tok or ""))
    if not s:
        return None
    # Handle [+-]?10^k or [+-]?10^{k} or [+-]?10**k
    m_pow = re.fullmatch(r"([+-]?)\s*10\s*(?:\^|\*\*)\s*\{?\s*([+-]?\d+(?:\.\d+)?)\s*\}?", s)
    if m_pow:
        sign = -1.0 if m_pow.group(1) == "-" else 1.0
        return sign * (10.0 ** float(m_pow.group(2)))
    # Handle a x 10^k (supports x, ×, *, \times normalized to x)
    m_sci = re.fullmatch(
        r"([+-]?\d+(?:\.\d+)?)\s*[x×*]\s*10\s*(?:\^|\*\*)\s*\{?\s*([+-]?\d+(?:\.\d+)?)\s*\}?",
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


def normalize_axis_mode(
    val: Any,
    label: str = "",
    ticks: list[float] | None = None,
    extra_text: str = "",
) -> str:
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
            "占比",
        )
    ):
        return "height_ratio"
    if any(k in s for k in ("log", "对数")):
        return "log10"
    if any(k in s for k in ("lin", "线性", "normal", "numeric", "scalar")):
        return "linear"

    # Check label + unit/description/note/meaning for height_ratio cues BEFORE defaulting to linear
    combined = f"{label} {extra_text}".lower()
    if any(
        k in combined
        for k in (
            "height_ratio",
            "height ratio",
            "relative_height",
            "relative height",
            "box_height",
            "box height",
            "高度占比",
            "框高比例",
            "相对高度",
            "占坐标框高度",
            "高度比例",
            "坐标框高度",
        )
    ):
        return "height_ratio"
    # If no numeric ticks were provided and label/unit indicates arbitrary units ("a.u.")
    if (not ticks) and any(k in combined for k in ("a.u.", "arb. unit", "arbitrary unit", "任意单位")):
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
            "lollipop",
            "impulse",
            "vbar",
            "竖棒",
            "棒图",
            "棒状图",
            "脉冲",
            "柱",
            "条形",
        )
    ):
        return "bar"
    if any(k in s for k in ("line", "curve", "折线", "曲线", "scatter", "plot")):
        return "line"
    return "line"


def _first_present(
    d: dict[str, Any],
    keys: tuple[str, ...],
    default: Any = None,
    consumed: set[str] | None = None,
) -> Any:
    for k in keys:
        if k in d and d[k] is not None:
            if consumed is not None:
                consumed.add(k)
            return d[k]
    # Case-insensitive fallback
    lower_key_map = {str(k).lower(): k for k, v in d.items() if v is not None}
    for k in keys:
        lk = k.lower()
        if lk in lower_key_map:
            orig_k = lower_key_map[lk]
            if consumed is not None:
                consumed.add(orig_k)
            return d[orig_k]
    return default


def _unwrap_root(raw: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Unwrap single root container keys (chart, plot, figure, meta, metadata, config).
    Returns (unwrapped_dict, preserved_outer_extras).
    """
    wrapper_keys = ("chart", "plot", "figure", "meta", "metadata", "config")
    preserved: dict[str, Any] = {}
    cur = raw
    for _ in range(2):
        if len(cur) == 1:
            only_k, only_v = next(iter(cur.items()))
            if str(only_k).lower() in wrapper_keys and isinstance(only_v, dict):
                cur = only_v
                continue
        elif len(cur) == 2:
            # Allow wrapper + case_id/task_id/version
            meta_like = [k for k in cur if str(k).lower() in wrapper_keys and isinstance(cur[k], dict)]
            other = [k for k in cur if k not in meta_like]
            if len(meta_like) == 1 and len(other) == 1 and str(other[0]).lower() in ("case_id", "task_id", "id", "version"):
                preserved[other[0]] = cur[other[0]]
                cur = cur[meta_like[0]]
                continue
        break
    return cur, preserved


def _find_axis_subdict(
    raw: dict[str, Any],
    axis_char: str,
    consumed_top: set[str],
) -> tuple[dict[str, Any], str]:
    ax_upper = axis_char.upper()
    ax_lower = axis_char.lower()
    zh_names = ("横轴", "x轴", "X轴") if ax_lower == "x" else ("纵轴", "y轴", "Y轴")
    candidate_keys = (
        f"{ax_lower}_axis",
        f"{ax_lower}axis",
        f"axis_{ax_lower}",
        ax_lower,
        ax_upper,
        *zh_names,
    )

    # 1) Direct top-level dict
    found = _first_present(raw, candidate_keys, consumed=consumed_top)
    if isinstance(found, dict):
        return found, f"{ax_lower}_axis"

    # 2) Nested under raw["axes"] (dict OR list)
    axes_obj = _first_present(raw, ("axes", "axis", "坐标轴"), consumed=consumed_top)
    if isinstance(axes_obj, dict):
        found = _first_present(axes_obj, candidate_keys)
        if isinstance(found, dict):
            return found, f"axes.{ax_lower}"
    elif isinstance(axes_obj, list):
        target_orient = "horizontal" if ax_lower == "x" else "vertical"
        for item in axes_obj:
            if not isinstance(item, dict):
                continue
            tag = str(
                _first_present(item, ("axis", "id", "dim", "direction", "orientation", "which", "轴"), "")
                or ""
            ).strip().lower()
            if tag in (ax_lower, f"{ax_lower}_axis", f"{ax_lower}axis", target_orient, *(z.lower() for z in zh_names)):
                return item, f"axes[{ax_lower}]"

    return {}, ""


def _parse_axis(
    raw: dict[str, Any],
    axis_char: str,
    consumed_top: set[str],
    unparsed: list[str],
) -> AxisSpec:
    ax_lower = axis_char.lower()
    zh_prefixes = ("横轴", "x轴", "X轴") if ax_lower == "x" else ("纵轴", "y轴", "Y轴")

    sub, sub_prefix = _find_axis_subdict(raw, axis_char, consumed_top)
    consumed_sub: set[str] = set()
    if sub:
        # Mark axis identifier keys as consumed if axis came from a list
        for id_k in ("axis", "id", "dim", "direction", "orientation", "which", "轴"):
            if id_k in sub:
                consumed_sub.add(id_k)

    def get_ax(
        sub_keys: tuple[str, ...],
        flat_suffixes: tuple[str, ...],
        zh_suffixes: tuple[str, ...] = (),
        default: Any = None,
    ) -> Any:
        if sub:
            val = _first_present(sub, sub_keys, consumed=consumed_sub)
            if val is not None:
                return val
        flat_keys = (
            tuple(f"{ax_lower}_{sfx}" for sfx in flat_suffixes)
            + tuple(f"{ax_lower}{sfx}" for sfx in flat_suffixes)
            + tuple(f"{zp}{zs}" for zp in zh_prefixes for zs in zh_suffixes)
        )
        return _first_present(raw, flat_keys, default, consumed=consumed_top)

    label = str(
        get_ax(
            ("label", "name", "title", "text", "名称", "轴名称", "标签"),
            ("label", "name", "title"),
            ("名称", "标签", "标题"),
            "",
        )
        or ""
    ).strip()
    unit = str(
        get_ax(("unit", "units", "单位"), ("unit", "units"), ("单位",), "") or ""
    ).strip()
    desc_text = " ".join(
        str(v)
        for v in (
            unit,
            get_ax(("description", "desc", "说明", "描述"), ("description", "desc"), ("说明",), ""),
            get_ax(("note", "notes", "备注"), ("note",), ("备注",), ""),
            get_ax(("meaning", "含义"), ("meaning",), ("含义",), ""),
        )
        if v
    )

    # Ticks (numeric or categorical string labels)
    raw_ticks = get_ax(
        ("ticks", "tick_values", "major_ticks", "values", "categories", "刻度", "坐标刻度", "类别"),
        ("ticks", "tick_values", "categories"),
        ("刻度", "坐标刻度", "类别"),
        [],
    )
    raw_tick_labels = get_ax(
        ("tick_labels", "ticklabels", "labels", "category_labels", "刻度标签", "类别标签"),
        ("tick_labels", "labels", "categories"),
        ("刻度标签", "标签"),
        [],
    )

    ticks: list[float] = []
    tick_labels: list[str] = []
    pixel_ticks: list[tuple[float, float]] = []
    is_categorical = False

    if isinstance(raw_ticks, list) and len(raw_ticks) > 0:
        parsed_nums = [parse_numeric_token(item) for item in raw_ticks]
        non_numeric_count = sum(1 for n in parsed_nums if n is None)
        # Only flip axis to categorical when > 50% of tick tokens are non-numeric
        if non_numeric_count > len(raw_ticks) / 2.0:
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
                    px_val = parse_numeric_token(px) if px is not None else None
                    if px_val is not None:
                        pixel_ticks.append((float(px_val), float(idx)))
        else:
            non_num_label_cnt = 0
            total_lbl_cnt = 0
            for idx, (item, num) in enumerate(zip(raw_ticks, parsed_nums)):
                if num is None:
                    # Skip isolated non-numeric tick without poisoning numeric/log axis
                    continue
                ticks.append(num)
                if isinstance(raw_tick_labels, list) and idx < len(raw_tick_labels):
                    lbl = str(raw_tick_labels[idx])
                    tick_labels.append(lbl)
                    total_lbl_cnt += 1
                    if parse_numeric_token(lbl) is None and lbl.strip():
                        non_num_label_cnt += 1
                elif isinstance(item, dict) and "label" in item:
                    lbl = str(item["label"])
                    tick_labels.append(lbl)
                    total_lbl_cnt += 1
                    if parse_numeric_token(lbl) is None and lbl.strip():
                        non_num_label_cnt += 1
                else:
                    tick_labels.append(str(item) if not isinstance(item, dict) else f"{num:g}")
                if isinstance(item, dict):
                    px = _first_present(item, ("pixel", "px", "pos", "position", ax_lower))
                    px_val = parse_numeric_token(px) if px is not None else None
                    if px_val is not None:
                        pixel_ticks.append((float(px_val), num))
            if total_lbl_cnt > 0 and non_num_label_cnt > total_lbl_cnt / 2.0:
                is_categorical = True
    elif isinstance(raw_tick_labels, list) and len(raw_tick_labels) > 0:
        parsed_lbls = [parse_numeric_token(lbl) for lbl in raw_tick_labels]
        non_num = sum(1 for n in parsed_lbls if n is None)
        if non_num > len(raw_tick_labels) / 2.0:
            is_categorical = True
            for idx, lbl in enumerate(raw_tick_labels):
                ticks.append(float(idx))
                tick_labels.append(str(lbl))
        else:
            for lbl, num in zip(raw_tick_labels, parsed_lbls):
                if num is not None:
                    ticks.append(num)
                    tick_labels.append(str(lbl))

    # Mode
    raw_mode = get_ax(
        ("type", "scale", "mode", "axis_type", "kind", "类型", "轴类型", "尺度"),
        ("type", "scale", "mode", "axis_type"),
        ("类型", "尺度"),
        "",
    )
    mode = normalize_axis_mode(raw_mode, label=label, ticks=ticks, extra_text=desc_text)
    if ax_lower == "x":
        # Task spec states X-axis is linear
        mode = "linear"

    # Explicit limits / range
    limits: tuple[float, float] | None = None
    explicit_limits = False
    raw_range = get_ax(
        ("limits", "range", "lim", "bounds", "domain", "span", "范围", "区间"),
        ("limits", "range", "lim", "bounds"),
        ("范围", "区间"),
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
        lo = parse_numeric_token(
            get_ax(("min", "low", "start", "vmin", "最小", "最小值"), ("min", "low", "start"), ("最小值",))
        )
        hi = parse_numeric_token(
            get_ax(("max", "high", "end", "vmax", "最大", "最大值"), ("max", "high", "end"), ("最大值",))
        )
        if lo is not None and hi is not None and lo != hi:
            limits = (lo, hi)
            explicit_limits = True

    # Detect declared monotonic direction (preserve decreasing axes such as FTIR 4000 -> 400 cm^-1)
    ticks_decreasing = (
        (not is_categorical)
        and len(ticks) >= 2
        and all(ticks[i] > ticks[i + 1] for i in range(len(ticks) - 1))
    )
    limits_decreasing = (limits is not None) and (limits[0] > limits[1])
    is_reversed = limits_decreasing or (limits is None and ticks_decreasing)

    # Check whether height_ratio axis is percent-cued ([0, 100]) vs fraction ([0, 1])
    percent_blob = f"{raw_mode} {unit} {label} {desc_text}".lower()
    is_percent_cued = any(
        tok in percent_blob for tok in ("percent", "percentage", "百分比", "百分", "%")
    )

    # Fallback limits for height_ratio or from ticks
    if limits is None:
        if mode == "height_ratio":
            # Interior tick marks do not delimit the plotting frame. Values above
            # one in the normal ratio range indicate percentage-point coordinates.
            if all(0.0 <= t <= 100.0 for t in ticks):
                upper = 100.0 if is_percent_cued or any(t > 1.0 for t in ticks) else 1.0
                limits = (upper, 0.0) if is_reversed else (0.0, upper)
            elif len(ticks) >= 2:
                limits = (ticks[0], ticks[-1]) if ticks_decreasing else (min(ticks), max(ticks))
            else:
                limits = (1.0, 0.0) if is_reversed else (0.0, 1.0)
            explicit_limits = True
        elif len(ticks) >= 2:
            limits = (ticks[0], ticks[-1]) if ticks_decreasing else (min(ticks), max(ticks))
            explicit_limits = False
        else:
            limits = (0.0, 1.0)
            explicit_limits = False

    # Preserve declared monotonic order (decreasing if reversed, ascending otherwise)
    if ticks and not is_categorical:
        paired = sorted(zip(ticks, tick_labels), key=lambda p: p[0], reverse=is_reversed)
        ticks = [p[0] for p in paired]
        tick_labels = [p[1] for p in paired]

    # Record unparsed keys in nested axis dict
    if sub:
        for k in sub:
            if k not in consumed_sub:
                unparsed.append(f"{sub_prefix}.{k}")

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
        is_reversed=is_reversed,
    )


def _is_color_omitted(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, str) and val.strip().lower() in _OMITTED_COLOR_TOKENS:
        return True
    return False


def _parse_series(
    raw: dict[str, Any],
    default_chart_type: str,
    consumed_top: set[str],
    unparsed: list[str],
) -> list[SeriesSpec]:
    raw_series = _first_present(
        raw,
        (
            "series",
            "datasets",
            "traces",
            "plots",
            "curves",
            "data",
            "data_series",
            "lines",
            "bars",
            "items",
            "legend",
            "系列",
            "数据系列",
            "竖棒",
            "曲线",
        ),
        [],
        consumed=consumed_top,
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

    # Support parallel dict {"labels": [...], "colors": [...]} or {"names": [...], "colors": [...]}
    if isinstance(raw_series, dict):
        p_labels = _first_present(raw_series, ("labels", "names", "series_names", "名称"))
        p_colors = _first_present(raw_series, ("colors", "colours", "palette", "颜色"))
        if isinstance(p_labels, list):
            p_types = _first_present(raw_series, ("types", "chart_types", "kinds", "类型"))
            p_styles = _first_present(raw_series, ("linestyles", "styles", "线型"))
            items = []
            for idx, lbl in enumerate(p_labels):
                entry: dict[str, Any] = {"name": str(lbl)}
                if isinstance(p_colors, list) and idx < len(p_colors):
                    entry["color"] = p_colors[idx]
                if isinstance(p_types, list) and idx < len(p_types):
                    entry["type"] = p_types[idx]
                if isinstance(p_styles, list) and idx < len(p_styles):
                    entry["linestyle"] = p_styles[idx]
                items.append(entry)
            raw_series = items
        else:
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

        consumed_item: set[str] = set()
        style_dict = item.get("style") if isinstance(item.get("style"), dict) else None
        if style_dict is not None:
            consumed_item.add("style")

        name = str(
            _first_present(
                item,
                ("name", "label", "series", "id", "title", "名称", "系列名称"),
                f"series_{idx + 1}",
                consumed=consumed_item,
            )
        ).strip()

        color_keys = ("color", "hex", "rgb", "colour", "stroke", "fill", "line_color", "bar_color", "颜色")
        color_raw_val = _first_present(item, color_keys, None, consumed=consumed_item)
        if color_raw_val is None and style_dict is not None:
            color_raw_val = _first_present(style_dict, color_keys, None)

        color_omitted = _is_color_omitted(color_raw_val)
        if color_omitted:
            rgb, hx, _ = parse_color(default_palette[idx % len(default_palette)])
            is_named = True
            color_raw_str = ""
        else:
            rgb, hx, is_named = parse_color(color_raw_val)
            color_raw_str = str(color_raw_val)

        type_keys = ("type", "chart_type", "kind", "plot_type", "geom", "类型", "图表类型")
        s_type_raw = _first_present(item, type_keys, None, consumed=consumed_item)
        if s_type_raw is None and style_dict is not None:
            s_type_raw = _first_present(style_dict, type_keys, None)
        s_type = normalize_chart_type(s_type_raw) if s_type_raw else default_chart_type

        ls_keys = ("linestyle", "line_style", "dash", "线型")
        linestyle_val = _first_present(item, ls_keys, None, consumed=consumed_item)
        if linestyle_val is None and style_dict is not None:
            linestyle_val = _first_present(style_dict, ("linestyle", "line_style", "dash", "line", "线型"), None)
        if linestyle_val is None and isinstance(item.get("style"), str):
            linestyle_val = item["style"]
            consumed_item.add("style")
        linestyle = str(linestyle_val or "solid")

        for k in item:
            if k not in consumed_item:
                unparsed.append(f"series[{idx}].{k}")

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


def _parse_plot_box_hint(
    raw: dict[str, Any],
    consumed_top: set[str],
) -> tuple[float, float, float, float] | None:
    box = _first_present(
        raw, ("plot_box", "axes_bbox", "plot_area", "bbox", "frame_box"), None, consumed=consumed_top
    )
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
            a, b, c, d = (float(v) for v in vals)
            if c > a and d > b:
                return (a, c, b, d)
    return None


def load_meta(meta_path: str | Path) -> PlotMeta:
    raw_loaded = json.loads(Path(meta_path).read_text(encoding="utf-8-sig"))
    if not isinstance(raw_loaded, dict):
        raise ValueError(f"meta.json root must be an object, got {type(raw_loaded).__name__}")

    raw, outer_extras = _unwrap_root(raw_loaded)
    if outer_extras:
        raw = {**outer_extras, **raw}

    consumed_top: set[str] = set()
    unparsed: list[str] = []

    # Mark benign metadata keys as consumed
    for benign in ("case_id", "task_id", "id", "version", "description", "notes", "note", "source"):
        if benign in raw:
            consumed_top.add(benign)

    title = str(
        _first_present(raw, ("title", "caption", "name", "标题", "图名"), "", consumed=consumed_top) or ""
    ).strip()
    top_type_raw = _first_present(
        raw,
        ("chart_type", "plot_type", "type", "kind", "chart", "图表类型", "类型"),
        "line",
        consumed=consumed_top,
    )
    default_chart_type = normalize_chart_type(top_type_raw)

    x_axis = _parse_axis(raw, "x", consumed_top, unparsed)
    y_axis = _parse_axis(raw, "y", consumed_top, unparsed)
    series = _parse_series(raw, default_chart_type, consumed_top, unparsed)
    box_hint = _parse_plot_box_hint(raw, consumed_top)

    for k in raw:
        if k not in consumed_top:
            unparsed.append(str(k))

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
        plot_box_hint=box_hint,
        raw=raw,
        unparsed_keys=unparsed,
    )

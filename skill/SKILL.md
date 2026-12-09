---
name: curve-digitize-redraw
description: Recover quantitative data (data.csv) and redraw genuinely editable native vector figures (figure.svg) from 2D scientific line charts and vertical bar charts (PNG/JPG) paired with coordinate metadata (meta.json), supporting linear X axes and linear, log10, or plot-box height-ratio Y axes.
---

# Scientific Curve Image Digitization & Editable Vector Redrawing

This skill guides an AI agent to run a deterministic Python computer-vision and SVG-rendering toolchain (`digitize.py`) to extract visual curve/bar data from PNG/JPG plot images with companion `meta.json` metadata, verify reconstruction accuracy, and produce:

1. `data.csv` — Fixed header `series,x,y`, UTF-8, finite numeric values only.
2. `figure.svg` — Native editable SVG (`<text>` for all labels/ticks/legend, real `<path>`/`<rect>` vector primitives for curves/bars, **zero** `<image>` embedded bitmaps).
3. `result.json` — Structured calibration, per-series extraction metrics, SVG compliance report, and warnings.

---

## Scope & Capability Boundaries

- **Supported chart types**: 2D line charts (`line`) and vertical bar charts (`bar`, including single, grouped, categorical-X, and positive/negative bars), as well as mixed line+bar plots.
- **Supported axes**:
  - X-axis: `linear` (numeric or categorical string labels on bar charts)
  - Y-axis: `linear`, `log10` (semi-log), or `height_ratio` (vertical coordinate expressed as a fraction/percentage of plot-box height).
- **Dependencies**: Pure `numpy` + `scipy` + `PIL` (Pillow) only — **zero OpenCV (`cv2`) dependency**.
- **Explicit non-goals**:
  - Recovered values are visual estimates from raster pixels, not lost original experimental measurement logs.
  - Never embed the original PNG/JPG bitmap (`<image>`) inside `figure.svg`.
  - Not intended for natural photographs, concept illustrations, 3D plots, pie charts, or arbitrary CAD/engineering blueprints.

---

## Package Layout

All scripts live alongside this `SKILL.md`:

| File | Role |
|---|---|
| `digitize.py` | Main CLI entry point (`digitize.py <image> <meta.json> <output_dir>`), orchestrates all stages, adaptive retry loop, and outputs `data.csv`, `figure.svg`, `result.json`. |
| `meta_parser.py` | Schema-agnostic defensive parser for English/Chinese `meta.json` variants, color formats (hex/RGB/CSS/matplotlib/Chinese names), scientific notation ticks, and axis modes. |
| `calibration.py` | Multi-cue plot-box detector (4-spine closed box, open L-frame axes, tinted panels), in-plot legend box masker (framed & frameless), spine tick-mark detector, and 3-mode coordinate calibrator. |
| `extractor.py` | CIE Lab perceptual color separation with competing background/grid/neutral anchors, adaptive color prototype snapping, bidirectional momentum line tracker (handles crossings & dashed gaps), and baseline-anchored vertical bar extractor. |
| `svg_renderer.py` | Pure-Python editable native SVG generator (CJK + Latin font fallback stack), strict XML compliance validator, and visual overlay renderer (`verify_overlay.png`). |

---

## Standard Runtime Workflow (Follow Step by Step)

### Step 1 — Inspect `/input` & Verify Python Environment First

Before running extraction, inspect all input files (including runtime `task.md` and `case.json` if present) and confirm the scientific Python stack is available:

```bash
ls -la /input <input_dir>
cat /input/task.md 2>/dev/null || true
cat /input/case.json 2>/dev/null || true
cat <meta.json>
python3 -c "import numpy, scipy, PIL; print('ok')"
```

Check:
- Exact image path (`.png` or `.jpg`/`.jpeg`), `meta.json` path, and required `<output_dir>` from `task.md` / `case.json`.
- Any runtime `output_contract` or extra required fields in `result.json` (such as `case_id`).
- How `meta.json` encodes axis labels, ticks (numeric or categorical strings), limits, axis types (`linear` / `log` / `height_ratio`), and series names/colors/chart types.

### Step 2 — Run `digitize.py` with Diagnostic Overlay in a Separate Debug Directory

Run the bundled `digitize.py` using the required 3-argument positional interface, placing diagnostic overlays outside `<output_dir>` so `<output_dir>` stays clean (`case_id` is auto-detected from a sibling `case.json` or can be passed with `--case-id`):

```bash
python3 <skill_dir>/digitize.py <image> <meta.json> <output_dir> --debug-dir /tmp/digitize_debug
```

*(If `digitize.py` is invoked directly from the skill directory or copied to `/app`, `python3 digitize.py <image> <meta.json> <output_dir>` works identically.)*

### Step 3 — Audit `data.csv`, `figure.svg`, and `result.json` (Plus `output_contract`)

Read the printed JSON summary and `<output_dir>/result.json`. Verify every gate:

1. **Output completeness (NEVER leave empty outputs)**:
   - `<output_dir>/data.csv` exists, header is strictly `series,x,y`, non-empty finite numeric rows for **every** series.
   - `<output_dir>/figure.svg` exists and is non-empty valid XML.
   - `<output_dir>/result.json` exists and `status == "ok"`.
2. **Runtime `output_contract` compliance**:
   - Check `/input/task.md` and `/input/case.json` for any required `result.json` fields (`case_id`, custom contract keys, or exact output filenames). If any extra contract field is required beyond what `digitize.py` emits, merge it into `<output_dir>/result.json` without removing existing metrics.
3. **SVG editability & vector integrity** (`result.json -> svg_validation`):
   - `valid_xml == true` and `compliant == true`
   - `image_count == 0` (must NEVER contain `<image>`)
   - `text_count > 0` (axis labels, tick labels, and legend entries are editable `<text>`)
   - `data_primitive_count > 0` (`<path>` for lines, `<rect>` for bars)
4. **Extraction quality** (`result.json -> series`):
   - Every expected series in `meta.json` has `num_points > 0` (for line charts typically 40–200 points; for bar charts matching the exact bar count).
   - `pixel_rmse <= 3.5` and `coverage >= 0.85` for each series.
   - `axes.x` and `axes.y` calibrated ranges and modes (`linear`, `log10`, `height_ratio`) match `meta.json`.

### Step 4 — Decision Rules & Fallback Recovery (When Any Gate Fails)

If Step 3 reveals a warning, any empty series (`num_points == 0`), poor coverage (`< 0.85`), elevated `pixel_rmse` (`> 3.5`), or misaligned `verify_overlay.png`:

1. **Inspect stderr, `result.json`, and `/tmp/digitize_debug/verify_overlay.png`** to identify whether the issue is `meta.json` parsing, plot-box detection, color threshold, or legend masking.
2. **Unusual `meta.json` structure**:
   - If `meta_parser.py` missed an unconventional field name (for example, deeply nested custom JSON keys or unusual non-standard color descriptors), write a clean normalized temporary JSON `/tmp/normalized_meta.json` with standard keys (`chart_type`, `title`, `x_axis: {label, type, limits, ticks}`, `y_axis: {label, type, limits, ticks}`, `series: [{name, color, type}]`) and re-run `digitize.py <image> /tmp/normalized_meta.json <output_dir>`.
3. **Plot-box misalignment** (e.g., double frame, heavy watermark, or faint axis spines):
   - Check the cyan rectangle in `/tmp/digitize_debug/verify_overlay.png` or measure spine pixel coordinates directly, then re-run with:
     ```bash
     python3 <skill_dir>/digitize.py <image> <meta.json> <output_dir> --plot-box x_left,x_right,y_top,y_bottom --debug-dir /tmp/digitize_debug
     ```
4. **Faint / low-contrast / JPEG-degraded series color**:
   - Re-run with a relaxed CIE Lab threshold (`--delta-e 36` or `--delta-e 44`), or tighten (`--delta-e 18`) if two very close colors bleed into each other.
5. **Curve occluded or falsely masked by legend detector**:
   - Check the amber rectangle in `/tmp/digitize_debug/verify_overlay.png`. If it incorrectly overlaps a data curve or bar, re-run with `--no-legend-mask`.
6. **Final verification**:
   - Confirm `<output_dir>` contains non-empty, valid `data.csv`, `figure.svg`, and `result.json` matching any runtime `output_contract`. Never leave empty outputs.

---

## CLI Reference

```text
python3 digitize.py <image> <meta.json> <output_dir>
    [--delta-e FLOAT]                  Base CIE Lab Delta-E threshold (default: 28.0)
    [--plot-box XL,XR,YT,YB]           Manual pixel plot-box override
    [--no-legend-mask]                 Disable automatic in-plot legend masking
    [--debug-dir DIR]                  Write verify_overlay.png diagnostic image here
    [--case-id ID]                     Record case_id in result.json (auto-detected from sibling case.json)
```

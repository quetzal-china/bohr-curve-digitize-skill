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

- **Supported chart types**: 2D line charts (`line`) and vertical bar charts (`bar`, including grouped bars and positive/negative bars), as well as mixed line+bar plots.
- **Supported axes**:
  - X-axis: `linear`
  - Y-axis: `linear`, `log10` (semi-log), or `height_ratio` (vertical coordinate expressed as a fraction/percentage of plot-box height).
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

### Step 1 — Inspect Input Files First (Never Assume Schema Blindly)

Before running any extraction, inspect the input directory, image file, and raw `meta.json`:

```bash
ls -la <input_dir>
cat <meta.json>
```

Check:
- Exact image path (`.png` or `.jpg`/`.jpeg`) and `meta.json` path.
- How `meta.json` encodes axis labels, ticks, limits, axis types (`linear` / `log` / `height_ratio`), and series names/colors/chart types.
- Note whether `meta.json` specifies explicit axis limits (`limits`/`range`/`min`/`max`) or only `ticks`, and whether series colors are exact hex codes or descriptive color names (e.g., `"blue"`, `"红"`).

### Step 2 — Run `digitize.py` with Diagnostic Overlay in a Separate Debug Directory

Run the bundled `digitize.py` using the required 3-argument positional interface, placing diagnostic overlays outside `<output_dir>` so `<output_dir>` stays clean:

```bash
python3 <skill_dir>/digitize.py <image> <meta.json> <output_dir> --debug-dir /tmp/digitize_debug
```

*(If `digitize.py` is invoked directly from the skill directory or copied to `/app`, `python3 digitize.py <image> <meta.json> <output_dir>` works identically.)*

### Step 3 — Audit `result.json`, `data.csv`, and `figure.svg`

Read the printed JSON summary and `<output_dir>/result.json`. Verify all quality gates:

1. **Output completeness**:
   - `<output_dir>/data.csv` exists, header is strictly `series,x,y`, no `NaN`/`Inf`.
   - `<output_dir>/figure.svg` exists.
   - `<output_dir>/result.json` exists and `status == "ok"`.
2. **SVG editability & vector integrity** (`result.json -> svg_validation`):
   - `valid_xml == true`
   - `compliant == true`
   - `image_count == 0` (must NEVER contain `<image>`)
   - `text_count > 0` (axis labels, tick labels, and legend entries are editable `<text>`)
   - `data_primitive_count > 0` (`<path>` for lines, `<rect>` for bars)
3. **Extraction quality** (`result.json -> series`):
   - Every expected series in `meta.json` has `num_points > 0` (for line charts typically 40–200 points; for bar charts matching the exact bar count).
   - `pixel_rmse <= 3.0` and `coverage >= 0.85` for each series.
   - `axes.x` and `axes.y` calibrated ranges and modes (`linear`, `log10`, `height_ratio`) match `meta.json`.

### Step 4 — Decision Rules & Fallback Recovery (When Any Gate Fails)

If Step 3 reveals a warning, missing series, poor coverage (`< 0.85`), elevated `pixel_rmse` (`> 3.5`), or misaligned `verify_overlay.png`:

1. **Unusual `meta.json` structure**:
   - If `meta_parser.py` missed an unconventional field name (for example, deeply nested custom JSON keys or unusual non-standard color descriptors), write a clean normalized temporary JSON `/tmp/normalized_meta.json` with standard keys (`chart_type`, `title`, `x_axis: {label, type, limits, ticks}`, `y_axis: {label, type, limits, ticks}`, `series: [{name, color, type}]`) and re-run `digitize.py <image> /tmp/normalized_meta.json <output_dir>`.
2. **Plot-box misalignment** (e.g., double frame, heavy watermark, or faint axis spines):
   - Inspect `/tmp/digitize_debug/verify_overlay.png` (the cyan rectangle shows the detected plot box) or measure spine pixel coordinates directly, then re-run with:
     ```bash
     python3 <skill_dir>/digitize.py <image> <meta.json> <output_dir> --plot-box x_left,x_right,y_top,y_bottom --debug-dir /tmp/digitize_debug
     ```
3. **Faint / low-contrast / JPEG-degraded series color**:
   - Re-run with a relaxed CIE Lab threshold (`--delta-e 36` or `--delta-e 44`), or tighten (`--delta-e 18`) if two very close colors bleed into each other.
4. **Curve occluded or falsely masked by legend detector**:
   - Check the orange rectangle in `/tmp/digitize_debug/verify_overlay.png`. If it incorrectly overlaps a data curve or bar, re-run with `--no-legend-mask`.
5. **Final verification**:
   - Confirm `<output_dir>` contains `data.csv`, `figure.svg`, and `result.json`, and re-check that every series name and axis label appears cleanly in `data.csv` and `figure.svg`.

---

## CLI Reference

```text
python3 digitize.py <image> <meta.json> <output_dir>
    [--delta-e FLOAT]                  Base CIE Lab Delta-E threshold (default: 28.0)
    [--plot-box XL,XR,YT,YB]           Manual pixel plot-box override
    [--no-legend-mask]                 Disable automatic in-plot legend masking
    [--debug-dir DIR]                  Write verify_overlay.png diagnostic image here
```

---
name: curve-digitize-redraw
description: Recover quantitative data (data.csv) and redraw genuinely editable native vector figures (figure.svg) from 2D scientific line charts, vertical bar charts, and thin vertical stick/stem plots (PNG/JPG) paired with coordinate metadata (meta.json), supporting linear X axes and linear, log10, or plot-box height-ratio Y axes.
---

# Scientific Curve Image Digitization & Editable Vector Redrawing

This skill guides an AI agent to run a deterministic Python computer-vision and SVG-rendering toolchain (`digitize.py`) to extract visual curve/bar/stick data from PNG/JPG plot images with companion `meta.json` metadata, verify reconstruction accuracy via text-terminal ASCII diagnostics, and produce:

1. `data.csv` — Fixed header `series,x,y`, UTF-8, finite numeric values only.
2. `figure.svg` — Native editable SVG (`<text>` for all labels/ticks/legend, real `<path>`/`<rect>` vector primitives for curves/bars/sticks, **zero** `<image>` embedded bitmaps).
3. `result.json` — Structured calibration, per-series extraction metrics (`pixel_rmse`, `span_coverage`, `density_coverage`, `precision`), `unparsed_meta_keys`, SVG compliance report, and warnings.

---

## Scope & Capability Boundaries

- **Supported chart types**: 2D line charts (`line`, including solid, dashed, dotted, 1px anti-aliased yellow/cyan/pastel, black curves, and sharp spectroscopic peaks), vertical bar charts (`bar`, including single, grouped, hollow/outlined, touching same-color, categorical-X, and positive/negative bars), thin vertical stick/stem/lollipop plots (`竖棒图`, 1–3px stems), and mixed line+bar plots.
- **Supported axes**:
  - X-axis: `linear` (numeric or categorical string labels on bar charts)
  - Y-axis: `linear`, `log10` (semi-log with dense minor ticks), or `height_ratio` (vertical coordinate expressed as a fraction/percentage of plot-box height).
  - For `height_ratio` without explicit limits, the full frame spans 0–1 for fractions or 0–100 for percentages. Listed interior ticks remain inside those bounds.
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
| `digitize.py` | Main CLI entry point (`digitize.py <image> <meta.json> <output_dir> --diagnose`), orchestrates all stages, honest-metric adaptive retry loop, 60×22 ASCII plot preview, and outputs `data.csv`, `figure.svg`, `result.json`. |
| `meta_parser.py` | Defensive schema-agnostic parser for wrapped/flat/list/Chinese `meta.json` variants, `[0..1]`/`[0..255]` RGB/hex/CSS/CJK colors, LaTeX/Unicode scientific ticks, axis modes, and `unparsed_keys` reporting. |
| `calibration.py` | Multi-cue plot-box detector (4-spine, open L-frame, offset L-corners, bottom-spine-only, dark backgrounds, tinted panels with white gridlines), bidirectional (inward + outward) tick detector with dense log minor-tick splitting, and series-color-guarded legend masker. |
| `extractor.py` | CIE Lab + Background-Ray projection (`R_k(alpha) = W + alpha*(S_k - W)`) color separation, sharp-peak bidirectional momentum line tracker, dotted-line speck preservation, and dual solid/hollow/touching bar & 1–3px vertical stick extractor. |
| `svg_renderer.py` | Pure-Python editable native SVG generator (XML attribute quote escaping, CJK + Latin font stack, unit-appended axis labels, dashed legend mirrors), strict XML validator, and visual overlay renderer. |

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
- How `meta.json` encodes axis labels, ticks (numeric, LaTeX/Unicode powers of 10, or categorical strings), limits, axis types (`linear` / `log` / `height_ratio`), and series names/colors/chart types.

### Step 2 — Run `digitize.py` with `--diagnose` and Separate `--debug-dir`

Always run with `--diagnose` (prints a compact 60×22 ASCII plot preview, unparsed `meta.json` keys, plot-box method, and tick peak alignment to `stderr`) and a separate `--debug-dir` outside `<output_dir>` so `<output_dir>` stays clean:

```bash
python3 <skill_dir>/digitize.py <image> <meta.json> <output_dir> --debug-dir /tmp/digitize_debug --diagnose
```

*(The same diagnostic report is also saved to `/tmp/digitize_debug/diagnostics.txt`, alongside `/tmp/digitize_debug/verify_overlay.png`.)*

### Step 3 — Audit ASCII Preview, `result.json`, `data.csv`, and `figure.svg`

Read the `--diagnose` ASCII preview, printed JSON summary, and `<output_dir>/result.json`. Verify every gate:

1. **Output completeness (NEVER leave empty outputs)**:
   - `<output_dir>/data.csv` exists, header is strictly `series,x,y`, non-empty finite numeric rows for **every** series.
   - `<output_dir>/figure.svg` exists and is non-empty valid XML.
   - `<output_dir>/result.json` exists and `status == "ok"`.
2. **Runtime `output_contract` compliance**:
   - Check `/input/task.md` and `/input/case.json` for any required `result.json` fields (`case_id`, custom contract keys, or exact output filenames). Merge any extra required contract key into `<output_dir>/result.json` without removing existing metrics.
3. **Metadata & Calibration audit** (from `--diagnose` and `result.json`):
   - Check `unparsed_meta_keys`: ensure no critical axis limit, scale, unit, or series color key was missed.
   - Check `plot_box.method`: if `default_margin_fallback` appears, inspect image dimensions/spines and supply `--plot-box`.
   - Check `axes.x` / `axes.y` modes (`linear`, `log10`, `height_ratio`), tick direction (`is_reversed`, e.g., decreasing FTIR/XPS X-axis `4000 -> 400`), and fitted tick positions vs detected peaks.
4. **SVG editability & vector integrity** (`result.json -> svg_validation`):
   - `valid_xml == true` and `compliant == true`
   - `image_count == 0`, `text_count > 0`, `data_primitive_count > 0`, and `missing_series == []`
5. **Extraction quality** (`result.json -> series` + 60×22 ASCII preview):
   - Every expected series has `num_points > 0` (line charts: typically 40–200 points; bar/stick charts: exact bar/stick count), and same-color sibling series (e.g. solid vs dashed) have distinct non-identical coordinates in `data.csv`.
   - `pixel_rmse <= 3.5`, `span_coverage >= 0.85` (for full-span curves), `density_coverage >= 0.70`, and `precision >= 0.75`.
   - Confirm the 60×22 ASCII preview matches the expected curve shapes/bar heights and that legend masks (`L`) do not swallow data bars or curves.

### Step 4 — Decision Rules & Targeted Recovery (When Any Gate Fails)

If Step 3 reveals a warning, empty series (`num_points == 0`), low `span_coverage` / `density_coverage`, low `precision`, or distorted ASCII preview:

1. **Unparsed `meta.json` keys or wrong axis mode**:
   - If `unparsed_meta_keys` shows a critical field that `meta_parser.py` did not consume (e.g. a bespoke nested schema), write a normalized temporary JSON `/tmp/normalized_meta.json` with standard keys (`chart_type`, `title`, `x_axis: {label, unit, type, limits, ticks}`, `y_axis: {label, unit, type, limits, ticks}`, `series: [{name, color, type, linestyle}]`) and re-run `digitize.py <image> /tmp/normalized_meta.json <output_dir> --diagnose`.
2. **Plot-box misalignment** (e.g. `default_margin_fallback`, double frame, or watermark):
   - Measure spine pixel coordinates with a quick Python snippet on the image and re-run with:
     ```bash
     python3 <skill_dir>/digitize.py <image> <meta.json> <output_dir> --plot-box x_left,x_right,y_top,y_bottom --diagnose
     ```
3. **Color threshold tuning**:
   - Faint / low-contrast / JPEG-degraded series (`density_coverage < 0.70` or `num_points == 0`): re-run with `--delta-e 36` or `--delta-e 44`.
   - Color bleed between close series or gridlines (`precision < 0.70`): re-run with `--delta-e 18`.
4. **Legend mask overlap**:
   - **ONLY** use `--no-legend-mask` if the ASCII preview shows `L` directly covering a missing bar or missing curve segment (`span_coverage < 0.80`). Do **NOT** pass `--no-legend-mask` on normal dashed or legend-crossing curves where bridging already succeeded cleanly (otherwise legend swatches will contaminate the curves!).
5. **Final verification**:
   - Confirm `<output_dir>` contains non-empty, valid `data.csv`, `figure.svg`, and `result.json` matching any runtime `output_contract`. Never leave empty outputs.

---

## CLI Reference

```text
python3 digitize.py <image> <meta.json> <output_dir>
    [--delta-e FLOAT]                  Base CIE Lab Delta-E threshold (default: 28.0)
    [--plot-box XL,XR,YT,YB]           Manual pixel plot-box override
    [--no-legend-mask]                 Disable automatic in-plot legend masking
    [--debug-dir DIR]                  Write verify_overlay.png and diagnostics.txt here
    [--case-id ID]                     Record case_id in result.json (auto-detected from case.json)
    [--diagnose]                       Print 60x22 ASCII plot preview & diagnostics to stderr
```

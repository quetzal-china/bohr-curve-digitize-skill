#!/usr/bin/env python3
"""Generate and digitize a two-series height-ratio chart with known data."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from synth_bench import gen_case_03_height_ratio_y


def main() -> None:
    demo_dir = ROOT / "tests" / "out" / "demo"
    case = gen_case_03_height_ratio_y(demo_dir / "input")
    output = demo_dir / "output"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "skill" / "digitize.py"),
            str(case / "figure.png"),
            str(case / "meta.json"),
            str(output),
            "--diagnose",
            "--debug-dir",
            str(demo_dir / "debug"),
        ],
        check=True,
    )

    result = json.loads((output / "result.json").read_text(encoding="utf-8"))
    expected = json.loads((case / "ground_truth.json").read_text(encoding="utf-8"))
    observed = {series["name"] for series in result["series"] if series["num_points"] > 0}
    if result["status"] != "ok" or observed != set(expected["series"]):
        raise SystemExit("Demo did not recover every series or produce a compliant SVG.")
    print(f"Demo recovered {len(observed)} series in {output}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Inspect (Step A) or preprocess (Step B) Djinni English CVs.

Serves: RO1, RO3 | Phase 0 preprocessing.

Default is Step A: inspect the raw table, write data/interim/djinni_cv_inspect.json,
and stop. Step B runs only after the user approves thresholds.

Usage:
    python scripts/prep_djinni_cv.py
    python scripts/prep_djinni_cv.py --inspect
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qgen.config import ConfigError
from qgen.data.djinni import run_djinni_cleaning
from qgen.data.djinni_cv import run_inspect
from qgen.data.step_b import step_b_approved


def main() -> int:
    parser = argparse.ArgumentParser(description="Djinni CV inspect / preprocess. No LLM calls.")
    parser.add_argument(
        "--inspect",
        action="store_true",
        default=True,
        help="Step A: inspect raw CVs and stop (default).",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Step B: apply approved preprocessing. Refused until approval.",
    )
    args = parser.parse_args()
    if args.apply:
        if not step_b_approved(ROOT):
            print(
                "Step B is blocked until the proposed it_keywords, min_cv_chars, "
                "token cap, and near-dup threshold are approved.",
                file=sys.stderr,
            )
            return 2
        try:
            report = run_djinni_cleaning(ROOT)
        except (ConfigError, FileNotFoundError) as exc:
            print(f"Step B cannot run: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(report.get("step_b"), indent=2))
        return 0
    print("Step A: inspecting raw Djinni CVs (no filtering, no LLM calls).", flush=True)
    report = run_inspect(ROOT)
    summary = {
        "n_rows": report["n_rows"],
        "unique_ids": report["unique_ids"],
        "duplicates": report["duplicates"],
        "cv_char_quantiles": report["cv_char_quantiles"],
        "cv_token_quantiles": report["cv_token_quantiles"],
        "cv_lang": report["cv_lang"],
        "detected_language_sample": report["detected_language_sample"],
        "inspect_path": "data/interim/djinni_cv_inspect.json",
        "examples_path": "data/interim/djinni_cv_inspect_examples.json",
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

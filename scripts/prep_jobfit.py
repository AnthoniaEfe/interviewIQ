#!/usr/bin/env python3
"""Inspect and convert JobFit-JevBench pairs. No LLM calls. No dataset-repo code.

Serves: RO1, RO3 | Phase 0 preprocessing.

Usage:
    python scripts/prep_jobfit.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qgen.data.jobfit import convert_jobfit


def main() -> int:
    print("Step A: inspecting JobFit-JevBench files.", flush=True)
    report = convert_jobfit(ROOT)
    inspect = report["inspect"]
    summary = {
        "counts": inspect["counts"],
        "splits": inspect["splits"],
        "test_distinct_cvs": inspect["test_distinct_cvs"],
        "double_rated": inspect["double_rated"],
        "sampling": inspect["sampling"],
        "text": inspect["text"],
        "pii": inspect["pii"],
        "n_pairs": report["n_pairs"],
        "split_sizes": report["split_sizes"],
        "test_cvs": report["test_cvs"],
        "double_rated_written": report["double_rated"],
        "agreement": report["agreement"]["dimensions"],
        "outputs": report["outputs"],
    }
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

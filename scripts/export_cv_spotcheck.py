#!/usr/bin/env python3
"""Write the 30-CV profile spot-check review page.

Serves: RO1 | Phase 2.1.

Usage:
    python scripts/export_cv_spotcheck.py
    python scripts/export_cv_spotcheck.py --sample experiments/<run_id>/cv_spotcheck_sample.jsonl
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qgen.profiling.spotcheck import write_spotcheck_html

DEFAULT_SAMPLE = ROOT / "experiments" / "20261224-104821-p2-profile-dry" / "cv_spotcheck_sample.jsonl"
DEFAULT_OUTPUT = ROOT / "data" / "annotations" / "cv_profile_spotcheck.html"


def main() -> int:
    parser = argparse.ArgumentParser(description="Export the CV profile spot-check page.")
    parser.add_argument("--sample", type=Path, default=DEFAULT_SAMPLE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    path = write_spotcheck_html(ROOT, args.sample, args.output)
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

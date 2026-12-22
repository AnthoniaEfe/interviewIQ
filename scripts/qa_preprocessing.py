#!/usr/bin/env python3
"""Run Phase 0 preprocessing QA. No LLM calls. Does not construct pairs.

Serves: RO3 | Phase 0 preprocessing.

Usage:
    python scripts/qa_preprocessing.py
    python scripts/qa_preprocessing.py --skip-repro
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qgen.data.qa_preprocessing import run_qa


def main() -> int:
    parser = argparse.ArgumentParser(description="QA Phase 0 preprocessing artefacts.")
    parser.add_argument(
        "--skip-repro",
        action="store_true",
        help="Skip the twice-run hash check. The default runs each prep script twice.",
    )
    args = parser.parse_args()
    report = run_qa(ROOT, rerun_prep=not args.skip_repro)
    summary = {
        "preprocessing_gate_passed": report["preprocessing_gate_passed"],
        "checks": report["checks"],
        "pii_passed": report["pii"]["passed"],
        "pii_audit_csv": report["pii_audit_csv"],
        "skillspan_lexicon_passed": report["leakage"]["skillspan_lexicon"]["passed"],
        "jobfit_djinni_separate": report["leakage"]["jobfit_djinni_separation"]["passed"],
        "cv_near_dup_clusters": report["leakage"]["djinni_cv_near_dup"]["near_dup_clusters"],
        "jd_near_dup_clusters": report["leakage"]["djinni_jd_near_dup"]["near_dup_clusters"],
        "reproducibility_passed": report["reproducibility"].get("passed"),
        "freeze": "data/processed/PREPROCESSING_FREEZE.json",
        "qa_json": "data/interim/preprocessing_qa.json",
    }
    print(json.dumps(summary, indent=2))
    return 0 if report["preprocessing_gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

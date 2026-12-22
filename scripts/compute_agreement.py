#!/usr/bin/env python3
"""Compute agreement on the double-annotated gap labels.

Serves: RO1 | Phase 0.6.

Usage:
    python scripts/compute_agreement.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qgen.data.annotations import (
    AnnotationError,
    agreement_report,
    load_gold_pairs,
    write_agreement_artifacts,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute gap-label agreement.")
    parser.add_argument(
        "--labels",
        type=Path,
        default=ROOT / "data" / "annotations" / "gap_labels.parquet",
    )
    parser.add_argument("--annotator-a", default="A")
    parser.add_argument("--annotator-b", default="B")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data" / "annotations",
    )
    args = parser.parse_args()
    try:
        if not args.labels.is_file():
            raise AnnotationError(f"Labels file not found: {args.labels}")
        labels = pd.read_parquet(args.labels)
        gold = load_gold_pairs(ROOT)
        double_pair_ids = set(gold.loc[gold["double_annotated"].astype(bool), "pair_id"].astype(str))
        report = agreement_report(
            labels,
            annotator_a=args.annotator_a,
            annotator_b=args.annotator_b,
            double_pair_ids=double_pair_ids,
        )
        paths = write_agreement_artifacts(report, args.output_dir)
    except (AnnotationError, FileNotFoundError) as exc:
        print(f"Agreement computation failed: {exc}", file=sys.stderr)
        return 2
    summary = {
        "n_double": report["n_double"],
        "percent_agreement": report["percent_agreement"],
        "cohens_kappa": report["cohens_kappa"],
        "n_disagreements": report["n_disagreements"],
        "outputs": {key: str(path) for key, path in paths.items()},
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

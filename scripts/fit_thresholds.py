#!/usr/bin/env python3
"""Fit fixed and adaptive redundancy thresholds from labelled dev pairs.

Serves: RO2, RO4-ii | Phase 2.6.

Usage:
    python scripts/fit_thresholds.py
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

from qgen.diversity.calibration import (
    CalibrationError,
    fit_thresholds,
    sha256_file,
    write_thresholds,
)
from qgen.diversity.redundancy import load_redundancy_config
from qgen.evaluation.stats import cohens_kappa


def main() -> int:
    parser = argparse.ArgumentParser(description="Fit redundancy thresholds on labelled calibration pairs.")
    parser.add_argument(
        "--labels-dir",
        type=Path,
        default=ROOT / "data" / "annotations" / "redundancy",
    )
    args = parser.parse_args()
    labels_dir = args.labels_dir
    try:
        config = load_redundancy_config(ROOT)
        sample = {
            str(item["item_id"]): item
            for item in json.loads((labels_dir / "sample.json").read_text(encoding="utf-8"))
        }
        agreed_path = labels_dir / "adjudicated.csv"
        labels_path = labels_dir / "labels.parquet"
        if not agreed_path.is_file() or not labels_path.is_file():
            raise CalibrationError("Import redundancy labels before fitting thresholds.")
        agreed = pd.read_csv(agreed_path)
        long = pd.read_parquet(labels_path)
        wide = long.pivot(index="item_id", columns="annotator_id", values="label")
        if "A" not in wide.columns or "B" not in wide.columns:
            raise CalibrationError("Kappa needs labels from annotators A and B.")
        kappa = cohens_kappa(wide["A"].astype(str).tolist(), wide["B"].astype(str).tolist())
        rows = []
        for item in agreed.itertuples(index=False):
            source = sample.get(str(item.item_id))
            if source is None:
                raise CalibrationError(f"Labelled item {item.item_id} is not in the calibration sample.")
            rows.append({**source, "label": str(item.label)})
        fitted = fit_thresholds(
            rows,
            shrinkage_k=float(config.get("shrinkage_k") or 10),
            n_draws=int(config.get("bootstrap_draws") or 10000),
            seed=int(config.get("bootstrap_seed") or 42),
        )
        payload = {
            "status": "fitted",
            "global_tau": fitted["global_tau"],
            "adaptive": {dimension: block["tau"] for dimension, block in fitted["adaptive"].items()},
            "adaptive_detail": fitted["adaptive"],
            "global_bootstrap": fitted["global_bootstrap"],
            "precision_recall_table": fitted["precision_recall_table"],
            "shrinkage_k": fitted["shrinkage_k"],
            "source_hash": sha256_file(labels_path),
            "n_labels": fitted["n_labels"],
            "n_double": len(wide),
            "kappa": float(kappa),
        }
        write_thresholds(ROOT / "configs" / "thresholds.yaml", payload)
        report_path = labels_dir / "threshold_fit.json"
        report_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"global_tau": payload["global_tau"], "kappa": payload["kappa"], "n_labels": payload["n_labels"]}))
        return 0
    except (CalibrationError, FileNotFoundError, json.JSONDecodeError) as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

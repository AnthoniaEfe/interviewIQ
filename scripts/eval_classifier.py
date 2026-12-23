#!/usr/bin/env python3
"""Score classifier labels against human competency labels.

Serves: RO2, RO3 | Phase 0.7.

Usage:
    python scripts/eval_classifier.py --human labels.csv --predicted preds.jsonl
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qgen.evaluation.competency import classifier_scores
from qgen.evaluation.metrics import DIMENSIONS


def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix == ".csv":
        return pd.read_csv(path)
    if path.suffix == ".jsonl":
        return pd.read_json(path, lines=True)
    raise ValueError(f"Unsupported table: {path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate the competency classifier.")
    parser.add_argument("--human", type=Path, required=True)
    parser.add_argument("--predicted", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data" / "annotations",
    )
    args = parser.parse_args()
    human = _read_table(args.human)
    predicted = _read_table(args.predicted)
    if "question_id" not in predicted.columns and "id" in predicted.columns:
        predicted = predicted.rename(columns={"id": "question_id"})
    if "question_id" not in human.columns and "id" in human.columns:
        human = human.rename(columns={"id": "question_id"})
    human_col = "human_competency" if "human_competency" in human.columns else "competency"
    pred_col = "competency" if "competency" in predicted.columns else "predicted_competency"
    human = human[human[human_col].fillna("").astype(str).str.strip().ne("")].copy()
    merged = human.merge(predicted, on="question_id", suffixes=("_human", "_pred"))
    if merged.empty:
        print("No overlapping question_id values.", file=sys.stderr)
        return 2
    y_true = merged[human_col if human_col in merged.columns else f"{human_col}_human"].astype(str).tolist()
    if pred_col in merged.columns:
        y_pred = merged[pred_col].astype(str).tolist()
    else:
        y_pred = merged[f"{pred_col}_pred"].astype(str).tolist()
    scores = classifier_scores(y_true, y_pred)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "classifier_eval.json"
    matrix_path = args.output_dir / "classifier_confusion_matrix.csv"
    summary_path.write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")
    with matrix_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["human\\predicted", *DIMENSIONS])
        for label in DIMENSIONS:
            writer.writerow([label, *[scores["confusion_matrix"][label][other] for other in DIMENSIONS]])
    print(json.dumps({key: scores[key] for key in ("n", "accuracy", "macro_f1", "cohens_kappa")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

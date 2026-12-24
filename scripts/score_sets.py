#!/usr/bin/env python3
"""Score question sets. Classifier dry-run is the default.

Serves: RO2, RO3 | Phase 1.5.

Usage:
    python scripts/score_sets.py --run-dir experiments/<run_id> --classifier-run experiments/<classifier_run> --out experiments/<run_id>/analysis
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
from qgen.evaluation.nondeterminism import eval_encoder
from qgen.evaluation.score_sets import (
    build_classifier,
    classify_batches,
    default_classifier_run,
    estimate_classifier,
    label_rows,
    load_existing_labels,
    load_metrics_config,
    load_sets,
    open_classifier_client,
    pairs_index,
    plan_classifier_batches,
    score_sets,
    write_jsonl,
    write_metrics,
)
from qgen.pipeline.pilot_baseline import record_ledger


def _resolve(path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else ROOT / candidate


def main() -> int:
    parser = argparse.ArgumentParser(description="Score question sets.")
    parser.add_argument("--run-dir", nargs="+", required=True)
    parser.add_argument("--classifier-run", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--dry-run", action="store_true", help="Estimate classifier cost. This is the default.")
    parser.add_argument("--live", action="store_true", help="Call the classifier API.")
    parser.add_argument("--local-only", action="store_true", help="Compute local metrics only. No classifier calls.")
    parser.add_argument("--concurrency", type=int, default=None)
    args = parser.parse_args()
    if args.dry_run and args.live:
        print("Choose either --dry-run or --live.", file=sys.stderr)
        return 2
    if args.local_only and args.live:
        print("--local-only cannot be combined with --live.", file=sys.stderr)
        return 2
    dry_run = not args.live
    run_dirs = [_resolve(item) for item in args.run_dir]
    if args.out is not None and len(run_dirs) > 1:
        print("--out can be used with only one --run-dir.", file=sys.stderr)
        return 2
    try:
        metrics_config = load_metrics_config(ROOT)
        pairs_by_id = pairs_index(ROOT)
        if args.local_only:
            classifier_run = _resolve(args.classifier_run) if args.classifier_run else None
            classifier = None
            grouped = {run_dir: load_sets(run_dir) for run_dir in run_dirs}
            all_sets = [row for rows in grouped.values() for row in rows if row.get("status") == "ok"]
            existing = load_existing_labels(classifier_run / "classifier_labels.jsonl") if classifier_run is not None else {}
            for run_dir in run_dirs:
                existing.update(load_existing_labels(run_dir / "analysis" / "classifier_labels.jsonl"))
            estimate = {"calls": 0, "input_tokens": 0, "output_tokens_upper_bound": 0, "estimated_usd": 0.0}
            labels = existing
            client = None
            run = None
            batches = []
        else:
            classifier_run = _resolve(args.classifier_run) if args.classifier_run else default_classifier_run(ROOT, dry_run=dry_run)
            client, run = open_classifier_client(ROOT, classifier_run, dry_run=dry_run)
            classifier = build_classifier(ROOT, client, metrics_config)
            grouped = {run_dir: load_sets(run_dir) for run_dir in run_dirs}
            all_sets = [row for rows in grouped.values() for row in rows if row.get("status") == "ok"]
            batches = plan_classifier_batches(all_sets, pairs_by_id, classifier)
            existing = load_existing_labels(classifier_run / "classifier_labels.jsonl")
        if args.local_only:
            pass
        elif dry_run:
            estimate = estimate_classifier(client, batches)
            labels = existing
        else:
            missing = []
            for batch in batches:
                pending = [item for item in batch["questions"] if item["id"] not in existing]
                if pending:
                    missing.append(batch)
            labels = dict(existing)
            concurrency = int(args.concurrency if args.concurrency is not None else (metrics_config.get("classifier") or {}).get("concurrency") or 4)
            labels.update(classify_batches(classifier, missing, concurrency=concurrency))
            estimate = None
        _, embed = eval_encoder(ROOT)
        taus = [float(item) for item in metrics_config["redundancy_taus"]]
        outputs = []
        for run_dir, rows in grouped.items():
            out_dir = _resolve(args.out) if args.out else run_dir / "analysis"
            scored = score_sets(rows, pairs_by_id, labels, embed=embed, metrics_config=metrics_config)
            metrics_path = out_dir / "metrics_per_set.csv"
            labels_path = out_dir / "classifier_labels.jsonl"
            write_metrics(metrics_path, scored, taus)
            prompt_hash = classifier.prompt_hash if classifier is not None else ""
            labels_for_run = label_rows(rows, labels, prompt_hash)
            if not args.local_only or labels_for_run:
                write_jsonl(labels_path, labels_for_run)
            outputs.append({"run_dir": run_dir.name, "metrics": str(metrics_path), "labels": str(labels_path), "n_sets": len(scored)})
        if args.local_only:
            pass
        elif estimate is None:
            write_jsonl(classifier_run / "classifier_labels.jsonl", label_rows(all_sets, labels, classifier.prompt_hash))
            summary = run.close()
            estimate = {
                "calls": int((summary.get("totals") or {}).get("calls") or 0),
                "input_tokens": int((summary.get("totals") or {}).get("input_tokens") or 0),
                "output_tokens_upper_bound": int((summary.get("totals") or {}).get("output_tokens") or 0),
                "estimated_usd": float((summary.get("totals") or {}).get("cost_usd") or 0.0),
            }
            record_ledger(ROOT, run, None)
        else:
            write_jsonl(classifier_run / "classifier_labels.jsonl", label_rows(all_sets, labels, classifier.prompt_hash))
            (classifier_run / "dry_run_estimate.json").write_text(json.dumps(estimate, indent=2) + "\n", encoding="utf-8")
            record_ledger(ROOT, run, estimate)
    except ConfigError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps({
        "dry_run": dry_run,
        "classifier_run": classifier_run.name if classifier_run is not None else None,
        "classifier_prompt_hash": classifier.prompt_hash if classifier is not None else None,
        "n_sets": len(all_sets),
        "estimate": estimate,
        "outputs": outputs,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

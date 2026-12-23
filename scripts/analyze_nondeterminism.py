#!/usr/bin/env python3
"""Measure nondeterminism across repeated baseline question sets.

Serves: RO3, RO4 | Phase 1.4.

Usage:
    python scripts/analyze_nondeterminism.py --run-id <analysis_run_id>
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qgen.config import ConfigError, load_yaml
from qgen.evaluation.nondeterminism import (
    DEFAULT_TAUS,
    analyze,
    append_report_summary,
    eval_encoder,
    load_metrics,
    load_repeat_sets,
    repeat_identity,
    write_analysis,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyse nondeterminism across baseline repeats.")
    parser.add_argument("--pairs-file", default="data/splits/repeat20.json")
    parser.add_argument("--runs", nargs="*", default=None, help="Baseline run directories. Default: live test runs covering the repeat pairs.")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--skip-embeddings", action="store_true")
    parser.add_argument("--no-report", action="store_true")
    args = parser.parse_args()
    pairs_file = Path(args.pairs_file)
    if not pairs_file.is_absolute():
        pairs_file = ROOT / pairs_file
    runs = None
    if args.runs:
        runs = [Path(item) if Path(item).is_absolute() else ROOT / item for item in args.runs]
    try:
        sets, run_dirs = load_repeat_sets(ROOT, runs, pairs_file)
        competencies = load_yaml(ROOT / "configs" / "competencies.yaml")
        taus = tuple(float(item) for item in (competencies.get("redundancy") or {}).get("eval_thresholds") or DEFAULT_TAUS)
        metrics = load_metrics(run_dirs, [str(item["pair_id"]) for item in sets] or json.loads(pairs_file.read_text())["pair_ids"])
        embed = None
        eval_model = str((load_yaml(ROOT / "configs" / "models.yaml").get("embeddings") or {}).get("eval_model") or "")
        embedding_error = None
        if sets and not args.skip_embeddings:
            try:
                eval_model, embed = eval_encoder(ROOT)
            except Exception as exc:
                embedding_error = f"{type(exc).__name__}: {exc}"
                print(f"Cosine overlap is TBD: {embedding_error}", file=sys.stderr)
        rows, summary = analyze(sets, metrics, embed=embed, taus=taus)
    except ConfigError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    run_id = args.run_id or datetime.now().strftime("%Y%m%d-%H%M%S") + "-p1-nondeterminism"
    output_dir = ROOT / "experiments" / run_id
    csv_path, summary_path = write_analysis(output_dir, rows, summary)
    identity = repeat_identity(sets)
    (output_dir / "analysis" / "nondeterminism_manifest.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "pairs_file": str(pairs_file.relative_to(ROOT)) if pairs_file.is_relative_to(ROOT) else str(pairs_file),
                "source_runs": [path.name for path in run_dirs],
                "eval_model": eval_model,
                "embedding_error": embedding_error,
                "taus": list(taus),
                "metrics_present": bool(metrics),
                "identity": identity,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    if not args.no_report:
        append_report_summary(ROOT / "report.md", summary, str(csv_path.relative_to(ROOT)))
    print("\n".join(summary))
    print(str(csv_path))
    print(str(summary_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Descriptive summary of baseline metrics. No API calls and no hypothesis tests.

Serves: RO3 | Phase 1.7.

Usage:
    python scripts/summarize_baseline.py --run-dir experiments/<main_naive> experiments/<main_instructed>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qgen.evaluation.baseline_summary import (
    cost_totals,
    failure_counts,
    load_baseline_rows,
    load_pair_strata,
    load_summary_config,
    nondeterminism_summary,
    summarize_rows,
    write_summary_csv,
)


def _resolve(path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else ROOT / candidate


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarise baseline metrics.")
    parser.add_argument("--run-dir", nargs="+", required=True)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--nondeterminism", default=None)
    parser.add_argument("--bootstrap-draws", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    run_dirs = [_resolve(item) for item in args.run_dir]
    config = load_summary_config(ROOT)
    summary_cfg = dict(config.get("summary") or {})
    draws = int(args.bootstrap_draws if args.bootstrap_draws is not None else summary_cfg.get("bootstrap_draws") or 10_000)
    seed = int(args.seed if args.seed is not None else summary_cfg.get("bootstrap_seed") or 42)
    strata = load_pair_strata(ROOT, config)
    rows = load_baseline_rows(run_dirs, strata)
    summary = summarize_rows(rows, n_draws=draws, seed=seed)
    run_id = args.run_id or "p1-baseline-summary"
    analysis = ROOT / "experiments" / run_id / "analysis"
    nondeterminism_path = _resolve(args.nondeterminism) if args.nondeterminism else None
    if nondeterminism_path is None:
        candidates = sorted((ROOT / "experiments").glob("*/analysis/nondeterminism.csv"))
        nondeterminism_path = candidates[-1] if candidates else None
    payload = {
        "run_id": run_id,
        "source_runs": [path.name for path in run_dirs],
        "bootstrap_draws": draws,
        "bootstrap_seed": seed,
        "hypothesis_tests": None,
        "metrics": summary,
        "failure_counts": failure_counts(rows),
        "cost_totals": cost_totals(run_dirs, rows),
        "nondeterminism": nondeterminism_summary(nondeterminism_path) if nondeterminism_path else [],
        "nondeterminism_source": str(nondeterminism_path.relative_to(ROOT)) if nondeterminism_path else None,
        "notes": [
            "Summaries are descriptive. No hypothesis tests are computed.",
            "instructed_minus_naive is the paired difference on the same pairs.",
            "Bootstrap intervals resample CV-JD pairs.",
            "Coverage fraction, L1 budget deviation, and normalised entropy use classifier labels when those labels are present.",
        ],
    }
    analysis.mkdir(parents=True, exist_ok=True)
    summary_path = analysis / "summary.json"
    summary_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    table_path = analysis / "tables" / "baseline_summary.csv"
    write_summary_csv(table_path, summary)
    print(summary_path)
    print(table_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

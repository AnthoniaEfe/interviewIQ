#!/usr/bin/env python3
"""Judge question sets. Dry-run is the default.

Serves: RO3 | Phase 1.6.

Usage:
    python scripts/judge_sets.py --run-dir experiments/<run_id> --role judge --repeat-id 1 --dry-run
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

from qgen.config import ConfigError, load_config
from qgen.data.splits import load_repeat_pair_ids
from qgen.evaluation.judge_sets import (
    estimate_judge,
    load_judge_config,
    load_sets,
    plan_judge_calls,
    run_judge_calls,
    score_rows,
    select_stability_sets,
    shuffle_sets,
    stability_agreement,
    write_jsonl,
    write_scores,
)
from qgen.evaluation.score_sets import pairs_index
from qgen.llm.client import LLMClient, RunContext
from qgen.pipeline.pilot_baseline import record_ledger


def _resolve(path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else ROOT / candidate


def _read_scores(path: Path) -> list[dict]:
    import csv
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    parser = argparse.ArgumentParser(description="Judge question sets.")
    parser.add_argument("--run-dir", nargs="+", required=True)
    parser.add_argument("--role", default="judge", choices=("judge",))
    parser.add_argument("--repeat-id", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--stability", action="store_true", help="Re-judge 20 sets per arm.")
    parser.add_argument("--judge-run", default=None)
    parser.add_argument("--concurrency", type=int, default=None)
    args = parser.parse_args()
    if args.dry_run and args.live:
        print("Choose either --dry-run or --live.", file=sys.stderr)
        return 2
    dry_run = not args.live
    run_dirs = [_resolve(item) for item in args.run_dir]
    try:
        judge_cfg = load_judge_config(ROOT)
        pairs_by_id = pairs_index(ROOT)
        grouped = {run_dir: [row for row in load_sets(run_dir) if row.get("status") == "ok"] for run_dir in run_dirs}
        all_sets = [row for rows in grouped.values() for row in rows]
        if args.stability:
            preferred = load_repeat_pair_ids(ROOT / "data" / "splits" / "repeat20.json")
            all_sets = select_stability_sets(
                all_sets,
                per_arm=int(judge_cfg["stability_pairs_per_arm"]),
                seed=int(judge_cfg["order_seed"]),
                preferred_pair_ids=preferred,
            )
        else:
            all_sets = shuffle_sets(all_sets, seed=int(judge_cfg["order_seed"]) + int(args.repeat_id))
        planned = plan_judge_calls(
            all_sets,
            pairs_by_id,
            prompt=judge_cfg["prompt"],
            order_seed=int(judge_cfg["order_seed"]),
            judge_repeat_id=int(args.repeat_id),
        )
        if args.judge_run:
            judge_run = _resolve(args.judge_run)
        else:
            suffix = "dry" if dry_run else "live"
            kind = "stability" if args.stability else "judge"
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            judge_run = ROOT / "experiments" / f"{stamp}-p1-{kind}-r{int(args.repeat_id)}-{suffix}"
        run = RunContext(judge_run.name, "p1", "judge", "judge", experiments_dir=judge_run.parent, dry_run=dry_run)
        client = LLMClient(run, config=load_config(ROOT))
        if dry_run:
            estimate = estimate_judge(client, planned, judge_repeat_id=int(args.repeat_id), max_tokens=int(judge_cfg["max_tokens"]))
            results = []
            record_ledger(ROOT, run, estimate)
            (judge_run / "dry_run_estimate.json").write_text(json.dumps(estimate, indent=2) + "\n", encoding="utf-8")
        else:
            concurrency = int(args.concurrency if args.concurrency is not None else judge_cfg["concurrency"])
            results = run_judge_calls(
                client,
                planned,
                judge_run,
                judge_repeat_id=int(args.repeat_id),
                max_tokens=int(judge_cfg["max_tokens"]),
                prompt_file_hash=str(judge_cfg["prompt_file_hash"]),
                concurrency=concurrency,
            )
            summary = run.close()
            totals = summary.get("totals") or {}
            estimate = {
                "calls": int(totals.get("calls") or 0),
                "input_tokens": int(totals.get("input_tokens") or 0),
                "output_tokens_upper_bound": int(totals.get("output_tokens") or 0),
                "estimated_usd": float(totals.get("cost_usd") or 0.0),
            }
            record_ledger(ROOT, run, None)
        rows = score_rows(results)
        if not dry_run:
            write_jsonl(judge_run / "judge_scores.jsonl", results)
            combined = judge_run / "analysis" / "judge_scores.csv"
            write_scores(combined, rows)
            for run_dir, source_rows in grouped.items():
                keys = {(str(row["pair_id"]), str(row["arm"]), int(row["repeat_id"])) for row in source_rows}
                subset = [
                    row for row in rows
                    if (str(row["pair_id"]), str(row["arm"]), int(row["generation_repeat_id"])) in keys
                ]
                name = "judge_scores.csv" if not args.stability else "judge_scores_stability.csv"
                write_scores(run_dir / "analysis" / name, subset)
        stability = None
        if args.stability and results:
            previous = []
            for run_dir in run_dirs:
                previous.extend(_read_scores(run_dir / "analysis" / "judge_scores.csv"))
            stability = stability_agreement(previous, rows)
            (judge_run / "analysis" / "judge_stability.json").write_text(json.dumps(stability, indent=2) + "\n", encoding="utf-8")
    except ConfigError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps({
        "dry_run": dry_run,
        "judge_run": judge_run.name,
        "role": args.role,
        "judge_repeat_id": int(args.repeat_id),
        "n_sets": len(planned),
        "prompt_file_hash": judge_cfg["prompt_file_hash"],
        "estimate": estimate,
        "n_ok": sum(1 for row in results if row.get("status") == "ok"),
        "stability": stability,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

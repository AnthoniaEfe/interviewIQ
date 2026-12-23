#!/usr/bin/env python3
"""Generate baseline question sets. Dry-run is the default.

Serves: RO3 | Phase 1.2.

Usage:
    python scripts/run_baseline.py --split dev --limit 10 --arm both --repeat-id 0 --seed 42 --run-name p1-baseline --dry-run
    python scripts/run_baseline.py --split dev --limit 10 --arm both --live
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qgen.config import ConfigError, is_unset, load_yaml
from qgen.pipeline.pilot_baseline import run_baseline


def main() -> int:
    parser = argparse.ArgumentParser(description="Run baseline question generation.")
    parser.add_argument("--split", default="dev", choices=("dev", "test"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--pairs-file", default=None, help="JSON file of pair ids, such as data/splits/repeat20.json.")
    parser.add_argument("--arm", default="both", choices=("both", "baseline_naive", "baseline_instructed"))
    parser.add_argument("--repeat-id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", default="p1-baseline")
    parser.add_argument("--dry-run", action="store_true", help="Estimate only. This is the default.")
    parser.add_argument("--live", action="store_true", help="Call the API. Refused unless this flag is set.")
    parser.add_argument("--pilot", action="store_true", help="Use Phase 1.2 pilot generation settings.")
    parser.add_argument("--reasoning-effort", choices=("none", "low"), default=None)
    parser.add_argument("--concurrency", type=int, default=None)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    if args.dry_run and args.live:
        print("Choose either --dry-run or --live.", file=sys.stderr)
        return 2
    dry_run = not args.live
    common = load_yaml(ROOT / "configs" / "generation_common.yaml")
    unset = is_unset(common.get("reasoning_effort")) or is_unset(common.get("max_tokens"))
    pilot = bool(args.pilot) or unset
    if args.live and unset:
        print("Refusing live baseline: generation_common settings are TBD.", file=sys.stderr)
        return 2
    if args.live and pilot and args.split != "dev":
        print("Refusing live pilot on the test split.", file=sys.stderr)
        return 2
    if args.live and not (ROOT / "configs" / "baseline_v1.freeze.json").is_file() and args.split == "test":
        print("Refusing live test baseline: configs/baseline_v1.freeze.json is missing.", file=sys.stderr)
        return 2
    pair_ids = None
    if args.pairs_file is not None:
        if args.limit is not None:
            print("Choose either --limit or --pairs-file.", file=sys.stderr)
            return 2
        from qgen.data.splits import load_repeat_pair_ids

        pairs_path = Path(args.pairs_file)
        if not pairs_path.is_absolute():
            pairs_path = ROOT / pairs_path
        pair_ids = load_repeat_pair_ids(pairs_path)
    try:
        manifest = run_baseline(
            ROOT,
            split=args.split,
            limit=args.limit,
            arm=args.arm,
            repeat_id=args.repeat_id,
            seed=args.seed,
            run_name=args.run_name,
            dry_run=dry_run,
            pilot=pilot,
            reasoning_effort=args.reasoning_effort,
            pair_ids=pair_ids,
            resume=not args.no_resume,
            concurrency=args.concurrency,
        )
    except ConfigError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    estimate = manifest["estimate"]
    print(json.dumps({
        "run_id": manifest["run_id"],
        "dry_run": dry_run,
        "split": args.split,
        "arms": manifest["arms"],
        "n_pairs": len(manifest["pair_ids"]),
        "estimated_calls": estimate["calls"],
        "estimated_input_tokens": estimate["input_tokens"],
        "estimated_output_tokens_upper_bound": estimate["output_tokens_upper_bound"],
        "estimated_usd_upper_bound": estimate["estimated_usd"],
        "within_budget": estimate["within_budget"],
        "budget_report": estimate["budget_report"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Run the treatment or ablation pipeline. Dry-run is the default.

Serves: RO1-RO4 | Phase 2.8.

Usage:
    python scripts/run_treatment.py --arm treatment_full --split dev --limit 10 --repeat-id 1 --dry-run --run-name p2-pilot
    python scripts/run_treatment.py --arm instructed_plus_filter --split dev --limit 10 --live --approved
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qgen.config import load_config
from qgen.llm.client import LLMClient, RunContext
from qgen.pipeline.pilot_baseline import record_ledger
from qgen.pipeline.treatment import (
    PILOT_ARMS,
    TreatmentError,
    TreatmentPipeline,
    assert_phase1_contracts,
    list_arm_configs,
    select_pairs,
    summarise_dry_run,
)


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run treatment question generation.")
    parser.add_argument("--arm", required=True)
    parser.add_argument("--split", default="dev", choices=("dev", "test"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--repeat-id", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--approved", action="store_true")
    parser.add_argument("--run-name", default="p2-pilot")
    args = parser.parse_args()
    if args.dry_run and args.live:
        print("Choose either --dry-run or --live.", file=sys.stderr)
        return 2
    dry_run = not args.live
    try:
        arms = list_arm_configs(ROOT)
        requested = list(PILOT_ARMS) if args.arm == "pilot" else [args.arm]
        unknown = [name for name in requested if name not in arms]
        if unknown:
            raise TreatmentError(f"Unknown arm {unknown}.")
        if args.split == "test" and dry_run is False:
            freeze = ROOT / "configs" / "treatment_v1.freeze.json"
            if not freeze.is_file():
                raise TreatmentError("Live test treatment needs configs/treatment_v1.freeze.json.")
            payload = json.loads(freeze.read_text(encoding="utf-8"))
            if str(payload.get("status")) != "frozen":
                raise TreatmentError("Live test treatment needs a completed treatment_v1 freeze.")
        if args.limit is not None and args.limit > 10 and args.split == "dev" and args.run_name.endswith("pilot"):
            raise TreatmentError("The Phase 2.8 pilot is capped at 10 development pairs.")
        if args.live and not args.approved:
            raise TreatmentError("Live treatment needs --live and --approved after the dry-run estimate.")
        if args.live and args.split != "dev":
            raise TreatmentError("The Phase 2.8 live pilot may use the development split only.")
        contracts = assert_phase1_contracts(ROOT, split=args.split)
        pairs = select_pairs(ROOT, split=args.split, limit=args.limit)
        if args.limit is not None and args.limit > 10 and "pilot" in args.run_name:
            raise TreatmentError("The Phase 2.8 pilot is capped at 10 development pairs.")
        run_id = f"{_stamp()}-{args.run_name}-{'dry' if dry_run else 'live'}"
        config = load_config(ROOT)
        run = RunContext(
            run_id,
            "p2",
            "treatment",
            "+".join(requested),
            experiments_dir=config.experiments_dir,
            dry_run=dry_run,
        )
        client = LLMClient(run, config=config)
        pipeline = TreatmentPipeline(client, project_root=ROOT)
        sets = []
        for arm_name in requested:
            for pair in pairs:
                sets.append(
                    pipeline.generate(
                        pair,
                        arm_name,
                        args.repeat_id,
                        dry_run=dry_run,
                        allow_proxy=dry_run,
                    )
                )
        run_dir = run.run_dir
        rows = [item.as_dict() for item in sets]
        (run_dir / "question_sets.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )
        summary = summarise_dry_run(sets) if dry_run else {
            "n_sets": len(sets),
            "n_ok": sum(1 for item in sets if item.status == "ok"),
        }
        payload = {
            "run_id": run_id,
            "dry_run": dry_run,
            "split": args.split,
            "arms": requested,
            "n_pairs": len(pairs),
            "repeat_id": args.repeat_id,
            "contracts": contracts,
            "summary": summary,
        }
        (run_dir / "treatment_manifest.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        estimate = {
            "calls": int(summary.get("generation_calls") or 0) + int(summary.get("gap_llm_upper_calls") or 0),
            "input_tokens": int(summary.get("generation_input_tokens") or 0)
            + int(summary.get("gap_llm_upper_input_tokens") or 0),
            "output_tokens_upper_bound": int(summary.get("generation_output_upper") or 0),
            "estimated_usd": float(summary.get("generation_usd") or 0.0)
            + float(summary.get("gap_llm_upper_usd") or 0.0),
        }
        if dry_run:
            record_ledger(ROOT, run, estimate)
        else:
            record_ledger(ROOT, run, None)
        print(json.dumps(payload, indent=2))
        if dry_run:
            print(
                "Live pilot was not started. Re-run with --live --approved after reviewing the estimate.",
                file=sys.stderr,
            )
        return 0
    except (TreatmentError, RuntimeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

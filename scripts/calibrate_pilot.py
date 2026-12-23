#!/usr/bin/env python3
"""Calibrate the Phase 1.2 baseline pilot on dev pairs.

Serves: RO3 | Phase 1.2.

Dry-run is the default. Live calibration requires --live.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qgen.config import load_yaml
from qgen.data.pair_llm import load_pairs_with_llm_texts
from qgen.data.splits import verify_splits
from qgen.llm.client import RunContext
from qgen.pipeline.pilot_baseline import (
    calibration_report,
    choose_effort,
    estimate_pilot,
    evaluate_question_sets,
    load_pilot_config,
    make_run_id,
    pilot_client,
    read_jsonl,
    recommended_max_tokens,
    role_stats,
    record_ledger,
    run_baseline,
    select_pairs,
)


def _print_estimate(estimate: dict[str, Any]) -> None:
    print(json.dumps(estimate, indent=2))
    full = estimate["full_pilot"]
    print(
        f"Full pilot estimate: {full['calls']} calls, {full['input_tokens']} input tokens, "
        f"{full['output_tokens_upper_bound']} output tokens upper bound, "
        f"${full['estimated_usd']:.6f} upper bound."
    )
    print(
        f"Budget: per-run cap ${estimate['per_run_cap']:.2f}; "
        f"Phase 1 cap ${estimate['phase_cap']:.2f}; "
        f"already spent ${estimate['phase_already_spent_usd']:.6f}."
    )


def dry_run(root: Path, seed: int, run_name: str) -> int:
    verify_splits(root / "data" / "splits")
    estimate = estimate_pilot(root, seed=seed)
    run_id = make_run_id(run_name, dry_run=True)
    run = RunContext(run_id, "p1", "calibrate_pilot", "both", experiments_dir=root / "experiments", dry_run=True)
    (run.run_dir / "dry_run_estimate.json").write_text(json.dumps(estimate, indent=2) + "\n", encoding="utf-8")
    record_ledger(root, run, estimate["full_pilot"])
    report = calibration_report(root, generation_runs=[], evaluation_run=None, chosen_effort=None)
    report += (
        "\n## Dry-run estimate\n\n"
        f"Dry-run `{run_id}` estimated the full pilot at {estimate['full_pilot']['calls']} calls, "
        f"{estimate['full_pilot']['input_tokens']} input tokens, "
        f"{estimate['full_pilot']['output_tokens_upper_bound']} output tokens as an upper bound, "
        f"and ${estimate['full_pilot']['estimated_usd']:.6f} upper bound. "
        "Live calibration has not been run.\n"
    )
    report_path = root / str(load_pilot_config(root)["report"])
    report_path.write_text(report, encoding="utf-8")
    _print_estimate(estimate)
    print(f"Wrote {run_id} and {report_path.relative_to(root)}.")
    print("Waiting for go-ahead before the live pilot.")
    return 0


def _set_yaml_scalar(path: Path, key: str, value: str, *, section: str | None = None) -> None:
    lines = path.read_text(encoding="utf-8").splitlines()
    current = None
    replaced = False
    for index, line in enumerate(lines):
        if line and not line.startswith(" ") and line.rstrip().endswith(":"):
            current = line.split(":", 1)[0]
        if section is None:
            if re.match(rf"^{re.escape(key)}:", line):
                lines[index] = f"{key}: {value}"
                replaced = True
                break
        elif current == section and re.match(rf"^\s+{re.escape(key)}:", line):
            indent = line[: len(line) - len(line.lstrip())]
            lines[index] = f"{indent}{key}: {value}"
            replaced = True
            break
    if not replaced:
        raise SystemExit(f"Could not update {key} in {path}.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _apply_recommendations(root: Path, generation_runs: list[Path], evaluation_run: Path, chosen: str) -> None:
    sets = []
    for run_dir in generation_runs:
        sets.extend(read_jsonl(run_dir / "question_sets.jsonl"))
    chosen_outputs = [
        float((row.get("usage") or {}).get("output_tokens") or 0)
        for row in sets
        if row.get("reasoning_effort") == chosen and row.get("status") == "ok"
    ]
    gen_cap = recommended_max_tokens(chosen_outputs)
    calls = read_jsonl(evaluation_run / "llm_calls.jsonl")
    cls_cap = role_stats(calls, "classifier")["recommended_max_tokens"]
    judge_cap = role_stats(calls, "judge")["recommended_max_tokens"]
    common = root / "configs" / "generation_common.yaml"
    models = root / "configs" / "models.yaml"
    _set_yaml_scalar(common, "reasoning_effort", chosen)
    if gen_cap is not None:
        _set_yaml_scalar(common, "max_tokens", str(gen_cap))
        _set_yaml_scalar(models, "max_tokens", str(gen_cap), section="generation")
        _set_yaml_scalar(models, "reasoning_effort", chosen, section="generation")
    if cls_cap is not None:
        _set_yaml_scalar(models, "max_tokens", str(cls_cap), section="classifier")
    if judge_cap is not None:
        _set_yaml_scalar(models, "max_tokens", str(judge_cap), section="judge")


def live_pilot(root: Path, seed: int, run_name: str) -> int:
    pilot = load_pilot_config(root)
    verify_splits(root / "data" / "splits")
    pairs = load_pairs_with_llm_texts(root)
    confirm = select_pairs(pairs, split="dev", limit=int(pilot["confirm_pairs"]), seed=seed)
    compare_ids = [str(item) for item in confirm["pair_id"].tolist()[: int(pilot["confirm_pairs"])]]
    compare_ids_5 = compare_ids[: int(pilot["compare_pairs"])]
    confirm_ids = compare_ids
    generation_runs: list[Path] = []
    stage_rows: dict[str, list[dict[str, Any]]] = {}
    for effort in pilot["compare_reasoning_efforts"]:
        manifest = run_baseline(
            root,
            split="dev",
            limit=None,
            arm="both",
            repeat_id=0,
            seed=seed,
            run_name=f"{run_name}-compare-{effort}",
            dry_run=False,
            pilot=True,
            reasoning_effort=str(effort),
            pair_ids=compare_ids_5,
        )
        run_dir = root / "experiments" / manifest["run_id"]
        generation_runs.append(run_dir)
        stage_rows[str(effort)] = read_jsonl(run_dir / "question_sets.jsonl")
    chosen = choose_effort(stage_rows)
    confirm_manifest = run_baseline(
        root,
        split="dev",
        limit=None,
        arm="both",
        repeat_id=0,
        seed=seed,
        run_name=f"{run_name}-confirm-{chosen}",
        dry_run=False,
        pilot=True,
        reasoning_effort=chosen,
        pair_ids=confirm_ids,
    )
    confirm_dir = root / "experiments" / confirm_manifest["run_id"]
    generation_runs.append(confirm_dir)

    # Unique pilot sets: both efforts on the comparison pairs, and the chosen effort on the new pairs.
    unique: dict[tuple[str, str, str], dict[str, Any]] = {}
    for run_dir in generation_runs:
        for row in read_jsonl(run_dir / "question_sets.jsonl"):
            key = (str(row["pair_id"]), str(row["arm"]), str(row.get("reasoning_effort")))
            unique[key] = row
    existing_eval = sorted((root / "experiments").glob(f"*-{run_name}-eval-live"))
    eval_id = existing_eval[-1].name if existing_eval else make_run_id(f"{run_name}-eval", dry_run=False)
    eval_run = RunContext(eval_id, "p1", "calibrate_eval", "both", experiments_dir=root / "experiments", dry_run=False)
    models = load_yaml(root / "configs" / "models.yaml")
    client = pilot_client(
        root,
        eval_run,
        reasoning_effort=chosen,
        max_tokens=int(pilot["pilot_generation_max_tokens"]),
    )
    pairs_by_id = {str(row["pair_id"]): row for row in pairs.to_dict(orient="records")}
    try:
        evaluate_question_sets(root, client, eval_run, list(unique.values()), pairs_by_id)
    finally:
        record_ledger(root, eval_run, None)
    del models
    _apply_recommendations(root, generation_runs, eval_run.run_dir, chosen)
    report = calibration_report(root, generation_runs=generation_runs, evaluation_run=eval_run.run_dir, chosen_effort=chosen)
    report_path = root / str(pilot["report"])
    report_path.write_text(report, encoding="utf-8")
    print(json.dumps({"chosen_reasoning_effort": chosen, "evaluation_run": eval_id, "report": str(report_path)}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibrate the Phase 1.2 baseline pilot on dev pairs.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", default="p1-pilot")
    args = parser.parse_args()
    if args.dry_run and args.live:
        print("Choose either --dry-run or --live.", file=sys.stderr)
        return 2
    if args.live:
        return live_pilot(ROOT, args.seed, args.run_name)
    return dry_run(ROOT, args.seed, args.run_name)


if __name__ == "__main__":
    raise SystemExit(main())

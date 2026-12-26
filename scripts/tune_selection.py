#!/usr/bin/env python3
"""Tune question selectors on cached development pools.

Serves: RO2, RO4-iii | Phase 2.7.

Selector scoring is offline and costs $0. Judge scoring of the shortlist is
dry-run by default. Live judging needs ``--live --approved``. Test pairs are
refused. Winners are written to configs/treatment.yaml only after judge scores
exist.

Usage:
    python scripts/tune_selection.py --split dev
    python scripts/tune_selection.py --split dev --live --approved
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qgen.config import load_config
from qgen.data.pair_llm import load_pairs_with_llm_texts
from qgen.data.pairs import make_embedder
from qgen.diversity.budget import CompetencyBudget
from qgen.diversity.redundancy import filter_model_name
from qgen.diversity.select import SelectionError
from qgen.diversity.tune import (
    build_grid,
    cached_pools_ready,
    embed_lookup,
    load_dev_pool_map,
    load_tune_config,
    make_selector,
    mean_metrics,
    pick_judge_winner,
    require_dev_split,
    sample_dev_pairs,
    score_selected_set,
    shortlist,
    summarise_judge_cell,
    write_selection_winners,
)
from qgen.evaluation.judge_sets import (
    estimate_judge,
    load_judge_config,
    plan_judge_calls,
    run_judge_calls,
)
from qgen.llm.client import LLMClient, RunContext
from qgen.pipeline.pilot_baseline import record_ledger


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")


def main() -> int:
    parser = argparse.ArgumentParser(description="Tune selectors on cached development pools.")
    parser.add_argument("--split", default="dev")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--approved", action="store_true")
    args = parser.parse_args()
    try:
        require_dev_split(args.split)
        if args.live and not args.approved:
            raise SelectionError("Live judge scoring needs --live and --approved.")
        tune = load_tune_config(ROOT)
        variant = str(tune["pool_variant"])
        if not cached_pools_ready(ROOT, variant):
            raise SelectionError(
                f"Cached {variant} development pools are missing. "
                "Generate them after the Phase 2.6 dry-run approval, then re-run tuning."
            )
        budget = CompetencyBudget.from_treatment(ROOT)
        pairs = load_pairs_with_llm_texts(ROOT)
        dev = pairs[pairs["split"].astype(str) == "dev"]
        pools = load_dev_pool_map(ROOT, variant)
        model_name = filter_model_name(ROOT)
        embedder = make_embedder(model_name, project_root=ROOT)

        def encode(texts: list[str]) -> np.ndarray:
            return embedder.encode(texts)

        grid = build_grid(tune)
        cell_rows: list[dict] = []
        selected_by_cell: dict[str, list[dict]] = {}
        pair_lookup = {str(row.pair_id): row for row in dev.itertuples(index=False)}
        for cell in grid:
            selector = make_selector(cell, tune["priority_weight_sets"])
            metrics_rows = []
            selected_sets = []
            for pair_id, questions in pools.items():
                pair = pair_lookup[pair_id]
                texts = [str(item["text"]) for item in questions] + [
                    str(pair.jd_text_llm),
                    str(pair.cv_text_llm),
                ]
                vectors = embed_lookup(encode, texts)
                embeddings = {}
                prepared = []
                for index, item in enumerate(questions):
                    question_id = str(item.get("question_id") or f"{pair_id}:{index}")
                    embeddings[question_id] = vectors[str(item["text"])]
                    prepared.append({**item, "question_id": question_id, "pool_index": index})
                result = selector.select(
                    prepared,
                    budget=budget,
                    embeddings=embeddings,
                    jd_embedding=vectors[str(pair.jd_text_llm)],
                    cv_embedding=vectors[str(pair.cv_text_llm)],
                )
                metrics_rows.append(
                    score_selected_set(
                        result.selected,
                        embeddings,
                        jd_embedding=vectors[str(pair.jd_text_llm)],
                        cv_embedding=vectors[str(pair.cv_text_llm)],
                        budget=budget,
                    )
                )
                selected_sets.append(
                    {
                        "pair_id": pair_id,
                        "arm": f"{cell['selector']}|{cell['weight_set']}|{cell['lambda']}",
                        "repeat_id": 1,
                        "questions": [item["text"] for item in result.selected],
                        "dimensions": [item["dimension"] for item in result.selected],
                    }
                )
            summary = mean_metrics(metrics_rows)
            key = f"{cell['selector']}|{cell['weight_set']}|{cell['lambda']}"
            selected_by_cell[key] = selected_sets
            cell_rows.append({**cell, **summary, "cell_id": key})
        top = shortlist(cell_rows, k=int(tune["shortlist"]))
        judge_ids = sample_dev_pairs(
            list(pools), n=int(tune["judge_pairs"]), seed=int(tune["seed"])
        )
        wanted = set(judge_ids)
        judge_sets = []
        for cell in top:
            for row in selected_by_cell[cell["cell_id"]]:
                if row["pair_id"] in wanted:
                    judge_sets.append(row)
        pair_map = {
            str(row.pair_id): {
                "cv_text_llm": str(row.cv_text_llm),
                "jd_text_llm": str(row.jd_text_llm),
            }
            for row in dev.itertuples(index=False)
        }
        judge_cfg = load_judge_config(ROOT)
        planned = plan_judge_calls(
            judge_sets,
            pair_map,
            prompt=judge_cfg["prompt"],
            order_seed=int(judge_cfg["order_seed"]),
            judge_repeat_id=1,
        )
        live = bool(args.live and args.approved)
        run_id = f"{_stamp()}-p2-tune-selection-{'live' if live else 'dry'}"
        config = load_config(ROOT)
        run_dir = config.experiments_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        run = RunContext(run_id, "p2", "tune_selection", "judge", experiments_dir=run_dir.parent, dry_run=not live)
        client = LLMClient(run, config=config)
        payload: dict = {
            "run_id": run_id,
            "split": "dev",
            "n_grid": len(grid),
            "shortlist": top,
            "judge_pair_ids": judge_ids,
            "live": live,
            "winner": None,
        }
        if not live:
            estimate = estimate_judge(
                client,
                planned,
                judge_repeat_id=1,
                max_tokens=int(judge_cfg["max_tokens"]),
            )
            record_ledger(ROOT, run, estimate)
            payload["judge_estimate"] = estimate
            (run_dir / "tune_selection.json").write_text(
                json.dumps(payload, indent=2) + "\n", encoding="utf-8"
            )
            print(json.dumps(payload, indent=2))
            print(
                "Judge scoring was not started. Re-run with --live --approved after reviewing the estimate.",
                file=sys.stderr,
            )
            return 0
        results = run_judge_calls(
            client,
            planned,
            run_dir,
            judge_repeat_id=1,
            max_tokens=int(judge_cfg["max_tokens"]),
            prompt_file_hash=str(judge_cfg["prompt_file_hash"]),
            concurrency=int(judge_cfg["concurrency"]),
        )
        record_ledger(ROOT, run, None)
        by_arm: dict[str, list] = {}
        for row in results:
            by_arm.setdefault(str(row["arm"]), []).append(row)
        judged = []
        for cell in top:
            arm = cell["cell_id"]
            summary = summarise_judge_cell(by_arm.get(arm, []), selected_by_cell[arm])
            judged.append({**cell, **summary})
        winner = pick_judge_winner(judged)
        write_selection_winners(ROOT, winner)
        payload["judged"] = judged
        payload["winner"] = winner
        (run_dir / "tune_selection.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(payload, indent=2))
        return 0
    except (SelectionError, RuntimeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

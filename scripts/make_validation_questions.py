#!/usr/bin/env python3
"""Draft ~100 validation questions from dev pairs. Dry-run by default.

Serves: RO2, RO3 | Phase 0.7.

This uses prompts/draft_generation.md, which is not the frozen Phase 1 baseline.
Human labelling CSVs never include model competency predictions.

Usage:
    python scripts/make_validation_questions.py
    python scripts/make_validation_questions.py --live
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qgen.config import ConfigError, ModelPrice, is_unset, load_yaml
from qgen.data.freeze import verify_preprocessing_freeze
from qgen.data.pair_llm import load_pairs_with_llm_texts
from qgen.data.splits import verify_splits
from qgen.evaluation.competency import (
    DRAFT_GENERATION_SCHEMA,
    build_draft_generation_messages,
    load_competency_config,
    load_prompt,
)
from qgen.llm.client import LLMClient, RunContext
from qgen.llm.cost import estimate_call_cost_usd
from qgen.llm.tokens import count_chat_tokens

DEFAULT_MAX_TOKENS = 1024


def _run_id() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S") + "-p0-validation-questions"


def sample_dev_pairs(pairs: pd.DataFrame, n_pairs: int, seed: int) -> pd.DataFrame:
    dev = pairs[pairs["split"] == "dev"].copy()
    if len(dev) < n_pairs:
        raise ConfigError(f"Need {n_pairs} dev pairs, found {len(dev)}.")
    rng = np.random.default_rng(seed)
    chosen: list[pd.DataFrame] = []
    remaining = n_pairs
    tiers = ["strong", "partial", "weak"]
    for index, tier in enumerate(tiers):
        pool = dev[dev["tier"] == tier]
        take = remaining if index == len(tiers) - 1 else n_pairs // len(tiers)
        take = min(take, len(pool), remaining)
        if take:
            picked = pool.sample(n=take, random_state=int(rng.integers(0, 1_000_000_000)))
            chosen.append(picked)
            remaining -= take
    if remaining:
        leftover = dev[~dev["pair_id"].isin(pd.concat(chosen)["pair_id"])]
        chosen.append(leftover.sample(n=remaining, random_state=int(rng.integers(0, 1_000_000_000))))
    frame = pd.concat(chosen, ignore_index=True)
    return frame.sort_values("pair_id").reset_index(drop=True)


def planned_generation_calls(pairs: pd.DataFrame, prompt: str, n_questions: int) -> list[dict]:
    calls = []
    for row in pairs.itertuples(index=False):
        calls.append(
            {
                "pair_id": str(row.pair_id),
                "messages": build_draft_generation_messages(
                    prompt,
                    cv_text=str(row.cv_text_llm),
                    jd_text=str(row.jd_text_llm),
                    n_questions=n_questions,
                ),
                "max_tokens": DEFAULT_MAX_TOKENS,
            }
        )
    return calls


def price_calls(model: str, calls: list[dict]) -> dict:
    pricing = load_yaml(ROOT / "configs" / "pricing.yaml")
    price_row = pricing[model]
    price = ModelPrice(
        model=model,
        input_per_1m=float(price_row["input_per_1m"]),
        cached_input_per_1m=float(price_row["cached_input_per_1m"]),
        output_per_1m=float(price_row["output_per_1m"]),
        currency=str(price_row["currency"]),
        source_url=str(price_row["source_url"]),
        retrieved_on=str(price_row["retrieved_on"]),
    )
    input_tokens = 0
    cost = 0.0
    for call in calls:
        counted = count_chat_tokens(model, call["messages"])
        input_tokens += counted
        cost += estimate_call_cost_usd(price, input_tokens=counted, max_output_tokens=int(call["max_tokens"]))
    models = load_yaml(ROOT / "configs" / "models.yaml")
    budget = load_yaml(ROOT / "configs" / "budget.yaml")
    return {
        "n_calls": len(calls),
        "input_tokens": input_tokens,
        "output_tokens_upper_bound": sum(int(call["max_tokens"]) for call in calls),
        "cost_usd_upper_bound": cost,
        "model": model,
        "generation_max_tokens_config": models["generation"]["max_tokens"],
        "budget_caps_set": not is_unset(budget.get("per_run_cap")),
        "per_run_cap": budget.get("per_run_cap"),
        "phase_cap_p0": (budget.get("phase_caps") or {}).get("p0"),
        "dry_run_max_tokens": DEFAULT_MAX_TOKENS,
        "note": "Upper bound only. Live generation is blocked until max_tokens, budget caps, and user approval are in place.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Make classifier-validation questions.")
    parser.add_argument("--live", action="store_true", help="Call the generation model after approval.")
    parser.add_argument(
        "--exclude-questions",
        type=Path,
        default=None,
        help="CSV of already drafted questions. Their pairs are not sampled again.",
    )
    parser.add_argument("--n-pairs", type=int, default=None, help="Override validation.n_pairs.")
    args = parser.parse_args()

    verify_preprocessing_freeze(ROOT)
    verify_splits(ROOT / "data" / "splits")
    config = load_competency_config(ROOT)
    validation = config["validation"]
    n_pairs = int(args.n_pairs if args.n_pairs is not None else validation["n_pairs"])
    questions_per_pair = int(validation["questions_per_pair"])
    seed = int(validation["seed"])
    if args.n_pairs is None and not 15 <= n_pairs <= 20:
        print("validation.n_pairs must be between 15 and 20.", file=sys.stderr)
        return 2
    prompt, prompt_hash = load_prompt(ROOT / str(validation["draft_prompt"]))
    pairs = load_pairs_with_llm_texts(ROOT)
    if args.exclude_questions is not None:
        existing = pd.read_csv(args.exclude_questions)
        excluded = set(existing["pair_id"].astype(str))
        pairs = pairs[~pairs["pair_id"].astype(str).isin(excluded)].copy()
    sampled = sample_dev_pairs(pairs, n_pairs, seed)
    calls = planned_generation_calls(sampled, prompt, questions_per_pair)
    models = load_yaml(ROOT / "configs" / "models.yaml")
    estimate = price_calls(str(models["generation"]["model"]), calls)
    estimate.update(
        {
            "n_pairs": int(len(sampled)),
            "questions_per_pair": questions_per_pair,
            "n_questions_target": n_pairs * questions_per_pair,
            "prompt_file_hash": prompt_hash,
            "seed": seed,
            "pair_ids": sampled["pair_id"].astype(str).tolist(),
        }
    )
    print(json.dumps(estimate, indent=2))
    if not args.live:
        return 0

    if is_unset(models["generation"].get("max_tokens")) or not estimate["budget_caps_set"]:
        print(
            "Refusing live generation: fill generation.max_tokens and budget caps, then re-run with --live after approval.",
            file=sys.stderr,
        )
        return 2

    run_id = _run_id()
    run = RunContext(run_id=run_id, phase="p0", stage="validation_questions", arm="draft", experiments_dir=ROOT / "experiments")
    client = LLMClient(run)
    rows = []
    try:
        for call, pair in zip(calls, sampled.itertuples(index=False)):
            completion = client.complete(
                "generation",
                call["messages"],
                DRAFT_GENERATION_SCHEMA,
                max_tokens=int(models["generation"]["max_tokens"]),
                pair_id=call["pair_id"],
            )
            questions = (completion.parsed or {}).get("questions") or []
            if len(questions) != questions_per_pair:
                raise ConfigError(f"{call['pair_id']} returned {len(questions)} questions, expected {questions_per_pair}.")
            for index, question in enumerate(questions, start=1):
                rows.append(
                    {
                        "question_id": f"{call['pair_id']}::q{index}",
                        "pair_id": call["pair_id"],
                        "question_text": str(question["text"]),
                        "jd_text": str(pair.jd_text_llm),
                        "human_competency": "",
                    }
                )
    finally:
        client.run.close()

    out_dir = ROOT / "data" / "annotations"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.exclude_questions is not None:
        previous = pd.read_csv(args.exclude_questions).fillna("")
        earlier = [
            {
                "question_id": str(row["question_id"]),
                "pair_id": str(row["pair_id"]),
                "question_text": str(row["question_text"]),
                "jd_text": str(row["jd_text"]),
                "human_competency": str(row.get("human_competency") or ""),
            }
            for row in previous.to_dict(orient="records")
        ]
        rows = earlier + rows
    csv_path = out_dir / "competency_validation_questions.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["question_id", "pair_id", "question_text", "jd_text", "human_competency"],
        )
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"run_id": run_id, "n_questions": len(rows), "csv": str(csv_path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

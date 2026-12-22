#!/usr/bin/env python3
"""Classify interview questions with the pinned classifier role. Dry-run by default.

Serves: RO2, RO3 | Phase 0.7.

Usage:
    python scripts/classify_questions.py data/annotations/competency_validation_questions.csv
    python scripts/classify_questions.py PATH --live
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qgen.config import ModelPrice, is_unset, load_yaml
from qgen.evaluation.competency import CompetencyClassifier, load_competency_config, load_prompt
from qgen.llm.client import LLMClient, RunContext
from qgen.llm.cost import estimate_call_cost_usd
from qgen.llm.tokens import count_chat_tokens

DEFAULT_MAX_TOKENS = 2048


def _run_id() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S") + "-p0-classify-questions"


def load_questions(path: Path) -> pd.DataFrame:
    if path.suffix == ".csv":
        frame = pd.read_csv(path)
    elif path.suffix == ".jsonl":
        frame = pd.read_json(path, lines=True)
    else:
        raise ValueError("Questions must be CSV or JSONL.")
    required = {"question_id", "pair_id", "question_text"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Question file is missing columns: {sorted(missing)}")
    return frame


def main() -> int:
    parser = argparse.ArgumentParser(description="Classify questions into five competencies.")
    parser.add_argument("questions", type=Path)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()

    config = load_competency_config(ROOT)
    classifier_cfg = config["classifier"]
    prompt, prompt_hash = load_prompt(ROOT / str(classifier_cfg["prompt"]))
    frame = load_questions(args.questions)
    dummy = CompetencyClassifier(
        client=None,  # type: ignore[arg-type]
        prompt_template=prompt,
        prompt_hash=prompt_hash,
        batch_size=int(classifier_cfg["batch_size"]),
        seed=int(classifier_cfg["seed"]),
        temperature=float(classifier_cfg["temperature"]),
        max_tokens=DEFAULT_MAX_TOKENS,
    )
    planned = []
    if "jd_text" in frame.columns:
        groups = frame.groupby("pair_id", sort=True)
    else:
        frame = frame.copy()
        frame["jd_text"] = ""
        groups = frame.groupby("pair_id", sort=True)
    for pair_id, group in groups:
        questions = [
            {"id": str(row.question_id), "text": str(row.question_text), "pair_id": str(pair_id)}
            for row in group.itertuples(index=False)
        ]
        planned.extend(dummy.planned_batches(questions, jd_text=str(group.iloc[0]["jd_text"])))

    models = load_yaml(ROOT / "configs" / "models.yaml")
    pricing = load_yaml(ROOT / "configs" / "pricing.yaml")
    budget = load_yaml(ROOT / "configs" / "budget.yaml")
    model = str(models["classifier"]["model"])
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
    for batch in planned:
        counted = count_chat_tokens(model, batch["messages"])
        input_tokens += counted
        cost += estimate_call_cost_usd(price, input_tokens=counted, max_output_tokens=DEFAULT_MAX_TOKENS)
    estimate = {
        "n_questions": int(len(frame)),
        "n_calls": len(planned),
        "input_tokens": input_tokens,
        "output_tokens_upper_bound": len(planned) * DEFAULT_MAX_TOKENS,
        "cost_usd_upper_bound": cost,
        "model": model,
        "role": "classifier",
        "temperature": 0.0,
        "prompt_file_hash": prompt_hash,
        "classifier_max_tokens_config": models["classifier"]["max_tokens"],
        "budget_caps_set": not is_unset(budget.get("per_run_cap")),
        "dry_run_max_tokens": DEFAULT_MAX_TOKENS,
    }
    print(json.dumps(estimate, indent=2))
    if not args.live:
        return 0
    if is_unset(models["classifier"].get("max_tokens")) or is_unset(budget.get("per_run_cap")):
        print("Refusing live classification: fill classifier.max_tokens and budget caps first.", file=sys.stderr)
        return 2

    run = RunContext(
        run_id=_run_id(),
        phase="p0",
        stage="classify_questions",
        arm="classifier",
        experiments_dir=ROOT / "experiments",
    )
    client = LLMClient(run)
    classifier = CompetencyClassifier(
        client=client,
        prompt_template=prompt,
        prompt_hash=prompt_hash,
        batch_size=int(classifier_cfg["batch_size"]),
        seed=int(classifier_cfg["seed"]),
        temperature=0.0,
        max_tokens=int(models["classifier"]["max_tokens"]),
    )
    labelled_rows = []
    try:
        for pair_id, group in frame.groupby("pair_id", sort=True):
            questions = [
                {"id": str(row.question_id), "text": str(row.question_text), "pair_id": str(pair_id)}
                for row in group.itertuples(index=False)
            ]
            labelled_rows.extend(classifier.classify(questions, jd_text=str(group.iloc[0].get("jd_text", ""))))
    finally:
        client.run.close()
    out_path = ROOT / "experiments" / run.run_id / "classifier_labels.jsonl"
    with out_path.open("w", encoding="utf-8") as handle:
        for row in labelled_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"run_id": run.run_id, "output": str(out_path), "n": len(labelled_rows)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Evaluate SkillSpan extractors. LLM variants dry-run unless --live is set.

Serves: RO1 | Phase 0.5.

Usage:
    python scripts/eval_skillspan.py --variant lexical --split dev
    python scripts/eval_skillspan.py --variant ner --split dev
    python scripts/eval_skillspan.py --variant llm --split slice50 --dry-run
    python scripts/eval_skillspan.py --variant hybrid --split dev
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

from qgen.config import ConfigError, load_config, load_yaml
from qgen.data.freeze import verify_preprocessing_freeze
from qgen.data.prep.manifest import git_commit
from qgen.evaluation.skillspan_eval import (
    bootstrap_ci,
    load_skillspan_jsonl,
    metrics_rows,
    write_metrics_csv,
    write_predictions,
)
from qgen.data.annotations import load_extraction_config
from qgen.extraction.hybrid import HybridExtractor, make_jobbert_hybrid
from qgen.extraction.lexical import LexicalExtractor
from qgen.extraction.llm_extractor import DEFAULT_BATCH_SIZE, DEFAULT_MAX_TOKENS, LlmExtractor, load_prompt
from qgen.extraction.ner import make_ner_extractor
from qgen.llm.client import DryRunCall, LLMClient, RunContext
from qgen.llm.cost import estimate_call_cost_usd
from qgen.llm.tokens import count_chat_tokens

SPLIT_FILES = {
    "train": "skillspan_train.jsonl",
    "dev": "skillspan_dev.jsonl",
    "test": "skillspan_test.jsonl",
    "slice50": "skillspan_dev_slice50.jsonl",
}


def _run_id(variant: str, split: str) -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S") + f"-p0-skillspan-{variant}-{split}"


def _price_estimate(project_root: Path, calls: list[dict]) -> dict:
    models = load_yaml(project_root / "configs" / "models.yaml")
    pricing = load_yaml(project_root / "configs" / "pricing.yaml")
    model = str(models["extraction"]["model"])
    price_row = pricing[model]
    from qgen.config import ModelPrice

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
    output_tokens = 0
    cost = 0.0
    for call in calls:
        counted = count_chat_tokens(model, call["messages"])
        input_tokens += counted
        output_tokens += int(call["max_tokens"])
        cost += estimate_call_cost_usd(price, input_tokens=counted, max_output_tokens=int(call["max_tokens"]))
    budget = load_yaml(project_root / "configs" / "budget.yaml")
    return {
        "n_calls": len(calls),
        "input_tokens": input_tokens,
        "output_tokens_upper_bound": output_tokens,
        "cost_usd_upper_bound": cost,
        "model": model,
        "budget_caps_set": str(budget.get("per_run_cap", "TBD")).upper() != "TBD",
        "per_run_cap": budget.get("per_run_cap"),
        "phase_cap_p0": (budget.get("phase_caps") or {}).get("p0"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate SkillSpan extractors.")
    parser.add_argument("--variant", choices=("lexical", "ner", "llm", "hybrid"), required=True)
    parser.add_argument("--split", choices=tuple(SPLIT_FILES), default="dev")
    parser.add_argument("--dry-run", action="store_true", help="Estimate LLM cost; no API calls.")
    parser.add_argument("--live", action="store_true", help="Allow live LLM calls after a dry-run.")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    args = parser.parse_args()

    extraction_cfg = load_extraction_config(ROOT)
    hybrid_components = list(extraction_cfg.get("hybrid_components") or ["skill_ner", "knowledge_ner"])
    hybrid_needs_llm = args.variant == "hybrid" and "llm" in hybrid_components
    if (args.variant == "llm" or hybrid_needs_llm) and not args.live:
        args.dry_run = True
    if args.live and args.dry_run:
        print("Choose either --dry-run or --live.", file=sys.stderr)
        return 2
    chosen = str(extraction_cfg.get("chosen_extractor") or "TBD")
    if args.split == "test" and chosen.upper() == "TBD":
        print("Refusing test evaluation until the extractor is selected on dev.", file=sys.stderr)
        return 2
    if args.split == "test" and (args.variant == "llm" or hybrid_needs_llm) and args.live:
        print("Refusing live test evaluation until the extractor is selected on dev.", file=sys.stderr)
        return 2

    verify_preprocessing_freeze(ROOT)
    sentences = load_skillspan_jsonl(ROOT / "data" / "processed" / SPLIT_FILES[args.split])
    run_id = _run_id(args.variant, args.split)
    run_dir = ROOT / "experiments" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    prompt_template, prompt_file_hash = load_prompt(ROOT)
    lexical = LexicalExtractor.from_lexicon_file(ROOT / "data" / "processed" / "skillspan_lexicon.json")
    ner = None
    llm = None
    client = None
    run_ctx = None

    needs_llm = args.variant == "llm" or hybrid_needs_llm
    if needs_llm:
        estimate_extractor = LlmExtractor(
            client=None,  # type: ignore[arg-type]
            prompt_template=prompt_template,
            prompt_hash=prompt_file_hash,
            batch_size=args.batch_size,
            max_tokens=args.max_tokens,
        )
        planned = estimate_extractor.planned_calls(sentences)
        estimate = _price_estimate(ROOT, planned)
        estimate.update(
            {
                "variant": args.variant,
                "split": args.split,
                "n_sentences": len(sentences),
                "prompt_file": "prompts/extract_skills_v1.md",
                "prompt_file_hash": prompt_file_hash,
                "batch_size": args.batch_size,
                "max_tokens": args.max_tokens,
                "temperature": 0.0,
            }
        )
        (run_dir / "dry_run_estimate.json").write_text(json.dumps(estimate, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(estimate, indent=2))
        if args.dry_run:
            (run_dir / "cost_summary.json").write_text(
                json.dumps(
                    {
                        "run_id": run_id,
                        "phase": "p0",
                        "dry_run": True,
                        "totals": {
                            "calls": estimate["n_calls"],
                            "input_tokens": estimate["input_tokens"],
                            "output_tokens": estimate["output_tokens_upper_bound"],
                            "cost_usd": estimate["cost_usd_upper_bound"],
                        },
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            (run_dir / "run_meta.json").write_text(
                json.dumps({"run_id": run_id, "variant": args.variant, "split": args.split, "dry_run": True}, indent=2)
                + "\n",
                encoding="utf-8",
            )
            return 0
        try:
            config = load_config(ROOT)
            config.budget()
            config.role_settings("extraction", {"max_tokens": args.max_tokens, "temperature": 0.0})
        except ConfigError as exc:
            print(f"Live LLM evaluation cannot start: {exc}", file=sys.stderr)
            return 2
        run_ctx = RunContext(run_id, "p0", "skillspan", args.variant, experiments_dir=ROOT / "experiments")
        # RunContext already created the directory; reuse it.
        client = LLMClient(run_ctx, config=config)
        llm = LlmExtractor(
            client,
            prompt_template=prompt_template,
            prompt_hash=prompt_file_hash,
            batch_size=args.batch_size,
            max_tokens=args.max_tokens,
        )

    if args.variant == "ner":
        ner = make_ner_extractor(
            project_root=ROOT,
            skill_model=str(extraction_cfg["skill_model"]),
            knowledge_model=str(extraction_cfg["knowledge_model"]),
        )

    if args.variant == "lexical":
        extractor = lexical
    elif args.variant == "ner":
        extractor = ner
    elif args.variant == "llm":
        extractor = llm
    elif hybrid_components == ["skill_ner", "knowledge_ner"]:
        extractor = make_jobbert_hybrid(
            project_root=ROOT,
            skill_model=str(extraction_cfg["skill_model"]),
            knowledge_model=str(extraction_cfg["knowledge_model"]),
        )
    else:
        components = [lexical]
        ner = make_ner_extractor(
            project_root=ROOT,
            skill_model=str(extraction_cfg["skill_model"]),
            knowledge_model=str(extraction_cfg["knowledge_model"]),
        )
        components.append(ner)
        if llm is not None:
            components.append(llm)
        extractor = HybridExtractor(components)

    assert extractor is not None
    predictions = extractor.extract(sentences)
    intervals = bootstrap_ci(sentences, predictions)
    rows = metrics_rows(intervals)
    write_predictions(run_dir / "predictions.jsonl", sentences, predictions)
    write_metrics_csv(run_dir / "metrics.csv", rows)
    meta = {
        "run_id": run_id,
        "variant": args.variant,
        "split": args.split,
        "n_sentences": len(sentences),
        "git_commit": git_commit(ROOT),
        "prompt_file_hash": prompt_file_hash if needs_llm else None,
        "llm_prompt_hashes": getattr(llm, "last_prompt_hashes", []),
        "strict_overall_f1": intervals["strict_overall"]["f1"],
    }
    (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    if run_ctx is not None:
        run_ctx.close()
    elif not (run_dir / "cost_summary.json").is_file():
        (run_dir / "cost_summary.json").write_text(
            json.dumps(
                {
                    "run_id": run_id,
                    "phase": "p0",
                    "totals": {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0},
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    print(json.dumps({"run_id": run_id, "metrics": intervals}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

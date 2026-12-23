#!/usr/bin/env python3
"""Phase 0 cost-logger pilot on at most 10 dev pairs.

Serves: RO3 | Phase 0.8.

Draft generation uses the OpenAI generation role. Classification uses the
pinned classifier role (`glm-5.3-flash`). The draft prompt is not the frozen
Phase 1 baseline. Dry-run is the default. Live calls need `--live` after
approval, filled `max_tokens`, budget caps, and `.env` keys.

Usage:
    python scripts/pilot_p0.py
    python scripts/pilot_p0.py --live
    python scripts/pilot_p0.py --live --cache-check --from-run RUN_ID
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qgen.config import ConfigError, ModelPrice, is_unset, load_yaml
from qgen.data.freeze import verify_preprocessing_freeze
from qgen.data.pair_llm import load_pairs_with_llm_texts
from qgen.data.prep.manifest import git_commit
from qgen.data.splits import verify_splits
from qgen.evaluation.competency import (
    CLASSIFY_SCHEMA,
    DRAFT_GENERATION_SCHEMA,
    CompetencyClassifier,
    build_draft_generation_messages,
    load_competency_config,
    load_prompt,
)
from qgen.evaluation.metrics import (
    automatic_relevance,
    competency_coverage,
    cosine_similarity,
    redundancy_report,
)
from qgen.llm.client import LLMClient, RunContext
from qgen.llm.cost import estimate_call_cost_usd
from qgen.llm.tokens import count_chat_tokens

GEN_MAX_TOKENS_DRY = 4096
CLS_MAX_TOKENS_DRY = 2048
CONFIG_SNAPSHOT = (
    "configs/models.yaml",
    "configs/pricing.yaml",
    "configs/budget.yaml",
    "configs/data.yaml",
    "configs/competencies.yaml",
    "configs/extraction.yaml",
)


def _run_id(suffix: str) -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S") + f"-p0-pilot-{suffix}"


def sample_dev_pairs(pairs: pd.DataFrame, n_pairs: int, seed: int) -> pd.DataFrame:
    if n_pairs > 10:
        raise ConfigError("Phase 0.8 pilot is limited to 10 pairs.")
    dev = pairs[pairs["split"] == "dev"].copy()
    if len(dev) < n_pairs:
        raise ConfigError(f"Need {n_pairs} dev pairs, found {len(dev)}.")
    rng = np.random.default_rng(seed)
    chosen: list[pd.DataFrame] = []
    remaining = n_pairs
    for index, tier in enumerate(["strong", "partial", "weak"]):
        pool = dev[dev["tier"] == tier]
        take = remaining if index == 2 else n_pairs // 3
        take = min(take, len(pool), remaining)
        if take:
            chosen.append(pool.sample(n=take, random_state=int(rng.integers(0, 1_000_000_000))))
            remaining -= take
    frame = pd.concat(chosen, ignore_index=True)
    return frame.sort_values("pair_id").reset_index(drop=True)


def _price(model: str) -> ModelPrice:
    row = load_yaml(ROOT / "configs" / "pricing.yaml")[model]
    return ModelPrice(
        model=model,
        input_per_1m=float(row["input_per_1m"]),
        cached_input_per_1m=float(row["cached_input_per_1m"]),
        output_per_1m=float(row["output_per_1m"]),
        currency=str(row["currency"]),
        source_url=str(row["source_url"]),
        retrieved_on=str(row["retrieved_on"]),
    )


def plan_calls(
    pairs: pd.DataFrame,
    *,
    gen_prompt: str,
    cls_prompt: str,
    n_questions: int,
    batch_size: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    generation = []
    classification = []
    dummy = CompetencyClassifier(
        client=None,  # type: ignore[arg-type]
        prompt_template=cls_prompt,
        prompt_hash="dry-run",
        batch_size=batch_size,
        seed=seed,
        temperature=0.0,
    )
    for row in pairs.itertuples(index=False):
        pair_id = str(row.pair_id)
        generation.append(
            {
                "role": "generation",
                "pair_id": pair_id,
                "messages": build_draft_generation_messages(
                    gen_prompt,
                    cv_text=str(row.cv_text_llm),
                    jd_text=str(row.jd_text_llm),
                    n_questions=n_questions,
                ),
                "max_tokens": GEN_MAX_TOKENS_DRY,
            }
        )
        placeholders = [
            {
                "id": f"{pair_id}::q{index}",
                "text": f"Draft interview question {index} about this candidate and role.",
                "pair_id": pair_id,
            }
            for index in range(1, n_questions + 1)
        ]
        for batch in dummy.planned_batches(placeholders, jd_text=str(row.jd_text_llm)):
            classification.append(
                {
                    "role": "classifier",
                    "pair_id": pair_id,
                    "messages": batch["messages"],
                    "max_tokens": CLS_MAX_TOKENS_DRY,
                }
            )
    return generation, classification


def estimate(generation: list[dict[str, Any]], classification: list[dict[str, Any]]) -> dict[str, Any]:
    models = load_yaml(ROOT / "configs" / "models.yaml")
    budget = load_yaml(ROOT / "configs" / "budget.yaml")
    rows = []
    totals = {"generation": 0.0, "classifier": 0.0}
    input_tokens = 0
    output_tokens = 0
    for call in generation + classification:
        model = str(models[call["role"]]["model"])
        counted = count_chat_tokens(model, call["messages"])
        cost = estimate_call_cost_usd(
            _price(model), input_tokens=counted, max_output_tokens=int(call["max_tokens"])
        )
        input_tokens += counted
        output_tokens += int(call["max_tokens"])
        totals[call["role"]] += cost
        rows.append(
            {
                "role": call["role"],
                "model": model,
                "pair_id": call["pair_id"],
                "input_tokens": counted,
                "output_tokens_upper_bound": int(call["max_tokens"]),
                "cost_usd": cost,
            }
        )
    return {
        "n_generation_calls": len(generation),
        "n_classifier_calls": len(classification),
        "n_calls": len(rows),
        "input_tokens": input_tokens,
        "output_tokens_upper_bound": output_tokens,
        "cost_usd_upper_bound": totals["generation"] + totals["classifier"],
        "cost_by_role": totals,
        "generation_model": models["generation"]["model"],
        "classifier_model": models["classifier"]["model"],
        "classifier_note": "Classifier role is glm-5.3-flash. Kimi is not used.",
        "generation_max_tokens_config": models["generation"]["max_tokens"],
        "classifier_max_tokens_config": models["classifier"]["max_tokens"],
        "budget_caps_set": not is_unset(budget.get("per_run_cap")),
        "per_run_cap": budget.get("per_run_cap"),
        "phase_cap_p0": (budget.get("phase_caps") or {}).get("p0"),
        "env_present": (ROOT / ".env").is_file(),
        "openai_key_set": bool(os.environ.get("OPENAI_API_KEY")),
        "zai_key_set": bool(os.environ.get("ZAI_API_KEY")),
        "dry_run_generation_max_tokens": GEN_MAX_TOKENS_DRY,
        "dry_run_classifier_max_tokens": CLS_MAX_TOKENS_DRY,
        "classifier_tokens_are_placeholder": True,
        "rows": rows,
    }


def write_snapshot(run_dir: Path, extra: dict[str, Any]) -> None:
    snap = run_dir / "config_snapshot"
    snap.mkdir(parents=True, exist_ok=True)
    for relative in CONFIG_SNAPSHOT:
        source = ROOT / relative
        if source.is_file():
            shutil.copy2(source, snap / source.name)
    payload = {
        "git_hash": git_commit(ROOT),
        "seeds": extra.get("seeds"),
        "n_pairs": extra.get("n_pairs"),
        "pair_ids": extra.get("pair_ids"),
        "draft_prompt_hash": extra.get("draft_prompt_hash"),
        "classifier_prompt_hash": extra.get("classifier_prompt_hash"),
        "split_hash": extra.get("split_hash"),
    }
    (run_dir / "run_meta.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _embed(texts: list[str], model_name: str) -> np.ndarray:
    try:
        from sentence_transformers import SentenceTransformer

        encoder = SentenceTransformer(model_name)
        vectors = encoder.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        return np.asarray(vectors, dtype=float)
    except ImportError:
        helper = os.environ.get("QGEN_EMBED_PYTHON") or "/Users/anthoniaefe/hfenv/bin/python"
        import subprocess
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            inp = Path(tmp) / "texts.json"
            out = Path(tmp) / "vectors.npy"
            inp.write_text(json.dumps(texts), encoding="utf-8")
            subprocess.run(
                [helper, str(ROOT / "scripts" / "embed_texts.py"), "--model", model_name, "--input", str(inp), "--output", str(out)],
                check=True,
            )
            return np.load(out)


def pair_metrics(
    questions: list[dict[str, Any]],
    *,
    jd_text: str,
    budget: dict[str, int],
    thresholds: list[float],
    independent: float,
    embed_model: str,
) -> dict[str, Any]:
    labels = [str(item["competency"]) for item in questions]
    n = len(questions)
    scale = n / max(sum(budget.values()), 1)
    scaled = {key: value * scale for key, value in budget.items()}
    result: dict[str, Any] = competency_coverage(labels, scaled)
    result["n_questions"] = n
    result["human_relevance"] = "TBD"
    texts = [str(item["text"]) for item in questions]
    try:
        vectors = _embed(texts + [jd_text], embed_model)
        question_vecs = vectors[:-1]
        jd_vec = vectors[-1]
        sim = question_vecs @ question_vecs.T
        result["automatic_relevance"] = automatic_relevance(question_vecs.tolist(), jd_vec.tolist())
        result["redundancy"] = redundancy_report(sim.tolist(), thresholds, independent_threshold=independent)
        result["embedding_model"] = embed_model
        result["embedding_note"] = (
            "Pilot supporting metrics used embeddings.filter_model because eval_model is TBD. "
            "Later evaluation must not reuse the treatment filter model."
        )
    except Exception as exc:  # noqa: BLE001
        result["automatic_relevance"] = "TBD"
        result["redundancy"] = "TBD"
        result["embedding_error"] = str(exc)
    _ = cosine_similarity
    return result


def live_blockers() -> list[str]:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    models = load_yaml(ROOT / "configs" / "models.yaml")
    budget = load_yaml(ROOT / "configs" / "budget.yaml")
    blockers = []
    if is_unset(models["generation"].get("max_tokens")):
        blockers.append("generation.max_tokens is TBD")
    if is_unset(models["classifier"].get("max_tokens")):
        blockers.append("classifier.max_tokens is TBD")
    if is_unset(budget.get("per_run_cap")):
        blockers.append("budget per_run_cap is TBD")
    if is_unset((budget.get("phase_caps") or {}).get("p0")):
        blockers.append("budget phase_caps.p0 is TBD")
    if not (ROOT / ".env").is_file():
        blockers.append(".env is missing")
    if not os.environ.get("OPENAI_API_KEY"):
        blockers.append("OPENAI_API_KEY is empty")
    if not os.environ.get("ZAI_API_KEY"):
        blockers.append("ZAI_API_KEY is empty")
    return blockers


def run_live(pairs: pd.DataFrame, config: dict[str, Any], run_id: str) -> dict[str, Any]:
    blockers = live_blockers()
    if blockers:
        raise ConfigError("Live pilot blocked: " + "; ".join(blockers))
    pilot = config["pilot"]
    n_questions = int(pilot["questions_per_pair"])
    gen_prompt, gen_hash = load_prompt(ROOT / str(pilot["draft_prompt"]))
    cls_cfg = config["classifier"]
    cls_prompt, cls_hash = load_prompt(ROOT / str(cls_cfg["prompt"]))
    models = load_yaml(ROOT / "configs" / "models.yaml")
    run = RunContext(
        run_id=run_id,
        phase="p0",
        stage="pilot",
        arm="draft-baseline",
        experiments_dir=ROOT / "experiments",
    )
    client = LLMClient(run)
    classifier = CompetencyClassifier(
        client=client,
        prompt_template=cls_prompt,
        prompt_hash=cls_hash,
        batch_size=int(cls_cfg["batch_size"]),
        seed=int(cls_cfg["seed"]),
        temperature=0.0,
        max_tokens=int(models["classifier"]["max_tokens"]),
    )
    outputs = []
    try:
        for row in pairs.itertuples(index=False):
            pair_id = str(row.pair_id)
            messages = build_draft_generation_messages(
                gen_prompt,
                cv_text=str(row.cv_text_llm),
                jd_text=str(row.jd_text_llm),
                n_questions=n_questions,
            )
            completion = client.complete(
                "generation",
                messages,
                DRAFT_GENERATION_SCHEMA,
                max_tokens=int(models["generation"]["max_tokens"]),
                pair_id=pair_id,
            )
            questions = []
            for index, item in enumerate((completion.parsed or {}).get("questions") or [], start=1):
                questions.append(
                    {
                        "id": f"{pair_id}::q{index}",
                        "text": str(item["text"]),
                        "pair_id": pair_id,
                    }
                )
            labelled = classifier.classify(questions, jd_text=str(row.jd_text_llm))
            metrics = pair_metrics(
                labelled,
                jd_text=str(row.jd_text_llm),
                budget={key: int(value) for key, value in config["budget"].items()},
                thresholds=[float(value) for value in config["redundancy"]["eval_thresholds"]],
                independent=float(config["redundancy"]["independent_threshold"]),
                embed_model=str(models["embeddings"]["filter_model"]),
            )
            outputs.append(
                {
                    "pair_id": pair_id,
                    "questions": labelled,
                    "metrics": metrics,
                    "generation_prompt_hash": completion.prompt_hash,
                    "generation_cache_hit": completion.cache_hit,
                }
            )
    finally:
        summary = client.run.close()
    run_dir = ROOT / "experiments" / run_id
    (run_dir / "pilot_outputs.json").write_text(json.dumps(outputs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_snapshot(
        run_dir,
        {
            "seeds": {"pilot": int(pilot["seed"]), "classifier": int(cls_cfg["seed"])},
            "n_pairs": int(len(pairs)),
            "pair_ids": pairs["pair_id"].astype(str).tolist(),
            "draft_prompt_hash": gen_hash,
            "classifier_prompt_hash": cls_hash,
            "split_hash": verify_splits(ROOT / "data" / "splits")["pair_ids_sha256"],
        },
    )
    return {"run_id": run_id, "outputs": outputs, "cost_summary": summary}


def compare_cache(first: dict[str, Any], second: dict[str, Any]) -> dict[str, Any]:
    first_map = {row["pair_id"]: row for row in first["outputs"]}
    second_map = {row["pair_id"]: row for row in second["outputs"]}
    identical = True
    mismatches = []
    for pair_id, left in first_map.items():
        right = second_map.get(pair_id)
        left_q = [(item["id"], item["text"], item.get("competency")) for item in left["questions"]]
        right_q = [(item["id"], item["text"], item.get("competency")) for item in (right or {}).get("questions", [])]
        if left_q != right_q:
            identical = False
            mismatches.append(pair_id)
    second_cost = float((second.get("cost_summary") or {}).get("totals", {}).get("cost_usd") or 0.0)
    return {
        "identical_outputs": identical,
        "mismatched_pairs": mismatches,
        "second_run_cost_usd": second_cost,
        "cache_zero_cost": second_cost == 0.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 0 pilot on <=10 dev pairs.")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--cache-check", action="store_true")
    parser.add_argument("--from-run", default=None)
    parser.add_argument("--n-pairs", type=int, default=None)
    args = parser.parse_args()

    verify_preprocessing_freeze(ROOT)
    split_info = verify_splits(ROOT / "data" / "splits")
    config = load_competency_config(ROOT)
    n_pairs = int(args.n_pairs or config["pilot"]["n_pairs"])
    seed = int(config["pilot"]["seed"])
    pairs = sample_dev_pairs(load_pairs_with_llm_texts(ROOT), n_pairs, seed)
    gen_prompt, gen_hash = load_prompt(ROOT / str(config["pilot"]["draft_prompt"]))
    cls_prompt, cls_hash = load_prompt(ROOT / str(config["classifier"]["prompt"]))
    generation, classification = plan_calls(
        pairs,
        gen_prompt=gen_prompt,
        cls_prompt=cls_prompt,
        n_questions=int(config["pilot"]["questions_per_pair"]),
        batch_size=int(config["classifier"]["batch_size"]),
        seed=int(config["classifier"]["seed"]),
    )
    dry = estimate(generation, classification)
    dry.update(
        {
            "n_pairs": int(len(pairs)),
            "questions_per_pair": int(config["pilot"]["questions_per_pair"]),
            "pair_ids": pairs["pair_id"].astype(str).tolist(),
            "draft_prompt_hash": gen_hash,
            "classifier_prompt_hash": cls_hash,
            "split_hash": split_info["pair_ids_sha256"],
            "live_blockers": live_blockers(),
        }
    )
    run_id = _run_id("dry")
    run_dir = ROOT / "experiments" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    write_snapshot(
        run_dir,
        {
            "seeds": {"pilot": seed, "classifier": int(config["classifier"]["seed"])},
            "n_pairs": int(len(pairs)),
            "pair_ids": dry["pair_ids"],
            "draft_prompt_hash": gen_hash,
            "classifier_prompt_hash": cls_hash,
            "split_hash": split_info["pair_ids_sha256"],
        },
    )
    (run_dir / "dry_run_estimate.json").write_text(json.dumps(dry, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: dry[key] for key in dry if key != "rows"}, indent=2))
    print(f"Wrote {run_dir / 'dry_run_estimate.json'}")
    if not args.live:
        return 0

    try:
        first = run_live(pairs, config, _run_id("live"))
    except ConfigError as exc:
        print(f"Pilot live run refused: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"run_id": first["run_id"], "cost_summary": first["cost_summary"]}, indent=2))
    if args.cache_check:
        second = run_live(pairs, config, _run_id("cache"))
        source = first
        if args.from_run:
            source_path = ROOT / "experiments" / args.from_run / "pilot_outputs.json"
            source = {"outputs": json.loads(source_path.read_text(encoding="utf-8"))}
        comparison = compare_cache(source, second)
        (ROOT / "experiments" / second["run_id"] / "cache_check.json").write_text(
            json.dumps(comparison, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(comparison, indent=2))
        if not comparison["identical_outputs"] or not comparison["cache_zero_cost"]:
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

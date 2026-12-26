"""Offline selection tuning on cached development pools.

Serves: RO2, RO4-iii | Phase 2.7.

Automatic metrics use ``embeddings.filter_model``. Judge scoring is a later
paid step and is refused until a dry-run estimate is approved. Test pairs are
never used.
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from qgen.config import load_config, load_yaml
from qgen.data.pair_llm import load_pairs_with_llm_texts
from qgen.diversity.budget import CompetencyBudget
from qgen.diversity.select import (
    MMR,
    CompetencyWeightedMMR,
    GreedyBudget,
    SelectionError,
    load_priority_weight_sets,
)
from qgen.evaluation.judge_sets import judge_messages, load_judge_config, present_questions
from qgen.evaluation.metrics import (
    automatic_relevance,
    coverage_fraction,
    l1_budget_deviation,
    mean_pairwise_similarity,
    pairwise_cosine,
    redundancy_rate,
)
from qgen.generation.dev_pools import pool_dir, pools_exist
from qgen.llm.cost import estimate_call_cost_usd
from qgen.llm.tokens import count_chat_tokens

Embedder = Callable[[Sequence[str]], np.ndarray]


def require_dev_split(split: str) -> None:
    if split != "dev":
        raise SelectionError("Selection tuning may use the development split only.")


def load_tune_config(project_root: Path) -> dict[str, Any]:
    treatment = load_yaml(Path(project_root) / "configs" / "treatment.yaml")
    selection = dict(treatment.get("selection") or {})
    lambdas = [float(item) for item in (selection.get("lambda_grid") or [])]
    if lambdas != [0.5, 0.6, 0.7, 0.8, 0.9]:
        raise SelectionError("selection.lambda_grid must be [0.5, 0.6, 0.7, 0.8, 0.9].")
    weight_sets = load_priority_weight_sets(project_root)
    return {
        "lambda_grid": lambdas,
        "priority_weight_sets": weight_sets,
        "shortlist": int(selection.get("shortlist") or 5),
        "judge_pairs": int(selection.get("judge_pairs") or 40),
        "seed": int(selection.get("seed") or 42),
        "pool_variant": str(selection.get("pool_variant") or "nogap"),
        "composite": dict(selection.get("composite") or {}),
    }


def build_grid(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    grid: list[dict[str, Any]] = [
        {"selector": "greedy_budget", "lambda": None, "weight_set": "uniform"}
    ]
    for lambda_ in config["lambda_grid"]:
        grid.append({"selector": "mmr", "lambda": float(lambda_), "weight_set": "uniform"})
        for weight_set in config["priority_weight_sets"]:
            grid.append(
                {
                    "selector": "competency_weighted_mmr",
                    "lambda": float(lambda_),
                    "weight_set": str(weight_set),
                }
            )
    return grid


def make_selector(cell: Mapping[str, Any], weight_sets: Mapping[str, Any]):
    weights = dict(weight_sets.get(str(cell["weight_set"])) or {})
    if cell["selector"] == "greedy_budget":
        return GreedyBudget(weights=weights, weight_set=str(cell["weight_set"]))
    if cell["selector"] == "mmr":
        return MMR(float(cell["lambda"]), weights=weights, weight_set=str(cell["weight_set"]))
    return CompetencyWeightedMMR(
        float(cell["lambda"]),
        weights=weights,
        weight_set=str(cell["weight_set"]),
    )


def automatic_composite(metrics: Mapping[str, Any], *, n_questions: int) -> float:
    """Registered automatic composite. Higher is better."""
    relevance = 0.5 * (float(metrics["relevance_jd"]) + float(metrics["relevance_cv"]))
    coverage = float(metrics["coverage_fraction"])
    redundancy = float(metrics["redundancy_tau_0.8"])
    l1 = float(metrics["l1_budget_deviation"]) / float(2 * n_questions)
    return relevance + coverage - redundancy - l1


def score_selected_set(
    selected: Sequence[Mapping[str, Any]],
    embeddings: Mapping[str, Sequence[float]],
    *,
    jd_embedding: Sequence[float],
    cv_embedding: Sequence[float],
    budget: CompetencyBudget,
) -> dict[str, Any]:
    vectors = [embeddings[str(item["question_id"])] for item in selected]
    labels = [str(item["dimension"]) for item in selected]
    similarity = pairwise_cosine(vectors)
    metrics = {
        "relevance_jd": automatic_relevance(vectors, jd_embedding),
        "relevance_cv": automatic_relevance(vectors, cv_embedding),
        "coverage_fraction": coverage_fraction(labels),
        "l1_budget_deviation": l1_budget_deviation(labels, budget.quotas),
        "mean_pairwise_similarity": mean_pairwise_similarity(similarity),
        "redundancy_tau_0.8": redundancy_rate(similarity, 0.8),
        "n_questions": len(selected),
    }
    metrics["automatic_composite"] = automatic_composite(metrics, n_questions=budget.n_questions)
    return metrics


def mean_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    if not rows:
        raise SelectionError("Cannot average an empty metric list.")
    keys = [key for key, value in rows[0].items() if isinstance(value, (int, float))]
    return {key: float(sum(float(row[key]) for row in rows) / len(rows)) for key in keys}


def shortlist(rows: Sequence[Mapping[str, Any]], *, k: int) -> list[dict[str, Any]]:
    ranked = sorted(
        rows,
        key=lambda item: (
            -float(item["automatic_composite"]),
            str(item["selector"]),
            str(item.get("lambda")),
            str(item["weight_set"]),
        ),
    )
    return [dict(item) for item in ranked[:k]]


def sample_dev_pairs(pair_ids: Sequence[str], *, n: int, seed: int) -> list[str]:
    ids = sorted(str(item) for item in pair_ids)
    if n > len(ids):
        raise SelectionError(f"Need {n} development pairs; found {len(ids)}.")
    rng = random.Random(seed)
    chosen = ids[:]
    rng.shuffle(chosen)
    return sorted(chosen[:n])


def cached_pools_ready(project_root: Path, variant: str) -> bool:
    pairs = load_pairs_with_llm_texts(project_root)
    dev_ids = pairs.loc[pairs["split"].astype(str) == "dev", "pair_id"].astype(str).tolist()
    return pools_exist(project_root, variant, dev_ids)


def load_dev_pool_map(project_root: Path, variant: str) -> dict[str, list[dict[str, Any]]]:
    directory = pool_dir(project_root, variant)
    files = sorted(directory.glob("*.jsonl"))
    if not files:
        raise SelectionError(f"No pool JSONL files in {directory}.")
    grouped: dict[str, list[dict[str, Any]]] = {}
    for path in files:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            payload = json.loads(line)
            pair_id = str(payload.get("pair_id") or path.stem)
            questions = payload.get("questions") or []
            for index, item in enumerate(questions):
                if not isinstance(item, Mapping):
                    continue
                text = str(item.get("text") or "").strip()
                dimension = str(item.get("dimension") or "")
                if not text or not dimension:
                    continue
                grouped.setdefault(pair_id, []).append(
                    {
                        "pair_id": pair_id,
                        "question_id": str(item.get("question_id") or f"{pair_id}:{index}"),
                        "text": text,
                        "dimension": dimension,
                        "gap_label": item.get("gap_label"),
                        "priority": item.get("priority"),
                        "pool_index": int(item.get("pool_index", index)),
                    }
                )
    if not grouped:
        raise SelectionError("Pools contain no labelled questions.")
    return grouped


def embed_lookup(embed: Embedder, texts: Sequence[str]) -> dict[str, np.ndarray]:
    unique = list(dict.fromkeys(str(text) for text in texts))
    vectors = np.asarray(embed(unique), dtype=float)
    return {text: vectors[index] for index, text in enumerate(unique)}


def estimate_judge_calls(
    project_root: Path,
    sets: Sequence[Mapping[str, Any]],
    pairs_by_id: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Count judge tokens for shortlisted sets. Does not call a provider."""
    config = load_config(project_root)
    judge = load_judge_config(project_root)
    model = str(config.models_raw["judge"]["model"])
    price = config.model_price(model)
    calls = 0
    input_tokens = 0
    max_tokens = int(judge["max_tokens"])
    for question_set in sets:
        pair = pairs_by_id[str(question_set["pair_id"])]
        presented = present_questions(question_set, order_seed=int(judge["order_seed"]), judge_repeat_id=1)
        messages = judge_messages(
            str(judge["prompt"]),
            cv_text=str(pair["cv_text_llm"]),
            jd_text=str(pair["jd_text_llm"]),
            presented=presented,
        )
        input_tokens += count_chat_tokens(model, messages)
        calls += 1
    estimated = estimate_call_cost_usd(price, input_tokens=input_tokens, max_output_tokens=max_tokens * calls)
    return {
        "calls": calls,
        "input_tokens": input_tokens,
        "max_output_tokens": max_tokens * calls,
        "estimated_usd": estimated,
        "model": model,
        "live": False,
    }


def judge_composite(mean_relevance: float, mean_redundancy: float, coverage: float) -> float:
    """Registered judge composite. Higher is better."""
    return (float(mean_relevance) / 5.0) + ((5.0 - float(mean_redundancy)) / 5.0) + float(coverage)


def summarise_judge_cell(
    scores: Sequence[Mapping[str, Any]],
    selected_sets: Sequence[Mapping[str, Any]],
) -> dict[str, float]:
    """Average the registered judge composite over the 40-pair subset."""
    by_pair = {str(item["pair_id"]): item for item in selected_sets}
    values: list[float] = []
    for row in scores:
        if str(row.get("status") or "") != "ok":
            raise SelectionError(f"Judge failed for {row.get('pair_id')} / {row.get('arm')}.")
        mapped = list(row.get("scores") or [])
        if not mapped:
            raise SelectionError(f"Judge returned no scores for {row.get('pair_id')}.")
        mean_rel = sum(float(item["relevance"]) for item in mapped) / len(mapped)
        redundancy = float(mapped[0]["set_redundancy"])
        labels = [str(dim) for dim in (by_pair[str(row["pair_id"])].get("dimensions") or [])]
        coverage = coverage_fraction(labels) if labels else 0.0
        values.append(judge_composite(mean_rel, redundancy, coverage))
    if not values:
        raise SelectionError("Judge composite needs at least one scored set.")
    return {"judge_composite": float(sum(values) / len(values)), "n_sets": float(len(values))}


def pick_judge_winner(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Choose the shortlisted cell with the highest judge composite."""
    if not rows:
        raise SelectionError("Cannot choose a winner from an empty shortlist.")
    ranked = sorted(
        rows,
        key=lambda item: (
            -float(item["judge_composite"]),
            -float(item.get("automatic_composite") or 0.0),
            str(item["selector"]),
            str(item.get("lambda")),
            str(item["weight_set"]),
        ),
    )
    return dict(ranked[0])


def write_selection_winners(project_root: Path, winner: Mapping[str, Any]) -> None:
    """Write the judged winner into configs/treatment.yaml. Refuses TBD values."""
    selector = str(winner.get("selector") or "")
    weight_set = str(winner.get("weight_set") or "")
    lambda_value = winner.get("lambda")
    if selector in {"", "TBD"} or weight_set in {"", "TBD"}:
        raise SelectionError("Refusing to write a TBD selector or weight set.")
    path = Path(project_root) / "configs" / "treatment.yaml"
    text = path.read_text(encoding="utf-8")
    replacements = {
        "  selector: TBD\n": f"  selector: {selector}\n",
        "  lambda: TBD\n": f"  lambda: {lambda_value if lambda_value is not None else 'null'}\n",
        "  weight_set: TBD\n": f"  weight_set: {weight_set}\n",
    }
    for old, new in replacements.items():
        if old not in text:
            raise SelectionError(f"configs/treatment.yaml is missing {old.strip()}.")
        text = text.replace(old, new, 1)
    path.write_text(text, encoding="utf-8")

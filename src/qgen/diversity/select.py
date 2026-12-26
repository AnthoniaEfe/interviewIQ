"""Question selectors: greedy budget fill, plain MMR, and competency-weighted MMR.

Serves: RO2, RO4-iii | Phase 2.7.

A *selector* chooses the final N questions from a labelled candidate pool.
``GreedyBudget`` fills each competency quota with the most relevant remaining
questions. ``MMR`` uses plain Maximal Marginal Relevance. ``CompetencyWeightedMMR``
multiplies relevance by the configured priority weights. Ties break by higher
relevance, then earlier pool index, then question id. Every candidate is logged
with its score components and the reason it was selected or rejected.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from qgen.config import load_yaml
from qgen.diversity.budget import CompetencyBudget
from qgen.diversity.mmr import candidate_weight, max_similarity_to_selected, mmr_score
from qgen.evaluation.metrics import DIMENSIONS, cosine_similarity
from qgen.prompting.gap_prompt import load_treatment_config


class SelectionError(ValueError):
    """Raised when a selector cannot build a valid question set."""


@dataclass
class SelectionResult:
    selected: list[dict[str, Any]]
    log: list[dict[str, Any]]
    selector: str
    lambda_: float | None
    weight_set: str | None
    enforce_budget: bool


class Selector(Protocol):
    name: str

    def select(
        self,
        candidates: Sequence[Mapping[str, Any]],
        *,
        budget: CompetencyBudget,
        embeddings: Mapping[str, Sequence[float]],
        jd_embedding: Sequence[float],
        cv_embedding: Sequence[float],
    ) -> SelectionResult:
        ...


def _question_id(item: Mapping[str, Any], index: int) -> str:
    return str(item.get("question_id") or item.get("id") or f"q{index}")


def prepare_candidates(candidates: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index, item in enumerate(candidates):
        text = str(item.get("text") or "").strip()
        dimension = str(item.get("dimension") or "")
        if not text:
            raise SelectionError(f"Candidate {index} has empty text.")
        if dimension not in DIMENSIONS:
            raise SelectionError(f"Candidate {index} has invalid dimension {dimension!r}.")
        row = dict(item)
        row["question_id"] = _question_id(item, index)
        row["text"] = text
        row["dimension"] = dimension
        row["pool_index"] = int(item.get("pool_index", index))
        rows.append(row)
    if not rows:
        raise SelectionError("Selector needs at least one candidate.")
    return rows


def relevance_score(
    question_vec: Sequence[float],
    jd_embedding: Sequence[float],
    cv_embedding: Sequence[float],
) -> float:
    return 0.5 * (
        cosine_similarity(question_vec, jd_embedding) + cosine_similarity(question_vec, cv_embedding)
    )


def _tie_key(score: float, relevance: float, pool_index: int, question_id: str) -> tuple:
    # Higher score and relevance win. Remaining ties keep the earlier pool row.
    return (-float(score), -float(relevance), int(pool_index), str(question_id))


def _embedding_for(item: Mapping[str, Any], embeddings: Mapping[str, Sequence[float]]) -> Sequence[float]:
    key = str(item["question_id"])
    if key in embeddings:
        return embeddings[key]
    text = str(item["text"])
    if text in embeddings:
        return embeddings[text]
    raise SelectionError(f"Missing embedding for {key}.")


@dataclass
class _BaseSelector:
    name: str
    lambda_: float | None = None
    weight_set: str | None = None
    weights: Mapping[str, Any] = field(default_factory=dict)
    enforce_budget: bool = True

    def _eligible(
        self,
        item: Mapping[str, Any],
        counts: Mapping[str, int],
        budget: CompetencyBudget,
    ) -> bool:
        if not self.enforce_budget:
            return True
        return int(counts.get(str(item["dimension"]), 0)) < budget.quota(str(item["dimension"]))


class GreedyBudget(_BaseSelector):
    """Fill each competency quota with the highest-relevance remaining questions."""

    def __init__(self, *, weights: Mapping[str, Any] | None = None, weight_set: str | None = None) -> None:
        super().__init__(
            name="greedy_budget",
            lambda_=None,
            weight_set=weight_set,
            weights=dict(weights or {}),
            enforce_budget=True,
        )

    def select(
        self,
        candidates: Sequence[Mapping[str, Any]],
        *,
        budget: CompetencyBudget,
        embeddings: Mapping[str, Sequence[float]],
        jd_embedding: Sequence[float],
        cv_embedding: Sequence[float],
    ) -> SelectionResult:
        rows = prepare_candidates(candidates)
        scored = []
        for item in rows:
            vector = _embedding_for(item, embeddings)
            relevance = relevance_score(vector, jd_embedding, cv_embedding)
            weight = candidate_weight(item, self.weights)
            scored.append({**item, "relevance": relevance, "weight": weight, "vector": vector})
        selected: list[dict[str, Any]] = []
        log: list[dict[str, Any]] = []
        counts = {dimension: 0 for dimension in budget.dimensions}
        remaining = list(scored)
        for dimension in budget.dimensions:
            pool = [item for item in remaining if item["dimension"] == dimension]
            pool.sort(
                key=lambda item: _tie_key(
                    item["relevance"] * item["weight"],
                    item["relevance"],
                    item["pool_index"],
                    item["question_id"],
                )
            )
            take = pool[: budget.quota(dimension)]
            skip = pool[budget.quota(dimension) :]
            for item in take:
                chosen = _public_row(item)
                selected.append(chosen)
                counts[dimension] += 1
                log.append(
                    _log_row(
                        item,
                        selected=True,
                        reason="quota_fill",
                        score=item["relevance"] * item["weight"],
                        max_similarity=0.0,
                    )
                )
            for item in skip:
                log.append(
                    _log_row(
                        item,
                        selected=False,
                        reason="quota_full",
                        score=item["relevance"] * item["weight"],
                        max_similarity=0.0,
                    )
                )
            remaining = [item for item in remaining if item["dimension"] != dimension]
        if len(selected) != budget.n_questions:
            raise SelectionError(
                f"GreedyBudget selected {len(selected)} questions; expected {budget.n_questions}."
            )
        return SelectionResult(
            selected=selected,
            log=log,
            selector=self.name,
            lambda_=None,
            weight_set=self.weight_set,
            enforce_budget=True,
        )


class MMR(_BaseSelector):
    """Plain MMR with optional competency quotas and uniform weights."""

    def __init__(
        self,
        lambda_: float,
        *,
        enforce_budget: bool = True,
        weights: Mapping[str, Any] | None = None,
        weight_set: str | None = "uniform",
    ) -> None:
        super().__init__(
            name="mmr",
            lambda_=float(lambda_),
            weight_set=weight_set,
            weights=dict(weights or {}),
            enforce_budget=enforce_budget,
        )

    def select(
        self,
        candidates: Sequence[Mapping[str, Any]],
        *,
        budget: CompetencyBudget,
        embeddings: Mapping[str, Sequence[float]],
        jd_embedding: Sequence[float],
        cv_embedding: Sequence[float],
    ) -> SelectionResult:
        return _mmr_select(self, candidates, budget, embeddings, jd_embedding, cv_embedding, weighted=False)


class CompetencyWeightedMMR(_BaseSelector):
    """MMR whose relevance term is multiplied by competency and priority weights."""

    def __init__(
        self,
        lambda_: float,
        *,
        weights: Mapping[str, Any] | None = None,
        weight_set: str | None = None,
        enforce_budget: bool = True,
    ) -> None:
        super().__init__(
            name="competency_weighted_mmr",
            lambda_=float(lambda_),
            weight_set=weight_set,
            weights=dict(weights or {}),
            enforce_budget=enforce_budget,
        )

    def select(
        self,
        candidates: Sequence[Mapping[str, Any]],
        *,
        budget: CompetencyBudget,
        embeddings: Mapping[str, Sequence[float]],
        jd_embedding: Sequence[float],
        cv_embedding: Sequence[float],
    ) -> SelectionResult:
        return _mmr_select(self, candidates, budget, embeddings, jd_embedding, cv_embedding, weighted=True)


def _mmr_select(
    selector: _BaseSelector,
    candidates: Sequence[Mapping[str, Any]],
    budget: CompetencyBudget,
    embeddings: Mapping[str, Sequence[float]],
    jd_embedding: Sequence[float],
    cv_embedding: Sequence[float],
    *,
    weighted: bool,
) -> SelectionResult:
    if selector.lambda_ is None:
        raise SelectionError("MMR selectors need a lambda value.")
    rows = prepare_candidates(candidates)
    scored = []
    for item in rows:
        vector = np.asarray(_embedding_for(item, embeddings), dtype=float)
        relevance = relevance_score(vector, jd_embedding, cv_embedding)
        weight = candidate_weight(item, selector.weights) if weighted else 1.0
        scored.append({**item, "relevance": relevance, "weight": weight, "vector": vector})
    selected: list[dict[str, Any]] = []
    selected_vecs: list[np.ndarray] = []
    log_state: dict[str, dict[str, Any]] = {}
    counts = {dimension: 0 for dimension in budget.dimensions}
    unused = {item["question_id"]: item for item in scored}

    while len(selected) < budget.n_questions and unused:
        ranked: list[tuple[tuple, dict[str, Any], float, float]] = []
        for item in unused.values():
            if not selector._eligible(item, counts, budget):
                log_state[item["question_id"]] = _log_row(
                    item,
                    selected=False,
                    reason="quota_full",
                    score=None,
                    max_similarity=None,
                )
                continue
            max_sim = max_similarity_to_selected(item["vector"], selected_vecs)
            score = mmr_score(
                relevance=item["relevance"],
                max_similarity=max_sim,
                lambda_=float(selector.lambda_),
                weight=item["weight"],
            )
            ranked.append(
                (
                    _tie_key(score, item["relevance"], item["pool_index"], item["question_id"]),
                    item,
                    score,
                    max_sim,
                )
            )
        if not ranked:
            break
        ranked.sort(key=lambda row: row[0])
        _, winner, score, max_sim = ranked[0]
        selected.append(_public_row(winner))
        selected_vecs.append(winner["vector"])
        counts[str(winner["dimension"])] += 1
        log_state[winner["question_id"]] = _log_row(
            winner,
            selected=True,
            reason="mmr_select",
            score=score,
            max_similarity=max_sim,
        )
        unused.pop(winner["question_id"])
        for _, item, other_score, other_sim in ranked[1:]:
            log_state[item["question_id"]] = _log_row(
                item,
                selected=False,
                reason="lower_mmr",
                score=other_score,
                max_similarity=other_sim,
            )

    for item in unused.values():
        if item["question_id"] not in log_state:
            log_state[item["question_id"]] = _log_row(
                item,
                selected=False,
                reason="not_reached",
                score=None,
                max_similarity=None,
            )
    if selector.enforce_budget and len(selected) != budget.n_questions:
        raise SelectionError(
            f"{selector.name} selected {len(selected)} questions; expected {budget.n_questions}."
        )
    log = [log_state[item["question_id"]] for item in scored]
    return SelectionResult(
        selected=selected,
        log=log,
        selector=selector.name,
        lambda_=selector.lambda_,
        weight_set=selector.weight_set,
        enforce_budget=selector.enforce_budget,
    )


def _public_row(item: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "question_id": item["question_id"],
        "text": item["text"],
        "dimension": item["dimension"],
        "pool_index": item["pool_index"],
        "relevance": item["relevance"],
        "weight": item["weight"],
    }


def _log_row(
    item: Mapping[str, Any],
    *,
    selected: bool,
    reason: str,
    score: float | None,
    max_similarity: float | None,
) -> dict[str, Any]:
    return {
        "question_id": item["question_id"],
        "text": item["text"],
        "dimension": item["dimension"],
        "pool_index": item["pool_index"],
        "relevance": item.get("relevance"),
        "weight": item.get("weight"),
        "max_similarity": max_similarity,
        "score": score,
        "selected": selected,
        "reason": reason,
    }


def load_selection_config(project_root: Path) -> dict[str, Any]:
    treatment = load_treatment_config(project_root)
    selection = dict(treatment.get("selection") or {})
    if not selection:
        raise SelectionError("configs/treatment.yaml is missing the selection block.")
    return selection


def selector_from_config(
    project_root: Path,
    *,
    name: str | None = None,
    lambda_: float | None = None,
    weight_set: str | None = None,
    enforce_budget: bool | None = None,
) -> _BaseSelector:
    selection = load_selection_config(project_root)
    chosen = str(name or selection.get("selector") or "TBD")
    if chosen in {"", "TBD"}:
        raise SelectionError("selection.selector is TBD.")
    lambda_value = lambda_ if lambda_ is not None else selection.get("lambda")
    set_name = str(weight_set or selection.get("weight_set") or "TBD")
    if set_name in {"", "TBD"}:
        raise SelectionError("selection.weight_set is TBD.")
    weight_sets = dict(selection.get("priority_weight_sets") or {})
    if set_name not in weight_sets:
        raise SelectionError(f"Unknown priority weight set {set_name!r}.")
    weights = dict(weight_sets[set_name] or {})
    budget_flag = selection.get("enforce_budget") if enforce_budget is None else enforce_budget
    if chosen == "greedy_budget":
        return GreedyBudget(weights=weights, weight_set=set_name)
    if lambda_value in (None, "TBD"):
        raise SelectionError("selection.lambda is TBD.")
    if chosen == "mmr":
        return MMR(float(lambda_value), enforce_budget=bool(budget_flag), weights=weights, weight_set=set_name)
    if chosen == "competency_weighted_mmr":
        return CompetencyWeightedMMR(
            float(lambda_value),
            weights=weights,
            weight_set=set_name,
            enforce_budget=bool(budget_flag),
        )
    raise SelectionError(f"Unknown selector {chosen!r}.")


def load_budget_for_selection(project_root: Path) -> CompetencyBudget:
    return CompetencyBudget.from_treatment(project_root)


def load_priority_weight_sets(project_root: Path) -> dict[str, Any]:
    raw = load_yaml(Path(project_root) / "configs" / "treatment.yaml")
    selection = dict(raw.get("selection") or {})
    sets = dict(selection.get("priority_weight_sets") or {})
    if not sets or len(sets) > 4:
        raise SelectionError("treatment.selection.priority_weight_sets must contain 1 to 4 sets.")
    return sets

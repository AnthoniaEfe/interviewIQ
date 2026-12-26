"""Competency budget for the final N-question set.

Serves: RO2 | Phase 2.5.

A *competency budget* is the target count of interview questions in each of
five dimensions: technical, behavioural, situational, cultural/motivational,
and role-specific. Those quotas must be non-negative integers, must name every
dimension, and must sum to the shared set size N.

A *candidate pool* is a larger set of labelled questions than the final set.
``allocate`` groups that pool by dimension. ``apply_budget`` then fills each
quota. If a dimension is short, the recorded order is: regenerate that
dimension, then borrow the best unused leftover from another dimension that
has already met its own quota. Every borrow or remaining gap is logged as
``budget_shortfall``. This module never calls a language model; a regenerator
callback may be injected by the pipeline.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from qgen.config import ConfigError, is_unset, load_yaml
from qgen.evaluation.metrics import DIMENSIONS

SHORTFALL_ORDER = ("regenerate", "borrow")
Regenerator = Callable[[str, int], Sequence[Any]]


class BudgetError(ValueError):
    """Raised when a competency budget or labelled pool is invalid."""


@dataclass(frozen=True)
class CompetencyBudget:
    """Validated quotas for the five competency dimensions."""

    quotas: dict[str, int]
    n_questions: int
    dimensions: tuple[str, ...] = DIMENSIONS
    shortfall_order: tuple[str, ...] = SHORTFALL_ORDER

    def quota(self, dimension: str) -> int:
        if dimension not in self.quotas:
            raise BudgetError(f"Unknown competency dimension {dimension!r}.")
        return int(self.quotas[dimension])

    @classmethod
    def from_treatment(cls, project_root: Path) -> CompetencyBudget:
        """Load quotas named by ``configs/treatment.yaml`` and validate them."""
        root = Path(project_root)
        treatment = load_yaml(root / "configs" / "treatment.yaml")
        if not isinstance(treatment, dict):
            raise BudgetError("configs/treatment.yaml must be a mapping.")
        common_rel = str(treatment.get("generation_common") or "configs/generation_common.yaml")
        competencies_rel = str(treatment.get("competencies") or "configs/competencies.yaml")
        common = load_yaml(root / common_rel)
        competencies = load_yaml(root / competencies_rel)
        if is_unset(common.get("n_questions")):
            raise BudgetError(f"{common_rel} n_questions is TBD or missing.")
        n_questions = int(common["n_questions"])
        dimensions = tuple(competencies.get("dimensions") or ())
        budget_raw = competencies.get("budget") or {}
        shortfall = treatment.get("budget_shortfall") or {}
        order = tuple(shortfall.get("order") or SHORTFALL_ORDER)
        return cls.from_mapping(
            budget_raw,
            n_questions=n_questions,
            dimensions=dimensions or DIMENSIONS,
            shortfall_order=order,
            source_n_questions=competencies.get("n_questions"),
        )

    @classmethod
    def from_mapping(
        cls,
        quotas: Mapping[str, Any],
        *,
        n_questions: int,
        dimensions: Sequence[str] = DIMENSIONS,
        shortfall_order: Sequence[str] = SHORTFALL_ORDER,
        source_n_questions: Any = None,
    ) -> CompetencyBudget:
        dim_tuple = tuple(dimensions)
        if dim_tuple != DIMENSIONS:
            raise BudgetError(f"Budget dimensions must be exactly {DIMENSIONS}.")
        if int(n_questions) < 1:
            raise BudgetError("n_questions must be a positive integer.")
        if (
            source_n_questions is not None
            and not is_unset(source_n_questions)
            and int(source_n_questions) != int(n_questions)
        ):
            raise BudgetError(
                "competencies.yaml n_questions does not match generation_common.n_questions."
            )
        extra = [key for key in quotas if key not in DIMENSIONS]
        if extra:
            raise BudgetError(f"Budget has unknown dimensions: {extra}.")
        counts: dict[str, int] = {}
        for dimension in DIMENSIONS:
            if dimension not in quotas or is_unset(quotas.get(dimension)):
                raise BudgetError(f"Budget is missing {dimension}.")
            try:
                value = int(quotas[dimension])
            except (TypeError, ValueError) as exc:
                raise BudgetError(f"Budget count for {dimension} must be an integer.") from exc
            if value < 0:
                raise BudgetError("Budget counts must be non-negative.")
            counts[dimension] = value
        total = sum(counts.values())
        if total != int(n_questions):
            raise BudgetError(f"Budget counts sum to {total}, expected n_questions={n_questions}.")
        order = tuple(shortfall_order)
        if order != SHORTFALL_ORDER:
            raise BudgetError(f"budget_shortfall.order must be {list(SHORTFALL_ORDER)}.")
        return cls(
            quotas=counts,
            n_questions=int(n_questions),
            dimensions=DIMENSIONS,
            shortfall_order=order,
        )


@dataclass
class BudgetQuestion:
    """One labelled candidate, with optional ranking score."""

    question_id: str
    text: str
    dimension: str
    score: float = 0.0
    pool_index: int = 0
    assigned_dimension: str | None = None
    borrowed: bool = False
    regenerated: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "question_id": self.question_id,
            "text": self.text,
            "dimension": self.dimension,
            "score": self.score,
            "pool_index": self.pool_index,
            "assigned_dimension": self.assigned_dimension,
            "borrowed": self.borrowed,
            "regenerated": self.regenerated,
        }


@dataclass
class BudgetFill:
    """Selected questions, leftover candidates, logs, and the compliance report."""

    selected: list[BudgetQuestion]
    leftovers: dict[str, list[BudgetQuestion]]
    shortfalls: list[dict[str, Any]]
    report: dict[str, Any]
    allocated: dict[str, list[BudgetQuestion]] = field(default_factory=dict)


def _as_mapping(item: Any) -> dict[str, Any]:
    if isinstance(item, BudgetQuestion):
        return item.as_dict()
    if isinstance(item, Mapping):
        return dict(item)
    text = getattr(item, "text", None)
    dimension = getattr(item, "dimension", None)
    if text is None:
        raise BudgetError("Each pool item must have a text field.")
    payload = {"text": text, "dimension": dimension}
    for key in ("question_id", "id", "score", "relevance"):
        if hasattr(item, key):
            payload[key] = getattr(item, key)
    return payload


def _pool_items(pool: Any) -> list[Any]:
    if pool is None:
        raise BudgetError("Pool is missing.")
    questions = getattr(pool, "questions", None)
    if questions is not None:
        return list(questions)
    if isinstance(pool, Sequence) and not isinstance(pool, (str, bytes)):
        return list(pool)
    raise BudgetError("Pool must be a sequence of questions or an object with questions.")


def _normalise_question(item: Any, index: int) -> BudgetQuestion:
    raw = _as_mapping(item)
    text = str(raw.get("text") or "").strip()
    if not text:
        raise BudgetError(f"Pool item {index} has empty text.")
    dimension = raw.get("dimension")
    if dimension not in DIMENSIONS:
        raise BudgetError(f"Pool item {index} has invalid dimension {dimension!r}.")
    score_raw = raw.get("score", raw.get("relevance", 0.0))
    try:
        score = float(score_raw if score_raw is not None else 0.0)
    except (TypeError, ValueError) as exc:
        raise BudgetError(f"Pool item {index} has a non-numeric score.") from exc
    question_id = str(raw.get("question_id") or raw.get("id") or f"q{index}")
    return BudgetQuestion(
        question_id=question_id,
        text=text,
        dimension=str(dimension),
        score=score,
        pool_index=index,
    )


def _rank_key(item: BudgetQuestion) -> tuple[float, int]:
    # Higher score wins. Ties keep the earlier pool position.
    return (-item.score, item.pool_index)


def allocate(pool: Any, budget: CompetencyBudget) -> dict[str, list[BudgetQuestion]]:
    """Group pool questions into per-dimension candidate lists.

    Lists keep every labelled candidate for that dimension, ranked by score
    and then by pool order. Quotas are not applied here; later fill and MMR
    steps choose from these lists.
    """
    if not isinstance(budget, CompetencyBudget):
        raise BudgetError("allocate requires a CompetencyBudget.")
    grouped: dict[str, list[BudgetQuestion]] = {dimension: [] for dimension in budget.dimensions}
    for index, item in enumerate(_pool_items(pool)):
        question = _normalise_question(item, index)
        grouped[question.dimension].append(question)
    for dimension in budget.dimensions:
        grouped[dimension].sort(key=_rank_key)
    return grouped


def _take_quota(
    grouped: Mapping[str, Sequence[BudgetQuestion]],
    budget: CompetencyBudget,
) -> tuple[dict[str, list[BudgetQuestion]], set[str]]:
    selected: dict[str, list[BudgetQuestion]] = {dimension: [] for dimension in budget.dimensions}
    used: set[str] = set()
    for dimension in budget.dimensions:
        for item in grouped.get(dimension) or []:
            if len(selected[dimension]) >= budget.quota(dimension):
                break
            chosen = BudgetQuestion(
                question_id=item.question_id,
                text=item.text,
                dimension=item.dimension,
                score=item.score,
                pool_index=item.pool_index,
                assigned_dimension=dimension,
            )
            selected[dimension].append(chosen)
            used.add(item.question_id)
    return selected, used


def _unused_ranked(
    grouped: Mapping[str, Sequence[BudgetQuestion]],
    used: set[str],
) -> list[BudgetQuestion]:
    unused: list[BudgetQuestion] = []
    for dimension in DIMENSIONS:
        for item in grouped.get(dimension) or []:
            if item.question_id not in used:
                unused.append(item)
    unused.sort(key=_rank_key)
    return unused


def _append_regenerated(
    selected: dict[str, list[BudgetQuestion]],
    used: set[str],
    dimension: str,
    fresh: Sequence[Any],
    *,
    start_index: int,
) -> int:
    added = 0
    for offset, item in enumerate(fresh):
        question = _normalise_question(item, start_index + offset)
        if question.dimension != dimension:
            continue
        if question.question_id in used:
            question.question_id = f"{question.question_id}-regen-{offset}"
        chosen = BudgetQuestion(
            question_id=question.question_id,
            text=question.text,
            dimension=question.dimension,
            score=question.score,
            pool_index=question.pool_index,
            assigned_dimension=dimension,
            regenerated=True,
        )
        selected[dimension].append(chosen)
        used.add(chosen.question_id)
        added += 1
    return added


def _log_shortfall(path: Path | None, row: Mapping[str, Any]) -> None:
    if path is None:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(row), ensure_ascii=False) + "\n")


def apply_budget(
    pool: Any,
    budget: CompetencyBudget,
    *,
    regenerate: Regenerator | None = None,
    log_path: Path | None = None,
    pair_id: str | None = None,
) -> BudgetFill:
    """Fill the competency quotas, handling shortfalls in the recorded order.

    Order for an under-filled dimension:
    1. Call ``regenerate(dimension, n_needed)`` when a callback is supplied.
    2. Borrow the best unused leftover from another dimension that has already
       met its own quota, and log ``budget_shortfall``.

    Borrowing never takes a question that another dimension still needs.
    """
    if not isinstance(budget, CompetencyBudget):
        raise BudgetError("apply_budget requires a CompetencyBudget.")
    grouped = allocate(pool, budget)
    selected, used = _take_quota(grouped, budget)
    logs: list[dict[str, Any]] = []
    regen_index = 10_000

    for dimension in budget.dimensions:
        available_after_pool = len(selected[dimension])
        need = budget.quota(dimension) - available_after_pool
        if need <= 0:
            continue
        regenerated = 0
        regen_error: str | None = None
        if regenerate is not None:
            try:
                fresh = list(regenerate(dimension, need) or [])
            except (BudgetError, ConfigError):
                raise
            except Exception as exc:  # noqa: BLE001 - log and continue to the borrow step
                fresh = []
                regen_error = f"{type(exc).__name__}: {exc}"
            regenerated = _append_regenerated(
                selected, used, dimension, fresh[:need], start_index=regen_index
            )
            regen_index += max(len(fresh), 1)
            need = budget.quota(dimension) - len(selected[dimension])
            if need <= 0:
                continue

        borrowed_ids: list[str] = []
        leftovers = [
            item
            for item in _unused_ranked(grouped, used)
            if item.dimension != dimension
        ]
        # Only surplus questions may be borrowed. A leftover exists only after
        # the source dimension has already filled its own quota.
        surplus = []
        source_taken = {dim: len(selected[dim]) for dim in budget.dimensions}
        for item in leftovers:
            source = item.dimension
            if source_taken[source] < budget.quota(source):
                continue
            surplus.append(item)
        while need > 0 and surplus:
            item = surplus.pop(0)
            if item.question_id in used:
                continue
            chosen = BudgetQuestion(
                question_id=item.question_id,
                text=item.text,
                dimension=item.dimension,
                score=item.score,
                pool_index=item.pool_index,
                assigned_dimension=dimension,
                borrowed=True,
            )
            selected[dimension].append(chosen)
            used.add(item.question_id)
            borrowed_ids.append(item.question_id)
            need -= 1

        row = {
            "event": "budget_shortfall",
            "pair_id": pair_id,
            "dimension": dimension,
            "quota": budget.quota(dimension),
            "available_after_pool": available_after_pool,
            "regenerated": regenerated,
            "borrowed": borrowed_ids,
            "remaining_shortfall": need,
            "step": "borrow" if borrowed_ids or need else "regenerate",
            "error": regen_error,
        }
        logs.append(row)
        _log_shortfall(log_path, row)

    leftovers = {
        dimension: [item for item in grouped[dimension] if item.question_id not in used]
        for dimension in budget.dimensions
    }
    flat = [item for dimension in budget.dimensions for item in selected[dimension]]
    report = compliance_report(flat, budget, shortfalls=logs)
    return BudgetFill(
        selected=flat,
        leftovers=leftovers,
        shortfalls=logs,
        report=report,
        allocated=grouped,
    )


def compliance_report(
    selected: Sequence[BudgetQuestion | Mapping[str, Any]],
    budget: CompetencyBudget,
    *,
    shortfalls: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compare assigned slot counts with the competency quotas."""
    assigned = {dimension: 0 for dimension in budget.dimensions}
    original = {dimension: 0 for dimension in budget.dimensions}
    borrowed = 0
    regenerated = 0
    rows: list[BudgetQuestion] = []
    for index, item in enumerate(selected):
        question = item if isinstance(item, BudgetQuestion) else _normalise_question(item, index)
        rows.append(question)
        slot = question.assigned_dimension or question.dimension
        if slot not in assigned:
            raise BudgetError(f"Selected item has invalid assigned dimension {slot!r}.")
        assigned[slot] += 1
        original[question.dimension] += 1
        borrowed += int(question.borrowed)
        regenerated += int(question.regenerated)
    shortfall_counts = {
        dimension: max(0, budget.quota(dimension) - assigned[dimension])
        for dimension in budget.dimensions
    }
    l1 = sum(abs(assigned[dimension] - budget.quota(dimension)) for dimension in budget.dimensions)
    compliant = (
        len(rows) == budget.n_questions
        and all(assigned[dimension] == budget.quota(dimension) for dimension in budget.dimensions)
    )
    return {
        "n_questions": budget.n_questions,
        "n_selected": len(rows),
        "quotas": dict(budget.quotas),
        "assigned_counts": assigned,
        "original_dimension_counts": original,
        "shortfalls": shortfall_counts,
        "l1_deviation": l1,
        "borrowed": borrowed,
        "regenerated": regenerated,
        "compliant": compliant,
        "budget_shortfall_events": [dict(item) for item in (shortfalls or [])],
    }

"""Competency labels, budget checks, and the GLM classifier wrapper.

Serves: RO2, RO3 | Phase 0.7.

A *competency* is one of five interview dimensions: technical, behavioural,
situational, cultural/motivational, and role-specific. A *budget* is the target
count for each dimension. The classifier uses the pinned ``classifier`` role
(`glm-5.3-flash`), temperature 0, batched requests, and a hashed prompt.
Question order is randomised before batching so position cannot leak a label.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from qgen.config import ConfigError, is_unset
from qgen.evaluation.metrics import DIMENSIONS
from qgen.evaluation.stats import cohens_kappa
from qgen.llm.client import LLMClient

CLASSIFY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["items"],
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["id", "competency"],
                "properties": {
                    "id": {"type": "string"},
                    "competency": {"type": "string", "enum": list(DIMENSIONS)},
                },
            },
        }
    },
}

DRAFT_GENERATION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["questions"],
    "properties": {
        "questions": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["text"],
                "properties": {"text": {"type": "string", "minLength": 1}},
            },
        }
    },
}


class CompetencyError(ValueError):
    """Raised when competency config or classifier output is invalid."""


def load_competency_config(project_root: Path) -> dict[str, Any]:
    path = project_root / "configs" / "competencies.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    dimensions = list(raw.get("dimensions") or DIMENSIONS)
    if tuple(dimensions) != DIMENSIONS:
        raise CompetencyError(f"Competency dimensions must be exactly {DIMENSIONS}.")
    budget = dict(raw.get("budget") or {})
    n_questions = int(raw.get("n_questions") or 0)
    validate_budget(budget, n_questions, dimensions)
    return raw


def validate_budget(
    budget: Mapping[str, Any],
    n_questions: int,
    dimensions: Sequence[str] = DIMENSIONS,
) -> dict[str, int]:
    """Require integer counts for all five dimensions that sum to ``n_questions``."""
    counts: dict[str, int] = {}
    for dimension in dimensions:
        if dimension not in budget or is_unset(budget.get(dimension)):
            raise CompetencyError(f"Budget is missing {dimension}.")
        value = int(budget[dimension])
        if value < 0:
            raise CompetencyError("Budget counts must be non-negative.")
        counts[dimension] = value
    if sum(counts.values()) != int(n_questions):
        raise CompetencyError(
            f"Budget counts sum to {sum(counts.values())}, expected n_questions={n_questions}."
        )
    return counts


def load_prompt(path: Path) -> tuple[str, str]:
    text = path.read_text(encoding="utf-8")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return text, digest


def randomise_question_order(
    questions: Sequence[Mapping[str, Any]],
    *,
    seed: int,
) -> list[dict[str, Any]]:
    """Shuffle questions with a recorded seed before classifier batching."""
    rows = [dict(question) for question in questions]
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(rows))
    return [rows[int(index)] for index in order]


def build_classify_messages(
    prompt_template: str,
    *,
    jd_text: str,
    batch: Sequence[Mapping[str, Any]],
) -> list[dict[str, str]]:
    payload = [{"id": str(item["id"]), "text": str(item["text"])} for item in batch]
    content = prompt_template.replace("{{jd_text}}", jd_text).replace(
        "{{questions_json}}", json.dumps(payload, ensure_ascii=False)
    )
    return [
        {"role": "system", "content": "Return only valid JSON that matches the requested schema."},
        {"role": "user", "content": content},
    ]


def build_draft_generation_messages(
    prompt_template: str,
    *,
    cv_text: str,
    jd_text: str,
    n_questions: int,
) -> list[dict[str, str]]:
    content = (
        prompt_template.replace("{{n_questions}}", str(n_questions))
        .replace("{{cv_text}}", cv_text)
        .replace("{{jd_text}}", jd_text)
    )
    return [
        {"role": "system", "content": "Return only valid JSON that matches the requested schema."},
        {"role": "user", "content": content},
    ]


class CompetencyClassifier:
    """Batched GLM classifier. All calls go through LLMClient.complete."""

    def __init__(
        self,
        client: LLMClient,
        *,
        prompt_template: str,
        prompt_hash: str,
        batch_size: int = 8,
        seed: int = 42,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> None:
        if temperature != 0.0:
            raise ConfigError("Classifier temperature is pinned to 0.0.")
        self.client = client
        self.prompt_template = prompt_template
        self.prompt_hash = prompt_hash
        self.batch_size = batch_size
        self.seed = seed
        self.temperature = temperature
        self.max_tokens = max_tokens

    def planned_batches(
        self,
        questions: Sequence[Mapping[str, Any]],
        *,
        jd_text: str,
    ) -> list[dict[str, Any]]:
        ordered = randomise_question_order(questions, seed=self.seed)
        batches = []
        for start in range(0, len(ordered), self.batch_size):
            batch = ordered[start : start + self.batch_size]
            batches.append(
                {
                    "questions": batch,
                    "messages": build_classify_messages(
                        self.prompt_template, jd_text=jd_text, batch=batch
                    ),
                    "pair_id": str(batch[0].get("pair_id") or batch[0]["id"]),
                }
            )
        return batches

    def classify(
        self,
        questions: Sequence[Mapping[str, Any]],
        *,
        jd_text: str,
    ) -> list[dict[str, Any]]:
        labelled = {str(item["id"]): dict(item) for item in questions}
        overrides: dict[str, Any] = {"temperature": self.temperature}
        if self.max_tokens is not None:
            overrides["max_tokens"] = self.max_tokens
        for batch in self.planned_batches(questions, jd_text=jd_text):
            def accept(parsed: Any, batch: Mapping[str, Any] = batch) -> None:
                if not isinstance(parsed, Mapping):
                    raise CompetencyError("Classifier did not return a JSON object.")
                by_id = {
                    str(item.get("id")): str(item.get("competency"))
                    for item in parsed.get("items", [])
                }
                for question in batch["questions"]:
                    question_id = str(question["id"])
                    label = by_id.get(question_id)
                    if label not in DIMENSIONS:
                        raise CompetencyError(f"Classifier returned an invalid label for {question_id}: {label!r}")

            completion = self.client.complete(
                "classifier",
                batch["messages"],
                CLASSIFY_SCHEMA,
                pair_id=batch["pair_id"],
                accept=accept,
                **overrides,
            )
            if completion.dry_run or completion.parsed is None:
                continue
            by_id = {
                str(item.get("id")): str(item.get("competency"))
                for item in completion.parsed.get("items", [])
            }
            for question in batch["questions"]:
                question_id = str(question["id"])
                label = by_id.get(question_id)
                if label not in DIMENSIONS:
                    raise CompetencyError(f"Classifier returned an invalid label for {question_id}: {label!r}")
                labelled[question_id]["competency"] = label
                labelled[question_id]["prompt_file_hash"] = self.prompt_hash
                labelled[question_id]["call_prompt_hash"] = completion.prompt_hash
        return [labelled[str(item["id"])] for item in questions]


def classifier_confusion(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str] = DIMENSIONS,
) -> dict[str, dict[str, int]]:
    if len(y_true) != len(y_pred):
        raise CompetencyError("Classifier evaluation needs equally long label lists.")
    matrix = {left: {right: 0 for right in labels} for left in labels}
    for truth, pred in zip(y_true, y_pred):
        if truth not in matrix or pred not in matrix[truth]:
            raise CompetencyError(f"Unexpected classifier labels: {truth!r}, {pred!r}")
        matrix[truth][pred] += 1
    return matrix


def classifier_scores(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str] = DIMENSIONS,
) -> dict[str, Any]:
    """Accuracy, macro-F1, Cohen's kappa, and confusion matrix versus human labels."""
    if not y_true:
        raise CompetencyError("Classifier evaluation needs at least one labelled question.")
    matrix = classifier_confusion(y_true, y_pred, labels)
    n = len(y_true)
    accuracy = sum(truth == pred for truth, pred in zip(y_true, y_pred)) / n
    f1s = []
    for label in labels:
        tp = matrix[label][label]
        fp = sum(matrix[other][label] for other in labels if other != label)
        fn = sum(matrix[label][other] for other in labels if other != label)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append(0.0 if precision + recall == 0.0 else 2 * precision * recall / (precision + recall))
    return {
        "n": n,
        "accuracy": float(accuracy),
        "macro_f1": float(sum(f1s) / len(f1s)),
        "cohens_kappa": cohens_kappa(list(y_true), list(y_pred)),
        "confusion_matrix": matrix,
    }

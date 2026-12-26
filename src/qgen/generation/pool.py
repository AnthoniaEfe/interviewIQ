"""Generate competency-labelled candidate pools.

Serves: RO1, RO2 | Phase 2.4.

A *candidate pool* is a larger set of questions than the final interview set.
Later selection keeps N of them. Pool size is M = alpha * quota for each
competency dimension. Shared model, reasoning effort, and temperature come
from ``configs/generation_common.yaml``. Only the output cap scales with the
number of questions requested in that call.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import jsonschema

from qgen.config import ConfigError, is_unset, load_yaml
from qgen.llm.client import LLMClient, StructuredOutputError
from qgen.llm.cost import estimate_call_cost_usd
from qgen.llm.tokens import count_chat_tokens
from qgen.prompting.gap_prompt import (
    DIMENSIONS,
    POOL_VARIANTS,
    build_pool_messages,
    load_treatment_config,
)
from qgen.prompts.baseline import INSTRUCTED_SCHEMA, load_generation_common, word_count

POOL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["questions"],
    "properties": {
        "questions": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["text", "dimension"],
                "properties": {
                    "text": {"type": "string", "minLength": 1},
                    "dimension": {"type": "string", "enum": list(DIMENSIONS)},
                },
            },
        }
    },
}


@dataclass
class PoolQuestion:
    text: str
    dimension: str | None = None


@dataclass
class CandidatePool:
    pair_id: str
    variant: str
    repeat_id: int
    questions: list[PoolQuestion]
    requested: dict[str, int]
    counts: dict[str, int]
    shortfalls: dict[str, int]
    prompt_hash: str
    max_tokens: int
    status: str = "ok"
    error: str | None = None
    attempts: int = 0
    usage: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["questions"] = [asdict(item) for item in self.questions]
        return payload


def per_question_cap(common: Mapping[str, Any]) -> float:
    """Shared output tokens allowed per final question."""
    for key in ("max_tokens", "n_questions"):
        if is_unset(common.get(key)):
            raise ConfigError(f"generation_common.{key} is TBD or missing.")
    n_questions = int(common["n_questions"])
    if n_questions < 1:
        raise ConfigError("generation_common.n_questions must be positive.")
    return float(common["max_tokens"]) / float(n_questions)


def pool_max_tokens(common: Mapping[str, Any], n_requested: int) -> int:
    """Scale the shared per-question cap by the number of questions in this call."""
    if int(n_requested) < 1:
        raise ConfigError("A pool call must request at least one question.")
    return math.ceil(per_question_cap(common) * int(n_requested))


def load_budget(project_root: Path) -> dict[str, int]:
    raw = load_yaml(Path(project_root) / "configs" / "competencies.yaml")
    budget = raw.get("budget") or {}
    counts = {dimension: int(budget[dimension]) for dimension in DIMENSIONS}
    if sum(counts.values()) != int(raw.get("n_questions") or 0):
        raise ConfigError("competencies.yaml budget must sum to n_questions.")
    return counts


def pool_targets(project_root: Path, variant: str) -> tuple[dict[str, int], int]:
    """Return per-dimension targets and the total number of pool questions."""
    treatment = load_treatment_config(project_root)
    alpha = int(treatment.get("alpha") or 2)
    if alpha < 1:
        raise ConfigError("treatment.alpha must be a positive integer.")
    common = load_generation_common(project_root)
    n_final = int(common["n_questions"])
    spec = ((treatment.get("pool_variants") or {}).get(variant) or {})
    if bool(spec.get("budget")):
        budget = load_budget(project_root)
        requested = {dimension: alpha * quota for dimension, quota in budget.items()}
        return requested, sum(requested.values())
    total = alpha * n_final
    return {dimension: 0 for dimension in DIMENSIONS}, total


class PoolGenerator:
    """Generate one candidate pool through the shared LLM client."""

    def __init__(self, client: LLMClient, *, project_root: Path) -> None:
        self.client = client
        self.project_root = Path(project_root)
        self.common = dict(load_generation_common(self.project_root))
        self.treatment = load_treatment_config(self.project_root)
        self._assert_shared_settings()

    def _assert_shared_settings(self) -> None:
        role = self.client.config.role_settings("generation")
        for key in ("model", "reasoning_effort", "temperature", "max_tokens", "n_questions", "max_words_per_question"):
            if is_unset(self.common.get(key)):
                raise ConfigError(f"configs/generation_common.yaml {key} is TBD or missing.")
        if str(self.common["model"]) != str(role.model):
            raise ConfigError("generation_common.model does not match models.yaml generation.model.")
        if float(self.common["temperature"]) != float(role.temperature):
            raise ConfigError("generation_common.temperature does not match models.yaml generation.temperature.")
        if str(self.common["reasoning_effort"]) != str(role.reasoning_effort):
            raise ConfigError(
                "generation_common.reasoning_effort does not match models.yaml generation.reasoning_effort."
            )
        if int(self.common["max_tokens"]) != int(role.max_tokens):
            raise ConfigError("generation_common.max_tokens does not match models.yaml generation.max_tokens.")

    def estimate(
        self,
        *,
        pair_id: str,
        variant: str,
        candidate_profile: Mapping[str, Any] | None = None,
        job_profile: Mapping[str, Any] | None = None,
        gap_matrix: Mapping[str, Any] | None = None,
        cv_text: str | None = None,
        jd_text: str | None = None,
    ) -> dict[str, Any]:
        """Count tokens for the first pool call. Does not contact a provider."""
        requested, total = pool_targets(self.project_root, variant)
        messages, prompt_hash = build_pool_messages(
            self.project_root,
            variant,
            candidate_profile=candidate_profile,
            job_profile=job_profile,
            gap_matrix=gap_matrix,
            cv_text=cv_text,
            jd_text=jd_text,
            counts=requested if self._budgeted(variant) else None,
            total=total,
            max_words=int(self.common["max_words_per_question"]),
        )
        model = str(self.common["model"])
        input_tokens = count_chat_tokens(model, messages)
        max_tokens = pool_max_tokens(self.common, total)
        price = self.client.config.model_price(model)
        return {
            "pair_id": pair_id,
            "variant": variant,
            "calls": 1,
            "input_tokens": input_tokens,
            "max_tokens": max_tokens,
            "estimated_usd": estimate_call_cost_usd(
                price, input_tokens=input_tokens, max_output_tokens=max_tokens
            ),
            "prompt_hash": prompt_hash,
            "requested": requested,
            "total": total,
        }

    def generate(
        self,
        *,
        pair_id: str,
        variant: str,
        repeat_id: int,
        candidate_profile: Mapping[str, Any] | None = None,
        job_profile: Mapping[str, Any] | None = None,
        gap_matrix: Mapping[str, Any] | None = None,
        cv_text: str | None = None,
        jd_text: str | None = None,
    ) -> CandidatePool:
        if variant not in POOL_VARIANTS:
            raise ConfigError(f"Unknown pool variant {variant!r}.")
        requested, total = pool_targets(self.project_root, variant)
        budgeted = self._budgeted(variant)
        accepted: list[PoolQuestion] = []
        usage = {
            "input_tokens": 0,
            "cached_tokens": 0,
            "output_tokens": 0,
            "reasoning_tokens": 0,
            "cost_usd": 0.0,
            "cache_hit": False,
        }
        prompt_hash = ""
        max_tokens = pool_max_tokens(self.common, total)
        max_regen = int(self.treatment.get("max_regen") or 2)
        if max_regen < 0 or max_regen > 2:
            raise ConfigError("treatment.max_regen must be between 0 and 2.")
        attempts_allowed = max_regen + 1
        error: str | None = None
        attempt = 0
        seed = int((self.common.get("seed_policy") or {}).get("base_seed") or 42) + int(repeat_id)

        for attempt in range(1, attempts_allowed + 1):
            remaining_counts, remaining_total = self._remaining(variant, requested, total, accepted)
            if remaining_total <= 0:
                break
            messages, prompt_hash = build_pool_messages(
                self.project_root,
                variant,
                candidate_profile=candidate_profile,
                job_profile=job_profile,
                gap_matrix=gap_matrix,
                cv_text=cv_text,
                jd_text=jd_text,
                counts=remaining_counts if budgeted else None,
                total=remaining_total,
                max_words=int(self.common["max_words_per_question"]),
                existing_questions=[asdict_question(item) for item in accepted],
            )
            max_tokens = pool_max_tokens(self.common, remaining_total)
            schema = self._schema(variant, remaining_total)
            try:
                result = self.client.complete(
                    "generation",
                    messages,
                    response_schema=schema,
                    pair_id=pair_id,
                    seed=seed,
                    max_tokens=max_tokens,
                    temperature=float(self.common["temperature"]),
                    repeat_id=int(repeat_id),
                    max_attempts=1,
                    arm=variant,
                )
            except StructuredOutputError as exc:
                error = f"{type(exc).__name__}: {exc}"
                failed = getattr(exc, "response", None)
                if failed is not None:
                    usage["input_tokens"] += int(failed.input_tokens)
                    usage["cached_tokens"] += int(failed.cached_tokens)
                    usage["output_tokens"] += int(failed.output_tokens)
                    usage["reasoning_tokens"] += int(getattr(failed, "reasoning_tokens", 0) or 0)
                continue

            usage["input_tokens"] += int(result.input_tokens)
            usage["cached_tokens"] += int(result.cached_tokens)
            usage["output_tokens"] += int(result.output_tokens)
            usage["reasoning_tokens"] += int(getattr(result, "reasoning_tokens", 0) or 0)
            usage["cost_usd"] += float(result.cost_usd)
            usage["cache_hit"] = bool(result.cache_hit)
            if result.dry_run:
                return CandidatePool(
                    pair_id=pair_id,
                    variant=variant,
                    repeat_id=int(repeat_id),
                    questions=[],
                    requested=requested,
                    counts={dimension: 0 for dimension in DIMENSIONS},
                    shortfalls=dict(requested) if budgeted else {"total": total},
                    prompt_hash=prompt_hash,
                    max_tokens=max_tokens,
                    status="dry_run",
                    attempts=attempt,
                    usage=usage,
                )
            if str(result.finish_reason or "") == "length":
                error = "finish_reason=length"
                continue
            try:
                fresh = self._parse(result, variant, remaining_total)
            except ConfigError as exc:
                error = str(exc)
                continue
            accepted.extend(self._accept_new(variant, requested, accepted, fresh))
            error = None
            if self._complete(variant, requested, total, accepted):
                break

        counts = dimension_counts(accepted)
        shortfalls = self._shortfalls(variant, requested, total, accepted)
        status = "ok" if not any(shortfalls.values()) else "shortfall"
        if status == "shortfall":
            self._log_shortfall(pair_id, variant, repeat_id, shortfalls, attempt, error)
        return CandidatePool(
            pair_id=pair_id,
            variant=variant,
            repeat_id=int(repeat_id),
            questions=accepted,
            requested=requested,
            counts=counts,
            shortfalls=shortfalls,
            prompt_hash=prompt_hash,
            max_tokens=max_tokens,
            status=status,
            error=error,
            attempts=attempt,
            usage=usage,
        )

    def _budgeted(self, variant: str) -> bool:
        spec = ((self.treatment.get("pool_variants") or {}).get(variant) or {})
        return bool(spec.get("budget"))

    def _schema(self, variant: str, n_requested: int) -> dict[str, Any]:
        if variant == "instructed":
            schema = json.loads(json.dumps(INSTRUCTED_SCHEMA))
            schema["properties"]["questions"]["minItems"] = n_requested
            schema["properties"]["questions"]["maxItems"] = n_requested
            return schema
        return json.loads(json.dumps(POOL_SCHEMA))

    def _parse(self, result: Any, variant: str, n_requested: int) -> list[PoolQuestion]:
        try:
            payload = result.parsed if result.parsed is not None else json.loads(result.text)
            jsonschema.validate(payload, self._schema(variant, n_requested))
        except (json.JSONDecodeError, jsonschema.ValidationError, TypeError) as exc:
            raise ConfigError(f"Invalid pool JSON: {exc}") from exc
        limit = int(self.common["max_words_per_question"])
        questions: list[PoolQuestion] = []
        for index, item in enumerate(payload["questions"], start=1):
            if variant == "instructed":
                text = str(item)
                dimension = None
            else:
                text = str(item["text"])
                dimension = str(item["dimension"])
            if not text.strip():
                raise ConfigError(f"Question {index} is empty.")
            if word_count(text) > limit:
                raise ConfigError(f"Question {index} has {word_count(text)} words; limit is {limit}.")
            questions.append(PoolQuestion(text=text.strip(), dimension=dimension))
        if variant == "instructed" and len(questions) != n_requested:
            raise ConfigError(f"Expected {n_requested} instructed questions, found {len(questions)}.")
        return questions

    def _accept_new(
        self,
        variant: str,
        requested: Mapping[str, int],
        accepted: Sequence[PoolQuestion],
        fresh: Sequence[PoolQuestion],
    ) -> list[PoolQuestion]:
        if variant == "instructed":
            return list(fresh)
        if not self._budgeted(variant):
            return list(fresh)
        counts = dimension_counts(accepted)
        kept: list[PoolQuestion] = []
        for item in fresh:
            dimension = str(item.dimension)
            if counts.get(dimension, 0) >= int(requested.get(dimension) or 0):
                continue
            kept.append(item)
            counts[dimension] = counts.get(dimension, 0) + 1
        return kept

    def _remaining(
        self,
        variant: str,
        requested: Mapping[str, int],
        total: int,
        accepted: Sequence[PoolQuestion],
    ) -> tuple[dict[str, int], int]:
        if variant == "instructed" or not self._budgeted(variant):
            missing = max(0, int(total) - len(accepted))
            return {dimension: 0 for dimension in DIMENSIONS}, missing
        counts = dimension_counts(accepted)
        remaining = {
            dimension: max(0, int(requested[dimension]) - int(counts.get(dimension) or 0))
            for dimension in DIMENSIONS
        }
        return remaining, sum(remaining.values())

    def _complete(
        self,
        variant: str,
        requested: Mapping[str, int],
        total: int,
        accepted: Sequence[PoolQuestion],
    ) -> bool:
        _, missing = self._remaining(variant, requested, total, accepted)
        return missing == 0

    def _shortfalls(
        self,
        variant: str,
        requested: Mapping[str, int],
        total: int,
        accepted: Sequence[PoolQuestion],
    ) -> dict[str, int]:
        remaining, missing = self._remaining(variant, requested, total, accepted)
        if variant == "instructed" or not self._budgeted(variant):
            return {"total": missing}
        return remaining

    def _log_shortfall(
        self,
        pair_id: str,
        variant: str,
        repeat_id: int,
        shortfalls: Mapping[str, int],
        attempts: int,
        error: str | None,
    ) -> None:
        path = self.client.run.run_dir / "pool_shortfalls.jsonl"
        row = {
            "pair_id": pair_id,
            "variant": variant,
            "repeat_id": repeat_id,
            "attempts": attempts,
            "shortfalls": dict(shortfalls),
            "error": error,
        }
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def dimension_counts(questions: Sequence[PoolQuestion]) -> dict[str, int]:
    counts = {dimension: 0 for dimension in DIMENSIONS}
    for item in questions:
        if item.dimension in counts:
            counts[str(item.dimension)] += 1
    return counts


def asdict_question(item: PoolQuestion) -> dict[str, Any]:
    return {"text": item.text, "dimension": item.dimension}

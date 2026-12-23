"""Baseline question generation.

Serves: RO3 | Phase 1.

``baseline_naive`` and ``baseline_instructed`` both send only the processed
cleaned CV and JD. Neither arm sees extracted fields, gap labels, a competency
budget, a redundancy filter, or MMR.
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import jsonschema

from qgen.config import ConfigError, is_unset, load_yaml
from qgen.llm.client import LLMClient, StructuredOutputError
from qgen.prompts.baseline import (
    INSTRUCTED_SCHEMA,
    build_baseline_messages,
    load_arm_prompt,
    load_generation_common,
    word_count,
)

BASELINE_ARMS = ("baseline_naive", "baseline_instructed")


@dataclass
class QuestionSet:
    """One baseline question set for one pair, arm, and repeat."""

    pair_id: str
    arm: str
    repeat_id: int
    questions: list[str]
    raw_response: str
    usage: dict[str, Any]
    finish_reason: str | None
    prompt_hash: str
    config_hash: str
    status: str = "ok"
    error: str | None = None
    attempts: int = 0
    seed: int | None = None
    failures: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def config_hash(project_root: Path, baseline_config: Path) -> str:
    """Hash the baseline config and the shared generation config it references."""
    baseline_raw = load_yaml(baseline_config)
    common_rel = baseline_raw.get("generation_common")
    if is_unset(common_rel):
        raise ConfigError("configs/baseline_v1.yaml must reference generation_common.")
    common_path = project_root / str(common_rel)
    blob = json.dumps(
        {
            "baseline_v1": _file_sha256(baseline_config),
            "generation_common": _file_sha256(common_path),
        },
        sort_keys=True,
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class BaselineGenerator:
    """Generate baseline question sets through the shared LLM client."""

    def __init__(
        self,
        client: LLMClient,
        *,
        project_root: Path,
        baseline_config: Path | None = None,
        pilot_settings: Mapping[str, Any] | None = None,
    ) -> None:
        self.client = client
        self.project_root = Path(project_root)
        self.baseline_config_path = Path(baseline_config or self.project_root / "configs" / "baseline_v1.yaml")
        self.baseline = load_yaml(self.baseline_config_path)
        common_rel = self.baseline.get("generation_common")
        if is_unset(common_rel):
            raise ConfigError("configs/baseline_v1.yaml must reference generation_common.")
        self.common_path = self.project_root / str(common_rel)
        self.common = dict(load_generation_common(self.project_root))
        if self.common_path.resolve() != (self.project_root / "configs" / "generation_common.yaml").resolve():
            self.common = dict(load_yaml(self.common_path))
        self.pilot_settings = dict(pilot_settings or {})
        if self.pilot_settings:
            # Pilot-only overrides. The frozen generation_common.yaml is not rewritten.
            self.common = dict(self.common)
            policy = dict(self.common.get("seed_policy") or {})
            for key in ("reasoning_effort", "max_tokens"):
                if key in self.pilot_settings and not is_unset(self.pilot_settings[key]):
                    self.common[key] = self.pilot_settings[key]
            if "base_seed" in self.pilot_settings and not is_unset(self.pilot_settings["base_seed"]):
                policy["base_seed"] = int(self.pilot_settings["base_seed"])
                self.common["seed_policy"] = policy
            self._apply_pilot_to_client()
        self.config_hash = config_hash(self.project_root, self.baseline_config_path)
        self.prompts: dict[str, tuple[str, str]] = {}
        for arm in BASELINE_ARMS:
            self.prompts[arm] = load_arm_prompt(self.project_root, arm)
            referenced = ((self.baseline.get("arms") or {}).get(arm) or {}).get("prompt")
            recorded = ((self.common.get("arms") or {}).get(arm) or {}).get("prompt")
            if str(referenced) != str(recorded):
                raise ConfigError(f"Prompt path for {arm} differs between baseline configs.")

    def _apply_pilot_to_client(self) -> None:
        """Send the pilot generation settings without editing configs/models.yaml."""
        config = self.client.config
        models = copy.deepcopy(config.models_raw)
        generation = dict(models.get("generation") or {})
        if not is_unset(self.common.get("reasoning_effort")):
            generation["reasoning_effort"] = self.common["reasoning_effort"]
        if not is_unset(self.common.get("max_tokens")):
            generation["max_tokens"] = int(self.common["max_tokens"])
        models["generation"] = generation
        config.models_raw = models

    def generate(self, pair: Mapping[str, Any], arm: str, repeat_id: int) -> QuestionSet:
        """Generate one question set. Final failures are logged and returned."""
        if arm not in BASELINE_ARMS:
            raise ConfigError(f"Unknown baseline arm {arm!r}. Expected one of {list(BASELINE_ARMS)}.")
        repeat_id = int(repeat_id)
        pair_id = str(pair.get("pair_id") or "")
        if not pair_id:
            raise ConfigError("Pair is missing pair_id.")

        settings = self._resolved_settings(repeat_id)
        cv_text, jd_text = self._documents(pair)
        template, prompt_file_hash = self.prompts[arm]
        messages = build_baseline_messages(
            template,
            cv_text=cv_text,
            jd_text=jd_text,
            n_questions=settings["n_questions"],
        )
        schema = self._schema(settings["n_questions"])
        max_retries = int(self.common.get("max_retries", 2))
        if max_retries < 0 or max_retries > 2:
            raise ConfigError("generation_common.max_retries must be between 0 and 2.")
        attempts_allowed = max_retries + 1

        usage = {
            "input_tokens": 0,
            "cached_tokens": 0,
            "output_tokens": 0,
            "reasoning_tokens": 0,
            "cost_usd": 0.0,
            "cache_hit": False,
        }
        failures: list[str] = []
        raw_response = ""
        finish_reason: str | None = None
        questions: list[str] = []
        status = "failed"
        error: str | None = None
        attempt = 0

        for attempt in range(1, attempts_allowed + 1):
            try:
                result = self.client.complete(
                    "generation",
                    messages,
                    response_schema=schema,
                    pair_id=pair_id,
                    seed=settings["seed"],
                    max_tokens=settings["max_tokens"],
                    temperature=settings["temperature"],
                    repeat_id=repeat_id,
                    max_attempts=1,
                    arm=arm,
                    accept=lambda parsed: self._accept_payload(parsed, settings),
                )
            except StructuredOutputError as exc:
                error = f"{type(exc).__name__}: {exc}"
                failures.append(error)
                failed = getattr(exc, "response", None)
                if failed is not None:
                    raw_response = failed.text
                    finish_reason = failed.finish_reason
                    usage["input_tokens"] += int(failed.input_tokens)
                    usage["cached_tokens"] += int(failed.cached_tokens)
                    usage["output_tokens"] += int(failed.output_tokens)
                    usage["reasoning_tokens"] += int(getattr(failed, "reasoning_tokens", 0) or 0)
                continue
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                failures.append(error)
                self._log_failure(pair_id, arm, repeat_id, attempt, error, prompt_file_hash)
                raise

            usage["input_tokens"] += int(result.input_tokens)
            usage["cached_tokens"] += int(result.cached_tokens)
            usage["output_tokens"] += int(result.output_tokens)
            usage["reasoning_tokens"] += int(getattr(result, "reasoning_tokens", 0) or 0)
            usage["cost_usd"] += float(result.cost_usd)
            usage["cache_hit"] = bool(result.cache_hit)
            raw_response = result.text
            finish_reason = result.finish_reason

            if result.dry_run:
                status = "dry_run"
                error = None
                questions = []
                break

            try:
                questions = self._validate(result, settings)
            except ConfigError as exc:
                error = str(exc)
                failures.append(error)
                continue
            status = "ok"
            error = None
            break

        if status == "failed":
            questions = []
            self._log_failure(pair_id, arm, repeat_id, attempt, error or "unknown failure", prompt_file_hash)

        return QuestionSet(
            pair_id=pair_id,
            arm=arm,
            repeat_id=repeat_id,
            questions=questions,
            raw_response=raw_response,
            usage=usage,
            finish_reason=finish_reason,
            prompt_hash=prompt_file_hash,
            config_hash=self.config_hash,
            status=status,
            error=error,
            attempts=attempt,
            seed=settings["seed"],
            failures=failures,
        )

    def _resolved_settings(self, repeat_id: int) -> dict[str, Any]:
        common = self.common
        for key in ("model", "reasoning_effort", "temperature", "max_tokens", "n_questions", "max_words_per_question"):
            if is_unset(common.get(key)):
                raise ConfigError(f"configs/generation_common.yaml {key} is TBD or missing.")
        policy = common.get("seed_policy") or {}
        if str(policy.get("rule") or "") != "base_seed_plus_repeat_id":
            raise ConfigError("seed_policy.rule must be base_seed_plus_repeat_id.")
        if is_unset(policy.get("base_seed")):
            raise ConfigError("seed_policy.base_seed is TBD or missing.")
        seed = int(policy["base_seed"]) + int(repeat_id)

        role = self.client.config.role_settings("generation")
        if str(common["model"]) != str(role.model):
            raise ConfigError("generation_common.model does not match models.yaml generation.model.")
        if float(common["temperature"]) != float(role.temperature):
            raise ConfigError("generation_common.temperature does not match models.yaml generation.temperature.")
        if str(common["reasoning_effort"]) != str(role.reasoning_effort):
            raise ConfigError(
                "generation_common.reasoning_effort does not match models.yaml generation.reasoning_effort."
            )
        if int(common["max_tokens"]) != int(role.max_tokens):
            raise ConfigError("generation_common.max_tokens does not match models.yaml generation.max_tokens.")
        return {
            "model": str(common["model"]),
            "temperature": float(common["temperature"]),
            "max_tokens": int(common["max_tokens"]),
            "n_questions": int(common["n_questions"]),
            "max_words_per_question": int(common["max_words_per_question"]),
            "seed": seed,
        }

    def _documents(self, pair: Mapping[str, Any]) -> tuple[str, str]:
        columns = self.baseline.get("input_columns") or {}
        cv_col = str(columns.get("cv") or "")
        jd_col = str(columns.get("jd") or "")
        if cv_col != "cv_text_llm" or jd_col != "jd_text_llm":
            raise ConfigError("Baseline inputs must be cv_text_llm and jd_text_llm.")
        missing = [name for name in (cv_col, jd_col) if name not in pair or pair.get(name) is None]
        if missing:
            raise ConfigError(f"Pair is missing processed cleaned text columns: {missing}.")
        return str(pair[cv_col]), str(pair[jd_col])

    def _schema(self, n_questions: int) -> dict[str, Any]:
        schema = json.loads(json.dumps(INSTRUCTED_SCHEMA))
        schema["properties"]["questions"]["minItems"] = n_questions
        schema["properties"]["questions"]["maxItems"] = n_questions
        return schema

    def _accept_payload(self, payload: Any, settings: Mapping[str, Any]) -> None:
        """Reject schema-valid replies that break the baseline question contract."""
        if not isinstance(payload, Mapping):
            raise ConfigError("Invalid baseline JSON: expected an object.")
        questions = payload.get("questions")
        if not isinstance(questions, list):
            raise ConfigError("Invalid baseline JSON: questions must be a list.")
        limit = int(settings["max_words_per_question"])
        for index, question in enumerate(questions, start=1):
            if not isinstance(question, str) or not question.strip():
                raise ConfigError(f"Question {index} is empty.")
            if word_count(question) > limit:
                raise ConfigError(
                    f"Question {index} has {word_count(question)} words; limit is {limit}."
                )

    def _validate(self, result: Any, settings: Mapping[str, Any]) -> list[str]:
        if str(result.finish_reason or "") == "length":
            raise ConfigError("finish_reason=length: the output cap was reached.")
        try:
            payload = result.parsed if result.parsed is not None else json.loads(result.text)
            jsonschema.validate(payload, self._schema(int(settings["n_questions"])))
        except (json.JSONDecodeError, jsonschema.ValidationError, TypeError) as exc:
            raise ConfigError(f"Invalid baseline JSON: {exc}") from exc
        questions = [str(item) for item in payload["questions"]]
        if len(questions) != int(settings["n_questions"]):
            raise ConfigError(f"Expected {settings['n_questions']} questions, found {len(questions)}.")
        limit = int(settings["max_words_per_question"])
        for index, question in enumerate(questions, start=1):
            if not question.strip():
                raise ConfigError(f"Question {index} is empty.")
            if word_count(question) > limit:
                raise ConfigError(
                    f"Question {index} has {word_count(question)} words; limit is {limit}."
                )
        return questions

    def _log_failure(
        self,
        pair_id: str,
        arm: str,
        repeat_id: int,
        attempts: int,
        error: str,
        prompt_hash: str,
    ) -> None:
        path = self.client.run.run_dir / "baseline_failures.jsonl"
        row = {
            "pair_id": pair_id,
            "arm": arm,
            "repeat_id": repeat_id,
            "attempts": attempts,
            "error": error,
            "prompt_hash": prompt_hash,
            "config_hash": self.config_hash,
        }
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

"""Load YAML experiment configs and refuse TBD placeholders.

Serves: RO3 | Phase 0.1.

A *config* is a YAML file of named settings. This module is the only reader of
``configs/*.yaml`` so later code cannot silently invent model names or prices.
A value is treated as unset when it is ``TBD``, empty, or missing. Callers that
need a real number or name must use :func:`require_set`, which raises a clear
error instead of guessing.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

# Roles that map onto entries in configs/models.yaml. Rule 08 also names `gap`;
# that role uses the extraction settings because both are OpenAI profile/gap steps.
ROLE_ALIASES: dict[str, str] = {
    "generation": "generation",
    "extraction": "extraction",
    "gap": "extraction",
    "judge": "judge",
    "classifier": "classifier",
}

VALID_ROLES = frozenset(ROLE_ALIASES)


class ConfigError(ValueError):
    """Raised when a required config value is missing, TBD, or malformed."""


def find_project_root(start: Path | None = None) -> Path:
    """Walk parents until ``configs/models.yaml`` is found.

    Serves: RO3. Tests may pass a temporary root; production code uses the repo.
    """
    here = (start or Path.cwd()).resolve()
    for candidate in (here, *here.parents):
        if (candidate / "configs" / "models.yaml").is_file():
            return candidate
    raise ConfigError(
        "Could not find project root (no configs/models.yaml). "
        "Run commands from the interviewIQ repository."
    )


def is_unset(value: Any) -> bool:
    """Return True for TBD / missing values that must not be used as real settings."""
    if value is None:
        return True
    return isinstance(value, str) and value.strip().upper() in {"", "TBD"}


def require_set(value: Any, dotted_key: str) -> Any:
    """Return ``value`` or raise if it is TBD/missing.

    ``dotted_key`` is shown in the error so the user knows which YAML field to fill.
    """
    if is_unset(value):
        raise ConfigError(
            f"Config value '{dotted_key}' is TBD or missing. "
            "Fill it from the official provider docs (models/pricing) or from the "
            "agreed budget before any LLM call or cost estimate."
        )
    return value


def load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML mapping. Empty files become {}."""
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    with path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"Config file {path} must contain a YAML mapping.")
    return data


def _as_float(value: Any, dotted_key: str) -> float:
    value = require_set(value, dotted_key)
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"Config value '{dotted_key}' must be a number, got {value!r}.") from exc


def _as_int(value: Any, dotted_key: str) -> int:
    number = _as_float(value, dotted_key)
    if int(number) != number:
        raise ConfigError(f"Config value '{dotted_key}' must be an integer, got {value!r}.")
    return int(number)


@dataclass(frozen=True)
class RoleSettings:
    """Resolved provider/model settings for one LLM role.

    ``top_p`` is optional. ``reasoning_effort`` is pinned in models.yaml so the
    same decoding policy is used for every call of that role.
    """

    role: str
    provider: str
    model: str
    temperature: float
    max_tokens: int
    seed: int | None
    top_p: float | None
    reasoning_effort: str | None


@dataclass(frozen=True)
class ProviderSettings:
    """How to reach one API provider. ``base_url`` may be None for the OpenAI default.

    ``structured_output`` is ``json_schema`` (OpenAI) or ``json_object`` (GLM).
    ``thinking`` is ``enabled`` for GLM-5.3-Flash, which cannot turn thinking off.
    """

    name: str
    base_url: str | None
    api_key_env: str
    structured_output: str
    thinking: str | None


@dataclass(frozen=True)
class ModelPrice:
    """USD prices per one million tokens, taken only from configs/pricing.yaml."""

    model: str
    input_per_1m: float
    cached_input_per_1m: float
    output_per_1m: float
    currency: str
    source_url: str
    retrieved_on: str


@dataclass(frozen=True)
class BudgetSettings:
    """Spend caps. The wrapper aborts *before* a call that would exceed a cap."""

    currency: str
    per_run_cap: float
    phase_caps: dict[str, float]
    retry_cap: int


@dataclass
class AppConfig:
    """In-memory view of the YAML files the LLM wrapper needs."""

    root: Path
    models_raw: dict[str, Any]
    pricing_raw: dict[str, Any]
    budget_raw: dict[str, Any]

    @property
    def models_path(self) -> Path:
        return self.root / "configs" / "models.yaml"

    @property
    def pricing_path(self) -> Path:
        return self.root / "configs" / "pricing.yaml"

    @property
    def budget_path(self) -> Path:
        return self.root / "configs" / "budget.yaml"

    @property
    def experiments_dir(self) -> Path:
        return self.root / "experiments"

    @property
    def cache_dir(self) -> Path:
        # Shared across runs so the same (model, params, prompt) is never paid twice.
        return self.root / ".cache" / "llm"

    def resolve_role(self, role: str) -> str:
        if role not in ROLE_ALIASES:
            raise ConfigError(
                f"Unknown LLM role {role!r}. Expected one of: {sorted(VALID_ROLES)}."
            )
        return ROLE_ALIASES[role]

    def _extraction_llm_max_tokens(self) -> Any:
        """Return the Phase 2 extraction/gap cap when models.yaml leaves it TBD."""
        path = self.root / "configs" / "extraction.yaml"
        if not path.is_file():
            return None
        raw = load_yaml(path)
        value = raw.get("llm_max_tokens")
        return None if is_unset(value) else value

    def extraction_output_cap(self) -> int | None:
        """Return the extraction/gap output cap, or None while it is still TBD."""
        try:
            return int(self.role_settings("extraction").max_tokens)
        except ConfigError:
            return None

    def role_settings(self, role: str, overrides: Mapping[str, Any] | None = None) -> RoleSettings:
        """Read provider/model/temperature/max_tokens for ``role`` from models.yaml.

        Overrides may replace temperature, max_tokens, or seed for one call, but
        never the provider, model, ``top_p``, or ``reasoning_effort``. Those stay
        pinned so baseline and treatment, and every judged item, share one policy.
        """
        canonical = self.resolve_role(role)
        block = self.models_raw.get(canonical)
        if not isinstance(block, dict):
            raise ConfigError(f"configs/models.yaml is missing a '{canonical}' mapping.")
        overrides = dict(overrides or {})
        for forbidden in ("provider", "model", "top_p", "reasoning_effort"):
            if forbidden in overrides:
                raise ConfigError(
                    f"Override '{forbidden}' is not allowed; pin it in configs/models.yaml."
                )
        provider = str(require_set(block.get("provider"), f"models.{canonical}.provider"))
        model = str(require_set(block.get("model"), f"models.{canonical}.model"))
        temperature = _as_float(
            overrides.get("temperature", block.get("temperature")),
            f"models.{canonical}.temperature",
        )
        max_tokens_raw = overrides.get("max_tokens", block.get("max_tokens"))
        if canonical == "extraction" and "max_tokens" not in overrides and is_unset(max_tokens_raw):
            overlay = self._extraction_llm_max_tokens()
            if overlay is not None:
                max_tokens_raw = overlay
        max_tokens = _as_int(
            max_tokens_raw,
            f"models.{canonical}.max_tokens",
        )
        seed_raw = overrides.get("seed", block.get("seed"))
        seed = None if is_unset(seed_raw) else _as_int(seed_raw, f"models.{canonical}.seed")
        top_p_raw = block.get("top_p")
        top_p = None if is_unset(top_p_raw) else _as_float(top_p_raw, f"models.{canonical}.top_p")
        effort_raw = block.get("reasoning_effort")
        reasoning_effort = None if is_unset(effort_raw) else str(effort_raw).strip()
        return RoleSettings(
            role=role,
            provider=provider,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            seed=seed,
            top_p=top_p,
            reasoning_effort=reasoning_effort,
        )

    def provider_settings(self, provider: str) -> ProviderSettings:
        providers = self.models_raw.get("providers")
        if not isinstance(providers, dict) or provider not in providers:
            raise ConfigError(f"configs/models.yaml is missing providers.{provider}.")
        block = providers[provider]
        if not isinstance(block, dict):
            raise ConfigError(f"providers.{provider} must be a mapping.")
        api_key_env = str(require_set(block.get("api_key_env"), f"providers.{provider}.api_key_env"))
        base_url_raw = block.get("base_url")
        # OpenAI may use the SDK default endpoint (null). Other providers must pin a URL.
        if provider != "openai":
            base_url = str(require_set(base_url_raw, f"providers.{provider}.base_url"))
        elif is_unset(base_url_raw):
            base_url = None
        else:
            base_url = str(base_url_raw)
        structured_raw = block.get("structured_output")
        if is_unset(structured_raw):
            structured_output = "json_schema" if provider == "openai" else "json_object"
        else:
            structured_output = str(structured_raw).strip()
        if structured_output not in {"json_schema", "json_object"}:
            raise ConfigError(
                f"providers.{provider}.structured_output must be json_schema or json_object, "
                f"got {structured_output!r}."
            )
        thinking_raw = block.get("thinking")
        thinking = None if is_unset(thinking_raw) else str(thinking_raw).strip()
        return ProviderSettings(
            name=provider,
            base_url=base_url,
            api_key_env=api_key_env,
            structured_output=structured_output,
            thinking=thinking,
        )

    def model_price(self, model: str) -> ModelPrice:
        block = self.pricing_raw.get(model)
        if not isinstance(block, dict):
            raise ConfigError(
                f"configs/pricing.yaml has no entry for model {model!r}. "
                "Add prices from the official pricing page; do not guess."
            )
        prefix = f"pricing.{model}"
        return ModelPrice(
            model=model,
            input_per_1m=_as_float(block.get("input_per_1m"), f"{prefix}.input_per_1m"),
            cached_input_per_1m=_as_float(
                block.get("cached_input_per_1m"), f"{prefix}.cached_input_per_1m"
            ),
            output_per_1m=_as_float(block.get("output_per_1m"), f"{prefix}.output_per_1m"),
            currency=str(require_set(block.get("currency"), f"{prefix}.currency")),
            source_url=str(require_set(block.get("source_url"), f"{prefix}.source_url")),
            retrieved_on=str(require_set(block.get("retrieved_on"), f"{prefix}.retrieved_on")),
        )

    def budget(self) -> BudgetSettings:
        raw = self.budget_raw
        phase_caps_raw = raw.get("phase_caps")
        if not isinstance(phase_caps_raw, dict):
            raise ConfigError("configs/budget.yaml is missing phase_caps.")
        phase_caps = {
            str(phase): _as_float(cap, f"budget.phase_caps.{phase}")
            for phase, cap in phase_caps_raw.items()
        }
        return BudgetSettings(
            currency=str(require_set(raw.get("currency"), "budget.currency")),
            per_run_cap=_as_float(raw.get("per_run_cap"), "budget.per_run_cap"),
            phase_caps=phase_caps,
            retry_cap=_as_int(raw.get("retry_cap"), "budget.retry_cap"),
        )


def load_config(root: Path | None = None) -> AppConfig:
    """Load models, pricing, and budget YAML from the project root.

    Also loads ``.env`` so API keys stay out of source files.
    """
    project_root = find_project_root(root) if root is None else Path(root).resolve()
    load_dotenv(project_root / ".env")
    return AppConfig(
        root=project_root,
        models_raw=load_yaml(project_root / "configs" / "models.yaml"),
        pricing_raw=load_yaml(project_root / "configs" / "pricing.yaml"),
        budget_raw=load_yaml(project_root / "configs" / "budget.yaml"),
    )

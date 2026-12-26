"""Build treatment and ablation pool prompts.

Serves: RO1, RO2 | Phase 2.4.

The treatment prompt uses compact profile fields and gap-matrix evidence
snippets. It does not receive the full CV or JD text. The instructed pool
variant is the exception: it reuses the frozen instructed baseline prompt and
asks for M questions from the cleaned documents.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from qgen.config import ConfigError, load_yaml
from qgen.prompts.baseline import build_baseline_messages, load_arm_prompt

DIMENSIONS = (
    "technical",
    "behavioural",
    "situational",
    "cultural_motivational",
    "role_specific",
)
POOL_VARIANTS = ("full", "nogap", "nobudget", "instructed")
TREATMENT_PLACEHOLDERS = (
    "{max_words}",
    "{request_block}",
    "{candidate_profile}",
    "{job_profile}",
    "{existing_questions}",
)


def prompt_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_treatment_config(project_root: Path) -> dict[str, Any]:
    path = Path(project_root) / "configs" / "treatment.yaml"
    raw = load_yaml(path)
    if not isinstance(raw, dict):
        raise ConfigError("configs/treatment.yaml must be a mapping.")
    return raw


def load_prompt_file(project_root: Path, relative: str) -> tuple[str, str]:
    path = Path(project_root) / relative
    text = path.read_text(encoding="utf-8")
    return text, prompt_sha256(text)


def compact_candidate_profile(profile: Mapping[str, Any]) -> dict[str, Any]:
    """Keep the fields a question writer needs, without the raw CV."""
    skills = []
    for item in profile.get("skills") or []:
        if isinstance(item, Mapping):
            skills.append(
                {
                    "name": item.get("name"),
                    "category": item.get("category"),
                    "level": item.get("level"),
                    "years": item.get("years"),
                }
            )
        else:
            skills.append(str(item))
    experience = []
    for item in profile.get("experience") or []:
        if not isinstance(item, Mapping):
            continue
        experience.append(
            {
                "title": item.get("title"),
                "organisation": item.get("organisation"),
                "years": item.get("years"),
                "responsibilities": list(item.get("responsibilities") or [])[:4],
            }
        )
    return {
        "skills": skills,
        "experience": experience,
        "education": list(profile.get("education") or []),
        "responsibilities": list(profile.get("responsibilities") or [])[:8],
        "domain": profile.get("domain"),
        "seniority": profile.get("seniority"),
        "soft_skills": list(profile.get("soft_skills") or []),
    }


def compact_job_profile(profile: Mapping[str, Any]) -> dict[str, Any]:
    """Keep JD role fields and requirement text, without the raw JD."""
    requirements = []
    for item in profile.get("requirements") or []:
        if not isinstance(item, Mapping):
            continue
        requirements.append(
            {
                "requirement_id": item.get("requirement_id"),
                "text": item.get("text"),
                "type": item.get("type"),
                "priority": item.get("priority"),
                "min_years": item.get("min_years"),
                "level": item.get("level"),
            }
        )
    return {
        "role": profile.get("role"),
        "domain": profile.get("domain"),
        "seniority": profile.get("seniority"),
        "requirements": requirements,
    }


def compact_gap_matrix(matrix: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for item in matrix.get("rows") or []:
        if not isinstance(item, Mapping):
            continue
        rows.append(
            {
                "requirement_id": item.get("requirement_id"),
                "requirement_text": item.get("requirement_text"),
                "label": item.get("label"),
                "evidence": item.get("evidence"),
            }
        )
    return rows


def request_block(
    *,
    counts: Mapping[str, int] | None,
    total: int,
    budgeted: bool,
) -> str:
    if budgeted:
        if not counts:
            raise ConfigError("A budgeted pool request needs per-dimension counts.")
        lines = [f"Write exactly {int(total)} questions with these dimension counts:"]
        for dimension in DIMENSIONS:
            lines.append(f"- {dimension}: {int(counts.get(dimension) or 0)}")
        return "\n".join(lines)
    return (
        f"Write exactly {int(total)} questions. "
        "Label each question with one competency dimension. "
        "There is no required count per dimension."
    )


def _fill(template: str, values: Mapping[str, str]) -> str:
    rendered = template
    for key, value in values.items():
        rendered = rendered.replace(key, value)
    missing = [key for key in TREATMENT_PLACEHOLDERS if key in rendered]
    if missing:
        raise ConfigError(f"Treatment prompt still contains placeholders: {missing}.")
    return rendered


def build_treatment_messages(
    template: str,
    *,
    candidate_profile: Mapping[str, Any],
    job_profile: Mapping[str, Any],
    gap_matrix: Mapping[str, Any] | None,
    counts: Mapping[str, int] | None,
    total: int,
    budgeted: bool,
    max_words: int,
    existing_questions: Sequence[Mapping[str, Any]] | None = None,
    include_gap: bool = True,
) -> list[dict[str, str]]:
    """Render a treatment or nogap prompt from structured fields only."""
    if include_gap and "{gap_matrix}" not in template:
        raise ConfigError("Gap-aware prompt is missing {gap_matrix}.")
    if include_gap and gap_matrix is None:
        raise ConfigError("Gap-aware pool generation requires a gap matrix.")
    values = {
        "{max_words}": str(int(max_words)),
        "{request_block}": request_block(counts=counts, total=total, budgeted=budgeted),
        "{candidate_profile}": json.dumps(compact_candidate_profile(candidate_profile), ensure_ascii=False),
        "{job_profile}": json.dumps(compact_job_profile(job_profile), ensure_ascii=False),
        "{existing_questions}": json.dumps(list(existing_questions or []), ensure_ascii=False),
    }
    if include_gap:
        values["{gap_matrix}"] = json.dumps(compact_gap_matrix(gap_matrix or {}), ensure_ascii=False)
    body = _fill(template, values)
    return [
        {"role": "system", "content": "Return only valid JSON that matches the requested schema."},
        {"role": "user", "content": body},
    ]


def build_pool_messages(
    project_root: Path,
    variant: str,
    *,
    candidate_profile: Mapping[str, Any] | None,
    job_profile: Mapping[str, Any] | None,
    gap_matrix: Mapping[str, Any] | None,
    cv_text: str | None,
    jd_text: str | None,
    counts: Mapping[str, int] | None,
    total: int,
    max_words: int,
    existing_questions: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[list[dict[str, str]], str]:
    """Build messages for one pool variant and return the prompt-file hash."""
    if variant not in POOL_VARIANTS:
        raise ConfigError(f"Unknown pool variant {variant!r}.")
    treatment = load_treatment_config(project_root)
    spec = ((treatment.get("pool_variants") or {}).get(variant) or {})
    prompt_rel = spec.get("prompt")
    if not prompt_rel:
        raise ConfigError(f"Pool variant {variant!r} has no prompt path.")
    if variant == "instructed":
        if not cv_text or not jd_text:
            raise ConfigError("The instructed pool variant needs cleaned CV and JD text.")
        body, digest = load_arm_prompt(project_root, "baseline_instructed")
        messages = build_baseline_messages(
            body,
            cv_text=cv_text,
            jd_text=jd_text,
            n_questions=total,
        )
        return messages, digest
    if candidate_profile is None or job_profile is None:
        raise ConfigError(f"Pool variant {variant!r} needs compact CV and JD profiles.")
    template, digest = load_prompt_file(project_root, str(prompt_rel))
    messages = build_treatment_messages(
        template,
        candidate_profile=candidate_profile,
        job_profile=job_profile,
        gap_matrix=gap_matrix,
        counts=counts,
        total=total,
        budgeted=bool(spec.get("budget")),
        max_words=max_words,
        existing_questions=existing_questions,
        include_gap=bool(spec.get("gap_aware")),
    )
    rendered = messages[1]["content"]
    if cv_text and cv_text in rendered:
        raise ConfigError("Treatment prompt must not include the full CV text.")
    if jd_text and jd_text in rendered:
        raise ConfigError("Treatment prompt must not include the full JD text.")
    return messages, digest

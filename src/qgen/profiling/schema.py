"""Pydantic models and JSON schemas for CV and JD profiles.

Serves: RO1 | Phase 2.1.

A *profile* is a structured summary of one document. Later gap analysis reads
these fields instead of the raw CV or JD. Invalid LLM JSON is rejected; it is
never silently repaired into a guessed profile.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

SENIORITY = ("intern", "junior", "mid", "senior", "lead", "unknown")
REQUIREMENT_TYPES = ("SKILL", "KNOWLEDGE", "RESPONSIBILITY", "OTHER")
PRIORITIES = ("must", "nice")
SKILL_CATEGORIES = ("skill", "knowledge", "soft", "other")


class ProfileSchemaError(ValueError):
    """Raised when a profile payload fails schema validation."""


class SkillItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    category: Literal["skill", "knowledge", "soft", "other"]
    level: str | None = None
    years: float | None = None


class ExperienceItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1)
    organisation: str | None = None
    start: str | None = None
    end: str | None = None
    years: float | None = None
    responsibilities: list[str] = Field(default_factory=list)


class EducationItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    degree: str | None = None
    field: str | None = None
    institution: str | None = None


class CandidateProfile(BaseModel):
    """Structured CV profile used by later gap analysis."""

    model_config = ConfigDict(extra="forbid")

    cv_id: str
    doc_hash: str
    prompt_hash: str
    skills: list[SkillItem]
    experience: list[ExperienceItem]
    education: list[EducationItem]
    responsibilities: list[str]
    domain: str
    seniority: Literal["intern", "junior", "mid", "senior", "lead", "unknown"]
    soft_skills: list[str]


class JobRequirement(BaseModel):
    """One JD requirement after extractor proposal and LLM structuring."""

    model_config = ConfigDict(extra="forbid")

    requirement_id: str
    text: str = Field(min_length=1)
    type: Literal["SKILL", "KNOWLEDGE", "RESPONSIBILITY", "OTHER"]
    priority: Literal["must", "nice"]
    min_years: float | None = None
    level: str | None = None
    llm_added: bool
    jd_start: int | None = None
    jd_end: int | None = None


class JobProfile(BaseModel):
    """Structured JD profile used by later gap analysis."""

    model_config = ConfigDict(extra="forbid")

    jd_id: str
    doc_hash: str
    prompt_hash: str
    extractor: str
    role: str
    domain: str
    seniority: Literal["intern", "junior", "mid", "senior", "lead", "unknown"]
    requirements: list[JobRequirement]


def _nullable(schema: dict[str, Any]) -> dict[str, Any]:
    return {"anyOf": [schema, {"type": "null"}]}


CV_LLM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "skills",
        "experience",
        "education",
        "responsibilities",
        "domain",
        "seniority",
        "soft_skills",
    ],
    "properties": {
        "skills": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["name", "category", "level", "years"],
                "properties": {
                    "name": {"type": "string", "minLength": 1},
                    "category": {"type": "string", "enum": list(SKILL_CATEGORIES)},
                    "level": _nullable({"type": "string"}),
                    "years": _nullable({"type": "number"}),
                },
            },
        },
        "experience": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["title", "organisation", "start", "end", "years", "responsibilities"],
                "properties": {
                    "title": {"type": "string", "minLength": 1},
                    "organisation": _nullable({"type": "string"}),
                    "start": _nullable({"type": "string"}),
                    "end": _nullable({"type": "string"}),
                    "years": _nullable({"type": "number"}),
                    "responsibilities": {"type": "array", "items": {"type": "string"}},
                },
            },
        },
        "education": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["degree", "field", "institution"],
                "properties": {
                    "degree": _nullable({"type": "string"}),
                    "field": _nullable({"type": "string"}),
                    "institution": _nullable({"type": "string"}),
                },
            },
        },
        "responsibilities": {"type": "array", "items": {"type": "string"}},
        "domain": {"type": "string"},
        "seniority": {"type": "string", "enum": list(SENIORITY)},
        "soft_skills": {"type": "array", "items": {"type": "string"}},
    },
}

JD_LLM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["role", "domain", "seniority", "requirements"],
    "properties": {
        "role": {"type": "string"},
        "domain": {"type": "string"},
        "seniority": {"type": "string", "enum": list(SENIORITY)},
        "requirements": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["candidate_id", "text", "type", "priority", "min_years", "level"],
                "properties": {
                    "candidate_id": _nullable({"type": "string"}),
                    "text": {"type": "string", "minLength": 1},
                    "type": {"type": "string", "enum": list(REQUIREMENT_TYPES)},
                    "priority": {"type": "string", "enum": list(PRIORITIES)},
                    "min_years": _nullable({"type": "number"}),
                    "level": _nullable({"type": "string"}),
                },
            },
        },
    },
}


def parse_candidate_profile(payload: dict[str, Any]) -> CandidateProfile:
    try:
        return CandidateProfile.model_validate(payload)
    except ValidationError as exc:
        raise ProfileSchemaError(str(exc)) from exc


def parse_job_profile(payload: dict[str, Any]) -> JobProfile:
    try:
        return JobProfile.model_validate(payload)
    except ValidationError as exc:
        raise ProfileSchemaError(str(exc)) from exc

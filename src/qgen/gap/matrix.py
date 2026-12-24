"""GapMatrix schema and parquet export.

Serves: RO1 | Phase 2.2.

A *gap matrix* assigns every JD requirement exactly one label: STRENGTH,
PARTIAL, or GAP. Each row stores a 0-1 score, a CV evidence snippet, and the
method that produced the label.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

LABELS = ("STRENGTH", "PARTIAL", "GAP")
DECIDERS = ("lexical", "embedding", "llm")


class GapSchemaError(ValueError):
    """Raised when a gap matrix fails validation."""


class GapRow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pair_id: str
    requirement_id: str
    requirement_text: str
    label: Literal["STRENGTH", "PARTIAL", "GAP"]
    score: float = Field(ge=0.0, le=1.0)
    evidence: str
    method: str
    decided_by: Literal["lexical", "embedding", "llm"]


class GapMatrix(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pair_id: str
    method: str
    rows: list[GapRow]
    llm_call_share: float = Field(ge=0.0, le=1.0)
    prompt_hash: str | None = None

    @field_validator("rows")
    @classmethod
    def _unique_requirements(cls, rows: list[GapRow]) -> list[GapRow]:
        ids = [row.requirement_id for row in rows]
        if len(ids) != len(set(ids)):
            raise ValueError("GapMatrix requirement_id values must be unique.")
        return rows

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([row.model_dump() for row in self.rows])

    def write_parquet(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.to_frame().to_parquet(path, index=False)
        return path


def parse_gap_matrix(payload: dict[str, Any]) -> GapMatrix:
    try:
        return GapMatrix.model_validate(payload)
    except ValidationError as exc:
        raise GapSchemaError(str(exc)) from exc


def label_from_score(score: float, *, strength_threshold: float, partial_threshold: float) -> str:
    """Map a similarity score onto STRENGTH / PARTIAL / GAP."""
    if partial_threshold > strength_threshold:
        raise GapSchemaError("partial_threshold must be <= strength_threshold.")
    if score >= strength_threshold:
        return "STRENGTH"
    if score >= partial_threshold:
        return "PARTIAL"
    return "GAP"


LLM_GAP_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["items"],
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["requirement_id", "label", "evidence"],
                "properties": {
                    "requirement_id": {"type": "string", "minLength": 1},
                    "label": {"type": "string", "enum": list(LABELS)},
                    "evidence": {"type": "string"},
                },
            },
        }
    },
}

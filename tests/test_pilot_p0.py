"""Phase 0 pilot planning tests. No LLM calls."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from qgen.config import ConfigError

_SPEC = importlib.util.spec_from_file_location(
    "pilot_p0", Path(__file__).resolve().parents[1] / "scripts" / "pilot_p0.py"
)
assert _SPEC and _SPEC.loader
_PILOT = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_PILOT)
sample_dev_pairs = _PILOT.sample_dev_pairs


def test_pilot_refuses_more_than_ten_pairs() -> None:
    frame = pd.DataFrame(
        {
            "pair_id": [f"p{i}" for i in range(12)],
            "split": ["dev"] * 12,
            "tier": ["strong"] * 4 + ["partial"] * 4 + ["weak"] * 4,
        }
    )
    with pytest.raises(ConfigError, match="10 pairs"):
        sample_dev_pairs(frame, 11, seed=42)


def test_pilot_samples_only_dev_pairs() -> None:
    frame = pd.DataFrame(
        {
            "pair_id": [f"p{i}" for i in range(12)],
            "split": ["dev"] * 9 + ["test"] * 3,
            "tier": (["strong", "partial", "weak"] * 4),
        }
    )
    sampled = sample_dev_pairs(frame, 6, seed=42)
    assert len(sampled) == 6
    assert set(sampled["split"]) == {"dev"}

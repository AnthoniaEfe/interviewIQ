"""Phase 1.4 repeat subset and nondeterminism analysis. No API calls."""

from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qgen.data.splits import load_repeat_pair_ids, select_repeat_pairs
from qgen.evaluation.nondeterminism import (
    analyze,
    coefficient_of_variation,
    cosine_overlap,
    exact_overlap,
    icc_absolute,
    load_repeat_sets,
    repeat_identity,
    write_analysis,
)

ROOT = Path(__file__).resolve().parents[1]


def test_repeat20_is_stratified_test_subset() -> None:
    pairs = pd.read_parquet(ROOT / "data" / "splits" / "pairs.parquet")
    selected = select_repeat_pairs(pairs, n_pairs=20, seed=42, split="test")
    again = select_repeat_pairs(pairs, n_pairs=20, seed=42, split="test")
    ids = load_repeat_pair_ids(ROOT / "data" / "splits" / "repeat20.json")
    assert list(selected["pair_id"].astype(str)) == ids == list(again["pair_id"].astype(str))
    assert len(ids) == 20
    assert set(selected["split"].astype(str)) == {"test"}
    counts = selected["tier"].astype(str).value_counts().to_dict()
    assert counts == {"weak": 7, "partial": 7, "strong": 6}
    assert selected["primary_keyword"].nunique() == 20
    notes = json.loads((ROOT / "data" / "splits" / "manifest_notes.json").read_text())
    digest = hashlib.sha256((ROOT / "data" / "splits" / "repeat20.json").read_bytes()).hexdigest()
    recorded = [item for item in notes["notes"] if item["file"] == "data/splits/repeat20.json"]
    assert recorded and recorded[0]["sha256"] == digest
    assert notes["frozen_manifest_sha256"] == hashlib.sha256((ROOT / "data" / "splits" / "manifest.json").read_bytes()).hexdigest()
    assert notes["frozen_pair_ids_sha256"] == "a3ab68bcad2f3d0eb1cf1bf26a2dff07ecf921345dbd0c05bc423fafce5f6311"


def test_cache_key_includes_repeat_id_and_arm(tmp_path: Path) -> None:
    from tests.test_baseline_pipeline import _generator, _pair, _questions

    generator, provider, _ = _generator(tmp_path, [_questions(), _questions(), _questions()])
    messages = [{"role": "user", "content": "same prompt"}]
    first = generator.client.complete("generation", messages, pair_id="p1", repeat_id=2, arm="baseline_naive", seed=44)
    other_arm = generator.client.complete("generation", messages, pair_id="p1", repeat_id=2, arm="baseline_instructed", seed=44)
    other_repeat = generator.client.complete("generation", messages, pair_id="p1", repeat_id=3, arm="baseline_naive", seed=44)
    assert first.cache_hit is False
    assert other_arm.cache_hit is False
    assert other_repeat.cache_hit is False
    assert len(provider.calls) == 3
    assert _pair()["pair_id"] == "p1"


def _set(pair_id: str, arm: str, repeat_id: int, questions: list[str]) -> dict:
    return {"pair_id": pair_id, "arm": arm, "repeat_id": repeat_id, "status": "ok", "questions": questions}


def test_overlap_cv_and_icc() -> None:
    assert exact_overlap(["A b", "c"], ["a  B", "d"]) == 0.5
    same = np.eye(2)
    assert cosine_overlap(same, 0.9) == 1.0
    assert cosine_overlap(np.zeros((2, 2)), 0.7) == 0.0
    assert coefficient_of_variation([10, 10, 10]) == 0.0
    stable = np.array([[1.0, 1.0, 1.0], [3.0, 3.0, 3.0], [5.0, 5.0, 5.0]])
    assert icc_absolute(stable) == pytest.approx(1.0)


def test_analysis_writes_five_line_summary(tmp_path: Path) -> None:
    sets = []
    metrics = []
    for pair_index, pair_id in enumerate(("p1", "p2", "p3")):
        for arm in ("baseline_naive", "baseline_instructed"):
            for repeat_id in (1, 2, 3):
                questions = [f"{pair_id} question {index} repeat {repeat_id}" for index in range(2)]
                sets.append(_set(pair_id, arm, repeat_id, questions))
                metrics.append({
                    "pair_id": pair_id,
                    "arm": arm,
                    "repeat_id": repeat_id,
                    "metric": "relevance",
                    "value": float(pair_index) + 0.1 * repeat_id,
                })

    def embed(texts):
        return np.array([[float(len(text)), 1.0] for text in texts])

    rows, summary = analyze(sets, metrics, embed=embed, taus=(0.7, 0.9))
    assert len(summary) == 5
    csv_path, summary_path = write_analysis(tmp_path, rows, summary)
    assert csv_path == tmp_path / "analysis" / "nondeterminism.csv"
    assert len(summary_path.read_text().splitlines()) == 5
    identity = repeat_identity(sets)
    assert identity["deterministic"] is False
    assert "not byte-identical" in identity["message"]


def test_identical_repeats_are_reported_as_deterministic_floor() -> None:
    sets = [_set("p1", "baseline_naive", repeat_id, ["same question"]) for repeat_id in (1, 2, 3)]
    identity = repeat_identity(sets)
    assert identity["deterministic"] is True
    assert "provider returned deterministic output" in identity["message"]
    assert "floor" in identity["message"]


def test_live_repeat_outputs_are_not_byte_identical() -> None:
    sets, _ = load_repeat_sets(ROOT)
    identity = repeat_identity(sets)
    if identity["compared_groups"] == 0:
        pytest.skip("Live Phase 1.4 repeat outputs do not exist yet.")
    if identity["deterministic"]:
        warnings.warn(identity["message"], stacklevel=1)
        return
    assert identity["identical_groups"] < identity["compared_groups"], identity["message"]

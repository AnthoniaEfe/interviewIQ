"""Phase 2.6 redundancy filter and threshold fitting. Known similarities only."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from qgen.diversity.calibration import (
    CalibrationError,
    best_f1_threshold,
    fit_thresholds,
    human_packet_rows,
    import_redundancy_labels,
    shrink_threshold,
    stratified_sample,
)
from qgen.diversity.redundancy import (
    EmbeddingCache,
    RedundancyError,
    RedundancyFilter,
    pairwise_cosine_from_texts,
    require_fitted_thresholds,
)

VECTORS = {
    "same-a": np.array([1.0, 0.0]),
    "same-b": np.array([1.0, 0.0]),
    "near": np.array([0.8, 0.6]),  # cosine 0.8 with same-a
    "far": np.array([0.0, 1.0]),  # cosine 0.0 with same-a
}


def _embed(texts: list[str]) -> np.ndarray:
    return np.vstack([VECTORS[text] for text in texts])


def _cache(tmp_path: Path) -> EmbeddingCache:
    return EmbeddingCache(tmp_path / "emb", _embed, model_name="fixture")


def test_embedding_cache_and_known_pairwise_cosine(tmp_path: Path) -> None:
    cache = _cache(tmp_path)
    matrix = pairwise_cosine_from_texts(["same-a", "near", "far"], cache)
    assert matrix[0, 1] == pytest.approx(0.8)
    assert matrix[0, 2] == pytest.approx(0.0)
    assert cache.misses == 3
    pairwise_cosine_from_texts(["same-a", "near"], cache)
    assert cache.hits == 2


def test_fixed_filter_rejects_when_similarity_exceeds_tau(tmp_path: Path) -> None:
    filt = RedundancyFilter(_cache(tmp_path), mode="fixed", global_tau=0.75)
    accepted = [{"text": "same-a", "dimension": "technical"}]
    near = filt.decide({"text": "near", "dimension": "behavioural"}, accepted)
    far = filt.decide({"text": "far", "dimension": "behavioural"}, accepted)
    equal = filt.decide({"text": "same-b", "dimension": "technical"}, [{"text": "near", "dimension": "technical"}])
    assert near.kept is False
    assert far.kept is True
    # 0.8 exceeds 0.75; equality is not tested here because same-b vs near is 0.8.
    assert equal.kept is False
    kept_at_boundary = RedundancyFilter(_cache(tmp_path), mode="fixed", global_tau=0.8)
    decision = kept_at_boundary.decide(
        {"text": "near", "dimension": "technical"},
        [{"text": "same-a", "dimension": "technical"}],
    )
    assert decision.max_similarity == pytest.approx(0.8)
    assert decision.kept is True


def test_adaptive_filter_uses_candidate_dimension_tau(tmp_path: Path) -> None:
    filt = RedundancyFilter(
        _cache(tmp_path),
        mode="adaptive",
        global_tau=0.9,
        tau_by_dimension={
            "technical": 0.85,
            "behavioural": 0.70,
            "situational": 0.90,
            "cultural_motivational": 0.90,
            "role_specific": 0.90,
        },
    )
    accepted = [{"text": "same-a", "dimension": "technical"}]
    technical = filt.decide({"text": "near", "dimension": "technical"}, accepted)
    behavioural = filt.decide({"text": "near", "dimension": "behavioural"}, accepted)
    assert technical.kept is True
    assert behavioural.kept is False
    assert technical.threshold == pytest.approx(0.85)
    assert behavioural.threshold == pytest.approx(0.70)


def test_human_packet_hides_scores_and_respects_cap() -> None:
    sample = [
        {
            "item_id": f"r{index:04d}",
            "question_a": "A?",
            "question_b": "B?",
            "cosine": 0.91,
            "dimension": "technical",
            "band": "[0.90,1.01)",
            "arm": "hidden",
        }
        for index in range(1, 8)
    ]
    packet = human_packet_rows(sample, cap=5)
    assert len(packet) == 5
    assert set(packet[0]) == {"item_id", "question_a", "question_b", "label"}
    stratified = stratified_sample(
        [
            {
                "dimension": dimension,
                "band": band,
                "question_a": "A?",
                "question_b": "B?",
                "cosine": 0.6,
            }
            for dimension in ("technical", "behavioural")
            for band in ("low", "high")
            for _ in range(4)
        ],
        n=6,
        seed=42,
    )
    assert len(stratified) == 6
    assert {item["dimension"] for item in stratified} == {"technical", "behavioural"}


def test_threshold_fit_max_f1_and_shrinkage(tmp_path: Path) -> None:
    rows = []
    # High-similarity redundant pairs and low-similarity distinct pairs.
    for index in range(6):
        rows.append({"dimension": "technical", "cosine": 0.90, "label": "redundant"})
        rows.append({"dimension": "technical", "cosine": 0.20, "label": "not_redundant"})
        rows.append({"dimension": "behavioural", "cosine": 0.85, "label": "redundant"})
        rows.append({"dimension": "behavioural", "cosine": 0.10, "label": "not_redundant"})
        rows.append({"dimension": "situational", "cosine": 0.88, "label": "redundant"})
        rows.append({"dimension": "situational", "cosine": 0.15, "label": "not_redundant"})
        rows.append({"dimension": "cultural_motivational", "cosine": 0.92, "label": "redundant"})
        rows.append({"dimension": "cultural_motivational", "cosine": 0.12, "label": "not_redundant"})
        rows.append({"dimension": "role_specific", "cosine": 0.87, "label": "redundant"})
        rows.append({"dimension": "role_specific", "cosine": 0.18, "label": "not_redundant"})
    fit = best_f1_threshold([row["cosine"] for row in rows], [row["label"] for row in rows])
    assert fit["f1"] == pytest.approx(1.0)
    assert fit["tau"] == pytest.approx(0.20)
    assert shrink_threshold(0.90, 0.70, n_d=10, k=10) == pytest.approx(0.80)
    payload = fit_thresholds(rows, shrinkage_k=10, n_draws=10000, seed=42)
    assert payload["n_labels"] == len(rows)
    assert "technical" in payload["adaptive"]
    modes = {(row["dimension"], row["mode"]) for row in payload["precision_recall_table"]}
    assert ("technical", "fixed") in modes
    assert ("technical", "adaptive") in modes
    path_a = tmp_path / "A.csv"
    path_b = tmp_path / "B.csv"
    path_a.write_text("item_id,question_a,question_b,label\nr1,A,B,redundant\n", encoding="utf-8")
    path_b.write_text("item_id,question_a,question_b,label\nr1,A,B,not_redundant\n", encoding="utf-8")
    labels = import_redundancy_labels({"A": path_a, "B": path_b}, ["r1"])
    assert set(labels["label"]) == {"redundant", "not_redundant"}


def test_unfitted_thresholds_are_rejected() -> None:
    with pytest.raises(RedundancyError, match="TBD"):
        require_fitted_thresholds({"status": "TBD", "global_tau": "TBD"})


def test_import_rejects_blank_labels(tmp_path: Path) -> None:
    path = tmp_path / "A.csv"
    path.write_text("item_id,question_a,question_b,label\nr1,A,B,\n", encoding="utf-8")
    with pytest.raises(CalibrationError, match="label"):
        import_redundancy_labels({"A": path}, ["r1"])

"""Pair construction, group split, and manifest hash checks."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qgen.data.pairs import PairingConfig, build_pairs, pair_id_for
from qgen.data.splits import (
    SplitError,
    assert_group_split,
    assign_annotation_flags,
    assign_group_split,
    build_manifest,
    pair_ids_sha256,
    verify_splits,
    write_split_artifacts,
)

KEYWORDS = ("Java", "Python", "QA")


class KeywordEmbedder:
    """Deterministic vectors: same keyword texts are close; others are far."""

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = []
        for text in texts:
            vector = np.zeros(8, dtype=np.float64)
            lowered = text.lower()
            for index, keyword in enumerate(KEYWORDS):
                if keyword.lower() in lowered:
                    vector[index] = 1.0
            # Small text-specific offset so scores are not all identical.
            vector[7] = (sum(ord(char) for char in text) % 17) / 100.0
            norm = np.linalg.norm(vector)
            vectors.append(vector / norm if norm else vector)
        return np.vstack(vectors)


def _tables(n_per_keyword: int = 12) -> tuple[pd.DataFrame, pd.DataFrame]:
    cv_rows = []
    jd_rows = []
    for keyword in KEYWORDS:
        for index in range(n_per_keyword):
            cv_rows.append(
                {
                    "id": f"cv-{keyword}-{index}",
                    "cv_text": f"{keyword} engineer with {index} years of {keyword} delivery",
                    "primary_keyword": keyword,
                }
            )
            jd_rows.append(
                {
                    "id": f"jd-{keyword}-{index}",
                    "jd_text": f"{keyword} role requiring {keyword} skills item {index}",
                    "primary_keyword": keyword,
                }
            )
    return pd.DataFrame(cv_rows), pd.DataFrame(jd_rows)


def _config() -> PairingConfig:
    return PairingConfig(
        seed=42,
        total=18,
        per_tier=6,
        candidate_cvs_per_keyword=10,
        candidate_jds_per_keyword=10,
        strong_quantile=0.67,
        partial_low_quantile=0.33,
        filter_model="fake",
        near_dup_threshold=0.90,
    )


def test_pairs_are_unique_and_tiered() -> None:
    cvs, jds = _tables()
    pairs = build_pairs(cvs, jds, _config(), KeywordEmbedder())
    assert len(pairs) == 18
    assert set(pairs["tier"]) == {"strong", "partial", "weak"}
    assert (pairs["tier"].value_counts() == 6).all()
    assert pairs["cv_id"].nunique() == 18
    assert pairs["jd_id"].nunique() == 18
    same = pairs[pairs["tier"].isin(["strong", "partial"])]
    assert (same["cv_keyword"] == same["jd_keyword"]).all()
    weak = pairs[pairs["tier"] == "weak"]
    assert (weak["cv_keyword"] != weak["jd_keyword"]).all()
    assert pairs["pair_id"].tolist() == [
        pair_id_for(cv_id, jd_id) for cv_id, jd_id in zip(pairs["cv_id"], pairs["jd_id"])
    ]


def test_group_split_shares_no_cv_or_jd() -> None:
    cvs, jds = _tables()
    pairs = build_pairs(cvs, jds, _config(), KeywordEmbedder())
    split = assign_group_split(pairs, n_dev=6, n_test=12, seed=42, near_dup_threshold=0.90)
    assert_group_split(split)
    assert int((split["split"] == "dev").sum()) == 6
    assert int((split["split"] == "test").sum()) == 12
    leaked = split.copy()
    leaked.loc[leaked.index[0], "split"] = "dev"
    leaked.loc[leaked.index[1], "split"] = "test"
    leaked.loc[leaked.index[1], "cv_id"] = leaked.loc[leaked.index[0], "cv_id"]
    with pytest.raises(SplitError, match="cv_id"):
        assert_group_split(leaked)


def test_near_duplicate_cvs_stay_in_one_split() -> None:
    cvs, jds = _tables()
    pairs = build_pairs(cvs, jds, _config(), KeywordEmbedder())
    # Force two selected CVs to be near-duplicates.
    pairs = pairs.copy()
    pairs.loc[pairs.index[0], "cv_text"] = "python django backend developer needed now"
    pairs.loc[pairs.index[1], "cv_text"] = "python django backend developer needed now"
    split = assign_group_split(pairs, n_dev=6, n_test=12, seed=42, near_dup_threshold=0.90)
    first = split.loc[split["cv_id"] == pairs.loc[pairs.index[0], "cv_id"], "split"].iloc[0]
    second = split.loc[split["cv_id"] == pairs.loc[pairs.index[1], "cv_id"], "split"].iloc[0]
    assert first == second


def test_gold_and_human_eval_flags(tmp_path: Path) -> None:
    cvs, jds = _tables()
    pairs = build_pairs(cvs, jds, _config(), KeywordEmbedder())
    pairs = assign_group_split(pairs, n_dev=6, n_test=12, seed=42, near_dup_threshold=0.90)
    flagged = assign_annotation_flags(
        pairs,
        gold_from_dev=3,
        gold_from_test=6,
        double_annotated=3,
        human_eval_n=3,
        seed=42,
    )
    assert int(flagged["gold"].sum()) == 9
    assert int(((flagged["gold"]) & (flagged["split"] == "dev")).sum()) == 3
    assert int(((flagged["gold"]) & (flagged["split"] == "test")).sum()) == 6
    assert int(flagged["double_annotated"].sum()) == 3
    assert bool((flagged.loc[flagged["double_annotated"], "gold"]).all())
    assert bool((flagged.loc[flagged["double_annotated"], "split"] == "test").all())
    assert int(flagged["human_eval"].sum()) == 3
    assert bool((flagged.loc[flagged["human_eval"], "split"] == "test").all())

    manifest = build_manifest(flagged, seed=42, embedding_model="fake")
    write_split_artifacts(flagged, tmp_path, manifest)
    verified = verify_splits(tmp_path)
    assert verified["pair_ids_sha256"] == pair_ids_sha256(flagged["pair_id"].astype(str).tolist())

    payload = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    payload["pair_ids_sha256"] = "0" * 64
    (tmp_path / "manifest.json").write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(SplitError, match="mismatch"):
        verify_splits(tmp_path)

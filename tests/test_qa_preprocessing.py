"""Preprocessing QA helpers: freeze verification and seniority bins."""

from __future__ import annotations

from pathlib import Path

import pytest

from qgen.data.freeze import FreezeMismatchError, verify_preprocessing_freeze, write_freeze
from qgen.data.qa_preprocessing import cv_seniority, jd_seniority, near_duplicate_report


def test_seniority_bins() -> None:
    assert cv_seniority(1.0) == "junior"
    assert cv_seniority(3.0) == "middle"
    assert cv_seniority(8.0) == "senior"
    assert jd_seniority("1y") == "junior"
    assert jd_seniority("3y") == "middle"
    assert jd_seniority("5y") == "senior"


def test_near_duplicate_finds_identical_shingles() -> None:
    report = near_duplicate_report(
        ["a", "b", "c"],
        [
            "python django backend developer needed",
            "python django backend developer needed",
            "kubernetes platform engineer",
        ],
        threshold=0.90,
    )
    assert report["exact_duplicate_clusters"] == 1
    assert report["near_dup_clusters"] >= 1


def test_freeze_verify_fails_on_hash_mismatch(tmp_path: Path) -> None:
    processed = tmp_path / "data" / "processed"
    processed.mkdir(parents=True)
    target = processed / "example.json"
    target.write_text("{}\n", encoding="utf-8")
    write_freeze(tmp_path, files=[target])
    verify_preprocessing_freeze(tmp_path)
    target.write_text('{"changed": true}\n', encoding="utf-8")
    with pytest.raises(FreezeMismatchError):
        verify_preprocessing_freeze(tmp_path)

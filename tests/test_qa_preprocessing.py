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


def test_audit_review_is_preserved_when_excerpt_is_unchanged(tmp_path: Path) -> None:
    import csv
    import json

    import pandas as pd

    from qgen.data.qa_preprocessing import _audit_complete, write_pii_audit_csv

    processed = tmp_path / "data" / "processed"
    processed.mkdir(parents=True)
    pd.DataFrame({"id": ["cv_1"], "cv_text": ["Python developer"], "primary_keyword": ["Python"]}).to_parquet(
        processed / "djinni_cvs.parquet", index=False
    )
    pd.DataFrame({"id": ["jd_1"], "jd_text": ["Need Python"], "primary_keyword": ["Python"]}).to_parquet(
        processed / "djinni_jds.parquet", index=False
    )
    pd.DataFrame(
        {"cv_id": ["c1"], "job_id": ["j1"], "cv_text": ["CV"], "job_text": ["JD"]}
    ).to_parquet(processed / "jobfit_pairs.parquet", index=False)
    for split in ("train", "dev", "test"):
        (processed / f"skillspan_{split}.jsonl").write_text(
            json.dumps({"id": split, "text": "Python", "source": "fixture"}) + "\n",
            encoding="utf-8",
        )
    path = write_pii_audit_csv(tmp_path, n=3)
    assert _audit_complete(path) is False
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["review_names"] = "none_observed"
        row["review_employers"] = "none_observed"
        row["review_unusual_identifiers"] = "none_observed"
        row["review_notes"] = "reviewed"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    again = write_pii_audit_csv(tmp_path, n=3)
    with again.open(encoding="utf-8", newline="") as handle:
        kept = list(csv.DictReader(handle))
    assert all(row["review_notes"] == "reviewed" for row in kept)
    assert _audit_complete(again) is True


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

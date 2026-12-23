"""JobFit conversion tests: join integrity and data-card split sizes."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from qgen.config import find_project_root
from qgen.data.jobfit import (
    EXPECTED_SPLIT_SIZES,
    EXPECTED_TEST_CVS,
    SCORE_DIMENSIONS,
    SPLITS,
    JobFitJoinError,
    build_jobfit_pairs,
    convert_jobfit,
    fix_jobfit_text,
    quadratic_weighted_kappa,
    spearman_correlation,
    validate_join_integrity,
)
from qgen.data.loaders import load_jobfit_jsonl


def _write_configs(root: Path) -> None:
    (root / "configs").mkdir(parents=True)
    (root / "configs" / "models.yaml").write_text("generation: {}\n", encoding="utf-8")
    (root / "configs" / "data.yaml").write_text("seed: 42\n", encoding="utf-8")


def _pair_row(cv: str, job: str, score: float, method: str) -> dict[str, object]:
    row: dict[str, object] = {"cv": cv, "job": job, "labeling_method": method}
    for dim in SCORE_DIMENSIONS:
        row[f"{dim}_score"] = score
        row[f"{dim}_confidence"] = 0.8
    return row


def _write_jobfit_fixture(root: Path) -> None:
    _write_configs(root)
    raw = root / "data" / "raw" / "jobfit_jevbench"
    (raw / "cvs").mkdir(parents=True)
    (raw / "jobs" / "acme").mkdir(parents=True)
    (raw / "labels").mkdir(parents=True)
    (raw / "splits").mkdir(parents=True)
    (raw / "questions.json").write_text(
        json.dumps({dim: {"scope": "pairwise", "type": "score", "name": dim, "criteria": ["a"]} for dim in SCORE_DIMENSIONS}),
        encoding="utf-8",
    )
    (raw / "cvs" / "alice.md").write_text("# Alice Example  \nPython engineer\n", encoding="utf-8")
    (raw / "cvs" / "bob.md").write_text("# Bob Example\nSQL analyst\n", encoding="utf-8")
    (raw / "jobs" / "acme" / "backend.md").write_text(
        "---\ncompany: Acme\ntitle: Backend\n---\nNeed Python.\n",
        encoding="utf-8",
    )
    (raw / "jobs" / "acme" / "data.md").write_text(
        "---\ncompany: Acme\ntitle: Data\n---\nNeed SQL.\n",
        encoding="utf-8",
    )
    pairs = [
        _pair_row("cvs/alice.md", "jobs/acme/backend.md", 0.75, "llm-judge:primary"),
        _pair_row("cvs/alice.md", "jobs/acme/data.md", 0.25, "llm-judge:primary"),
        _pair_row("cvs/bob.md", "jobs/acme/backend.md", 0.0, "llm-judge:primary"),
        _pair_row("cvs/bob.md", "jobs/acme/data.md", 0.5, "llm-judge:primary"),
    ]
    doubles = [_pair_row("cvs/bob.md", "jobs/acme/data.md", 0.625, "llm-judge:second")]
    split_map = {
        "train": pairs[:2],
        "val": [pairs[2]],
        "test": [pairs[3]],
        "calib": [],
    }
    (raw / "labels" / "pairs.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in pairs), encoding="utf-8"
    )
    (raw / "labels" / "pairs_double.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in doubles), encoding="utf-8"
    )
    for name in ("cvs.jsonl", "cvs_double.jsonl", "jobs.jsonl", "jobs_double.jsonl"):
        (raw / "labels" / name).write_text("", encoding="utf-8")
    for split, rows in split_map.items():
        payload = "".join(json.dumps({"cv": row["cv"], "job": row["job"]}) + "\n" for row in rows)
        (raw / "splits" / f"{split}.jsonl").write_text(payload, encoding="utf-8")


def test_text_fix_is_whitespace_and_encoding_only() -> None:
    raw = "Title  \r\nWhat’s next?\t\n"
    fixed = fix_jobfit_text(raw)
    assert "\r" not in fixed
    assert fixed.splitlines()[0] == "Title"
    assert "What's next?" in fixed or "What’s next?" in fixed
    assert "Title" in fixed


def test_agreement_helpers_perfect_and_rank() -> None:
    assert spearman_correlation([0.0, 0.5, 1.0], [0.0, 0.5, 1.0]) == pytest.approx(1.0)
    assert quadratic_weighted_kappa([0.0, 0.5, 1.0], [0.0, 0.5, 1.0]) == pytest.approx(1.0)
    assert spearman_correlation([0.0, 0.5, 1.0], [1.0, 0.5, 0.0]) == pytest.approx(-1.0)


def test_join_integrity_on_fixture(tmp_path: Path) -> None:
    _write_jobfit_fixture(tmp_path)
    report = convert_jobfit(tmp_path)
    frame = pd.read_parquet(tmp_path / "data" / "processed" / "jobfit_pairs.parquet")
    labels = load_jobfit_jsonl("labels/pairs.jsonl", tmp_path)
    splits = {split: load_jobfit_jsonl(f"splits/{split}.jsonl", tmp_path) for split in SPLITS}
    validate_join_integrity(frame, labels=labels, splits=splits)
    assert report["n_pairs"] == 4
    from qgen.data.jobfit import anonymised_jobfit_id, pair_id_for

    assert set(frame["pair_id"]) == {
        pair_id_for(anonymised_jobfit_id("cvs/alice.md"), anonymised_jobfit_id("jobs/acme/backend.md")),
        pair_id_for(anonymised_jobfit_id("cvs/alice.md"), anonymised_jobfit_id("jobs/acme/data.md")),
        pair_id_for(anonymised_jobfit_id("cvs/bob.md"), anonymised_jobfit_id("jobs/acme/backend.md")),
        pair_id_for(anonymised_jobfit_id("cvs/bob.md"), anonymised_jobfit_id("jobs/acme/data.md")),
    }
    assert not any("alice" in str(value) or "bob" in str(value) for value in frame["pair_id"])
    assert int(frame["is_double_rated"].sum()) == 1
    doubled = frame.loc[frame["is_double_rated"]].iloc[0]
    assert doubled["overall_fit"] == 0.5
    assert doubled["overall_fit_r2"] == 0.625
    assert doubled["overall_fit_norm"] == doubled["overall_fit"]
    assert frame["is_tfidf_nearest_pair"].isna().all()
    alice = frame.loc[frame["cv_id"] == anonymised_jobfit_id("cvs/alice.md")].iloc[0]
    assert alice["cv_text"].startswith("# [NAME]")
    assert "Alice Example" not in alice["cv_text"]
    assert "  " not in alice["cv_text"].splitlines()[0]


def test_join_integrity_fails_on_orphan_label(tmp_path: Path) -> None:
    _write_jobfit_fixture(tmp_path)
    frame = build_jobfit_pairs(tmp_path)
    labels = load_jobfit_jsonl("labels/pairs.jsonl", tmp_path)
    splits = {split: load_jobfit_jsonl(f"splits/{split}.jsonl", tmp_path) for split in SPLITS}
    labels.append(_pair_row("cvs/alice.md", "jobs/acme/missing.md", 0.1, "llm-judge:primary"))
    with pytest.raises(JobFitJoinError):
        validate_join_integrity(frame, labels=labels, splits=splits)


def test_real_split_sizes_match_data_card() -> None:
    root = find_project_root()
    raw_pairs = root / "data" / "raw" / "jobfit_jevbench" / "labels" / "pairs.jsonl"
    processed = root / "data" / "processed" / "jobfit_pairs.parquet"
    if not raw_pairs.is_file():
        pytest.skip("JobFit raw files are not present.")
    if not processed.is_file():
        convert_jobfit(root)
        processed = root / "data" / "processed" / "jobfit_pairs.parquet"
    frame = pd.read_parquet(processed)
    labels = load_jobfit_jsonl("labels/pairs.jsonl", root)
    splits = {split: load_jobfit_jsonl(f"splits/{split}.jsonl", root) for split in SPLITS}
    validate_join_integrity(
        frame,
        labels=labels,
        splits=splits,
        expected_split_sizes=EXPECTED_SPLIT_SIZES,
        expected_test_cvs=EXPECTED_TEST_CVS,
    )
    assert len(labels) == sum(EXPECTED_SPLIT_SIZES.values())
    assert int(frame.loc[frame["split"] == "test", "cv_id"].nunique()) == 25

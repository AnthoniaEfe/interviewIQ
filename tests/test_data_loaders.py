"""Loader tests use tiny fixtures; they do not download datasets."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from qgen.data.loaders import (
    load_djinni_cvs,
    load_jobfit_jsonl,
    load_skillspan_conll,
    load_skillspan_json,
)


def _write_configs(root: Path) -> None:
    configs = root / "configs"
    configs.mkdir()
    (configs / "models.yaml").write_text("generation: {}\n", encoding="utf-8")


def test_load_djinni_cvs_from_parquet(tmp_path: Path) -> None:
    _write_configs(tmp_path)
    dest = tmp_path / "data" / "raw" / "djinni_cv"
    dest.mkdir(parents=True)
    pd.DataFrame([{"id": "cv-1", "CV": "Python developer", "Primary Keyword": "Python"}]).to_parquet(
        dest / "part.parquet"
    )
    frame = load_djinni_cvs(tmp_path)
    assert list(frame["id"]) == ["cv-1"]


def test_load_skillspan_jsonl(tmp_path: Path) -> None:
    _write_configs(tmp_path)
    dest = tmp_path / "data" / "raw" / "skillspan" / "json"
    dest.mkdir(parents=True)
    row = {
        "idx": 0,
        "tokens": ["Python"],
        "tags_skill": ["O"],
        "tags_knowledge": ["B-Knowledge"],
        "source": "tech",
    }
    (dest / "train.json").write_text(json.dumps(row) + "\n", encoding="utf-8")
    rows = load_skillspan_json("train", tmp_path)
    assert rows[0]["source"] == "tech"


def test_load_skillspan_conll(tmp_path: Path) -> None:
    _write_configs(tmp_path)
    dest = tmp_path / "data" / "raw" / "skillspan" / "conll"
    dest.mkdir(parents=True)
    (dest / "skillspan_tech_dev.conll").write_text(
        "Python\tO\tB-Knowledge\nrocks\tO\tO\n\n",
        encoding="utf-8",
    )
    sentences = load_skillspan_conll("tech", "dev", tmp_path)
    assert sentences[0]["tokens"] == ["Python", "rocks"]
    assert sentences[0]["tags_knowledge"][0] == "B-Knowledge"


def test_load_jobfit_jsonl(tmp_path: Path) -> None:
    _write_configs(tmp_path)
    dest = tmp_path / "data" / "raw" / "jobfit_jevbench" / "splits"
    dest.mkdir(parents=True)
    (dest / "test.jsonl").write_text('{"cv": "cvs/a.md", "job": "jobs/x.md"}\n', encoding="utf-8")
    rows = load_jobfit_jsonl("splits/test.jsonl", tmp_path)
    assert rows[0]["cv"] == "cvs/a.md"


def test_missing_raw_dir_raises(tmp_path: Path) -> None:
    _write_configs(tmp_path)
    with pytest.raises(FileNotFoundError, match="download_data"):
        load_djinni_cvs(tmp_path)

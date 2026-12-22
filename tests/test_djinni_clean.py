"""Cleaning tests on tiny synthetic Djinni tables."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from qgen.data.djinni import audit_sample, clean_cv_frame, clean_jd_frame, processed_id


def test_cv_filters_count_each_drop_reason() -> None:
    frame = pd.DataFrame(
        [
            {
                "id": "keep-1",
                "CV": "Python developer with enough characters to pass the length gate. " * 8,
                "Primary Keyword": "Python",
                "English Level": "fluent",
                "Experience Years": 4.0,
            },
            {
                "id": "short-1",
                "CV": "too short",
                "Primary Keyword": "Python",
                "English Level": "upper",
                "Experience Years": 1.0,
            },
            {
                "id": "sales-1",
                "CV": "Sales profile with enough characters to pass the length gate. " * 8,
                "Primary Keyword": "Sales",
                "English Level": "upper",
                "Experience Years": 2.0,
            },
            {
                "id": "miss-1",
                "CV": "Keyword missing but the text is long enough to pass the length gate. " * 8,
                "Primary Keyword": None,
                "English Level": "upper",
                "Experience Years": 2.0,
            },
        ]
    )
    cleaned, dropped = clean_cv_frame(
        frame, it_keywords=["Python"], min_cv_chars=300, anonymise=True
    )
    assert list(cleaned["source_id"]) == ["keep-1"]
    assert cleaned.iloc[0]["id"] == processed_id("cv", "keep-1")
    assert dropped == {
        "below_min_cv_chars": 1,
        "not_it_keyword": 1,
        "missing_primary_keyword": 1,
    }


def test_jd_redacts_company_and_drops_non_it() -> None:
    frame = pd.DataFrame(
        [
            {
                "id": "jd-1",
                "Position": "Python engineer",
                "Long Description": "Acme Robotics needs a backend engineer.",
                "Company Name": "Acme Robotics",
                "Primary Keyword": "Python",
                "Exp Years": "2y",
            },
            {
                "id": "jd-2",
                "Position": "Sales lead",
                "Long Description": "Sell software.",
                "Company Name": "Other Co",
                "Primary Keyword": "Sales",
                "Exp Years": "1y",
            },
        ]
    )
    cleaned, dropped = clean_jd_frame(frame, it_keywords=["Python"], anonymise=True)
    assert list(cleaned["source_id"]) == ["jd-1"]
    assert "Acme Robotics" not in cleaned.iloc[0]["jd_text"]
    assert "[COMPANY]" in cleaned.iloc[0]["jd_text"]
    assert dropped == {"not_it_keyword": 1}


def test_audit_sample_is_seeded_and_mixed() -> None:
    cvs = pd.DataFrame(
        {
            "id": [f"cv_{i}" for i in range(10)],
            "source_id": [f"s{i}" for i in range(10)],
            "primary_keyword": ["Python"] * 10,
            "cv_text": [f"cv text {i}" for i in range(10)],
        }
    )
    jds = pd.DataFrame(
        {
            "id": [f"jd_{i}" for i in range(10)],
            "source_id": [f"j{i}" for i in range(10)],
            "primary_keyword": ["Python"] * 10,
            "jd_text": [f"jd text {i}" for i in range(10)],
        }
    )
    first = audit_sample(cvs, jds, seed=42, n=6)
    second = audit_sample(cvs, jds, seed=42, n=6)
    assert list(first["id"]) == list(second["id"])
    assert set(first["kind"]) == {"cv", "jd"}
    assert len(first) == 6


def test_clean_config_rejects_tbd_keywords(tmp_path: Path) -> None:
    from qgen.config import ConfigError
    from qgen.data.djinni import load_djinni_clean_config

    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "models.yaml").write_text("generation: {}\n", encoding="utf-8")
    (configs / "data.yaml").write_text(
        yaml.safe_dump({"seed": 42, "djinni": {"min_cv_chars": 300, "it_keywords": "TBD"}}),
        encoding="utf-8",
    )
    try:
        load_djinni_clean_config(tmp_path)
    except ConfigError as exc:
        assert "it_keywords" in str(exc)
    else:
        raise AssertionError("TBD it_keywords must be rejected")

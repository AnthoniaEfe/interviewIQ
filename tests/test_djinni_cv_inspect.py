"""Inspect-only tests for Djinni CV Step A on synthetic rows."""

from __future__ import annotations

import pandas as pd

from qgen.data.djinni_cv import inspect_djinni_cvs


def _row(**overrides: object) -> dict[str, object]:
    base = {
        "Position": "Python developer",
        "Moreinfo": "Builds APIs.",
        "Looking For": None,
        "Highlights": None,
        "Primary Keyword": "Python",
        "English Level": "upper",
        "Experience Years": 3.0,
        "CV": "Python developer with Django and PostgreSQL experience across several products.",
        "CV_lang": "en",
        "id": "id-1",
        "__index_level_0__": 1,
    }
    base.update(overrides)
    return base


def test_inspect_reports_nulls_duplicates_and_anonymised_examples() -> None:
    frame = pd.DataFrame(
        [
            _row(id="a", CV="short"),
            _row(id="b", CV="short"),
            _row(
                id="c",
                CV="Very long CV text. " * 80 + " Contact me at person@example.com or +1 202 555 0148.",
                **{"Primary Keyword": "Sales", "Looking For": "Remote"},
            ),
            _row(id="d", CV="Python engineer shipping APIs. " * 20, **{"English Level": None}),
        ]
    )
    report = inspect_djinni_cvs(frame, lang_sample_n=4)
    assert report["n_rows"] == 4
    looking = next(item for item in report["nulls"] if item["column"] == "Looking For")
    assert looking["null_or_empty"] == 3
    assert report["duplicates"]["extra_copies"] == 1
    keywords = {item["value"] for item in report["primary_keyword"]}
    assert keywords == {"Python", "Sales"}
    long_example = max(report["long_examples"], key=lambda item: item["n_chars"])
    assert "person@example.com" not in long_example["cv"]
    assert "[EMAIL]" in long_example["cv"]
    assert report["short_examples"]
    assert all(item["n_chars"] < 50 for item in report["short_examples"])
    assert all("short" == item["cv"] or item["n_chars"] < 50 for item in report["short_examples"])

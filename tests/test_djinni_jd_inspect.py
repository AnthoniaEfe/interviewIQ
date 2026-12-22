"""Inspect-only tests for Djinni JD Step A on synthetic rows."""

from __future__ import annotations

import pandas as pd

from qgen.data.djinni_jd import inspect_djinni_jds


def _row(**overrides: object) -> dict[str, object]:
    base = {
        "Position": "Python developer",
        "Long Description": "*Requirements*\nPython and Django.\n*We offer*\nRemote work.",
        "Company Name": "Example LLC",
        "Exp Years": "3y",
        "Primary Keyword": "Python",
        "English Level": "upper",
        "Published": "2021-01-01 00:00:00",
        "Long Description_lang": "en",
        "id": "id-1",
        "__index_level_0__": 1,
    }
    base.update(overrides)
    return base


def test_inspect_reports_headings_reposts_and_hides_company() -> None:
    frame = pd.DataFrame(
        [
            _row(id="a"),
            _row(
                id="b",
                **{
                    "Long Description": "Please email jobs@example.com about this role.",
                    "Company Name": "Example LLC",
                    "Position": "Python developer",
                },
            ),
            _row(
                id="c",
                **{
                    "Primary Keyword": "Sales",
                    "Long Description": "<p>Sell software</p>\n• Call clients",
                    "Company Name": "Other Co",
                    "Position": "Account Manager",
                },
            ),
        ]
    )
    report = inspect_djinni_jds(frame, lang_sample_n=3)
    assert report["n_rows"] == 3
    assert report["sections"]["jd_with_section"]["requirements"]["count"] == 1
    assert report["duplicates_and_reposts"]["same_company_and_position_extra"] == 1
    assert report["markup"]["html_tags"] == 1
    assert report["leftovers"]["non_it_keyword_rows"] == 1
    blob = " ".join(example["long_description"] + example["company"] for example in report["examples"])
    assert "Example LLC" not in blob
    assert "jobs@example.com" not in blob

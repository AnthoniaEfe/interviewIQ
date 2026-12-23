"""Browser competency-labelling page builder. No API calls."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("export_competency_labeler", ROOT / "scripts" / "export_competency_labeler.py")
assert SPEC and SPEC.loader
labeler = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(labeler)


def test_pilot_export_hides_model_labels(tmp_path: Path) -> None:
    pilot = tmp_path / "pilot.json"
    pilot.write_text(
        json.dumps(
            [
                {
                    "pair_id": "p1",
                    "questions": [
                        {"id": "p1::q1", "text": "Explain </script> caching.", "competency": "technical"},
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    rows = labeler.questions_from_pilot(pilot, {"p1": "Need Python."})
    assert rows[0]["human_competency"] == ""
    template = labeler.TEMPLATE.read_text(encoding="utf-8")
    page = labeler.render_page(template, rows, "fixture")
    assert "__LABELER_DATA__" not in page
    assert "</script> caching" not in page
    assert "\\u003c/script> caching." in page
    embedded = page.split('id="embedded-questions" type="application/json">', 1)[1].split("</script>", 1)[0]
    payload = json.loads(embedded)
    assert set(payload["questions"][0]) == {"question_id", "pair_id", "question_text", "jd_text", "human_competency"}
    assert payload["questions"][0]["human_competency"] == ""
    assert payload["questions"][0]["question_text"] == "Explain </script> caching."
    assert "Download all results" in page
    for label in ("technical", "behavioural", "situational", "cultural_motivational", "role_specific"):
        assert label in page


def test_csv_export_keeps_existing_human_labels(tmp_path: Path) -> None:
    source = tmp_path / "questions.csv"
    with source.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=labeler.QUESTION_FIELDS)
        writer.writeheader()
        writer.writerow(
            {
                "question_id": "p1::q1",
                "pair_id": "p1",
                "question_text": "Tell me about a conflict.",
                "jd_text": "",
                "human_competency": "technical",
            }
        )
    rows = labeler.questions_from_csv(source, {"p1": "Team lead role."})
    assert rows[0]["jd_text"] == "Team lead role."
    assert rows[0]["human_competency"] == "technical"
    out = tmp_path / "out.csv"
    labeler.write_questions_csv(out, rows)
    exported = list(csv.DictReader(out.open(encoding="utf-8")))
    assert exported[0]["human_competency"] == "technical"
    assert list(exported[0].keys()) == labeler.QUESTION_FIELDS

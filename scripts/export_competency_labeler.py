#!/usr/bin/env python3
"""Build a standalone browser page for human competency labelling.

Serves: RO2, RO3 | Phase 0.7.

The page is self-contained. It hides any model competency labels and downloads
a CSV that ``scripts/eval_classifier.py`` can read.

Usage:
    python scripts/export_competency_labeler.py
    python scripts/export_competency_labeler.py --questions data/annotations/competency_validation_questions.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qgen.data.annotations import load_human_annotation_cap, require_human_row_cap
from qgen.data.freeze import verify_preprocessing_freeze
from qgen.data.pair_llm import load_pairs_with_llm_texts
from qgen.data.splits import verify_splits

TEMPLATE = ROOT / "src" / "qgen" / "humaneval" / "competency_labeler.html"
PLACEHOLDER = '{"questions":[],"source":""}'
DEFAULT_PILOT = ROOT / "experiments" / "20261223-002314-p0-pilot-live" / "pilot_outputs.json"
DEFAULT_OUTPUT = ROOT / "data" / "annotations" / "competency_labeler.html"
QUESTION_FIELDS = ["question_id", "pair_id", "question_text", "jd_text", "human_competency"]


def _jd_lookup(pairs: pd.DataFrame) -> dict[str, str]:
    column = "jd_text_llm" if "jd_text_llm" in pairs.columns else "jd_text"
    return {str(row.pair_id): str(getattr(row, column)) for row in pairs.itertuples(index=False)}


def questions_from_pilot(path: Path, jd_by_pair: dict[str, str]) -> list[dict[str, str]]:
    """Take question text only. Drop model competency labels."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"{path} is not a pilot output list.")
    rows: list[dict[str, str]] = []
    for item in payload:
        pair_id = str(item["pair_id"])
        if pair_id not in jd_by_pair:
            raise ValueError(f"Pair {pair_id} is not in the frozen splits.")
        for question in item.get("questions") or []:
            question_id = str(question.get("id") or question.get("question_id") or "")
            text = str(question.get("text") or question.get("question_text") or "")
            rows.append(
                {
                    "question_id": question_id,
                    "pair_id": pair_id,
                    "question_text": text,
                    "jd_text": jd_by_pair[pair_id],
                    "human_competency": "",
                }
            )
    return _validate(rows)


def questions_from_csv(path: Path, jd_by_pair: dict[str, str]) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = []
        for raw in reader:
            pair_id = str(raw.get("pair_id") or "")
            jd_text = jd_by_pair.get(pair_id, "") or str(raw.get("jd_text") or "")
            rows.append(
                {
                    "question_id": str(raw.get("question_id") or ""),
                    "pair_id": pair_id,
                    "question_text": str(raw.get("question_text") or ""),
                    "jd_text": jd_text,
                    "human_competency": str(raw.get("human_competency") or ""),
                }
            )
    return _validate(rows)


def _validate(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    if not rows:
        raise ValueError("No questions were found.")
    seen: set[str] = set()
    for row in rows:
        if not row["question_id"] or not row["pair_id"] or not row["question_text"]:
            raise ValueError("Each question needs question_id, pair_id, and question_text.")
        if row["question_id"] in seen:
            raise ValueError(f"Duplicate question_id: {row['question_id']}")
        seen.add(row["question_id"])
        label = str(row.get("human_competency") or "").strip()
        row["human_competency"] = label
    return rows


def render_page(template: str, rows: list[dict[str, str]], source: str) -> str:
    if PLACEHOLDER not in template:
        raise ValueError("Labeler template is missing the data placeholder.")
    payload = {
        "source": source,
        "questions": [
            {
                "question_id": row["question_id"],
                "pair_id": row["pair_id"],
                    "question_text": row["question_text"],
                    "jd_text": row["jd_text"],
                    "human_competency": row.get("human_competency", ""),
                }
            for row in rows
        ],
    }
    blob = json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c")
    return template.replace(PLACEHOLDER, blob)


def write_questions_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=QUESTION_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Export the browser competency-labelling page.")
    parser.add_argument(
        "--questions",
        type=Path,
        default=None,
        help="Optional CSV of questions. Default: existing Phase 0 pilot questions.",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    verify_preprocessing_freeze(ROOT)
    verify_splits(ROOT / "data" / "splits")
    pairs = load_pairs_with_llm_texts(ROOT)
    jd_by_pair = _jd_lookup(pairs)

    if args.questions is None:
        rows = questions_from_pilot(DEFAULT_PILOT, jd_by_pair)
        source = "Source: existing draft questions from 20261223-002314-p0-pilot-live. Model labels are hidden."
    else:
        rows = questions_from_csv(args.questions, jd_by_pair)
        source = f"Source: {args.questions.name}. Model labels are hidden."

    require_human_row_cap(len(rows), load_human_annotation_cap(ROOT))
    page = render_page(TEMPLATE.read_text(encoding="utf-8"), rows, source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(page, encoding="utf-8")
    csv_path = args.output.with_name("competency_labeler_questions.csv")
    write_questions_csv(csv_path, rows)
    print(json.dumps({"html": str(args.output), "questions_csv": str(csv_path), "n_questions": len(rows)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

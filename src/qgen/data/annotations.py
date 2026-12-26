"""Gap-annotation packets, import checks, and inter-rater agreement.

Serves: RO1 | Phase 0.6.

A *requirement* is a skill or knowledge span taken from a job description.
Annotators label each requirement as STRENGTH, PARTIAL, or GAP against the
paired CV. Packets hide sampling tier and extractor metadata. *Cohen's kappa*
measures agreement between two raters after correcting for chance agreement.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from qgen.config import ConfigError, is_unset, load_yaml
from qgen.extraction.schema import Span

ALLOWED_LABELS = ("STRENGTH", "PARTIAL", "GAP")
PACKET_FIELDS = (
    "pair_id",
    "requirement_id",
    "requirement_text",
    "cv_text",
    "label",
    "evidence_span",
    "added_by_annotator",
)
LONG_FIELDS = ("annotator_id", "pair_id", "requirement_id", "label", "evidence")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


class AnnotationError(ValueError):
    """Raised when packets, labels, or agreement inputs are invalid."""


def load_human_annotation_cap(project_root: Path) -> int:
    """Return the shared row cap for one human annotation task."""
    annotation_path = project_root / "configs" / "annotation.yaml"
    if annotation_path.is_file():
        raw = load_yaml(annotation_path)
        return int(raw.get("max_human_annotation_rows", 50))
    extraction_path = project_root / "configs" / "extraction.yaml"
    if extraction_path.is_file():
        extraction = load_yaml(extraction_path)
        return int(extraction.get("max_human_annotation_rows", 50))
    return 50


def load_extraction_config(project_root: Path) -> dict[str, Any]:
    raw = load_yaml(project_root / "configs" / "extraction.yaml")
    chosen = raw.get("chosen_extractor", "TBD")
    cap = load_human_annotation_cap(project_root)
    batch_size = int(raw.get("batch_size", cap))
    return {
        "chosen_extractor": chosen,
        "allowed_extractors": list(raw.get("allowed_extractors") or ["lexical", "ner", "llm", "hybrid"]),
        "packet_seed": int(raw.get("packet_seed", 42)),
        "annotators": list(raw.get("annotators") or ["A", "B"]),
        "batch_size": batch_size,
        "max_human_annotation_rows": cap,
        "annotation_split": str(raw.get("annotation_split") or "dev"),
        "skill_model": str(raw.get("skill_model") or "jjzha/jobbert_skill_extraction"),
        "knowledge_model": str(raw.get("knowledge_model") or "jjzha/jobbert_knowledge_extraction"),
        "hybrid_components": list(raw.get("hybrid_components") or ["skill_ner", "knowledge_ner"]),
        "llm_max_tokens": raw.get("llm_max_tokens", "TBD"),
    }


def require_chosen_extractor(config: Mapping[str, Any], override: str | None = None) -> str:
    chosen = override if override is not None else config.get("chosen_extractor")
    if is_unset(chosen):
        raise ConfigError(
            "configs/extraction.yaml chosen_extractor is TBD. "
            "Phase 0.5 must record the extractor selected on SkillSpan dev "
            "before gold JD requirements can be exported."
        )
    chosen = str(chosen)
    allowed = set(config.get("allowed_extractors") or [])
    if allowed and chosen not in allowed:
        raise ConfigError(f"Unknown extractor {chosen!r}. Expected one of {sorted(allowed)}.")
    return chosen


def split_jd_sentences(jd_text: str) -> list[dict[str, Any]]:
    """Split a job description into sentence records with character offsets."""
    text = jd_text or ""
    sentences: list[dict[str, Any]] = []
    cursor = 0
    parts = _SENTENCE_SPLIT.split(text)
    for index, part in enumerate(parts):
        piece = part.strip()
        if not piece:
            continue
        start = text.find(piece, cursor)
        if start < 0:
            start = cursor
        end = start + len(piece)
        sentences.append({"id": f"s{index}", "text": piece, "start": start, "end": end})
        cursor = end
    if not sentences and text.strip():
        sentences.append({"id": "s0", "text": text.strip(), "start": 0, "end": len(text.strip())})
    return sentences


def requirement_id_for(pair_id: str, start: int, end: int, text: str) -> str:
    digest = hashlib.sha256(f"{pair_id}|{start}|{end}|{text}".encode("utf-8")).hexdigest()[:12]
    return f"{pair_id}::r{digest}"


def spans_to_requirements(
    pair_id: str,
    jd_text: str,
    sentence_spans: Sequence[tuple[Mapping[str, Any], Sequence[Span]]],
) -> list[dict[str, Any]]:
    """Convert sentence-level extractor spans into unique JD requirements."""
    seen: set[tuple[int, int, str]] = set()
    rows: list[dict[str, Any]] = []
    for sentence, spans in sentence_spans:
        base = int(sentence["start"])
        for span in spans:
            start = base + int(span.start)
            end = base + int(span.end)
            key = (start, end, span.text)
            if key in seen or start >= end:
                continue
            seen.add(key)
            rows.append(
                {
                    "pair_id": pair_id,
                    "requirement_id": requirement_id_for(pair_id, start, end, span.text),
                    "requirement_text": span.text,
                    "jd_start": start,
                    "jd_end": end,
                    "jd_text_check": jd_text[start:end] if 0 <= start < end <= len(jd_text) else span.text,
                }
            )
    rows.sort(key=lambda row: (row["jd_start"], row["jd_end"], row["requirement_id"]))
    return rows


def cache_key(extractor: str, jd_id: str, jd_text: str) -> str:
    digest = hashlib.sha256(f"{extractor}\n{jd_id}\n{jd_text}".encode("utf-8")).hexdigest()
    return digest


def load_gold_pairs(project_root: Path) -> pd.DataFrame:
    path = project_root / "data" / "splits" / "pairs.parquet"
    if not path.is_file():
        raise AnnotationError(f"Frozen pairs not found: {path}")
    pairs = pd.read_parquet(path)
    gold = pairs[pairs["gold"].astype(bool)].copy()
    if gold.empty:
        raise AnnotationError("No gold pairs found in data/splits/pairs.parquet.")
    return gold


def assign_annotators(gold: pd.DataFrame, annotators: Sequence[str]) -> dict[str, pd.DataFrame]:
    """Annotator A labels every gold pair; later annotators label the double-annotated subset."""
    if len(annotators) < 2:
        raise AnnotationError("At least two annotator ids are required.")
    assignment = {annotators[0]: gold}
    double = gold[gold["double_annotated"].astype(bool)]
    for annotator in annotators[1:]:
        assignment[annotator] = double
    return assignment


def require_human_row_cap(n_rows: int, cap: int) -> None:
    """Refuse a human annotation task that exceeds the configured row cap."""
    if cap < 1:
        raise AnnotationError("max_human_annotation_rows must be at least 1.")
    if n_rows > cap:
        raise AnnotationError(
            f"Human annotation tasks are capped at {cap} rows; this task has {n_rows}."
        )


def sample_annotation_rows(
    pairs: pd.DataFrame,
    requirements_by_pair: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    n_rows: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Sample at most ``n_rows`` requirements, spreading them across pairs."""
    if n_rows < 1:
        raise AnnotationError("The annotation sample size must be at least 1.")
    rng = random.Random(seed)
    pair_ids = sorted({str(pair_id) for pair_id in pairs["pair_id"].astype(str)})
    rng.shuffle(pair_ids)
    queues: dict[str, list[Mapping[str, Any]]] = {}
    cv_text = {
        str(row.pair_id): str(row.cv_text)
        for row in pairs.itertuples(index=False)
    }
    for pair_id in pair_ids:
        rows = [dict(item) for item in requirements_by_pair.get(pair_id, [])]
        rng.shuffle(rows)
        queues[pair_id] = rows
    chosen: list[dict[str, Any]] = []
    while len(chosen) < n_rows and any(queues[pair_id] for pair_id in pair_ids):
        for pair_id in pair_ids:
            if len(chosen) >= n_rows:
                break
            if not queues[pair_id]:
                continue
            item = queues[pair_id].pop()
            chosen.append(
                {
                    "pair_id": pair_id,
                    "requirement_id": str(item["requirement_id"]),
                    "requirement_text": str(item["requirement_text"]),
                    "cv_text": cv_text[pair_id],
                    "label": "",
                    "evidence_span": "",
                    "added_by_annotator": False,
                }
            )
    if not chosen:
        raise AnnotationError("No requirements were available for the annotation sample.")
    rng.shuffle(chosen)
    return chosen


def write_annotation_sample(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    *,
    seed: int,
    split: str,
    cap: int,
) -> Path:
    require_human_row_cap(len(rows), cap)
    payload = {
        "seed": seed,
        "split": split,
        "n_rows": len(rows),
        "n_pairs": len({str(row["pair_id"]) for row in rows}),
        "max_human_annotation_rows": cap,
        "requirement_ids": [str(row["requirement_id"]) for row in rows],
        "pair_ids": sorted({str(row["pair_id"]) for row in rows}),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def load_annotation_sample(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise AnnotationError(f"Annotation sample not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def build_packet_rows(
    pairs: pd.DataFrame,
    requirements_by_pair: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    seed: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for pair in pairs.itertuples(index=False):
        pair_id = str(pair.pair_id)
        cv_text = str(pair.cv_text)
        for requirement in requirements_by_pair.get(pair_id, []):
            rows.append(
                {
                    "pair_id": pair_id,
                    "requirement_id": str(requirement["requirement_id"]),
                    "requirement_text": str(requirement["requirement_text"]),
                    "cv_text": cv_text,
                    "label": "",
                    "evidence_span": "",
                    "added_by_annotator": False,
                }
            )
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(rows))
    return [rows[int(index)] for index in order]


def write_packet(path_stem: Path, rows: Sequence[Mapping[str, Any]]) -> tuple[Path, Path]:
    jsonl_path = path_stem.with_suffix(".jsonl")
    csv_path = path_stem.with_suffix(".csv")
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps({field: row[field] for field in PACKET_FIELDS}, ensure_ascii=False) + "\n")
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(PACKET_FIELDS))
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row[field] for field in PACKET_FIELDS})
    return jsonl_path, csv_path


def batch_rows(rows: Sequence[Mapping[str, Any]], batch_size: int) -> list[list[Mapping[str, Any]]]:
    if batch_size <= 0:
        raise AnnotationError("batch_size must be positive")
    return [list(rows[start : start + batch_size]) for start in range(0, len(rows), batch_size)] or [[]]


def read_packet(path: Path) -> list[dict[str, Any]]:
    return _read_packet(path)


def packet_annotator_id(path: Path) -> str:
    """Read the annotator id from a packet filename such as ``A_batch01.jsonl``."""
    match = re.match(r"(?:annotator)?([A-Za-z0-9]+)", path.stem)
    if not match:
        raise AnnotationError(f"Cannot read annotator id from packet name: {path.name}")
    return match.group(1)


def original_requirement_ids(rows: Sequence[Mapping[str, Any]]) -> set[str]:
    """Requirement ids that were exported, excluding annotator-added rows."""
    ids: set[str] = set()
    for row in rows:
        if _as_bool(row.get("added_by_annotator")):
            continue
        requirement_id = str(row.get("requirement_id") or "").strip()
        if requirement_id:
            ids.add(requirement_id)
    return ids


def _read_packet(path: Path) -> list[dict[str, Any]]:
    if path.suffix == ".jsonl":
        rows = []
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    rows.append(json.loads(line))
        return rows
    if path.suffix == ".csv":
        with path.open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))
    raise AnnotationError(f"Unsupported packet format: {path}")


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def validate_packet_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    expected_requirement_ids: Iterable[str] | None = None,
) -> list[dict[str, Any]]:
    """Check allowed labels and completeness for one completed packet."""
    cleaned: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, row in enumerate(rows):
        missing = [field for field in PACKET_FIELDS if field not in row]
        if missing:
            raise AnnotationError(f"Packet row {index} is missing fields: {missing}")
        label = str(row.get("label") or "").strip().upper()
        if label not in ALLOWED_LABELS:
            raise AnnotationError(
                f"Packet row {index} has invalid label {row.get('label')!r}. "
                f"Allowed: {ALLOWED_LABELS}."
            )
        requirement_id = str(row["requirement_id"]).strip()
        if not requirement_id:
            raise AnnotationError(f"Packet row {index} has an empty requirement_id.")
        if requirement_id in seen:
            raise AnnotationError(f"Duplicate requirement_id in packet: {requirement_id}")
        seen.add(requirement_id)
        cleaned.append(
            {
                "pair_id": str(row["pair_id"]),
                "requirement_id": requirement_id,
                "requirement_text": str(row["requirement_text"]),
                "cv_text": str(row["cv_text"]),
                "label": label,
                "evidence_span": "" if row.get("evidence_span") is None else str(row.get("evidence_span")),
                "added_by_annotator": _as_bool(row.get("added_by_annotator")),
            }
        )
    if expected_requirement_ids is not None:
        expected = set(expected_requirement_ids)
        missing_ids = sorted(expected - seen)
        if missing_ids:
            raise AnnotationError(
                f"Packet is incomplete; missing {len(missing_ids)} requirement ids, "
                f"for example {missing_ids[:3]}."
            )
    return cleaned


def expected_ids_for_completed_packet(
    completed_path: Path,
    expected_dir: Path,
) -> set[str]:
    """Load original requirement ids from the matching blank packet."""
    candidates = [
        expected_dir / completed_path.name,
        expected_dir / f"{completed_path.stem}.jsonl",
        expected_dir / f"{completed_path.stem}.csv",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return original_requirement_ids(_read_packet(candidate))
    raise AnnotationError(
        f"No matching blank packet for {completed_path.name} in {expected_dir}. "
        "Export packets before import so completeness can be checked."
    )


def import_packets(
    packet_paths: Sequence[Path],
    *,
    expected_dir: Path | None = None,
) -> pd.DataFrame:
    """Validate completed packets and return long-format labels."""
    records: list[dict[str, Any]] = []
    for path in packet_paths:
        annotator_id = packet_annotator_id(path)
        expected_ids = (
            expected_ids_for_completed_packet(path, expected_dir) if expected_dir is not None else None
        )
        rows = validate_packet_rows(_read_packet(path), expected_requirement_ids=expected_ids)
        for row in rows:
            records.append(
                {
                    "annotator_id": annotator_id,
                    "pair_id": row["pair_id"],
                    "requirement_id": row["requirement_id"],
                    "label": row["label"],
                    "evidence": row["evidence_span"],
                }
            )
    if not records:
        raise AnnotationError("No annotation rows were imported.")
    frame = pd.DataFrame(records, columns=list(LONG_FIELDS))
    return frame


def assert_gold_coverage(
    labels: pd.DataFrame,
    gold: pd.DataFrame,
    *,
    annotators: Sequence[str],
) -> None:
    """Require annotator A on every gold pair and later annotators on the double set."""
    assignment = assign_annotators(gold, annotators)
    for annotator, frame in assignment.items():
        expected_pairs = set(frame["pair_id"].astype(str))
        observed = set(labels.loc[labels["annotator_id"] == annotator, "pair_id"].astype(str))
        missing = sorted(expected_pairs - observed)
        if missing:
            raise AnnotationError(
                f"Annotator {annotator} is missing labels for {len(missing)} gold pairs, "
                f"for example {missing[:3]}."
            )


def assert_sample_coverage(
    labels: pd.DataFrame,
    sample: Mapping[str, Any],
    *,
    annotators: Sequence[str],
) -> None:
    """Require every annotator to label the sampled requirement ids."""
    expected = {str(item) for item in sample.get("requirement_ids") or []}
    if not expected:
        raise AnnotationError("The annotation sample has no requirement ids.")
    for annotator in annotators:
        observed = set(
            labels.loc[labels["annotator_id"] == annotator, "requirement_id"].astype(str)
        )
        missing = sorted(expected - observed)
        if missing:
            raise AnnotationError(
                f"Annotator {annotator} is missing {len(missing)} sampled requirement ids, "
                f"for example {missing[:3]}."
            )


def write_gap_labels(frame: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    return path


def cohens_kappa(labels_a: Sequence[str], labels_b: Sequence[str]) -> float:
    """Cohen's kappa for two aligned label sequences."""
    if len(labels_a) != len(labels_b):
        raise AnnotationError("Kappa requires equally long label lists.")
    n = len(labels_a)
    if n == 0:
        raise AnnotationError("Kappa requires at least one double-annotated item.")
    agree = sum(left == right for left, right in zip(labels_a, labels_b))
    po = agree / n
    counts_a = Counter(labels_a)
    counts_b = Counter(labels_b)
    labels = sorted(set(counts_a) | set(counts_b) | set(ALLOWED_LABELS))
    pe = sum((counts_a[label] / n) * (counts_b[label] / n) for label in labels)
    if pe == 1.0:
        return 1.0 if po == 1.0 else 0.0
    return float((po - pe) / (1.0 - pe))


def confusion_matrix(labels_a: Sequence[str], labels_b: Sequence[str]) -> dict[str, dict[str, int]]:
    matrix = {left: {right: 0 for right in ALLOWED_LABELS} for left in ALLOWED_LABELS}
    for left, right in zip(labels_a, labels_b):
        if left not in matrix or right not in matrix[left]:
            raise AnnotationError(f"Unexpected labels in confusion matrix: {left!r}, {right!r}")
        matrix[left][right] += 1
    return matrix


def agreement_report(
    labels: pd.DataFrame,
    *,
    annotator_a: str,
    annotator_b: str,
    double_requirement_ids: Iterable[str] | None = None,
    double_pair_ids: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Agreement on items labelled by both annotators."""
    left = labels[labels["annotator_id"] == annotator_a][
        ["requirement_id", "pair_id", "label", "evidence"]
    ].rename(columns={"label": "label_a", "evidence": "evidence_a"})
    right = labels[labels["annotator_id"] == annotator_b][
        ["requirement_id", "label", "evidence"]
    ].rename(columns={"label": "label_b", "evidence": "evidence_b"})
    merged = left.merge(right, on="requirement_id", how="inner")
    if double_pair_ids is not None:
        allowed_pairs = set(double_pair_ids)
        merged = merged[merged["pair_id"].astype(str).isin(allowed_pairs)]
    if double_requirement_ids is not None:
        allowed = set(double_requirement_ids)
        merged = merged[merged["requirement_id"].isin(allowed)]
    if merged.empty:
        raise AnnotationError("No overlapping double-annotated requirement ids.")
    labels_a = merged["label_a"].astype(str).tolist()
    labels_b = merged["label_b"].astype(str).tolist()
    n = len(merged)
    percent = float(sum(a == b for a, b in zip(labels_a, labels_b)) / n)
    disagreements = merged[merged["label_a"] != merged["label_b"]].copy()
    return {
        "annotator_a": annotator_a,
        "annotator_b": annotator_b,
        "n_double": n,
        "percent_agreement": percent,
        "cohens_kappa": cohens_kappa(labels_a, labels_b),
        "confusion_matrix": confusion_matrix(labels_a, labels_b),
        "n_disagreements": int(len(disagreements)),
        "disagreements": disagreements.to_dict(orient="records"),
    }


def write_agreement_artifacts(report: Mapping[str, Any], output_dir: Path) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "gap_agreement.json"
    matrix_path = output_dir / "gap_confusion_matrix.csv"
    adjudication_path = output_dir / "gap_adjudication.csv"
    summary = {key: value for key, value in report.items() if key != "disagreements"}
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    matrix = report["confusion_matrix"]
    with matrix_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["annotator_a\\annotator_b", *ALLOWED_LABELS])
        for label in ALLOWED_LABELS:
            writer.writerow([label, *[matrix[label][other] for other in ALLOWED_LABELS]])
    fieldnames = ["pair_id", "requirement_id", "label_a", "label_b", "evidence_a", "evidence_b"]
    with adjudication_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in report["disagreements"]:
            writer.writerow({field: row.get(field, "") for field in fieldnames})
    return {
        "summary": summary_path,
        "confusion_matrix": matrix_path,
        "adjudication": adjudication_path,
    }


def packet_forbidden_fields(row: Mapping[str, Any]) -> list[str]:
    """Return packet keys that would leak tier or model metadata."""
    forbidden = {
        "tier",
        "similarity",
        "split",
        "extractor",
        "model",
        "prediction",
        "span_type",
        "gold",
        "double_annotated",
    }
    return sorted(key for key in row if key in forbidden)

"""SkillSpan span and token metrics with bootstrap confidence intervals.

Serves: RO1 | Phase 0.5.

*Strict span F1* counts a prediction as correct only when start, end, and type
all match a gold span. *Relaxed span F1* counts a same-type overlap as a match.
*Token F1* scores BIO-style labels on whitespace tokens. A *bootstrap 95% CI*
resamples sentences with replacement and reports the 2.5 and 97.5 percentiles
of the metric.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from qgen.extraction.normalise import offsets_for, sentence_tokens
from qgen.extraction.schema import SPAN_TYPES, Span, sentence_id, sentence_text, spans_from_gold

BOOTSTRAP_N = 1000
BOOTSTRAP_SEED = 42


def _prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def _strict_counts(gold: Sequence[Span], pred: Sequence[Span], span_type: str | None) -> tuple[int, int, int]:
    gold_keys = {(s.start, s.end, s.type) for s in gold if span_type is None or s.type == span_type}
    pred_keys = {(s.start, s.end, s.type) for s in pred if span_type is None or s.type == span_type}
    tp = len(gold_keys & pred_keys)
    return tp, len(pred_keys) - tp, len(gold_keys) - tp


def _overlap(left: Span, right: Span) -> bool:
    return left.start < right.end and right.start < left.end


def _relaxed_counts(gold: Sequence[Span], pred: Sequence[Span], span_type: str | None) -> tuple[int, int, int]:
    gold_items = [s for s in gold if span_type is None or s.type == span_type]
    pred_items = [s for s in pred if span_type is None or s.type == span_type]
    used_gold: set[int] = set()
    tp = 0
    for predicted in pred_items:
        match = None
        for index, gold_span in enumerate(gold_items):
            if index in used_gold:
                continue
            if predicted.type == gold_span.type and _overlap(predicted, gold_span):
                match = index
                break
        if match is None:
            continue
        used_gold.add(match)
        tp += 1
    return tp, len(pred_items) - tp, len(gold_items) - tp


def _token_labels(text: str, spans: Sequence[Span], tokens: Sequence[str] | None) -> dict[str, list[str]]:
    token_list = sentence_tokens(text, tokens)
    offsets = offsets_for(text, token_list)
    labels = {span_type: ["O"] * len(token_list) for span_type in SPAN_TYPES}
    for span in spans:
        if span.type not in labels:
            continue
        first = True
        for index, (start, end) in enumerate(offsets):
            if start < span.end and end > span.start:
                labels[span.type][index] = "B" if first else "I"
                first = False
    return labels


def _token_counts(
    text: str,
    gold: Sequence[Span],
    pred: Sequence[Span],
    tokens: Sequence[str] | None,
    span_type: str | None,
) -> tuple[int, int, int]:
    gold_labels = _token_labels(text, gold, tokens)
    pred_labels = _token_labels(text, pred, tokens)
    types = SPAN_TYPES if span_type is None else (span_type,)
    tp = fp = fn = 0
    for current in types:
        for gold_tag, pred_tag in zip(gold_labels[current], pred_labels[current]):
            gold_pos = gold_tag != "O"
            pred_pos = pred_tag != "O"
            if gold_pos and pred_pos:
                tp += 1
            elif pred_pos:
                fp += 1
            elif gold_pos:
                fn += 1
    return tp, fp, fn


def score_sentences(
    sentences: Sequence[Mapping[str, Any]],
    predictions: Sequence[Sequence[Span]],
) -> dict[str, Any]:
    """Micro-average metrics overall and per SKILL/KNOWLEDGE."""
    if len(sentences) != len(predictions):
        raise ValueError("predictions must align with sentences")
    buckets = {
        "strict": {None: [0, 0, 0], "SKILL": [0, 0, 0], "KNOWLEDGE": [0, 0, 0]},
        "relaxed": {None: [0, 0, 0], "SKILL": [0, 0, 0], "KNOWLEDGE": [0, 0, 0]},
        "token": {None: [0, 0, 0], "SKILL": [0, 0, 0], "KNOWLEDGE": [0, 0, 0]},
    }
    per_sentence: list[dict[str, Any]] = []
    for sentence, pred in zip(sentences, predictions):
        gold = spans_from_gold(sentence)
        text = sentence_text(sentence)
        row: dict[str, Any] = {"id": sentence_id(sentence, len(per_sentence))}
        for span_type in (None, "SKILL", "KNOWLEDGE"):
            for kind, counter in (
                ("strict", _strict_counts),
                ("relaxed", _relaxed_counts),
            ):
                tp, fp, fn = counter(gold, pred, span_type)
                bucket = buckets[kind][span_type]
                bucket[0] += tp
                bucket[1] += fp
                bucket[2] += fn
            tp, fp, fn = _token_counts(text, gold, pred, sentence.get("tokens"), span_type)
            bucket = buckets["token"][span_type]
            bucket[0] += tp
            bucket[1] += fp
            bucket[2] += fn
        per_sentence.append(row)

    metrics: dict[str, Any] = {}
    for kind, by_type in buckets.items():
        for span_type, counts in by_type.items():
            label = "overall" if span_type is None else span_type
            metrics[f"{kind}_{label}"] = _prf(*counts)
    return {"metrics": metrics, "n_sentences": len(sentences)}


def _metric_f1_from_indices(
    sentences: Sequence[Mapping[str, Any]],
    predictions: Sequence[Sequence[Span]],
    indices: Sequence[int],
    key: str,
) -> float:
    sample_s = [sentences[i] for i in indices]
    sample_p = [predictions[i] for i in indices]
    return float(score_sentences(sample_s, sample_p)["metrics"][key]["f1"])


def bootstrap_ci(
    sentences: Sequence[Mapping[str, Any]],
    predictions: Sequence[Sequence[Span]],
    *,
    n_boot: int = BOOTSTRAP_N,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, dict[str, float]]:
    """Sentence-level bootstrap percentile intervals for each F1 key."""
    keys = [
        f"{kind}_{label}"
        for kind in ("strict", "relaxed", "token")
        for label in ("overall", "SKILL", "KNOWLEDGE")
    ]
    point = score_sentences(sentences, predictions)["metrics"]
    rng = np.random.default_rng(seed)
    n = len(sentences)
    draws = {key: [] for key in keys}
    if n == 0:
        return {key: {"f1": 0.0, "ci_low": 0.0, "ci_high": 0.0} for key in keys}
    for _ in range(n_boot):
        indices = rng.integers(0, n, size=n)
        scored = score_sentences([sentences[i] for i in indices], [predictions[i] for i in indices])
        for key in keys:
            draws[key].append(float(scored["metrics"][key]["f1"]))
    intervals = {}
    for key in keys:
        values = np.asarray(draws[key], dtype=np.float64)
        intervals[key] = {
            "f1": float(point[key]["f1"]),
            "precision": float(point[key]["precision"]),
            "recall": float(point[key]["recall"]),
            "ci_low": float(np.quantile(values, 0.025)),
            "ci_high": float(np.quantile(values, 0.975)),
        }
    return intervals


def metrics_rows(intervals: Mapping[str, Mapping[str, float]]) -> list[dict[str, Any]]:
    rows = []
    for key, values in intervals.items():
        kind, label = key.split("_", 1)
        rows.append(
            {
                "match": kind,
                "label": label,
                "precision": values["precision"],
                "recall": values["recall"],
                "f1": values["f1"],
                "ci_low": values["ci_low"],
                "ci_high": values["ci_high"],
            }
        )
    return rows


def write_metrics_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    fieldnames = ["match", "label", "precision", "recall", "f1", "ci_low", "ci_high"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_predictions(
    path: Path,
    sentences: Sequence[Mapping[str, Any]],
    predictions: Sequence[Sequence[Span]],
) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for sentence, spans in zip(sentences, predictions):
            handle.write(
                json.dumps(
                    {
                        "id": sentence.get("id"),
                        "text": sentence_text(sentence),
                        "gold": [span.as_dict() for span in spans_from_gold(sentence)],
                        "pred": [span.as_dict() for span in spans],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def load_skillspan_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows

"""Redundancy calibration sampling, label import, and threshold fitting.

Serves: RO2, RO4-ii | Phase 2.6.

Calibration uses same-dimension question pairs from development pools.
Annotators see two questions and a blank label. Cosine scores, arm names, and
pool variants are hidden. A *positive* label means the two questions are
redundant: they ask essentially the same thing.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from qgen.data.annotations import load_human_annotation_cap
from qgen.diversity.redundancy import EmbeddingCache, load_redundancy_config
from qgen.evaluation.metrics import DIMENSIONS, cosine_similarity
from qgen.evaluation.stats import bootstrap_ci

ALLOWED_LABELS = ("redundant", "not_redundant")
PACKET_FIELDS = ("item_id", "question_a", "question_b", "label")
HIDDEN_FIELDS = ("cosine", "dimension", "band", "arm", "variant", "pair_id")


class CalibrationError(ValueError):
    """Raised when calibration pools, packets, or labels are invalid."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def cosine_band(score: float, edges: Sequence[float]) -> str:
    cuts = [0.0, *[float(item) for item in edges], 1.01]
    for index in range(len(cuts) - 1):
        low, high = cuts[index], cuts[index + 1]
        if low <= float(score) < high:
            return f"[{low:.2f},{high:.2f})"
    return f"[{cuts[-2]:.2f},1.00]"


def load_pool_questions(pool_dir: Path) -> list[dict[str, Any]]:
    """Read generated pool JSONL files. Each row needs text and dimension."""
    rows: list[dict[str, Any]] = []
    files = sorted(Path(pool_dir).glob("*.jsonl"))
    if not files:
        raise CalibrationError(f"No pool JSONL files in {pool_dir}.")
    for path in files:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            payload = json.loads(line)
            pair_id = str(payload.get("pair_id") or path.stem)
            variant = str(payload.get("variant") or "")
            questions = payload.get("questions") or []
            for index, item in enumerate(questions):
                if isinstance(item, Mapping):
                    text = str(item.get("text") or "").strip()
                    dimension = item.get("dimension")
                else:
                    text = str(item).strip()
                    dimension = None
                if not text or dimension not in DIMENSIONS:
                    continue
                rows.append(
                    {
                        "pair_id": pair_id,
                        "variant": variant,
                        "question_id": f"{pair_id}:{index}",
                        "text": text,
                        "dimension": str(dimension),
                    }
                )
    if not rows:
        raise CalibrationError("Pools contain no labelled questions.")
    return rows


def same_dimension_pairs(
    questions: Sequence[Mapping[str, Any]],
    cache: EmbeddingCache,
    *,
    bands: Sequence[float],
) -> list[dict[str, Any]]:
    """Build unordered same-dimension pairs within each CV-JD pool."""
    by_pool: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for item in questions:
        by_pool[str(item["pair_id"])].append(item)
    pairs: list[dict[str, Any]] = []
    for pool_id, items in by_pool.items():
        texts = [str(item["text"]) for item in items]
        vectors = cache.encode(texts)
        for left in range(len(items)):
            for right in range(left + 1, len(items)):
                if items[left]["dimension"] != items[right]["dimension"]:
                    continue
                score = cosine_similarity(vectors[left], vectors[right])
                first, second = items[left], items[right]
                if str(first["question_id"]) > str(second["question_id"]):
                    first, second = second, first
                pairs.append(
                    {
                        "pool_pair_id": pool_id,
                        "question_a_id": first["question_id"],
                        "question_b_id": second["question_id"],
                        "question_a": first["text"],
                        "question_b": second["text"],
                        "dimension": first["dimension"],
                        "cosine": float(score),
                        "band": cosine_band(score, bands),
                    }
                )
    return pairs


def stratified_sample(
    pairs: Sequence[Mapping[str, Any]],
    *,
    n: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Sample about ``n`` pairs, spreading across dimension and cosine band."""
    if n < 1:
        raise CalibrationError("Calibration sample size must be positive.")
    rng = random.Random(seed)
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for item in pairs:
        buckets[(str(item["dimension"]), str(item["band"]))].append(dict(item))
    for bucket in buckets.values():
        rng.shuffle(bucket)
    keys = sorted(buckets)
    chosen: list[dict[str, Any]] = []
    while len(chosen) < min(n, len(pairs)) and any(buckets[key] for key in keys):
        for key in keys:
            if len(chosen) >= n:
                break
            if buckets[key]:
                chosen.append(buckets[key].pop())
    rng.shuffle(chosen)
    for index, item in enumerate(chosen, start=1):
        item["item_id"] = f"r{index:04d}"
    return chosen


def human_packet_rows(sample: Sequence[Mapping[str, Any]], *, cap: int) -> list[dict[str, str]]:
    """Return a blinded labelling table of at most ``cap`` rows."""
    if cap < 1:
        raise CalibrationError("Human export cap must be positive.")
    rows = []
    for item in list(sample)[:cap]:
        rows.append(
            {
                "item_id": str(item["item_id"]),
                "question_a": str(item["question_a"]),
                "question_b": str(item["question_b"]),
                "label": "",
            }
        )
    leaked = [field for field in HIDDEN_FIELDS if any(field in row for row in rows)]
    if leaked:
        raise CalibrationError(f"Human packet leaked hidden fields: {leaked}.")
    return rows


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def read_label_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise CalibrationError(f"{path} is empty.")
    return [{key: str(row.get(key) or "") for key in row} for row in rows]


def import_redundancy_labels(
    packet_paths: Mapping[str, Path],
    expected_ids: Sequence[str],
) -> pd.DataFrame:
    """Validate completed packets and return long-format labels."""
    expected = [str(item) for item in expected_ids]
    records: list[dict[str, str]] = []
    for annotator, path in packet_paths.items():
        rows = read_label_csv(path)
        seen: set[str] = set()
        for row in rows:
            item_id = str(row.get("item_id") or "")
            label = str(row.get("label") or "").strip()
            if item_id not in expected:
                raise CalibrationError(f"{path} has unknown item_id {item_id!r}.")
            if item_id in seen:
                raise CalibrationError(f"{path} repeats item_id {item_id}.")
            if label not in ALLOWED_LABELS:
                raise CalibrationError(
                    f"{path} item {item_id} has label {label!r}; "
                    f"allowed: {ALLOWED_LABELS}."
                )
            seen.add(item_id)
            records.append({"annotator_id": str(annotator), "item_id": item_id, "label": label})
        missing = [item_id for item_id in expected if item_id not in seen]
        if missing:
            raise CalibrationError(f"{path} is missing labels for {missing[:5]}.")
    return pd.DataFrame.from_records(records)


def adjudicate_labels(labels: pd.DataFrame) -> pd.DataFrame:
    """Keep agreed labels. Disagreements need an adjudicated file later."""
    wide = labels.pivot(index="item_id", columns="annotator_id", values="label")
    rows = []
    disagreements = []
    for item_id, row in wide.iterrows():
        values = [str(row[column]) for column in wide.columns if pd.notna(row[column])]
        if len(set(values)) == 1:
            rows.append({"item_id": str(item_id), "label": values[0], "source": "agreed"})
        else:
            disagreements.append(str(item_id))
    if disagreements:
        raise CalibrationError(
            "Annotators disagree on "
            f"{len(disagreements)} items. Write data/annotations/redundancy_adjudicated.csv."
        )
    return pd.DataFrame(rows)


def _binary(labels: Sequence[str]) -> np.ndarray:
    return np.asarray([1 if item == "redundant" else 0 for item in labels], dtype=int)


def precision_recall_f1(y_true: Sequence[int], y_pred: Sequence[int]) -> dict[str, float]:
    truth = np.asarray(list(y_true), dtype=int)
    pred = np.asarray(list(y_pred), dtype=int)
    tp = int(np.sum((truth == 1) & (pred == 1)))
    fp = int(np.sum((truth == 0) & (pred == 1)))
    fn = int(np.sum((truth == 1) & (pred == 0)))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 0.0 if precision + recall == 0.0 else 2 * precision * recall / (precision + recall)
    return {"precision": float(precision), "recall": float(recall), "f1": float(f1), "n": len(truth)}


def candidate_thresholds(scores: Sequence[float]) -> list[float]:
    values = sorted({round(float(score), 6) for score in scores})
    if not values:
        raise CalibrationError("Threshold fitting needs similarity scores.")
    # Include a point below the minimum so the classifier can mark every pair redundant.
    return [max(0.0, values[0] - 1e-6), *values]


def best_f1_threshold(scores: Sequence[float], labels: Sequence[str]) -> dict[str, float]:
    """Choose the threshold with the highest F1. Ties keep the higher tau."""
    y_true = _binary(labels)
    best = {"tau": 1.0, "f1": -1.0, "precision": 0.0, "recall": 0.0}
    for tau in candidate_thresholds(scores):
        y_pred = [1 if float(score) > float(tau) else 0 for score in scores]
        metrics = precision_recall_f1(y_true, y_pred)
        if metrics["f1"] > best["f1"] or (metrics["f1"] == best["f1"] and tau > best["tau"]):
            best = {"tau": float(tau), **metrics}
    return best


def shrink_threshold(raw_tau: float, global_tau: float, n_d: int, k: float) -> float:
    if n_d < 0 or k < 0:
        raise CalibrationError("Shrinkage counts must be non-negative.")
    weight = n_d / (n_d + k) if (n_d + k) else 0.0
    return float(weight * raw_tau + (1.0 - weight) * global_tau)


def _tau_statistic(scores: np.ndarray, labels: Sequence[str]) -> Any:
    def statistic(sample: np.ndarray) -> float:
        chosen = [int(index) for index in sample]
        return float(
            best_f1_threshold([float(scores[index]) for index in chosen], [labels[index] for index in chosen])[
                "tau"
            ]
        )

    return statistic


def fit_thresholds(
    rows: Sequence[Mapping[str, Any]],
    *,
    shrinkage_k: float,
    n_draws: int,
    seed: int,
) -> dict[str, Any]:
    """Fit global and adaptive thresholds from labelled calibration pairs."""
    if not rows:
        raise CalibrationError("Threshold fitting needs labelled rows.")
    scores = [float(item["cosine"]) for item in rows]
    labels = [str(item["label"]) for item in rows]
    if any(label not in ALLOWED_LABELS for label in labels):
        raise CalibrationError("Fitting labels must be redundant or not_redundant.")
    global_fit = best_f1_threshold(scores, labels)
    index = np.arange(len(rows), dtype=float)
    global_ci = bootstrap_ci(
        index,
        statistic=_tau_statistic(np.asarray(scores, dtype=float), labels),
        n_draws=n_draws,
        seed=seed,
    )
    adaptive: dict[str, Any] = {}
    table: list[dict[str, Any]] = []
    for dimension in DIMENSIONS:
        subset = [item for item in rows if str(item["dimension"]) == dimension]
        n_d = len(subset)
        if n_d:
            raw = best_f1_threshold(
                [float(item["cosine"]) for item in subset],
                [str(item["label"]) for item in subset],
            )
            dim_scores = np.asarray([float(item["cosine"]) for item in subset], dtype=float)
            dim_labels = [str(item["label"]) for item in subset]
            dim_ci = bootstrap_ci(
                np.arange(n_d, dtype=float),
                statistic=_tau_statistic(dim_scores, dim_labels),
                n_draws=n_draws,
                seed=seed,
            )
            raw_tau = float(raw["tau"])
        else:
            raw = {"tau": global_fit["tau"], "f1": 0.0, "precision": 0.0, "recall": 0.0}
            dim_ci = {"estimate": global_fit["tau"], "ci_low": global_fit["tau"], "ci_high": global_fit["tau"]}
            raw_tau = float(global_fit["tau"])
        shrunk = shrink_threshold(raw_tau, float(global_fit["tau"]), n_d, float(shrinkage_k))
        adaptive[dimension] = {
            "tau_raw": raw_tau,
            "tau": shrunk,
            "n": n_d,
            "weight": (n_d / (n_d + float(shrinkage_k))) if (n_d + float(shrinkage_k)) else 0.0,
            "bootstrap": dim_ci,
        }
        for mode, tau in (("fixed", float(global_fit["tau"])), ("adaptive", shrunk)):
            eval_rows = subset or list(rows)
            y_true = _binary([str(item["label"]) for item in eval_rows])
            y_pred = [1 if float(item["cosine"]) > tau else 0 for item in eval_rows]
            metrics = precision_recall_f1(y_true, y_pred)
            table.append(
                {
                    "dimension": dimension,
                    "mode": mode,
                    "tau": tau,
                    "n": len(eval_rows),
                    **metrics,
                }
            )
    return {
        "global_tau": float(global_fit["tau"]),
        "global_fit": global_fit,
        "global_bootstrap": global_ci,
        "adaptive": adaptive,
        "precision_recall_table": table,
        "n_labels": len(rows),
        "shrinkage_k": float(shrinkage_k),
    }


def write_thresholds(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(yaml.safe_dump(dict(payload), sort_keys=False), encoding="utf-8")


def planned_human_rows(project_root: Path, config: Mapping[str, Any] | None = None) -> int:
    settings = dict(config or load_redundancy_config(project_root))
    cap = load_human_annotation_cap(project_root)
    requested = int(settings.get("human_export_rows") or cap)
    return min(requested, cap)


def require_dev_split(split: str) -> None:
    if split != "dev":
        raise CalibrationError("Redundancy calibration may use the dev split only.")

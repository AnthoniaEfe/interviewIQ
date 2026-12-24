"""Gold-set gap evaluation and small dev-only grid search.

Serves: RO1, RO4-i | Phase 2.3.

Gold labels are STRENGTH / PARTIAL / GAP. *Macro-F1* averages F1 across those
three classes. *GAP recall* is the share of true GAP rows that the method also
labels GAP. Bootstrap intervals resample pairs, not individual requirements.
This step must not read test-gold labels.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from qgen.data.annotations import ALLOWED_LABELS, cohens_kappa, confusion_matrix
from qgen.evaluation.stats import bootstrap_ci
from qgen.gap.base import GapInput, Requirement
from qgen.gap.matrix import GapMatrix

GOLD_LABELS_NAME = "gap_labels.parquet"
ADJUDICATED_NAMES = ("adjudicated", "gold", "A")


class GapEvalError(RuntimeError):
    """Raised when gold evaluation cannot run."""


def require_dev_split(split: str) -> None:
    if split != "dev":
        raise GapEvalError(
            "Phase 2.3 may evaluate gold labels on the dev split only. "
            "test-gold is reserved for Phase 2.9."
        )


def load_adjudicated_labels(root: Path) -> pd.DataFrame:
    path = Path(root) / "data" / "annotations" / GOLD_LABELS_NAME
    if not path.is_file():
        raise GapEvalError(
            f"Adjudicated gold labels not found: {path}. "
            "Phase 0.6 annotation and adjudication must finish before gold evaluation."
        )
    frame = pd.read_parquet(path)
    if "label" not in frame.columns or "requirement_id" not in frame.columns:
        raise GapEvalError("gap_labels.parquet must contain requirement_id and label.")
    if "annotator_id" in frame.columns:
        for name in ADJUDICATED_NAMES:
            subset = frame[frame["annotator_id"].astype(str) == name]
            if not subset.empty:
                return subset.copy()
    return frame.copy()


def gold_dev_pair_ids(pairs: pd.DataFrame) -> list[str]:
    gold = pairs[(pairs["split"] == "dev") & (pairs["gold"].astype(bool))]
    return sorted(gold["pair_id"].astype(str).tolist())


def _prf(y_true: Sequence[str], y_pred: Sequence[str], label: str) -> dict[str, float]:
    tp = sum(t == label and p == label for t, p in zip(y_true, y_pred))
    fp = sum(t != label and p == label for t, p in zip(y_true, y_pred))
    fn = sum(t == label and p != label for t, p in zip(y_true, y_pred))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "support": float(tp + fn)}


def restrict_labels_to_pairs(labels: pd.DataFrame, pair_ids: Sequence[str]) -> pd.DataFrame:
    allowed = set(pair_ids)
    subset = labels[labels["pair_id"].astype(str).isin(allowed)].copy()
    leaked = set(labels["pair_id"].astype(str)) - allowed
    if leaked:
        # Test-gold rows may exist in a later combined file. Phase 2.3 drops them.
        subset.attrs["dropped_non_dev_pairs"] = sorted(leaked)
    return subset


def _pooled_metrics(y_true: Sequence[str], y_pred: Sequence[str]) -> dict[str, float]:
    per_class = {label: _prf(y_true, y_pred, label) for label in ALLOWED_LABELS}
    return {
        "macro_f1": float(np.mean([per_class[label]["f1"] for label in ALLOWED_LABELS])),
        "gap_recall": per_class["GAP"]["recall"],
        "kappa": cohens_kappa(list(y_true), list(y_pred)) if y_true else 0.0,
    }


def _bootstrap_over_pairs(
    pair_rows: Mapping[str, list[tuple[str, str]]],
    *,
    n_draws: int,
    seed: int,
) -> dict[str, dict[str, float]]:
    pair_ids = sorted(pair_rows)
    if not pair_ids:
        raise GapEvalError("Bootstrap over pairs needs at least one pair.")

    def _resample_stat(stat_name: str) -> dict[str, float]:
        def statistic(sample: np.ndarray) -> float:
            truths: list[str] = []
            preds: list[str] = []
            for raw in sample:
                pair_id = pair_ids[int(raw)]
                for truth, pred in pair_rows[pair_id]:
                    truths.append(truth)
                    preds.append(pred)
            return _pooled_metrics(truths, preds)[stat_name]

        # Resample pair indices, then recompute pooled gold metrics.
        indices = np.arange(len(pair_ids), dtype=float)
        return bootstrap_ci(indices, statistic=statistic, n_draws=n_draws, seed=seed)

    return {name: _resample_stat(name) for name in ("macro_f1", "gap_recall", "kappa")}


def score_predictions(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    pair_ids: Sequence[str],
    *,
    n_draws: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    if not (len(y_true) == len(y_pred) == len(pair_ids)):
        raise GapEvalError("Gold scoring inputs must be aligned.")
    if not y_true:
        raise GapEvalError("Gold scoring needs at least one labelled requirement.")
    per_class = {label: _prf(y_true, y_pred, label) for label in ALLOWED_LABELS}
    pooled = _pooled_metrics(y_true, y_pred)
    pair_rows: dict[str, list[tuple[str, str]]] = {}
    for pair_id, truth, pred in zip(pair_ids, y_true, y_pred):
        pair_rows.setdefault(str(pair_id), []).append((truth, pred))
    intervals = _bootstrap_over_pairs(pair_rows, n_draws=n_draws, seed=seed)
    width = intervals["macro_f1"]["ci_high"] - intervals["macro_f1"]["ci_low"]
    return {
        "n_rows": len(y_true),
        "n_pairs": len(pair_rows),
        "per_class": per_class,
        "macro_f1": pooled["macro_f1"],
        "gap_recall": pooled["gap_recall"],
        "kappa": pooled["kappa"],
        "confusion_matrix": confusion_matrix(list(y_true), list(y_pred)),
        "bootstrap_macro_f1": intervals["macro_f1"],
        "bootstrap_gap_recall": intervals["gap_recall"],
        "bootstrap_kappa": intervals["kappa"],
        "ci_width": width,
        "overfitting_risk": True,
        "overfitting_note": (
            "dev-gold has few pairs, so threshold search can overfit. "
            "Report CI widths and do not treat the best grid cell as a confirmed gain."
        ),
    }


def align_matrix_to_gold(matrix: GapMatrix, gold: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    wanted = gold[gold["pair_id"].astype(str) == matrix.pair_id]
    by_id = {row.requirement_id: row.label for row in matrix.rows}
    y_true: list[str] = []
    y_pred: list[str] = []
    pair_ids: list[str] = []
    for row in wanted.itertuples(index=False):
        req_id = str(row.requirement_id)
        if req_id not in by_id:
            continue
        y_true.append(str(row.label))
        y_pred.append(by_id[req_id])
        pair_ids.append(matrix.pair_id)
    return y_true, y_pred, pair_ids


def build_grid(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return a small, documented grid. The total must stay at most 30."""
    grids = [
        {
            "method": "lexical",
            "lexical.variant": variant,
            "lexical.strength_threshold": strength,
            "lexical.partial_threshold": partial,
        }
        for variant in ("tfidf", "bm25")
        for strength in (0.25, 0.40)
        for partial in (0.10, 0.20)
        if partial <= strength
    ]
    grids.extend(
        {
            "method": "embedding",
            "embedding.strength_threshold": strength,
            "embedding.partial_threshold": partial,
        }
        for strength in (0.55, 0.70)
        for partial in (0.30, 0.45)
        if partial <= strength
    )
    # User-supplied initial calibration cells. High cut-offs prioritise
    # avoiding false-positive STRENGTH labels. They are search candidates only.
    grids.append(
        {
            "method": "lexical",
            "lexical.variant": "tfidf",
            "lexical.strength_threshold": 0.75,
            "lexical.partial_threshold": 0.40,
        }
    )
    grids.append(
        {
            "method": "embedding",
            "embedding.strength_threshold": 0.82,
            "embedding.partial_threshold": 0.68,
        }
    )
    grids.extend(
        {
            "method": "hybrid",
            "hybrid.band_low": low,
            "hybrid.band_high": high,
            "hybrid.partial_threshold": partial,
            "lexical.variant": variant,
            "lexical.strength_threshold": high,
            "lexical.partial_threshold": partial,
        }
        for variant in ("tfidf", "bm25")
        for low, partial, high in ((0.10, 0.15, 0.30), (0.15, 0.20, 0.40), (0.20, 0.25, 0.45))
    )
    grids.append({"method": "llm"})
    limit = int((config.get("eval") or {}).get("max_grid_configs") or 30)
    if len(grids) > limit:
        raise GapEvalError(f"Grid has {len(grids)} configs; the Phase 2.3 cap is {limit}.")
    return grids


def apply_grid_cell(base: Mapping[str, Any], cell: Mapping[str, Any]) -> dict[str, Any]:
    merged = json.loads(json.dumps(base))
    for key, value in cell.items():
        if key == "method":
            continue
        block, field = key.split(".", 1)
        merged.setdefault(block, {})[field] = value
    return merged


def pair_from_row(row: Any, requirements: Sequence[Mapping[str, Any]]) -> GapInput:
    return GapInput(
        pair_id=str(row.pair_id),
        cv_text=str(row.cv_text_llm),
        jd_text=str(row.jd_text_llm),
        requirements=[
            Requirement(str(item["requirement_id"]), str(item["requirement_text"]))
            for item in requirements
        ],
    )


def write_json(path: Path, payload: Mapping[str, Any] | list[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def load_selection_rule(root: Path) -> dict[str, Any]:
    path = Path(root) / "docs" / "preregistration_phase2.md"
    if not path.is_file():
        raise GapEvalError(
            "docs/preregistration_phase2.md is required before applying the gap-method selection rule."
        )
    text = path.read_text(encoding="utf-8")
    marker = "```yaml\nselection_rule:"
    start = text.find(marker)
    if start < 0:
        raise GapEvalError(
            "The Phase 2 preregistration must contain a YAML selection_rule block before method choice."
        )
    block = text[start + len("```yaml\n") :]
    end = block.find("```")
    if end < 0:
        raise GapEvalError("The preregistration selection_rule YAML block is not closed.")
    import yaml

    payload = yaml.safe_load(block[:end])
    rule = payload.get("selection_rule") if isinstance(payload, dict) else None
    if not isinstance(rule, dict) or not rule.get("primary"):
        raise GapEvalError("selection_rule.primary is required in the preregistration.")
    return rule


def select_gap_method(rows: Sequence[Mapping[str, Any]], rule: Mapping[str, Any]) -> dict[str, Any]:
    if not rows:
        raise GapEvalError("Selection needs at least one scored grid cell.")
    primary = str(rule["primary"])
    maximize = bool(rule.get("maximize", True))
    tie_break = [str(item) for item in (rule.get("tie_break") or [])]

    def sort_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
        primary_value = float(row[primary])
        keys: list[Any] = [primary_value if maximize else -primary_value]
        for item in tie_break:
            reverse = item.startswith("-")
            name = item[1:] if reverse else item
            value = float(row.get(name) or 0.0)
            keys.append(-value if reverse else value)
        return tuple(keys)

    ranked = sorted(rows, key=sort_key, reverse=True)
    winner = dict(ranked[0])
    winner["selection_rule"] = dict(rule)
    winner["n_candidates"] = len(rows)
    return winner

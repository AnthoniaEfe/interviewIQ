"""JobFit validation check for gap-derived fit scores.

Serves: RO1, RO4-i | Phase 2.3.

Each gap matrix is mapped to a scalar
``fit = sum(w_label * importance) / sum(importance)`` with
``w = {STRENGTH: 1, PARTIAL: 0.5, GAP: 0}``. The scalar is compared with
JobFit ``skills_match``, ``experience_level_match``, and ``overall_fit``.
*Spearman* correlation compares ranks. *MAE* is mean absolute error.
Bootstrap resamples CVs. JobFit test pairs are never loaded here.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from qgen.data.jobfit import spearman_correlation
from qgen.evaluation.stats import bootstrap_ci
from qgen.gap.eval_gold import GapEvalError
from qgen.gap.matrix import GapMatrix

ALLOWED_JOBFIT_SPLITS = ("train", "val", "calib")
COMPARE_COLUMNS = ("skills_match_norm", "experience_level_match_norm", "overall_fit_norm")


def require_jobfit_dev_split(split: str) -> None:
    if split == "test":
        raise GapEvalError("Phase 2.3 must not touch JobFit test.")
    if split not in ALLOWED_JOBFIT_SPLITS:
        raise GapEvalError(f"JobFit split {split!r} is not a development split.")


def load_jobfit_split(root: Path, split: str) -> pd.DataFrame:
    require_jobfit_dev_split(split)
    path = Path(root) / "data" / "processed" / "jobfit_pairs.parquet"
    # Filter at read time so JobFit test rows are not used in Phase 2.3.
    frame = pd.read_parquet(path, filters=[("split", "==", split)])
    if frame.empty:
        raise GapEvalError(f"No JobFit rows for split {split!r}.")
    if (frame["split"].astype(str) == "test").any():
        raise GapEvalError("Phase 2.3 must not touch JobFit test.")
    return frame.copy()


def load_double_rated_ceiling(root: Path) -> dict[str, Any]:
    path = Path(root) / "data" / "processed" / "jobfit_agreement.json"
    return json.loads(path.read_text(encoding="utf-8"))


def fit_score(
    matrix: GapMatrix,
    *,
    weights: Mapping[str, float] | None = None,
    importance: Mapping[str, float] | None = None,
) -> float:
    label_weights = dict(weights or {"STRENGTH": 1.0, "PARTIAL": 0.5, "GAP": 0.0})
    if not matrix.rows:
        return 0.0
    numer = 0.0
    denom = 0.0
    for row in matrix.rows:
        weight = float((importance or {}).get(row.requirement_id, 1.0))
        numer += float(label_weights[row.label]) * weight
        denom += weight
    return numer / denom if denom else 0.0


def _mae(left: Sequence[float], right: Sequence[float]) -> float:
    a = np.asarray(list(left), dtype=float)
    b = np.asarray(list(right), dtype=float)
    return float(np.mean(np.abs(a - b)))


def compare_fit_scores(
    predicted: Sequence[float],
    labels: pd.DataFrame,
    *,
    n_draws: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    if len(predicted) != len(labels):
        raise GapEvalError("JobFit predictions and labels must be aligned.")
    report: dict[str, Any] = {"n_pairs": len(labels), "n_cvs": int(labels["cv_id"].nunique())}
    cv_ids = labels["cv_id"].astype(str).tolist()
    unique_cvs = sorted(set(cv_ids))
    for column in COMPARE_COLUMNS:
        if column not in labels.columns:
            raise GapEvalError(f"JobFit table is missing {column}.")
        target = labels[column].astype(float).tolist()
        report[column] = {
            "spearman": spearman_correlation(list(predicted), target),
            "mae": _mae(predicted, target),
        }
        grouped: dict[str, list[tuple[float, float]]] = {cv_id: [] for cv_id in unique_cvs}
        for cv_id, pred, truth in zip(cv_ids, predicted, target):
            grouped[cv_id].append((float(pred), float(truth)))

        def mae_stat(sample: np.ndarray, groups: dict[str, list[tuple[float, float]]] = grouped) -> float:
            errors = []
            for raw in sample:
                for pred, truth in groups[unique_cvs[int(raw)]]:
                    errors.append(abs(pred - truth))
            return float(np.mean(errors)) if errors else 0.0

        def spearman_stat(
            sample: np.ndarray, groups: dict[str, list[tuple[float, float]]] = grouped
        ) -> float:
            preds: list[float] = []
            truths: list[float] = []
            for raw in sample:
                for pred, truth in groups[unique_cvs[int(raw)]]:
                    preds.append(pred)
                    truths.append(truth)
            return float(spearman_correlation(preds, truths))

        indices = np.arange(len(unique_cvs), dtype=float)
        mae_interval = bootstrap_ci(indices, statistic=mae_stat, n_draws=n_draws, seed=seed)
        spearman_interval = bootstrap_ci(indices, statistic=spearman_stat, n_draws=n_draws, seed=seed)
        report[column]["bootstrap_mae_over_cvs"] = mae_interval
        report[column]["bootstrap_spearman_over_cvs"] = spearman_interval
        report[column]["mae_ci_width"] = mae_interval["ci_high"] - mae_interval["ci_low"]
        report[column]["spearman_ci_width"] = spearman_interval["ci_high"] - spearman_interval["ci_low"]
    return report


def fit_label_weights(
    predicted_components: Sequence[Mapping[str, float]],
    target: Sequence[float],
) -> dict[str, float]:
    """Fit STRENGTH/PARTIAL/GAP weights on validation pairs by least squares."""
    if len(predicted_components) != len(target) or not target:
        raise GapEvalError("Fitted JobFit weights need aligned validation rows.")
    design = np.asarray(
        [
            [
                float(row.get("STRENGTH", 0.0)),
                float(row.get("PARTIAL", 0.0)),
                float(row.get("GAP", 0.0)),
            ]
            for row in predicted_components
        ],
        dtype=float,
    )
    coef, *_ = np.linalg.lstsq(design, np.asarray(list(target), dtype=float), rcond=None)
    return {"STRENGTH": float(coef[0]), "PARTIAL": float(coef[1]), "GAP": float(coef[2])}


def label_weight_components(
    matrix: GapMatrix,
    *,
    importance: Mapping[str, float] | None = None,
) -> dict[str, float]:
    totals = {"STRENGTH": 0.0, "PARTIAL": 0.0, "GAP": 0.0}
    denom = 0.0
    for row in matrix.rows:
        weight = float((importance or {}).get(row.requirement_id, 1.0))
        totals[row.label] += weight
        denom += weight
    if denom <= 0:
        return totals
    return {label: value / denom for label, value in totals.items()}

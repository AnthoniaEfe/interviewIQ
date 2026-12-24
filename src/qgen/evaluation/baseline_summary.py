"""Descriptive summaries of baseline question-set metrics.

Serves: RO3 | Phase 1.7.

A *bootstrap* confidence interval resamples the observed CV–JD pairs many
times and records how much the mean moves. The interval is descriptive.
No hypothesis test is computed here.
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from qgen.config import ConfigError, load_yaml

ARMS = ("baseline_naive", "baseline_instructed")
METRICS = (
    ("relevance_jd", "relevance_auto_jd"),
    ("relevance_cv", "relevance_auto_cv"),
    ("judge_relevance", "judge_relevance"),
    ("coverage_fraction", "coverage_fraction"),
    ("l1_budget_deviation", "l1_budget_deviation"),
    ("normalised_entropy", "normalised_entropy"),
    ("redundancy_tau_0.6", "redundancy_tau_0.6"),
    ("redundancy_tau_0.7", "redundancy_tau_0.7"),
    ("redundancy_tau_0.8", "redundancy_tau_0.8"),
    ("redundancy_tau_0.9", "redundancy_tau_0.9"),
    ("mean_pairwise_similarity", "mean_pairwise_similarity"),
    ("mean_words", "words_per_question"),
    ("cost_per_set", "cost_per_set"),
)
SUMMARY_COLUMNS = (
    "scope",
    "group",
    "metric",
    "comparison",
    "n_pairs",
    "mean",
    "sd",
    "median",
    "iqr",
    "ci_low",
    "ci_high",
    "n_bootstrap",
)


def _number(value: Any) -> float | None:
    if value is None or value == "" or value == "TBD":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number):
        return None
    return number


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def keyword_group_map(metrics_config: Mapping[str, Any]) -> dict[str, str]:
    groups = dict((metrics_config.get("summary") or {}).get("keyword_groups") or {})
    mapping: dict[str, str] = {}
    for group, keywords in groups.items():
        for keyword in keywords or []:
            mapping[str(keyword)] = str(group)
    return mapping


def load_pair_strata(root: Path, metrics_config: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    pairs = pd.read_parquet(Path(root) / "data" / "splits" / "pairs.parquet")
    cvs = pd.read_parquet(Path(root) / "data" / "processed" / "djinni_cvs.parquet")
    seniority = {
        str(row.cv_id): str(row.seniority) if pd.notna(row.seniority) else "unknown"
        for row in cvs[["cv_id", "seniority"]].itertuples(index=False)
    }
    groups = keyword_group_map(metrics_config)
    strata: dict[str, dict[str, str]] = {}
    for row in pairs.itertuples(index=False):
        keyword = str(row.primary_keyword)
        strata[str(row.pair_id)] = {
            "tier": str(row.tier),
            "primary_keyword": keyword,
            "primary_keyword_group": groups.get(keyword, "other"),
            "seniority": seniority.get(str(row.cv_id), "unknown"),
        }
    return strata


def _judge_means(run_dir: Path) -> dict[tuple[str, str, int], float]:
    buckets: dict[tuple[str, str, int], list[float]] = defaultdict(list)
    for row in read_csv(run_dir / "analysis" / "judge_scores.csv"):
        if row.get("status") not in {"ok", ""}:
            continue
        relevance = _number(row.get("relevance"))
        if relevance is None:
            continue
        key = (str(row["pair_id"]), str(row["arm"]), int(row.get("generation_repeat_id") or row.get("repeat_id") or 0))
        buckets[key].append(relevance)
    return {key: float(np.mean(values)) for key, values in buckets.items()}


def load_baseline_rows(run_dirs: Sequence[Path], strata: Mapping[str, Mapping[str, str]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for run_dir in run_dirs:
        run_dir = Path(run_dir)
        sets_path = run_dir / "all_sets.jsonl"
        if not sets_path.is_file():
            sets_path = run_dir / "question_sets.jsonl"
        sets = read_jsonl(sets_path)
        metrics = {
            (str(row["pair_id"]), str(row["arm"]), int(row["repeat_id"])): row
            for row in read_csv(run_dir / "analysis" / "metrics_per_set.csv")
        }
        judge = _judge_means(run_dir)
        for question_set in sets:
            pair_id = str(question_set["pair_id"])
            arm = str(question_set["arm"])
            repeat_id = int(question_set["repeat_id"])
            metric = metrics.get((pair_id, arm, repeat_id), {})
            usage = question_set.get("usage") or {}
            stratum = strata.get(pair_id, {})
            row: dict[str, Any] = {
                "run_id": run_dir.name,
                "pair_id": pair_id,
                "arm": arm,
                "repeat_id": repeat_id,
                "status": str(question_set.get("status") or ""),
                "tier": stratum.get("tier", "unknown"),
                "primary_keyword": stratum.get("primary_keyword", "unknown"),
                "primary_keyword_group": stratum.get("primary_keyword_group", "other"),
                "seniority": stratum.get("seniority", "unknown"),
                "cost_per_set": _number(usage.get("cost_usd")),
                "judge_relevance": judge.get((pair_id, arm, repeat_id)),
            }
            for source, _ in METRICS:
                if source in {"judge_relevance", "cost_per_set"}:
                    continue
                row[source] = _number(metric.get(source))
            rows.append(row)
    return rows


def bootstrap_mean_ci(values: Sequence[float], *, n_draws: int, seed: int) -> tuple[float | None, float | None]:
    array = np.asarray(list(values), dtype=float)
    if array.size == 0:
        return None, None
    if n_draws < 10_000:
        raise ConfigError("Bootstrap CIs must use at least 10,000 draws.")
    rng = np.random.default_rng(int(seed))
    index = rng.integers(0, array.size, size=(int(n_draws), array.size))
    draws = array[index].mean(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975])
    return float(low), float(high)


def describe(values: Sequence[float], *, n_draws: int, seed: int) -> dict[str, Any]:
    array = np.asarray([float(value) for value in values if value is not None], dtype=float)
    if array.size == 0:
        return {"n_pairs": 0, "mean": None, "sd": None, "median": None, "iqr": None, "ci_low": None, "ci_high": None, "n_bootstrap": int(n_draws)}
    q75, q25 = np.quantile(array, [0.75, 0.25])
    low, high = bootstrap_mean_ci(array, n_draws=n_draws, seed=seed)
    return {
        "n_pairs": int(array.size),
        "mean": float(array.mean()),
        "sd": float(array.std(ddof=1)) if array.size > 1 else 0.0,
        "median": float(np.median(array)),
        "iqr": float(q75 - q25),
        "ci_low": low,
        "ci_high": high,
        "n_bootstrap": int(n_draws),
    }


def _paired_values(rows: Sequence[Mapping[str, Any]], metric: str) -> tuple[list[float], list[float], list[float]]:
    by_pair: dict[str, dict[str, float]] = defaultdict(dict)
    for row in rows:
        value = row.get(metric)
        if value is None:
            continue
        by_pair[str(row["pair_id"])][str(row["arm"])] = float(value)
    naive, instructed, difference = [], [], []
    for pair_id in sorted(by_pair):
        arms = by_pair[pair_id]
        if "baseline_naive" in arms and "baseline_instructed" in arms:
            naive.append(arms["baseline_naive"])
            instructed.append(arms["baseline_instructed"])
            difference.append(arms["baseline_instructed"] - arms["baseline_naive"])
    return naive, instructed, difference


def summarize_scope(rows: Sequence[Mapping[str, Any]], *, scope: str, group: str, n_draws: int, seed: int) -> list[dict[str, Any]]:
    output = []
    for source, name in METRICS:
        for arm in ARMS:
            values = [row[source] for row in rows if row["arm"] == arm and row.get(source) is not None]
            stats = describe(values, n_draws=n_draws, seed=seed)
            output.append({"scope": scope, "group": group, "metric": name, "comparison": arm, **stats})
        _, _, difference = _paired_values(rows, source)
        stats = describe(difference, n_draws=n_draws, seed=seed)
        output.append({"scope": scope, "group": group, "metric": name, "comparison": "instructed_minus_naive", **stats})
    return output


def summarize_rows(rows: Sequence[Mapping[str, Any]], *, n_draws: int = 10_000, seed: int = 42) -> list[dict[str, Any]]:
    summary = summarize_scope(rows, scope="overall", group="all", n_draws=n_draws, seed=seed)
    for scope in ("tier", "primary_keyword_group", "seniority"):
        groups = sorted({str(row.get(scope) or "unknown") for row in rows})
        for group in groups:
            subset = [row for row in rows if str(row.get(scope) or "unknown") == group]
            summary.extend(summarize_scope(subset, scope=scope, group=group, n_draws=n_draws, seed=seed))
    return summary


def failure_counts(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, int]]:
    counts: dict[str, Counter] = {arm: Counter() for arm in ARMS}
    for row in rows:
        arm = str(row["arm"])
        counts.setdefault(arm, Counter())
        counts[arm][str(row.get("status") or "unknown")] += 1
    return {arm: dict(counter) for arm, counter in counts.items()}


def cost_totals(run_dirs: Sequence[Path], rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_arm: dict[str, float] = {arm: 0.0 for arm in ARMS}
    for row in rows:
        by_arm[str(row["arm"])] = by_arm.get(str(row["arm"]), 0.0) + float(row.get("cost_per_set") or 0.0)
    runs = []
    for run_dir in run_dirs:
        summary_path = Path(run_dir) / "cost_summary.json"
        if not summary_path.is_file():
            continue
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        totals = payload.get("totals") or {}
        runs.append(
            {
                "run_id": Path(run_dir).name,
                "calls": int(totals.get("calls") or 0),
                "input_tokens": int(totals.get("input_tokens") or 0),
                "output_tokens": int(totals.get("output_tokens") or 0),
                "cost_usd": float(totals.get("cost_usd") or 0.0),
            }
        )
    return {
        "generation_by_arm": by_arm,
        "generation_total_usd": float(sum(by_arm.values())),
        "runs": runs,
    }


def nondeterminism_summary(path: Path) -> list[dict[str, str]]:
    rows = read_csv(path)
    return [
        row
        for row in rows
        if row.get("section") in {"metric", "overlap_summary", "cv_summary", "identity"}
    ]


def write_summary_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(SUMMARY_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow({column: "TBD" if row.get(column) is None else row.get(column) for column in SUMMARY_COLUMNS})


def load_summary_config(root: Path) -> dict[str, Any]:
    return load_yaml(Path(root) / "configs" / "metrics.yaml")

"""Nondeterminism across repeated baseline generations.

Serves: RO3, RO4 | Phase 1.4.

*Nondeterminism* is the change in a generated question set when the same
CV–JD pair is generated again with a different seed. The *floor* is that
run-to-run variation. Later arm differences should be read against this floor.

*Intraclass correlation (ICC)* is the share of variation in a metric that is
between CV–JD pairs rather than between repeats of the same pair. An ICC near 1
means repeats of the same pair agree.

*Coefficient of variation (CV)* is the standard deviation divided by the mean.
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from qgen.config import ConfigError, load_yaml
from qgen.data.splits import load_repeat_pair_ids

DEFAULT_TAUS = (0.70, 0.75, 0.80, 0.85, 0.90)
KNOWN_METRICS = (
    "relevance",
    "coverage_fraction",
    "l1_budget_deviation",
    "normalised_entropy",
    "redundancy_rate",
    "mean_pairwise_similarity",
)
ID_COLUMNS = {
    "pair_id",
    "arm",
    "repeat_id",
    "metric",
    "value",
    "status",
    "seed",
    "valid",
    "n_questions",
    "empty_questions",
    "over_word_limit",
    "mean_words",
    "median_words",
    "min_words",
    "max_words",
    "total_words",
}
CSV_FIELDS = (
    "section",
    "arm",
    "metric",
    "pair_id",
    "repeat_a",
    "repeat_b",
    "tau",
    "statistic",
    "value",
    "n",
    "status",
)

Embedder = Callable[[Sequence[str]], np.ndarray]


def question_bytes(questions: Sequence[str]) -> bytes:
    """Canonical bytes of a question list."""
    return json.dumps([str(item) for item in questions], ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def normalise_question(text: str) -> str:
    return " ".join(str(text).casefold().split())


def word_count(text: str) -> int:
    return len(str(text).split())


def icc_one_way(matrix: np.ndarray) -> float | None:
    """ICC(1,1): one-way random-effects intraclass correlation.

    ``matrix`` has one row per pair and one column per repeat.
    """
    values = np.asarray(matrix, dtype=float)
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] < 2:
        return None
    n, k = values.shape
    grand = float(values.mean())
    row_means = values.mean(axis=1)
    between = float(k * np.sum((row_means - grand) ** 2) / (n - 1))
    within = float(np.sum((values - row_means[:, None]) ** 2) / (n * (k - 1)))
    denom = between + (k - 1) * within
    if denom == 0.0:
        return None
    return float((between - within) / denom)


def icc_absolute(matrix: np.ndarray) -> float | None:
    """ICC(A,1): two-way absolute-agreement single-measure intraclass correlation."""
    values = np.asarray(matrix, dtype=float)
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] < 2:
        return None
    n, k = values.shape
    grand = float(values.mean())
    row_means = values.mean(axis=1)
    col_means = values.mean(axis=0)
    between = float(k * np.sum((row_means - grand) ** 2) / (n - 1))
    repeats = float(n * np.sum((col_means - grand) ** 2) / (k - 1))
    residual = float(
        np.sum((values - row_means[:, None] - col_means[None, :] + grand) ** 2) / ((n - 1) * (k - 1))
    )
    denom = between + (k - 1) * residual + k * (repeats - residual) / n
    if denom == 0.0:
        return None
    return float((between - residual) / denom)


def coefficient_of_variation(values: Sequence[float]) -> float | None:
    array = np.asarray(list(values), dtype=float)
    if array.size < 2:
        return None
    mean = float(array.mean())
    if mean == 0.0:
        return None
    return float(array.std(ddof=1) / mean)


def exact_overlap(left: Sequence[str], right: Sequence[str]) -> float | None:
    """Share of questions that match exactly after case and whitespace normalisation."""
    if not left or not right:
        return None
    left_counts = Counter(normalise_question(item) for item in left)
    right_counts = Counter(normalise_question(item) for item in right)
    matched = sum(min(count, right_counts.get(key, 0)) for key, count in left_counts.items())
    return float(matched / max(len(left), len(right)))


def cosine_overlap(similarity: np.ndarray, tau: float) -> float | None:
    """One-to-one overlap of questions whose cosine similarity is at least ``tau``.

    Greedy matching takes the highest remaining similarity first.
    """
    matrix = np.asarray(similarity, dtype=float)
    if matrix.ndim != 2 or matrix.size == 0:
        return None
    n_left, n_right = matrix.shape
    candidates = [
        (float(matrix[i, j]), i, j)
        for i in range(n_left)
        for j in range(n_right)
        if float(matrix[i, j]) >= float(tau)
    ]
    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    used_left: set[int] = set()
    used_right: set[int] = set()
    matched = 0
    for _, i, j in candidates:
        if i in used_left or j in used_right:
            continue
        used_left.add(i)
        used_right.add(j)
        matched += 1
    return float(matched / max(n_left, n_right))


def _fmt(value: float | None) -> str:
    if value is None or not np.isfinite(value):
        return "TBD"
    return f"{float(value):.6f}"


def _row(**kwargs: Any) -> dict[str, str]:
    row = {field: "" for field in CSV_FIELDS}
    for key, value in kwargs.items():
        row[key] = "" if value is None else str(value)
    return row


def load_question_sets(run_dirs: Sequence[Path], pair_ids: Sequence[str]) -> list[dict[str, Any]]:
    wanted = {str(item) for item in pair_ids}
    found: dict[tuple[str, str, int], dict[str, Any]] = {}
    for run_dir in run_dirs:
        run_dir = Path(run_dir)
        path = run_dir / "all_sets.jsonl"
        if not path.is_file():
            path = run_dir / "question_sets.jsonl"
        if not path.is_file():
            raise ConfigError(f"{run_dir} has no question sets.")
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            pair_id = str(row.get("pair_id"))
            if pair_id not in wanted:
                continue
            if row.get("status") == "dry_run":
                continue
            key = (pair_id, str(row.get("arm")), int(row.get("repeat_id")))
            if key in found:
                raise ConfigError(f"Duplicate question set for {key}.")
            found[key] = row
    return [found[key] for key in sorted(found)]


def discover_live_runs(experiments: Path, pair_ids: Sequence[str]) -> list[Path]:
    wanted = {str(item) for item in pair_ids}
    runs: list[Path] = []
    for manifest_path in sorted(Path(experiments).glob("*/baseline_manifest.json")):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("dry_run") or manifest.get("split") != "test":
            continue
        ids = {str(item) for item in manifest.get("pair_ids") or []}
        if ids & wanted:
            runs.append(manifest_path.parent)
    return runs


def repeat_identity(sets: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compare live repeat outputs for byte identity."""
    grouped: dict[tuple[str, str], dict[int, bytes]] = defaultdict(dict)
    for row in sets:
        if row.get("status") != "ok":
            continue
        grouped[(str(row["pair_id"]), str(row["arm"]))][int(row["repeat_id"])] = question_bytes(row.get("questions") or [])
    compared = 0
    identical = 0
    identical_pairs: list[str] = []
    for (pair_id, arm), repeats in sorted(grouped.items()):
        if len(repeats) < 2:
            continue
        compared += 1
        payloads = list(repeats.values())
        if all(payload == payloads[0] for payload in payloads[1:]):
            identical += 1
            identical_pairs.append(f"{pair_id}|{arm}")
    deterministic = compared > 0 and identical == compared
    if compared == 0:
        message = "No live repeat outputs are available, so byte identity is TBD."
    elif deterministic:
        message = (
            "The provider returned deterministic output: every live repeat of the same pair and arm "
            "was byte-identical. The nondeterminism floor is therefore 0 for this sample. "
            "A zero floor means later differences between arms cannot be compared with measured "
            "sampling noise, and that floor would be understated if later generations vary."
        )
    else:
        message = (
            f"Live repeat outputs were not byte-identical for {compared - identical} of {compared} "
            "pair-arm groups."
        )
    return {
        "compared_groups": compared,
        "identical_groups": identical,
        "deterministic": deterministic,
        "identical_pairs": identical_pairs,
        "message": message,
    }


def _metric_files(run_dir: Path) -> list[Path]:
    names = (
        "analysis/metrics_per_set.csv",
        "metrics_per_set.csv",
        "metrics.csv",
        "metrics.jsonl",
        "analysis/metrics.csv",
        "analysis/metrics.jsonl",
        "evaluation_records.jsonl",
    )
    return [run_dir / name for name in names if (run_dir / name).is_file()]


def _read_metric_file(path: Path, default_repeat: int | None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if path.suffix == ".csv":
        with path.open(encoding="utf-8", newline="") as handle:
            records = list(csv.DictReader(handle))
    else:
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for record in records:
        pair_id = str(record.get("pair_id") or "")
        arm = str(record.get("arm") or "")
        repeat_raw = record.get("repeat_id", default_repeat)
        if not pair_id or not arm or repeat_raw in (None, ""):
            continue
        repeat_id = int(repeat_raw)
        if "metric" in record and "value" in record:
            try:
                value = float(record["value"])
            except (TypeError, ValueError):
                continue
            rows.append({"pair_id": pair_id, "arm": arm, "repeat_id": repeat_id, "metric": str(record["metric"]), "value": value})
            continue
        for key, value in record.items():
            if key in ID_COLUMNS:
                continue
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if not np.isfinite(number):
                continue
            rows.append({"pair_id": pair_id, "arm": arm, "repeat_id": repeat_id, "metric": str(key), "value": number})
    return rows


def load_metrics(run_dirs: Sequence[Path], pair_ids: Sequence[str]) -> list[dict[str, Any]]:
    wanted = {str(item) for item in pair_ids}
    rows: list[dict[str, Any]] = []
    for run_dir in run_dirs:
        manifest_path = Path(run_dir) / "baseline_manifest.json"
        default_repeat = None
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("repeat_id") is not None:
                default_repeat = int(manifest["repeat_id"])
        for path in _metric_files(Path(run_dir)):
            for row in _read_metric_file(path, default_repeat):
                if row["pair_id"] in wanted:
                    rows.append(row)
    return rows


def _metric_rows(metrics: Sequence[Mapping[str, Any]], arms: Sequence[str]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    if not metrics:
        for arm in arms:
            for metric in KNOWN_METRICS:
                for statistic in ("mean", "sd", "icc"):
                    rows.append(_row(section="metric", arm=arm, metric=metric, statistic=statistic, value="TBD", n=0, status="TBD"))
        return rows
    grouped: dict[tuple[str, str], dict[str, dict[int, float]]] = defaultdict(lambda: defaultdict(dict))
    for item in metrics:
        grouped[(str(item["arm"]), str(item["metric"]))][str(item["pair_id"])][int(item["repeat_id"])] = float(item["value"])
    for (arm, metric), by_pair in sorted(grouped.items()):
        complete = []
        for pair_id, repeats in sorted(by_pair.items()):
            if len(repeats) < 2:
                continue
            ordered = [repeats[repeat_id] for repeat_id in sorted(repeats)]
            complete.append(ordered)
            array = np.asarray(ordered, dtype=float)
            rows.append(_row(section="metric_pair", arm=arm, metric=metric, pair_id=pair_id, statistic="mean", value=_fmt(float(array.mean())), n=len(ordered), status="ok"))
            rows.append(_row(section="metric_pair", arm=arm, metric=metric, pair_id=pair_id, statistic="sd", value=_fmt(float(array.std(ddof=1))), n=len(ordered), status="ok"))
        widths = {len(item) for item in complete}
        if not complete or len(widths) != 1:
            for statistic in ("mean", "sd", "icc"):
                rows.append(_row(section="metric", arm=arm, metric=metric, statistic=statistic, value="TBD", n=len(complete), status="TBD"))
            continue
        matrix = np.asarray(complete, dtype=float)
        within_sd = matrix.std(axis=1, ddof=1)
        rows.append(_row(section="metric", arm=arm, metric=metric, statistic="mean", value=_fmt(float(matrix.mean())), n=matrix.shape[0], status="ok"))
        rows.append(_row(section="metric", arm=arm, metric=metric, statistic="sd", value=_fmt(float(within_sd.mean())), n=matrix.shape[0], status="ok"))
        icc = icc_absolute(matrix)
        rows.append(_row(section="metric", arm=arm, metric=metric, statistic="icc", value=_fmt(icc), n=matrix.shape[0], status="ok" if icc is not None else "TBD"))
        icc1 = icc_one_way(matrix)
        rows.append(_row(section="metric", arm=arm, metric=metric, statistic="icc_1_1", value=_fmt(icc1), n=matrix.shape[0], status="ok" if icc1 is not None else "TBD"))
    return rows


def _similarity(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left_norm = left / np.clip(np.linalg.norm(left, axis=1, keepdims=True), 1e-12, None)
    right_norm = right / np.clip(np.linalg.norm(right, axis=1, keepdims=True), 1e-12, None)
    return left_norm @ right_norm.T


def analyze(
    sets: Sequence[Mapping[str, Any]],
    metrics: Sequence[Mapping[str, Any]],
    *,
    embed: Embedder | None,
    taus: Sequence[float] = DEFAULT_TAUS,
) -> tuple[list[dict[str, str]], list[str]]:
    ok_sets = [row for row in sets if row.get("status") == "ok"]
    arms = sorted({str(row["arm"]) for row in ok_sets}) or ["baseline_naive", "baseline_instructed"]
    rows = _metric_rows(metrics, arms)
    if not ok_sets:
        for arm in arms:
            rows.append(_row(section="overlap_summary", arm=arm, metric="exact_overlap", statistic="mean", value="TBD", n=0, status="TBD"))
            for tau in taus:
                rows.append(_row(section="overlap_summary", arm=arm, metric="cosine_overlap", tau=f"{tau:.2f}", statistic="mean", value="TBD", n=0, status="TBD"))
            for name in ("question_count", "mean_question_words"):
                rows.append(_row(section="cv_summary", arm=arm, metric=name, statistic="mean_cv", value="TBD", n=0, status="TBD"))
    grouped: dict[tuple[str, str], dict[int, list[str]]] = defaultdict(dict)
    for row in ok_sets:
        grouped[(str(row["pair_id"]), str(row["arm"]))][int(row["repeat_id"])] = [str(q) for q in row.get("questions") or []]

    vectors: dict[str, np.ndarray] = {}
    if embed is not None:
        texts = sorted({question for repeats in grouped.values() for questions in repeats.values() for question in questions})
        if texts:
            encoded = np.asarray(embed(texts), dtype=float)
            vectors = {text: encoded[index] for index, text in enumerate(texts)}

    overlap_values: dict[tuple[str, str], list[float]] = defaultdict(list)
    cv_values: dict[tuple[str, str], list[float]] = defaultdict(list)
    for (pair_id, arm), repeats in sorted(grouped.items()):
        repeat_ids = sorted(repeats)
        counts = [len(repeats[repeat_id]) for repeat_id in repeat_ids]
        lengths = [
            float(np.mean([word_count(question) for question in repeats[repeat_id]])) if repeats[repeat_id] else 0.0
            for repeat_id in repeat_ids
        ]
        for name, values in (("question_count", counts), ("mean_question_words", lengths)):
            cv = coefficient_of_variation(values)
            if cv is not None:
                cv_values[(arm, name)].append(cv)
            rows.append(_row(section="cv", arm=arm, metric=name, pair_id=pair_id, statistic="cv", value=_fmt(cv), n=len(values), status="ok" if cv is not None else "TBD"))
        for left_index, left_id in enumerate(repeat_ids):
            for right_id in repeat_ids[left_index + 1 :]:
                left = repeats[left_id]
                right = repeats[right_id]
                exact = exact_overlap(left, right)
                if exact is not None:
                    overlap_values[(arm, "exact")].append(exact)
                rows.append(_row(
                    section="overlap",
                    arm=arm,
                    metric="exact_overlap",
                    pair_id=pair_id,
                    repeat_a=left_id,
                    repeat_b=right_id,
                    statistic="overlap",
                    value=_fmt(exact),
                    n=1,
                    status="ok" if exact is not None else "TBD",
                ))
                if vectors and left and right:
                    similarity = _similarity(
                        np.stack([vectors[item] for item in left]),
                        np.stack([vectors[item] for item in right]),
                    )
                    for tau in taus:
                        overlap = cosine_overlap(similarity, tau)
                        if overlap is not None:
                            overlap_values[(arm, f"cosine_{tau:.2f}")].append(overlap)
                        rows.append(_row(
                            section="overlap",
                            arm=arm,
                            metric="cosine_overlap",
                            pair_id=pair_id,
                            repeat_a=left_id,
                            repeat_b=right_id,
                            tau=f"{tau:.2f}",
                            statistic="overlap",
                            value=_fmt(overlap),
                            n=1,
                            status="ok" if overlap is not None else "TBD",
                        ))
                else:
                    for tau in taus:
                        rows.append(_row(
                            section="overlap",
                            arm=arm,
                            metric="cosine_overlap",
                            pair_id=pair_id,
                            repeat_a=left_id,
                            repeat_b=right_id,
                            tau=f"{tau:.2f}",
                            statistic="overlap",
                            value="TBD",
                            status="TBD",
                        ))

    for (arm, name), values in sorted(overlap_values.items()):
        metric = "exact_overlap" if name == "exact" else "cosine_overlap"
        tau = "" if name == "exact" else name.split("_", 1)[1]
        rows.append(_row(section="overlap_summary", arm=arm, metric=metric, tau=tau, statistic="mean", value=_fmt(float(np.mean(values))), n=len(values), status="ok"))
    for (arm, name), values in sorted(cv_values.items()):
        rows.append(_row(section="cv_summary", arm=arm, metric=name, statistic="mean_cv", value=_fmt(float(np.mean(values))), n=len(values), status="ok"))

    identity = repeat_identity(ok_sets)
    rows.append(_row(
        section="identity",
        metric="byte_identical_groups",
        statistic="count",
        value=str(identity["identical_groups"]),
        n=identity["compared_groups"],
        status="ok" if identity["compared_groups"] else "TBD",
    ))
    summary = summary_lines(rows, identity, metrics_present=bool(metrics))
    return rows, summary


def _lookup(rows: Sequence[Mapping[str, str]], **wanted: str) -> str:
    for row in rows:
        if all(row.get(key) == value for key, value in wanted.items()):
            return row["value"]
    return "TBD"


def summary_lines(rows: Sequence[Mapping[str, str]], identity: Mapping[str, Any], *, metrics_present: bool) -> list[str]:
    arms = sorted({row["arm"] for row in rows if row["arm"]}) or ["baseline_naive", "baseline_instructed"]

    def describe(section: str, metric: str, statistic: str, tau: str = "") -> str:
        parts = []
        for arm in arms:
            value = _lookup(rows, section=section, arm=arm, metric=metric, statistic=statistic, tau=tau)
            parts.append(f"{arm}={value}")
        return ", ".join(parts)

    if metrics_present:
        metric_bits = []
        for metric in sorted({row["metric"] for row in rows if row["section"] == "metric"}):
            metric_bits.append(
                f"{metric} mean/sd/icc "
                + ", ".join(
                    f"{arm} {_lookup(rows, section='metric', arm=arm, metric=metric, statistic='mean')}/"
                    f"{_lookup(rows, section='metric', arm=arm, metric=metric, statistic='sd')}/"
                    f"{_lookup(rows, section='metric', arm=arm, metric=metric, statistic='icc')}"
                    for arm in arms
                )
            )
        metric_line = "Per-metric mean, within-pair SD, and ICC(A,1) across repeats: " + "; ".join(metric_bits) + "."
    else:
        metric_line = "Per-metric mean, within-pair SD, and ICC across repeats are TBD until Phase 1.5 metrics exist."
    lines = [
        metric_line,
        "Exact set-overlap between repeat pairs: " + describe("overlap_summary", "exact_overlap", "mean") + ".",
        "Cosine set-overlap at tau=0.75: " + describe("overlap_summary", "cosine_overlap", "mean", "0.75") + ".",
        "Coefficient of variation of question count: " + describe("cv_summary", "question_count", "mean_cv")
        + "; mean question length: " + describe("cv_summary", "mean_question_words", "mean_cv") + ".",
        str(identity["message"]),
    ]
    if len(lines) != 5:
        raise RuntimeError("Nondeterminism summary must be five lines.")
    return lines


def write_analysis(output_dir: Path, rows: Sequence[Mapping[str, str]], summary: Sequence[str]) -> tuple[Path, Path]:
    analysis = Path(output_dir) / "analysis"
    analysis.mkdir(parents=True, exist_ok=True)
    csv_path = analysis / "nondeterminism.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(CSV_FIELDS))
        writer.writeheader()
        writer.writerows(rows)
    summary_path = analysis / "nondeterminism_summary.md"
    summary_path.write_text("\n".join(summary) + "\n", encoding="utf-8")
    return csv_path, summary_path


def eval_encoder(root: Path) -> tuple[str, Embedder]:
    models = load_yaml(Path(root) / "configs" / "models.yaml")
    model_name = str((models.get("embeddings") or {}).get("eval_model") or "")
    if not model_name or model_name == "TBD":
        raise ConfigError("embeddings.eval_model is TBD.")
    from qgen.data.pairs import make_embedder

    encoder = make_embedder(model_name, project_root=Path(root))
    return model_name, encoder.encode


def load_repeat_sets(root: Path, runs: Sequence[Path] | None = None, pairs_file: Path | None = None) -> tuple[list[dict[str, Any]], list[Path]]:
    root = Path(root)
    pairs_path = Path(pairs_file) if pairs_file is not None else root / "data" / "splits" / "repeat20.json"
    pair_ids = load_repeat_pair_ids(pairs_path)
    run_dirs = [Path(item) for item in runs] if runs else discover_live_runs(root / "experiments", pair_ids)
    sets = load_question_sets(run_dirs, pair_ids) if run_dirs else []
    return sets, run_dirs


def append_report_summary(report_path: Path, summary: Sequence[str], source: str) -> None:
    path = Path(report_path)
    text = path.read_text(encoding="utf-8")
    marker = "### Nondeterminism across baseline repeats (Phase 1.4)"
    block = marker + "\n\n" + "\n".join(summary) + f"\n\nSource: `{source}`.\n"
    if marker in text:
        start = text.index(marker)
        rest = text[start + len(marker) :]
        next_heading = rest.find("\n## ")
        end = len(text) if next_heading < 0 else start + len(marker) + next_heading + 1
        text = text[:start] + block + "\n" + text[end:]
    else:
        anchor = "## 6. Results\n"
        if anchor not in text:
            text = text.rstrip() + "\n\n" + block
        else:
            insert_at = text.index(anchor) + len(anchor)
            text = text[:insert_at] + "\n" + block + text[insert_at:]
    path.write_text(text, encoding="utf-8")

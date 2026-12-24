"""Score baseline question sets.

Serves: RO2, RO3 | Phase 1.5.

The metric functions receive question text, competency labels, and embeddings.
They do not receive the arm name. Arm is copied onto the output row only as an
identifier.
"""

from __future__ import annotations

import csv
import hashlib
import json
import threading
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from qgen.config import ConfigError, is_unset, load_config, load_yaml
from qgen.data.pair_llm import load_pairs_with_llm_texts
from qgen.evaluation.competency import CLASSIFY_SCHEMA, CompetencyClassifier, load_prompt, randomise_question_order
from qgen.evaluation.metrics import DIMENSIONS, score_question_set
from qgen.llm.client import LLMClient, RunContext

Embedder = Callable[[Sequence[str]], np.ndarray]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(dict(row), ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def load_metrics_config(root: Path) -> dict[str, Any]:
    path = Path(root) / "configs" / "metrics.yaml"
    if not path.is_file():
        raise ConfigError(f"Missing {path}.")
    config = load_yaml(path)
    budget = dict(config.get("target_budget") or {})
    for dimension in DIMENSIONS:
        if dimension not in budget or is_unset(budget.get(dimension)):
            raise ConfigError(f"configs/metrics.yaml target_budget.{dimension} is missing.")
    taus = [float(item) for item in config.get("redundancy_taus") or []]
    if taus != [0.6, 0.7, 0.8, 0.9]:
        raise ConfigError("configs/metrics.yaml redundancy_taus must be [0.6, 0.7, 0.8, 0.9].")
    classifier = dict(config.get("classifier") or {})
    if float(classifier.get("temperature", 0.0)) != 0.0:
        raise ConfigError("Classifier temperature must be 0.0.")
    return config


def load_sets(run_dir: Path) -> list[dict[str, Any]]:
    run_dir = Path(run_dir)
    for name in ("all_sets.jsonl", "question_sets.jsonl"):
        path = run_dir / name
        if path.is_file():
            return read_jsonl(path)
    sets_dir = run_dir / "sets"
    if sets_dir.is_dir():
        return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(sets_dir.glob("*.json"))]
    raise ConfigError(f"{run_dir} has no question sets.")


def set_key(row: Mapping[str, Any]) -> tuple[str, str, int]:
    return (str(row["pair_id"]), str(row["arm"]), int(row["repeat_id"]))


def opaque_question_id(row: Mapping[str, Any], index: int) -> str:
    """Stable question id that does not contain the arm name."""
    payload = f"{row['pair_id']}|{row.get('arm')}|{int(row['repeat_id'])}|{index}|{json.dumps(row.get('questions') or [], ensure_ascii=False)}"
    return "q" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def metric_columns(taus: Sequence[float]) -> list[str]:
    return [
        "pair_id",
        "repeat_id",
        "arm",
        "status",
        "valid",
        "n_questions",
        "empty_questions",
        "over_word_limit",
        "mean_words",
        "median_words",
        "min_words",
        "max_words",
        "total_words",
        "coverage_fraction",
        "l1_budget_deviation",
        "normalised_entropy",
        *[f"redundancy_tau_{float(tau):.1f}" for tau in taus],
        "mean_pairwise_similarity",
        "relevance_jd",
        "relevance_cv",
    ]


def _cell(value: Any) -> Any:
    if value is None:
        return "TBD"
    if isinstance(value, bool):
        return "true" if value else "false"
    return value


def plan_classifier_batches(
    sets: Sequence[Mapping[str, Any]],
    pairs_by_id: Mapping[str, Mapping[str, Any]],
    classifier: CompetencyClassifier,
) -> list[dict[str, Any]]:
    """Batch questions that share a job description. Arm names are not sent."""
    by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in sets:
        pair_id = str(row["pair_id"])
        for index, question in enumerate(row.get("questions") or []):
            by_pair[pair_id].append(
                {
                    "id": opaque_question_id(row, index),
                    "text": str(question),
                    "pair_id": pair_id,
                    "question_index": index,
                    "arm": str(row["arm"]),
                    "repeat_id": int(row["repeat_id"]),
                }
            )
    batches: list[dict[str, Any]] = []
    for pair_id in sorted(by_pair):
        pair = pairs_by_id.get(pair_id)
        if pair is None:
            raise ConfigError(f"No CV/JD text for pair {pair_id}.")
        planned = classifier.planned_batches(by_pair[pair_id], jd_text=str(pair["jd_text_llm"]))
        for batch in planned:
            # The classifier sees only opaque ids and question text.
            batch["questions"] = [
                {"id": item["id"], "text": item["text"], "pair_id": item["pair_id"]}
                for item in batch["questions"]
            ]
            batches.append(batch)
    return batches


def estimate_classifier(client: LLMClient, batches: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    calls = 0
    input_tokens = 0
    output_tokens = 0
    cost = 0.0
    for batch in batches:
        result = client.complete(
            "classifier",
            batch["messages"],
            CLASSIFY_SCHEMA,
            pair_id=batch["pair_id"],
            temperature=0.0,
        )
        calls += 1
        input_tokens += int(result.input_tokens)
        output_tokens += int(result.output_tokens)
        cost += float(result.cost_usd)
    within = True
    error = None
    try:
        client.budget.check_before_call(cost)
    except Exception as exc:
        within = False
        error = str(exc)
    return {
        "calls": calls,
        "input_tokens": input_tokens,
        "output_tokens_upper_bound": output_tokens,
        "estimated_usd": cost,
        "within_budget": within,
        "budget_error": error,
        "budget_report": client.budget.dry_run_report(cost),
    }


def require_batch_labels(parsed: Any, questions: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    """Reject a classifier reply that omits or mislabels any requested question id."""
    if not isinstance(parsed, Mapping):
        raise ConfigError("Classifier did not return a JSON object.")
    by_id = {
        str(item.get("id")): str(item.get("competency"))
        for item in parsed.get("items", [])
    }
    labels: dict[str, str] = {}
    for question in questions:
        question_id = str(question["id"])
        label = by_id.get(question_id)
        if label not in DIMENSIONS:
            raise ConfigError(f"Classifier returned an invalid label for {question_id}: {label!r}")
        labels[question_id] = label
    return labels


def classify_batches(
    classifier: CompetencyClassifier,
    batches: Sequence[Mapping[str, Any]],
    *,
    concurrency: int,
) -> dict[str, dict[str, Any]]:
    labels: dict[str, dict[str, Any]] = {}
    lock = threading.Lock()

    def one(batch: Mapping[str, Any]) -> list[dict[str, Any]]:
        overrides: dict[str, Any] = {"temperature": 0.0}
        if classifier.max_tokens is not None:
            overrides["max_tokens"] = classifier.max_tokens

        def accept(parsed: Any) -> None:
            require_batch_labels(parsed, batch["questions"])

        completion = classifier.client.complete(
            "classifier",
            batch["messages"],
            CLASSIFY_SCHEMA,
            pair_id=batch["pair_id"],
            accept=accept,
            **overrides,
        )
        if completion.dry_run:
            return []
        if str(completion.finish_reason or "") == "length":
            raise ConfigError("Classifier finish_reason=length.")
        by_id = require_batch_labels(completion.parsed, batch["questions"])
        rows = []
        for question in batch["questions"]:
            question_id = str(question["id"])
            rows.append(
                {
                    "question_id": question_id,
                    "competency": by_id[question_id],
                    "prompt_file_hash": classifier.prompt_hash,
                    "call_prompt_hash": completion.prompt_hash,
                    "finish_reason": completion.finish_reason,
                }
            )
        return rows

    with ThreadPoolExecutor(max_workers=max(1, int(concurrency))) as pool:
        futures = [pool.submit(one, batch) for batch in batches]
        for future in as_completed(futures):
            for row in future.result():
                with lock:
                    if row["question_id"] in labels:
                        raise ConfigError(f"Duplicate classifier label for {row['question_id']}.")
                    labels[row["question_id"]] = row
    return labels


def load_existing_labels(path: Path) -> dict[str, dict[str, Any]]:
    labels: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path):
        question_id = str(row.get("question_id") or "")
        if question_id and row.get("competency") in DIMENSIONS:
            labels[question_id] = dict(row)
    return labels


def embed_texts(texts: Sequence[str], embed: Embedder) -> dict[str, np.ndarray]:
    unique = list(dict.fromkeys(str(text) for text in texts))
    if not unique:
        return {}
    vectors = np.asarray(embed(unique), dtype=float)
    return {text: vectors[index] for index, text in enumerate(unique)}


def score_sets(
    sets: Sequence[Mapping[str, Any]],
    pairs_by_id: Mapping[str, Mapping[str, Any]],
    labels: Mapping[str, Mapping[str, Any]],
    *,
    embed: Embedder,
    metrics_config: Mapping[str, Any],
) -> list[dict[str, Any]]:
    texts: list[str] = []
    for row in sets:
        pair = pairs_by_id[str(row["pair_id"])]
        texts.extend(str(item) for item in row.get("questions") or [])
        texts.append(str(pair["jd_text_llm"]))
        texts.append(str(pair["cv_text_llm"]))
    vectors = embed_texts(texts, embed)
    taus = [float(item) for item in metrics_config["redundancy_taus"]]
    budget = {key: float(value) for key, value in dict(metrics_config["target_budget"]).items()}
    rows: list[dict[str, Any]] = []
    for question_set in sets:
        pair_id = str(question_set["pair_id"])
        questions = [str(item) for item in question_set.get("questions") or []]
        pair = pairs_by_id[pair_id]
        question_ids = [opaque_question_id(question_set, index) for index in range(len(questions))]
        assigned = [labels.get(question_id, {}).get("competency") for question_id in question_ids]
        complete_labels = [str(label) for label in assigned] if assigned and all(label in DIMENSIONS for label in assigned) else None
        scored = score_question_set(
            questions,
            complete_labels,
            [vectors[item] for item in questions] if questions else None,
            vectors[str(pair["jd_text_llm"])],
            vectors[str(pair["cv_text_llm"])],
            target_budget=budget,
            taus=taus,
            expected_n=int(metrics_config["n_questions"]),
            max_words=int(metrics_config["max_words_per_question"]),
            status=str(question_set.get("status") or ""),
        )
        rows.append(
            {
                "pair_id": pair_id,
                "repeat_id": int(question_set["repeat_id"]),
                "arm": str(question_set["arm"]),
                "status": str(question_set.get("status") or ""),
                **scored,
            }
        )
    rows.sort(key=lambda item: (item["pair_id"], item["arm"], item["repeat_id"]))
    return rows


def write_metrics(path: Path, rows: Sequence[Mapping[str, Any]], taus: Sequence[float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = metric_columns(taus)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: _cell(row.get(column)) for column in columns})


def label_rows(sets: Sequence[Mapping[str, Any]], labels: Mapping[str, Mapping[str, Any]], prompt_file_hash: str) -> list[dict[str, Any]]:
    rows = []
    for question_set in sets:
        for index, question in enumerate(question_set.get("questions") or []):
            question_id = opaque_question_id(question_set, index)
            labelled = labels.get(question_id) or {}
            rows.append(
                {
                    "pair_id": str(question_set["pair_id"]),
                    "repeat_id": int(question_set["repeat_id"]),
                    "arm": str(question_set["arm"]),
                    "question_index": index,
                    "question_id": question_id,
                    "question": str(question),
                    "competency": labelled.get("competency"),
                    "prompt_file_hash": labelled.get("prompt_file_hash") or prompt_file_hash,
                    "call_prompt_hash": labelled.get("call_prompt_hash"),
                }
            )
    return rows


def build_classifier(root: Path, client: LLMClient, metrics_config: Mapping[str, Any]) -> CompetencyClassifier:
    classifier_cfg = dict(metrics_config.get("classifier") or {})
    prompt_path = Path(root) / str(classifier_cfg["prompt"])
    prompt, digest = load_prompt(prompt_path)
    models = load_yaml(Path(root) / "configs" / "models.yaml")
    classifier_model = dict(models.get("classifier") or {})
    if float(classifier_model.get("temperature")) != 0.0:
        raise ConfigError("models.yaml classifier.temperature must be 0.0.")
    return CompetencyClassifier(
        client,
        prompt_template=prompt,
        prompt_hash=digest,
        batch_size=int(classifier_cfg.get("batch_size") or 8),
        seed=int(classifier_cfg.get("order_seed") or 42),
        temperature=0.0,
        max_tokens=int(classifier_model["max_tokens"]),
    )


def pairs_index(root: Path) -> dict[str, dict[str, Any]]:
    frame = load_pairs_with_llm_texts(root)
    return {str(row["pair_id"]): row for row in frame.to_dict(orient="records")}


def default_classifier_run(root: Path, *, dry_run: bool) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    suffix = "dry" if dry_run else "live"
    return Path(root) / "experiments" / f"{stamp}-p1-score-classifier-{suffix}"


def open_classifier_client(root: Path, classifier_run: Path, *, dry_run: bool, providers: Mapping[str, Any] | None = None) -> tuple[LLMClient, RunContext]:
    classifier_run = Path(classifier_run)
    run = RunContext(
        classifier_run.name,
        "p1",
        "classifier",
        "classifier",
        experiments_dir=classifier_run.parent,
        dry_run=dry_run,
    )
    config = load_config(root)
    client = LLMClient(run, config=config, providers=providers)
    return client, run


__all__ = [
    "build_classifier",
    "classify_batches",
    "default_classifier_run",
    "estimate_classifier",
    "label_rows",
    "load_existing_labels",
    "load_metrics_config",
    "load_sets",
    "open_classifier_client",
    "pairs_index",
    "plan_classifier_batches",
    "randomise_question_order",
    "score_sets",
    "write_jsonl",
    "write_metrics",
]

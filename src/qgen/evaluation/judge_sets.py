"""Blind LLM judging of question-set relevance and redundancy.

Serves: RO3 | Phase 1.6.

Judge scores are secondary. Human ratings remain the primary evidence.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import threading
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from qgen.config import ConfigError, load_yaml
from qgen.data.jobfit import quadratic_weighted_kappa, spearman_correlation
from qgen.evaluation.competency import load_prompt
from qgen.evaluation.score_sets import load_sets, read_jsonl, write_jsonl
from qgen.llm.client import LLMClient

JUDGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["items", "redundancy"],
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["id", "relevance"],
                "properties": {
                    "id": {"type": "string"},
                    "relevance": {"type": "integer", "minimum": 1, "maximum": 5},
                },
            },
        },
        "redundancy": {"type": "integer", "minimum": 1, "maximum": 5},
    },
}

SCORE_COLUMNS = (
    "pair_id",
    "arm",
    "generation_repeat_id",
    "judge_repeat_id",
    "question_index",
    "presented_order",
    "relevance",
    "set_redundancy",
    "status",
    "finish_reason",
    "prompt_file_hash",
    "call_prompt_hash",
    "input_tokens",
    "output_tokens",
    "reasoning_tokens",
    "cost_usd",
    "seed",
)


def load_judge_config(root: Path) -> dict[str, Any]:
    metrics = load_yaml(Path(root) / "configs" / "metrics.yaml")
    judge = dict(metrics.get("judge") or {})
    if float(judge.get("temperature", 0.0)) != 0.0:
        raise ConfigError("Judge temperature must be 0.0.")
    prompt_rel = str(judge.get("prompt") or "prompts/judge_relevance_v1.md")
    prompt, digest = load_prompt(Path(root) / prompt_rel)
    lowered = prompt.casefold()
    for banned in ("baseline_naive", "baseline_instructed", "treatment", "pipeline"):
        if banned in lowered:
            raise ConfigError(f"Judge prompt must not mention {banned}.")
    models = load_yaml(Path(root) / "configs" / "models.yaml")
    judge_model = dict(models.get("judge") or {})
    if float(judge_model.get("temperature")) != 0.0:
        raise ConfigError("models.yaml judge.temperature must be 0.0.")
    return {
        "prompt": prompt,
        "prompt_file_hash": digest,
        "order_seed": int(judge.get("order_seed") or 42),
        "temperature": 0.0,
        "concurrency": int(judge.get("concurrency") or 4),
        "stability_pairs_per_arm": int(judge.get("stability_pairs_per_arm") or 20),
        "max_tokens": int(judge_model["max_tokens"]),
    }


def _opaque_id(question_set: Mapping[str, Any], index: int) -> str:
    payload = f"{question_set['pair_id']}|{question_set.get('arm')}|{int(question_set['repeat_id'])}|{index}"
    return "q" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def present_questions(question_set: Mapping[str, Any], *, order_seed: int, judge_repeat_id: int) -> list[dict[str, Any]]:
    """Randomise question order and keep the original index for mapping back."""
    questions = [str(item) for item in question_set.get("questions") or []]
    rows = [
        {"id": _opaque_id(question_set, index), "text": text, "question_index": index}
        for index, text in enumerate(questions)
    ]
    seed = int(order_seed) + int(judge_repeat_id)
    # Mix the pair identity into the seed so each set has its own order.
    salt = int(hashlib.sha256(str(question_set["pair_id"]).encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed + salt)
    order = [rows[int(index)] for index in rng.permutation(len(rows))]
    for presented, row in enumerate(order):
        row["presented_order"] = presented
    return order


def judge_messages(prompt: str, *, cv_text: str, jd_text: str, presented: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    payload = [{"id": str(item["id"]), "text": str(item["text"])} for item in presented]
    content = (
        prompt.replace("{{cv_text}}", cv_text)
        .replace("{{jd_text}}", jd_text)
        .replace("{{questions_json}}", json.dumps(payload, ensure_ascii=False))
    )
    return [
        {"role": "system", "content": "Return only valid JSON that matches the requested schema."},
        {"role": "user", "content": content},
    ]


def shuffle_sets(sets: Sequence[Mapping[str, Any]], *, seed: int) -> list[dict[str, Any]]:
    rows = [dict(row) for row in sets]
    order = np.random.default_rng(int(seed)).permutation(len(rows))
    return [rows[int(index)] for index in order]


def select_stability_sets(sets: Sequence[Mapping[str, Any]], *, per_arm: int, seed: int, preferred_pair_ids: Sequence[str] | None = None) -> list[dict[str, Any]]:
    """Choose ``per_arm`` sets from each arm for the stability re-judge."""
    by_arm: dict[str, list[dict[str, Any]]] = {}
    for row in sets:
        by_arm.setdefault(str(row["arm"]), []).append(dict(row))
    chosen: list[dict[str, Any]] = []
    preferred = [str(item) for item in preferred_pair_ids or []]
    for arm in sorted(by_arm):
        rows = sorted(by_arm[arm], key=lambda item: (str(item["pair_id"]), int(item["repeat_id"])))
        if preferred:
            wanted = set(preferred)
            picked = [row for row in rows if str(row["pair_id"]) in wanted]
            if len(picked) < per_arm:
                raise ConfigError(f"Stability subset for {arm} has {len(picked)} sets; need {per_arm}.")
            chosen.extend(picked[:per_arm])
        else:
            rng = np.random.default_rng(int(seed))
            order = rng.permutation(len(rows))
            chosen.extend(rows[int(index)] for index in order[:per_arm])
    return shuffle_sets(chosen, seed=seed)


def plan_judge_calls(
    sets: Sequence[Mapping[str, Any]],
    pairs_by_id: Mapping[str, Mapping[str, Any]],
    *,
    prompt: str,
    order_seed: int,
    judge_repeat_id: int,
) -> list[dict[str, Any]]:
    planned = []
    for question_set in sets:
        pair_id = str(question_set["pair_id"])
        pair = pairs_by_id.get(pair_id)
        if pair is None:
            raise ConfigError(f"No CV/JD text for pair {pair_id}.")
        presented = present_questions(question_set, order_seed=order_seed, judge_repeat_id=judge_repeat_id)
        messages = judge_messages(
            prompt,
            cv_text=str(pair["cv_text_llm"]),
            jd_text=str(pair["jd_text_llm"]),
            presented=presented,
        )
        planned.append({"set": dict(question_set), "presented": presented, "messages": messages})
    return planned


def map_judge_scores(planned: Mapping[str, Any], parsed: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Map shuffled judge items back to the original question order."""
    items = parsed.get("items")
    if not isinstance(items, list):
        raise ConfigError("Judge JSON is missing items.")
    by_id = {str(item.get("id")): item for item in items}
    redundancy = int(parsed["redundancy"])
    if redundancy < 1 or redundancy > 5:
        raise ConfigError("Judge redundancy must be 1-5.")
    mapped = []
    for item in planned["presented"]:
        scored = by_id.get(str(item["id"]))
        if scored is None:
            raise ConfigError(f"Judge omitted question {item['id']}.")
        relevance = int(scored["relevance"])
        if relevance < 1 or relevance > 5:
            raise ConfigError("Judge relevance must be 1-5.")
        mapped.append(
            {
                "question_index": int(item["question_index"]),
                "presented_order": int(item["presented_order"]),
                "relevance": relevance,
                "set_redundancy": redundancy,
            }
        )
    mapped.sort(key=lambda row: row["question_index"])
    return mapped


def _set_output_path(out_dir: Path, question_set: Mapping[str, Any], judge_repeat_id: int) -> Path:
    pair_id = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in str(question_set["pair_id"]))
    arm = str(question_set["arm"])
    return out_dir / "sets" / f"{pair_id}__{arm}__g{int(question_set['repeat_id'])}__j{int(judge_repeat_id)}.json"


def estimate_judge(client: LLMClient, planned: Sequence[Mapping[str, Any]], *, judge_repeat_id: int, max_tokens: int) -> dict[str, Any]:
    calls = 0
    input_tokens = 0
    output_tokens = 0
    cost = 0.0
    for item in planned:
        result = client.complete(
            "judge",
            item["messages"],
            JUDGE_SCHEMA,
            pair_id=str(item["set"]["pair_id"]),
            temperature=0.0,
            max_tokens=max_tokens,
            repeat_id=int(judge_repeat_id),
            seed=42 + int(judge_repeat_id),
            arm=str(item["set"]["arm"]),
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


def judge_one(
    client: LLMClient,
    planned: Mapping[str, Any],
    *,
    judge_repeat_id: int,
    max_tokens: int,
    prompt_file_hash: str,
) -> dict[str, Any]:
    question_set = planned["set"]
    seed = 42 + int(judge_repeat_id)
    def accept(parsed: Any) -> None:
        map_judge_scores(planned, parsed or {})

    completion = client.complete(
        "judge",
        planned["messages"],
        JUDGE_SCHEMA,
        pair_id=str(question_set["pair_id"]),
        temperature=0.0,
        max_tokens=max_tokens,
        repeat_id=int(judge_repeat_id),
        seed=seed,
        arm=str(question_set["arm"]),
        accept=accept,
    )
    base = {
        "pair_id": str(question_set["pair_id"]),
        "arm": str(question_set["arm"]),
        "generation_repeat_id": int(question_set["repeat_id"]),
        "judge_repeat_id": int(judge_repeat_id),
        "finish_reason": completion.finish_reason,
        "prompt_file_hash": prompt_file_hash,
        "call_prompt_hash": completion.prompt_hash,
        "input_tokens": int(completion.input_tokens),
        "output_tokens": int(completion.output_tokens),
        "reasoning_tokens": int(getattr(completion, "reasoning_tokens", 0) or 0),
        "cost_usd": float(completion.cost_usd),
        "seed": seed,
    }
    if completion.dry_run:
        return {**base, "status": "dry_run", "scores": []}
    if str(completion.finish_reason or "") == "length":
        return {**base, "status": "failed", "error": "finish_reason=length", "scores": []}
    try:
        scores = map_judge_scores(planned, completion.parsed or {})
    except (ConfigError, KeyError, TypeError, ValueError) as exc:
        return {**base, "status": "failed", "error": str(exc), "scores": []}
    return {**base, "status": "ok", "scores": scores}


def run_judge_calls(
    client: LLMClient,
    planned: Sequence[Mapping[str, Any]],
    out_dir: Path,
    *,
    judge_repeat_id: int,
    max_tokens: int,
    prompt_file_hash: str,
    concurrency: int,
) -> list[dict[str, Any]]:
    out_dir = Path(out_dir)
    (out_dir / "sets").mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    lock = threading.Lock()

    def one(item: Mapping[str, Any]) -> dict[str, Any]:
        path = _set_output_path(out_dir, item["set"], judge_repeat_id)
        if path.is_file():
            previous = json.loads(path.read_text(encoding="utf-8"))
            if previous.get("status") == "ok":
                return previous
        payload = judge_one(
            client,
            item,
            judge_repeat_id=judge_repeat_id,
            max_tokens=max_tokens,
            prompt_file_hash=prompt_file_hash,
        )
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return payload

    with ThreadPoolExecutor(max_workers=max(1, int(concurrency))) as pool:
        futures = [pool.submit(one, item) for item in planned]
        for future in as_completed(futures):
            payload = future.result()
            with lock:
                results.append(payload)
    results.sort(key=lambda row: (row["pair_id"], row["arm"], row["generation_repeat_id"], row["judge_repeat_id"]))
    return results


def score_rows(results: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for result in results:
        scores = list(result.get("scores") or [])
        if not scores:
            rows.append({column: result.get(column, "") for column in SCORE_COLUMNS})
            continue
        for score in scores:
            row = {column: result.get(column, "") for column in SCORE_COLUMNS}
            row.update(score)
            rows.append(row)
    return rows


def write_scores(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(SCORE_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in SCORE_COLUMNS})


def _finite(value: float) -> float | None:
    if value is None or not math.isfinite(float(value)):
        return None
    return float(value)


def stability_agreement(first: Sequence[Mapping[str, Any]], second: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Spearman and quadratic weighted kappa between two judging passes."""
    def index(rows: Sequence[Mapping[str, Any]]) -> dict[tuple[str, str, int, int], Mapping[str, Any]]:
        return {
            (str(row["pair_id"]), str(row["arm"]), int(row["generation_repeat_id"]), int(row["question_index"])): row
            for row in rows
            if row.get("status") == "ok" and row.get("relevance") not in ("", None)
        }

    left = index(first)
    right = index(second)
    shared = sorted(set(left) & set(right))
    if not shared:
        return {"n_questions": 0, "relevance_spearman": None, "relevance_weighted_kappa": None, "redundancy_spearman": None, "redundancy_weighted_kappa": None}
    rel_a = [float(left[key]["relevance"]) for key in shared]
    rel_b = [float(right[key]["relevance"]) for key in shared]
    set_keys = sorted({key[:3] for key in shared})
    red_a = [float(left[key + (0,)]["set_redundancy"]) if key + (0,) in left else float(next(left[k]["set_redundancy"] for k in shared if k[:3] == key)) for key in set_keys]
    red_b = [float(right[key + (0,)]["set_redundancy"]) if key + (0,) in right else float(next(right[k]["set_redundancy"] for k in shared if k[:3] == key)) for key in set_keys]
    return {
        "n_questions": len(shared),
        "n_sets": len(set_keys),
        "relevance_spearman": _finite(spearman_correlation(rel_a, rel_b)),
        "relevance_weighted_kappa": _finite(quadratic_weighted_kappa(rel_a, rel_b)),
        "redundancy_spearman": _finite(spearman_correlation(red_a, red_b)),
        "redundancy_weighted_kappa": _finite(quadratic_weighted_kappa(red_a, red_b)),
    }


__all__ = [
    "JUDGE_SCHEMA",
    "estimate_judge",
    "load_judge_config",
    "load_sets",
    "map_judge_scores",
    "plan_judge_calls",
    "present_questions",
    "read_jsonl",
    "run_judge_calls",
    "score_rows",
    "select_stability_sets",
    "shuffle_sets",
    "stability_agreement",
    "write_jsonl",
    "write_scores",
]

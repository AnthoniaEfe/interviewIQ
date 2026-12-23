"""Phase 1.2 baseline runner and calibration pilot.

Serves: RO3 | Phase 1.2.

The pilot compares two reasoning-effort settings on dev pairs only. Dry-run
counts tokens and estimated USD without calling an API. Live calls require an
explicit live flag.
"""

from __future__ import annotations

import json
import math
import shutil
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from qgen.config import AppConfig, ConfigError, ModelPrice, is_unset, load_config, load_yaml
from qgen.data.pair_llm import load_pairs_with_llm_texts
from qgen.data.prep.manifest import git_commit
from qgen.llm.budget import BudgetExceededError
from qgen.data.splits import verify_splits
from qgen.evaluation.competency import CompetencyClassifier, load_prompt
from qgen.llm.client import LLMClient, RunContext
from qgen.llm.cost import estimate_call_cost_usd
from qgen.llm.tokens import count_chat_tokens
from qgen.pipeline.baseline import BASELINE_ARMS, BaselineGenerator
from qgen.prompts.baseline import build_baseline_messages, load_arm_prompt, word_count

JUDGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["items", "coverage", "redundancy"],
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
        "coverage": {"type": "integer", "minimum": 1, "maximum": 5},
        "redundancy": {"type": "integer", "minimum": 1, "maximum": 5},
    },
}
PILOT_CONFIG = "configs/pilot_baseline.yaml"


def load_pilot_config(root: Path) -> dict[str, Any]:
    pilot = load_yaml(root / PILOT_CONFIG)
    if str(pilot.get("split")) != "dev":
        raise ConfigError("The Phase 1.2 pilot split must be dev.")
    efforts = [str(item) for item in pilot.get("compare_reasoning_efforts") or []]
    if efforts != ["none", "low"]:
        raise ConfigError("Pilot comparison efforts must be [none, low].")
    return pilot


def select_pairs(pairs: pd.DataFrame, *, split: str, limit: int | None, seed: int) -> pd.DataFrame:
    """Select pairs from one frozen split, stratified by tier when possible."""
    if split not in {"dev", "test"}:
        raise ConfigError(f"Unknown split {split!r}.")
    pool = pairs[pairs["split"].astype(str) == split].copy()
    if pool.empty:
        raise ConfigError(f"No pairs in split {split!r}.")
    if limit is None or int(limit) >= len(pool):
        frame = pool.sort_values("pair_id").reset_index(drop=True)
    else:
        limit = int(limit)
        if limit < 1:
            raise ConfigError("--limit must be at least 1.")
        rng = np.random.default_rng(int(seed))
        tiers = [tier for tier in ("strong", "partial", "weak") if (pool["tier"].astype(str) == tier).any()]
        chosen: list[pd.DataFrame] = []
        remaining = limit
        if tiers:
            base, extra = divmod(limit, len(tiers))
            for index, tier in enumerate(tiers):
                group = pool[pool["tier"].astype(str) == tier]
                take = min(len(group), base + (1 if index < extra else 0), remaining)
                if take:
                    chosen.append(group.sample(n=take, random_state=int(rng.integers(0, 1_000_000_000))))
                    remaining -= take
        frame = pd.concat(chosen, ignore_index=True) if chosen else pool.iloc[0:0]
        if remaining:
            leftover = pool[~pool["pair_id"].isin(frame["pair_id"])]
            frame = pd.concat(
                [frame, leftover.sample(n=remaining, random_state=int(rng.integers(0, 1_000_000_000)))],
                ignore_index=True,
            )
        frame = frame.sort_values("pair_id").reset_index(drop=True)
    order = np.random.default_rng(int(seed)).permutation(len(frame))
    return frame.iloc[order].reset_index(drop=True)


def resolve_arms(arm: str) -> list[str]:
    if arm in {"both", "all"}:
        return list(BASELINE_ARMS)
    if arm in BASELINE_ARMS:
        return [arm]
    raise ConfigError(f"Unknown arm {arm!r}. Expected both, baseline_naive, or baseline_instructed.")


def make_run_id(run_name: str, *, dry_run: bool) -> str:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    suffix = "dry" if dry_run else "live"
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in run_name).strip("-") or "baseline"
    return f"{stamp}-{safe}-{suffix}"


def _price(root: Path, model: str) -> ModelPrice:
    row = load_yaml(root / "configs" / "pricing.yaml")[model]
    return ModelPrice(
        model=model,
        input_per_1m=float(row["input_per_1m"]),
        cached_input_per_1m=float(row["cached_input_per_1m"]),
        output_per_1m=float(row["output_per_1m"]),
        currency=str(row["currency"]),
        source_url=str(row["source_url"]),
        retrieved_on=str(row["retrieved_on"]),
    )


def pilot_client(
    root: Path,
    run: RunContext,
    *,
    reasoning_effort: str,
    max_tokens: int,
    providers: Mapping[str, Any] | None = None,
) -> LLMClient:
    """Build a client whose in-memory generation settings match this pilot stage."""
    config = load_config(root)
    models = json.loads(json.dumps(config.models_raw))
    generation = dict(models["generation"])
    generation["reasoning_effort"] = reasoning_effort
    generation["max_tokens"] = int(max_tokens)
    models["generation"] = generation
    pilot_config = AppConfig(
        root=config.root,
        models_raw=models,
        pricing_raw=config.pricing_raw,
        budget_raw=config.budget_raw,
    )
    return LLMClient(run, config=pilot_config, providers=providers)


def judge_messages(template: str, *, cv_text: str, jd_text: str, questions: Sequence[Mapping[str, str]]) -> list[dict[str, str]]:
    payload = [{"id": str(item["id"]), "text": str(item["text"])} for item in questions]
    content = (
        template.replace("{{cv_text}}", cv_text)
        .replace("{{jd_text}}", jd_text)
        .replace("{{questions_json}}", json.dumps(payload, ensure_ascii=False))
    )
    return [
        {"role": "system", "content": "Return only valid JSON that matches the requested schema."},
        {"role": "user", "content": content},
    ]


def placeholder_questions(pair_id: str, arm: str, n_questions: int) -> list[dict[str, str]]:
    text = " ".join(["word"] * 40)
    return [{"id": f"{pair_id}:{arm}:{index}", "text": text, "pair_id": pair_id} for index in range(n_questions)]


def question_rows(question_set: Mapping[str, Any]) -> list[dict[str, str]]:
    pair_id = str(question_set["pair_id"])
    arm = str(question_set["arm"])
    questions = list(question_set.get("questions") or [])
    return [
        {"id": f"{pair_id}:{arm}:{index}", "text": str(text), "pair_id": pair_id}
        for index, text in enumerate(questions)
    ]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), ensure_ascii=False) + "\n")


def append_cost_ledger(root: Path, row: Mapping[str, Any]) -> None:
    path = root / "docs" / "costs.md"
    lines = path.read_text(encoding="utf-8").splitlines()
    insert_at = None
    for index, line in enumerate(lines):
        if line.startswith("| 20"):
            insert_at = index
    if insert_at is None:
        raise ConfigError("docs/costs.md has no ledger rows.")
    line = (
        f"| {row['date']} | {row['run_id']} | {row['phase']} | {row['stage']} | {row['arm']} | "
        f"{row['calls']} | {row['input_tokens']} | {row['output_tokens']} | {row['usd']} | "
        f"{row['cumulative']} | {row['phase_budget']} | {row['remaining']} |"
    )
    lines.insert(insert_at + 1, line)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def spend_usd(root: Path, phase: str | None = None) -> float:
    total = 0.0
    for summary in sorted((root / "experiments").glob("*/cost_summary.json")):
        payload = json.loads(summary.read_text(encoding="utf-8"))
        if phase is not None and payload.get("phase") != phase:
            continue
        run_id = str(payload.get("run_id") or summary.parent.name)
        # Dry-run summaries may store estimates. Only live spend is cumulative.
        if payload.get("dry_run") or "dry" in run_id:
            continue
        total += float((payload.get("totals") or {}).get("cost_usd") or 0.0)
    return total


def record_ledger(root: Path, run: RunContext, estimate: Mapping[str, Any] | None = None) -> None:
    summary = run.close()
    totals = summary.get("totals") or {}
    budget = load_yaml(root / "configs" / "budget.yaml")
    phase_cap = float((budget.get("phase_caps") or {}).get(run.phase))
    cumulative = spend_usd(root)
    phase_spent = spend_usd(root, run.phase)
    if run.dry_run and estimate is not None:
        calls = f"{int(estimate['calls'])} (estimate)"
        input_tokens = f"{int(estimate['input_tokens'])} (estimate)"
        output_tokens = f"{int(estimate['output_tokens_upper_bound'])} upper bound"
        usd = f"{float(estimate['estimated_usd']):.8f} estimate / 0 actual"
    else:
        calls = str(int(totals.get("calls") or 0))
        input_tokens = str(int(totals.get("input_tokens") or 0))
        output_tokens = str(int(totals.get("output_tokens") or 0))
        usd = f"{float(totals.get('cost_usd') or 0.0):.8f}"
    append_cost_ledger(
        root,
        {
            "date": datetime.now().strftime("%Y-%m-%d"),
            "run_id": run.run_id,
            "phase": run.phase,
            "stage": run.stage,
            "arm": run.arm,
            "calls": calls,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "usd": usd,
            "cumulative": f"{cumulative:.7f}",
            "phase_budget": f"{phase_cap:g}",
            "remaining": f"{phase_cap - phase_spent:.7f}",
        },
    )


def generation_settings(root: Path, *, reasoning_effort: str | None, seed: int, pilot: bool) -> dict[str, Any]:
    common = load_yaml(root / "configs" / "generation_common.yaml")
    pilot_cfg = load_pilot_config(root)
    if pilot:
        effort = reasoning_effort or str((pilot_cfg.get("compare_reasoning_efforts") or ["none"])[0])
        max_tokens = int(pilot_cfg["pilot_generation_max_tokens"])
        if not is_unset(common.get("max_tokens")):
            max_tokens = int(common["max_tokens"])
    else:
        if is_unset(common.get("reasoning_effort")) or is_unset(common.get("max_tokens")):
            raise ConfigError(
                "generation_common.reasoning_effort and max_tokens are TBD. "
                "Use the Phase 1.2 pilot until those settings are frozen."
            )
        effort = str(common["reasoning_effort"])
        if reasoning_effort is not None and str(reasoning_effort) != effort:
            raise ConfigError("reasoning_effort is frozen in configs/generation_common.yaml.")
        max_tokens = int(common["max_tokens"])
    return {"reasoning_effort": str(effort), "max_tokens": int(max_tokens), "base_seed": int(seed)}


def write_baseline_freeze(root: Path) -> Path:
    """Record hashes of the frozen baseline prompts and configs.

    Refuses to freeze while generation_common reasoning_effort or max_tokens is TBD.
    """
    import hashlib

    common = load_yaml(root / "configs" / "generation_common.yaml")
    for key in ("reasoning_effort", "max_tokens"):
        if is_unset(common.get(key)):
            raise ConfigError(f"Cannot freeze baseline: generation_common.{key} is TBD.")
    files = [
        "prompts/baseline_v1.md",
        "prompts/baseline_instructed_v1.md",
        "configs/generation_common.yaml",
        "configs/baseline_v1.yaml",
        "configs/models.yaml",
        "configs/pricing.yaml",
        "configs/budget.yaml",
    ]
    hashes = {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in files
    }
    payload = {
        "name": "baseline-v1",
        "frozen_on": datetime.now().strftime("%Y-%m-%d"),
        "git_hash": git_commit(root),
        "reasoning_effort": common["reasoning_effort"],
        "max_tokens": common["max_tokens"],
        "sha256": hashes,
    }
    path = root / "configs" / "baseline_v1.freeze.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def _is_rate_limit(exc: BaseException) -> bool:
    message = str(exc).lower()
    return "429" in message or "rate limit" in message or "rate_limit" in message or "too many requests" in message


def _set_path(run_dir: Path, pair_id: str, arm: str, repeat_id: int) -> Path:
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in pair_id)
    return run_dir / "sets" / f"{safe}__{arm}__r{int(repeat_id)}.json"


def _resume_dir(root: Path, run_name: str, *, dry_run: bool) -> Path | None:
    suffix = "dry" if dry_run else "live"
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in run_name).strip("-") or "baseline"
    matches = sorted((root / "experiments").glob(f"*-{safe}-{suffix}"))
    return matches[-1] if matches else None


def _snapshot_configs(root: Path, run_dir: Path) -> None:
    snapshot = run_dir / "config_snapshot"
    snapshot.mkdir(parents=True, exist_ok=True)
    for name in ("models.yaml", "pricing.yaml", "budget.yaml", "generation_common.yaml", "baseline_v1.yaml", "pilot_baseline.yaml"):
        source = root / "configs" / name
        if source.is_file():
            shutil.copy2(source, snapshot / name)


def run_baseline(
    root: Path,
    *,
    split: str,
    limit: int | None,
    arm: str,
    repeat_id: int,
    seed: int,
    run_name: str,
    dry_run: bool,
    pilot: bool = False,
    reasoning_effort: str | None = None,
    pair_ids: Sequence[str] | None = None,
    providers: Mapping[str, Any] | None = None,
    record_cost: bool = True,
    resume: bool = True,
    concurrency: int | None = None,
) -> dict[str, Any]:
    """Generate baseline question sets, or estimate them in dry-run."""
    verify_splits(root / "data" / "splits")
    pairs = load_pairs_with_llm_texts(root)
    arms = resolve_arms(arm)
    pilot_cfg = load_pilot_config(root)
    if pair_ids is None:
        selected = select_pairs(pairs, split=split, limit=limit, seed=seed)
    else:
        wanted = [str(item) for item in pair_ids]
        indexed = pairs.set_index(pairs["pair_id"].astype(str), drop=False)
        missing = [item for item in wanted if item not in indexed.index]
        if missing:
            raise ConfigError(f"Unknown pair ids: {missing[:3]}")
        selected = indexed.loc[wanted].reset_index(drop=True)
        if set(selected["split"].astype(str)) - {split}:
            raise ConfigError(f"Selected pairs are not all in split {split!r}.")
    if pilot and split != "dev" and not dry_run:
        raise ConfigError("The Phase 1.2 pilot may use dev pairs only.")
    settings = generation_settings(root, reasoning_effort=reasoning_effort, seed=seed, pilot=pilot)
    existing = _resume_dir(root, run_name, dry_run=dry_run) if resume else None
    run_id = existing.name if existing is not None else make_run_id(run_name, dry_run=dry_run)
    run = RunContext(run_id, "p1", "baseline", arm, experiments_dir=root / "experiments", dry_run=dry_run)
    client = pilot_client(
        root,
        run,
        reasoning_effort=settings["reasoning_effort"],
        max_tokens=settings["max_tokens"],
        providers=providers,
    )
    generator = BaselineGenerator(client, project_root=root, pilot_settings=settings)
    workers = int(concurrency if concurrency is not None else pilot_cfg.get("concurrency") or 4)
    retries = int(pilot_cfg.get("rate_limit_retries") or 4)
    backoff = float(pilot_cfg.get("rate_limit_backoff_s") or 2.0)
    sets_dir = run.run_dir / "sets"
    sets_dir.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    rows: list[dict[str, Any]] = []
    estimate: dict[str, Any] = {}

    def generate_one(pair: Mapping[str, Any], current_arm: str) -> dict[str, Any]:
        path = _set_path(run.run_dir, str(pair["pair_id"]), current_arm, repeat_id)
        if resume and path.is_file():
            previous = json.loads(path.read_text(encoding="utf-8"))
            if previous.get("status") in {"ok", "dry_run"}:
                previous["resumed"] = True
                return previous
        delay = backoff
        last_error: Exception | None = None
        for attempt in range(retries + 1):
            try:
                result = generator.generate(pair, current_arm, int(repeat_id))
                payload = result.as_dict()
                payload["reasoning_effort"] = settings["reasoning_effort"]
                payload["max_tokens"] = settings["max_tokens"]
                payload["split"] = split
                payload["resumed"] = False
                path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                return payload
            except BudgetExceededError:
                raise
            except Exception as exc:
                last_error = exc
                if not _is_rate_limit(exc) or attempt == retries:
                    raise
                time.sleep(delay)
                delay *= 2
        raise RuntimeError(f"Rate-limit retries exhausted: {last_error}")

    try:
        jobs = [(pair, current_arm) for pair in selected.to_dict(orient="records") for current_arm in arms]
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futures = [pool.submit(generate_one, pair, current_arm) for pair, current_arm in jobs]
            for future in as_completed(futures):
                payload = future.result()
                with lock:
                    rows.append(payload)
        rows.sort(key=lambda row: (str(row["pair_id"]), str(row["arm"])))
        calls = read_jsonl(run.run_dir / "llm_calls.jsonl")
        for payload in rows:
            matched = [
                float(call.get("latency_s") or 0.0)
                for call in calls
                if call.get("role") == "generation"
                and str(call.get("pair_id")) == str(payload["pair_id"])
                and str(call.get("arm")) == str(payload["arm"])
            ]
            payload["latency_s"] = sum(matched) if matched else None
            path = _set_path(run.run_dir, str(payload["pair_id"]), str(payload["arm"]), int(repeat_id))
            path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        write_jsonl(run.run_dir / "question_sets.jsonl", rows)
        write_jsonl(run.run_dir / "all_sets.jsonl", rows)
        _snapshot_configs(root, run.run_dir)
        estimate = estimate_from_sets(rows, client)
        manifest = {
            "run_id": run_id,
            "split": split,
            "arms": arms,
            "repeat_id": int(repeat_id),
            "seed": int(seed),
            "seeds": [int(seed) + int(repeat_id)],
            "git_hash": git_commit(root),
            "reasoning_effort": settings["reasoning_effort"],
            "max_tokens": settings["max_tokens"],
            "dry_run": dry_run,
            "pilot": pilot,
            "concurrency": workers,
            "pair_ids": [str(item) for item in selected["pair_id"].tolist()],
            "n_sets": len(rows),
            "resumed_sets": sum(1 for row in rows if row.get("resumed")),
            "estimate": estimate,
        }
        (run.run_dir / "baseline_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        if dry_run:
            (run.run_dir / "dry_run_estimate.json").write_text(json.dumps(estimate, indent=2) + "\n", encoding="utf-8")
        return manifest
    finally:
        if record_cost:
            record_ledger(root, run, estimate if dry_run else None)
        else:
            run.close()


def estimate_from_sets(rows: Sequence[Mapping[str, Any]], client: LLMClient) -> dict[str, Any]:
    calls = len(rows)
    input_tokens = sum(int((row.get("usage") or {}).get("input_tokens") or 0) for row in rows)
    output_tokens = sum(int((row.get("usage") or {}).get("output_tokens") or 0) for row in rows)
    cost = sum(float((row.get("usage") or {}).get("cost_usd") or 0.0) for row in rows)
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


def token_summary(values: Sequence[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "p95": None, "max": None}
    array = np.asarray(list(values), dtype=float)
    return {"mean": float(array.mean()), "p95": float(np.percentile(array, 95)), "max": float(array.max())}


def recommended_max_tokens(values: Sequence[float]) -> int | None:
    if not values:
        return None
    return int(math.ceil(1.5 * float(np.percentile(np.asarray(list(values), dtype=float), 95))))


def choose_effort(stage_rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> str:
    """Choose one reasoning effort for both arms.

    Predeclared order: higher parse-success rate, then lower length-finish rate,
    then lower mean cost per pair. A remaining tie chooses ``none``.
    """
    ranked = []
    for effort, rows in stage_rows.items():
        n = len(rows) or 1
        parse_success = sum(1 for row in rows if row.get("status") == "ok") / n
        length_rate = sum(1 for row in rows if row.get("finish_reason") == "length") / n
        cost = sum(float((row.get("usage") or {}).get("cost_usd") or 0.0) for row in rows) / n
        ranked.append((-parse_success, length_rate, cost, 0 if effort == "none" else 1, effort))
    ranked.sort()
    return str(ranked[0][4])


def temperature_status(calls: Sequence[Mapping[str, Any]], role: str) -> str:
    rows = [row for row in calls if row.get("role") == role]
    if not rows:
        return "TBD"
    errors = [str(row.get("error") or "") for row in rows]
    if any("temperature" in error.lower() for error in errors):
        return "rejected"
    if any(not row.get("error") for row in rows):
        return "accepted"
    return "not observed"


def role_stats(calls: Sequence[Mapping[str, Any]], role: str) -> dict[str, Any]:
    rows = [row for row in calls if row.get("role") == role]
    outputs = [float(row.get("output_tokens") or 0) for row in rows]
    reasoning = [float(row.get("reasoning_tokens") or 0) for row in rows]
    latencies = [float(row.get("latency_s") or 0.0) for row in rows]
    parsed = sum(1 for row in rows if not row.get("error"))
    return {
        "calls": len(rows),
        "parse_success": parsed,
        "parse_success_rate": (parsed / len(rows)) if rows else None,
        "finish_reason_counts": dict(Counter(str(row.get("finish_reason")) for row in rows)),
        "output_tokens": token_summary(outputs),
        "reasoning_tokens": token_summary(reasoning),
        "latency_s": token_summary(latencies),
        "cost_usd": float(sum(float(row.get("cost_usd") or 0.0) for row in rows)),
        "temperature_0": temperature_status(rows, role),
        "recommended_max_tokens": recommended_max_tokens(outputs),
        "reasoning_tokens_zero": bool(rows) and all(value == 0 for value in reasoning),
        "reasoning_tokens_min": min(reasoning) if reasoning else None,
    }


def eval_messages(root: Path, pair: Mapping[str, Any], question_set: Mapping[str, Any]) -> dict[str, Any]:
    pilot = load_pilot_config(root)
    classifier_prompt, classifier_hash = load_prompt(root / str(pilot["classifier_prompt"]))
    judge_prompt, judge_hash = load_prompt(root / str(pilot["judge_prompt"]))
    if "status: pilot" not in classifier_prompt or "status: pilot" not in judge_prompt:
        raise ConfigError("Pilot classifier and judge prompts must be marked status: pilot.")
    n_questions = int(load_yaml(root / "configs" / "generation_common.yaml")["n_questions"])
    pair_id = str(question_set["pair_id"])
    questions = question_rows(question_set) or placeholder_questions(pair_id, str(question_set["arm"]), n_questions)
    classifier = CompetencyClassifier(
        client=None,  # type: ignore[arg-type]
        prompt_template=classifier_prompt,
        prompt_hash=classifier_hash,
        batch_size=int(pilot.get("classifier_batch_size") or 8),
        seed=int(pilot.get("seed") or 42),
        temperature=0.0,
    )
    batches = classifier.planned_batches(questions, jd_text=str(pair["jd_text_llm"]))
    judge = judge_messages(judge_prompt, cv_text=str(pair["cv_text_llm"]), jd_text=str(pair["jd_text_llm"]), questions=questions)
    return {
        "classifier_batches": batches,
        "judge_messages": judge,
        "classifier_hash": classifier_hash,
        "judge_hash": judge_hash,
        "questions": questions,
    }


def estimate_calls_for(
    root: Path,
    pairs: pd.DataFrame,
    arms: Sequence[str],
    *,
    generation_max_tokens: int,
    include_evaluation: bool,
) -> dict[str, Any]:
    models = load_yaml(root / "configs" / "models.yaml")
    common = load_yaml(root / "configs" / "generation_common.yaml")
    n_questions = int(common["n_questions"])
    roles = {
        "generation": (str(models["generation"]["model"]), int(generation_max_tokens)),
        "classifier": (str(models["classifier"]["model"]), int(models["classifier"]["max_tokens"])),
        "judge": (str(models["judge"]["model"]), int(models["judge"]["max_tokens"])),
    }
    prices = {role: _price(root, model) for role, (model, _) in roles.items()}
    totals: dict[str, Any] = {
        "calls": 0,
        "input_tokens": 0,
        "output_tokens_upper_bound": 0,
        "estimated_usd": 0.0,
        "by_role": {
            role: {"calls": 0, "input_tokens": 0, "output_tokens_upper_bound": 0, "estimated_usd": 0.0}
            for role in roles
        },
    }

    def add(role: str, messages: list[dict[str, str]]) -> None:
        model, cap = roles[role]
        counted = count_chat_tokens(model, messages)
        cost = estimate_call_cost_usd(prices[role], input_tokens=counted, max_output_tokens=cap)
        totals["calls"] += 1
        totals["input_tokens"] += counted
        totals["output_tokens_upper_bound"] += cap
        totals["estimated_usd"] += cost
        bucket = totals["by_role"][role]
        bucket["calls"] += 1
        bucket["input_tokens"] += counted
        bucket["output_tokens_upper_bound"] += cap
        bucket["estimated_usd"] += cost

    for pair in pairs.to_dict(orient="records"):
        for arm in arms:
            template, _ = load_arm_prompt(root, arm)
            messages = build_baseline_messages(
                template,
                cv_text=str(pair["cv_text_llm"]),
                jd_text=str(pair["jd_text_llm"]),
                n_questions=n_questions,
            )
            add("generation", messages)
            if not include_evaluation:
                continue
            fake_set = {"pair_id": str(pair["pair_id"]), "arm": arm, "questions": []}
            planned = eval_messages(root, pair, fake_set)
            for batch in planned["classifier_batches"]:
                add("classifier", batch["messages"])
            add("judge", planned["judge_messages"])
    return totals


def evaluate_question_sets(
    root: Path,
    client: LLMClient,
    run: RunContext,
    question_sets: Sequence[Mapping[str, Any]],
    pairs_by_id: Mapping[str, Mapping[str, Any]],
) -> None:
    pilot = load_pilot_config(root)
    models = load_yaml(root / "configs" / "models.yaml")
    classifier_prompt, classifier_hash = load_prompt(root / str(pilot["classifier_prompt"]))
    classifier = CompetencyClassifier(
        client=client,
        prompt_template=classifier_prompt,
        prompt_hash=classifier_hash,
        batch_size=int(pilot.get("classifier_batch_size") or 8),
        seed=int(pilot.get("seed") or 42),
        temperature=0.0,
        max_tokens=int(models["classifier"]["max_tokens"]),
    )
    judge_prompt, judge_hash = load_prompt(root / str(pilot["judge_prompt"]))
    classifier_rows = []
    judge_rows = []
    for question_set in question_sets:
        if question_set.get("status") != "ok":
            continue
        pair = pairs_by_id[str(question_set["pair_id"])]
        questions = question_rows(question_set)
        run.set_stage("classifier")
        try:
            labelled = classifier.classify(questions, jd_text=str(pair["jd_text_llm"]))
            classifier_rows.append(
                {
                    "pair_id": question_set["pair_id"],
                    "arm": question_set["arm"],
                    "reasoning_effort": question_set.get("reasoning_effort"),
                    "status": "ok",
                    "labels": [{"id": item["id"], "competency": item.get("competency")} for item in labelled],
                    "prompt_file_hash": classifier_hash,
                }
            )
        except Exception as exc:
            classifier_rows.append(
                {
                    "pair_id": question_set["pair_id"],
                    "arm": question_set["arm"],
                    "reasoning_effort": question_set.get("reasoning_effort"),
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                    "prompt_file_hash": classifier_hash,
                }
            )
        run.set_stage("judge")
        messages = judge_messages(
            judge_prompt,
            cv_text=str(pair["cv_text_llm"]),
            jd_text=str(pair["jd_text_llm"]),
            questions=questions,
        )
        try:
            judged = client.complete(
                "judge",
                messages,
                JUDGE_SCHEMA,
                pair_id=str(question_set["pair_id"]),
                temperature=0.0,
                max_tokens=int(models["judge"]["max_tokens"]),
                seed=int(pilot.get("seed") or 42),
                arm=str(question_set["arm"]),
            )
            judge_rows.append(
                {
                    "pair_id": question_set["pair_id"],
                    "arm": question_set["arm"],
                    "reasoning_effort": question_set.get("reasoning_effort"),
                    "status": "ok" if judged.parsed is not None else "failed",
                    "parsed": judged.parsed,
                    "finish_reason": judged.finish_reason,
                    "prompt_file_hash": judge_hash,
                }
            )
        except Exception as exc:
            judge_rows.append(
                {
                    "pair_id": question_set["pair_id"],
                    "arm": question_set["arm"],
                    "reasoning_effort": question_set.get("reasoning_effort"),
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                    "prompt_file_hash": judge_hash,
                }
            )
    write_jsonl(run.run_dir / "classifier_labels.jsonl", classifier_rows)
    write_jsonl(run.run_dir / "judge_scores.jsonl", judge_rows)


def excerpt(text: str, limit: int = 280) -> str:
    compact = " ".join(str(text).split())
    if len(compact) <= limit:
        return compact
    return compact[:limit].rstrip() + "…"


def fmt(value: Any) -> str:
    if value is None:
        return "TBD"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def calibration_report(
    root: Path,
    *,
    generation_runs: Sequence[Path],
    evaluation_run: Path | None,
    chosen_effort: str | None,
) -> str:
    pilot = load_pilot_config(root)
    pairs = load_pairs_with_llm_texts(root)
    pairs_by_id = {str(row["pair_id"]): row for row in pairs.to_dict(orient="records")}
    sets: list[dict[str, Any]] = []
    calls: list[dict[str, Any]] = []
    unique_sets: dict[tuple[str, str, str], dict[str, Any]] = {}
    for run_dir in generation_runs:
        for row in read_jsonl(run_dir / "question_sets.jsonl"):
            key = (str(row.get("pair_id")), str(row.get("arm")), str(row.get("reasoning_effort")))
            previous = unique_sets.get(key)
            if previous is None or (previous.get("usage") or {}).get("cache_hit"):
                unique_sets[key] = row
        calls.extend(row for row in read_jsonl(run_dir / "llm_calls.jsonl") if not row.get("cache_hit"))
    sets = list(unique_sets.values())
    if evaluation_run is not None:
        calls.extend(row for row in read_jsonl(evaluation_run / "llm_calls.jsonl") if not row.get("cache_hit"))

    lines = [
        "# Phase 1.2 baseline calibration pilot",
        "",
        "Serves: RO3 | Phase 1.2.",
        "",
        "This report calibrates the baseline generator on dev pairs only. "
        "The classifier and judge prompts are draft `pilot` prompts.",
        "",
        f"- Recommended reasoning_effort: `{chosen_effort or 'TBD'}`",
        f"- Pilot runs: {', '.join(path.name for path in generation_runs) or 'TBD'}",
        f"- Evaluation run: `{evaluation_run.name if evaluation_run else 'TBD'}`",
        "",
        "## Generation",
        "",
        "| effort | arm | sets | parse success | finish reasons | output mean | output p95 | output max | reasoning mean | reasoning p95 | reasoning max | mean words/question | cost per pair | latency mean s |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in sets:
        grouped.setdefault((str(row.get("reasoning_effort")), str(row.get("arm"))), []).append(row)
    if not grouped:
        lines.append("| TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |")
    for (effort, arm), rows in sorted(grouped.items()):
        ok = [row for row in rows if row.get("status") == "ok"]
        outputs = [float((row.get("usage") or {}).get("output_tokens") or 0) for row in rows]
        reasoning = [float((row.get("usage") or {}).get("reasoning_tokens") or 0) for row in rows]
        words = [word_count(q) for row in ok for q in row.get("questions") or []]
        costs = [float((row.get("usage") or {}).get("cost_usd") or 0.0) for row in rows]
        finishes = Counter(str(row.get("finish_reason")) for row in rows)
        out = token_summary(outputs)
        rea = token_summary(reasoning)
        lat = [float(row["latency_s"]) for row in rows if row.get("latency_s") is not None]
        lines.append(
            "| "
            + " | ".join(
                [
                    effort,
                    arm,
                    str(len(rows)),
                    f"{len(ok)}/{len(rows)}",
                    ", ".join(f"{k}={v}" for k, v in sorted(finishes.items())) or "TBD",
                    fmt(out["mean"]),
                    fmt(out["p95"]),
                    fmt(out["max"]),
                    fmt(rea["mean"]),
                    fmt(rea["p95"]),
                    fmt(rea["max"]),
                    fmt(float(np.mean(words)) if words else None),
                    fmt(float(np.mean(costs)) if costs else None),
                    fmt(float(np.mean(lat)) if lat else None),
                ]
            )
            + " |"
        )

    chosen_sets = [
        row for row in rows_ok(sets) if chosen_effort and row.get("reasoning_effort") == chosen_effort
    ]
    chosen_outputs = [float((row.get("usage") or {}).get("output_tokens") or 0) for row in chosen_sets]
    gen_cap = recommended_max_tokens(chosen_outputs)
    lines += [
        "",
        f"Recommended generation `max_tokens` = ceil(1.5 × p95 output tokens) = `{fmt(gen_cap)}`.",
        "",
        "The choice of reasoning effort uses the predeclared rule in `configs/pilot_baseline.yaml`: "
        "higher parse success, then fewer `finish_reason=length` results, then lower cost per pair. "
        "A remaining tie chooses `none`.",
        "",
        "## Classifier and judge",
        "",
    ]
    for role in ("classifier", "judge"):
        stats = role_stats(calls, role)
        lines += [
            f"### {role}",
            "",
            f"- calls: {stats['calls'] if stats['calls'] else 'TBD'}",
            f"- parse success: {stats['parse_success']}/{stats['calls']}" if stats["calls"] else "- parse success: TBD",
            f"- finish_reason counts: {stats['finish_reason_counts'] or 'TBD'}",
            f"- reasoning_tokens mean / p95 / max: {fmt(stats['reasoning_tokens']['mean'])} / {fmt(stats['reasoning_tokens']['p95'])} / {fmt(stats['reasoning_tokens']['max'])}",
            f"- reasoning_tokens is 0: {fmt(stats['reasoning_tokens_zero']) if stats['calls'] else 'TBD'}",
            f"- minimum reasoning_tokens: {fmt(stats['reasoning_tokens_min'])}",
            f"- temperature 0 accepted: {stats['temperature_0']}",
            f"- recommended `{role}.max_tokens`: {fmt(stats['recommended_max_tokens'])}",
            "",
        ]
    lines += [
        "GLM-5.3-Flash thinking cannot be disabled. The lowest configured reasoning effort is `low`.",
        "",
        "## Projected cost",
        "",
    ]
    if chosen_sets:
        by_arm: dict[str, list[float]] = {}
        for row in chosen_sets:
            by_arm.setdefault(str(row["arm"]), []).append(float((row.get("usage") or {}).get("cost_usd") or 0.0))
        test_n = int(pilot["test_pairs"])
        repeat_pairs = int(pilot["repeat_pairs"])
        repeat_seeds = int(pilot["repeat_seeds"])
        test_cost = 0.0
        repeat_cost = 0.0
        complete = True
        for arm in BASELINE_ARMS:
            values = by_arm.get(arm) or []
            if not values:
                complete = False
                lines.append(f"- {arm}: TBD")
                continue
            mean_cost = float(np.mean(values))
            test_cost += mean_cost * test_n
            repeat_cost += mean_cost * repeat_pairs * repeat_seeds
            lines.append(f"- {arm} observed generation cost per pair: ${mean_cost:.6f}")
        if complete:
            lines += [
                f"- Projected generation cost for {test_n} test pairs × 2 arms: ${test_cost:.6f}",
                f"- Projected generation cost for {repeat_pairs} × {repeat_seeds} repeats × 2 arms: ${repeat_cost:.6f}",
                "",
            ]
    else:
        lines += [
            "- Projected generation cost for 200 test pairs × 2 arms: TBD",
            "- Projected generation cost for 20 × 3 repeats × 2 arms: TBD",
            "",
        ]
    lines += ["## Example question sets", ""]
    examples = list(chosen_sets[:5])
    if not examples:
        lines.append("TBD")
    for row in examples:
        pair = pairs_by_id.get(str(row["pair_id"]), {})
        lines += [
            f"### {row['pair_id']} ({row['arm']})",
            "",
            f"Anonymised JD excerpt: {excerpt(pair.get('jd_text_llm', ''))}",
            "",
            f"Anonymised CV excerpt: {excerpt(pair.get('cv_text_llm', ''))}",
            "",
        ]
        for question in row.get("questions") or []:
            lines.append(f"- {question}")
        lines.append("")
    lines += [
        "## Prompt notes",
        "",
        "No prompt change is recommended from this calibration. Any format fix will be listed here for approval.",
        "",
    ]
    return "\n".join(lines)


def rows_ok(rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [row for row in rows if row.get("status") == "ok"]


def estimate_pilot(root: Path, *, seed: int) -> dict[str, Any]:
    """Estimate the full Phase 1.2 pilot without API calls."""
    pilot = load_pilot_config(root)
    pairs = load_pairs_with_llm_texts(root)
    confirm = select_pairs(pairs, split="dev", limit=int(pilot["confirm_pairs"]), seed=seed)
    compare = confirm.iloc[: int(pilot["compare_pairs"])].reset_index(drop=True)
    new_pairs = confirm.iloc[int(pilot["compare_pairs"]) :].reset_index(drop=True)
    arms = list(pilot["arms"])
    cap = int(pilot["pilot_generation_max_tokens"])
    budget = load_yaml(root / "configs" / "budget.yaml")
    models = load_yaml(root / "configs" / "models.yaml")

    compare_generation = [
        estimate_calls_for(root, compare, arms, generation_max_tokens=cap, include_evaluation=False)
        for _ in pilot["compare_reasoning_efforts"]
    ]
    confirm_generation = estimate_calls_for(root, confirm, arms, generation_max_tokens=cap, include_evaluation=False)

    def evaluation_only(frame: pd.DataFrame) -> dict[str, Any]:
        est = estimate_calls_for(root, frame, arms, generation_max_tokens=cap, include_evaluation=True)
        roles = ("classifier", "judge")
        return {
            "calls": sum(est["by_role"][role]["calls"] for role in roles),
            "input_tokens": sum(est["by_role"][role]["input_tokens"] for role in roles),
            "output_tokens_upper_bound": sum(est["by_role"][role]["output_tokens_upper_bound"] for role in roles),
            "estimated_usd": sum(est["by_role"][role]["estimated_usd"] for role in roles),
        }

    # Evaluation covers every unique pilot set: both efforts on the comparison pairs,
    # and the chosen effort on the additional confirmation pairs.
    parts = [*compare_generation, confirm_generation, evaluation_only(compare), evaluation_only(compare), evaluation_only(new_pairs)]
    full = {
        "calls": sum(part["calls"] for part in parts),
        "input_tokens": sum(part["input_tokens"] for part in parts),
        "output_tokens_upper_bound": sum(part["output_tokens_upper_bound"] for part in parts),
        "estimated_usd": sum(part["estimated_usd"] for part in parts),
    }
    ten = estimate_calls_for(root, confirm, arms, generation_max_tokens=cap, include_evaluation=True)
    per_run = float(budget["per_run_cap"])
    phase_cap = float(budget["phase_caps"]["p1"])
    already = spend_usd(root, "p1")
    return {
        "split": "dev",
        "compare_pair_ids": [str(item) for item in compare["pair_id"].tolist()],
        "confirm_pair_ids": [str(item) for item in confirm["pair_id"].tolist()],
        "ten_dev_pairs_both_arms": ten,
        "full_pilot": full,
        "per_run_cap": per_run,
        "phase_cap": phase_cap,
        "phase_already_spent_usd": already,
        "within_per_run_cap": full["estimated_usd"] <= per_run,
        "within_phase_cap": already + full["estimated_usd"] <= phase_cap,
        "generation_max_tokens": cap,
        "models": {
            "generation": models["generation"]["model"],
            "classifier": models["classifier"]["model"],
            "judge": models["judge"]["model"],
        },
    }

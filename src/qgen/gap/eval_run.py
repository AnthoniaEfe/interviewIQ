"""Phase 2.3 gap evaluation runner.

Serves: RO1, RO4-i | Phase 2.3.

Dry-run counts LLM-gap tokens on the 40 dev-gold pairs and JobFit validation
pairs. Live scoring is refused until gold labels, the preregistration,
``extraction.max_tokens``, and approval are all present. Test-gold and JobFit
test are never loaded.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from qgen.config import ConfigError, is_unset, load_config
from qgen.data.annotations import (
    load_extraction_config,
    require_chosen_extractor,
    spans_to_requirements,
    split_jd_sentences,
)
from qgen.data.pair_llm import load_pairs_with_llm_texts
from qgen.extraction.schema import Extractor, Span
from qgen.gap.base import GapInput, Requirement, load_gap_config
from qgen.gap.embedding import EmbeddingGap, load_sentence_encoder
from qgen.gap.eval_gold import (
    GapEvalError,
    apply_grid_cell,
    build_grid,
    gold_dev_pair_ids,
    load_adjudicated_labels,
    load_selection_rule,
    require_dev_split,
    restrict_labels_to_pairs,
    score_predictions,
    select_gap_method,
    write_csv,
    write_json,
)
from qgen.gap.eval_jobfit import (
    COMPARE_COLUMNS,
    compare_fit_scores,
    fit_label_weights,
    fit_score,
    label_weight_components,
    load_double_rated_ceiling,
    load_jobfit_split,
    require_jobfit_dev_split,
)
from qgen.gap.hybrid import HybridGap
from qgen.gap.lexical import LexicalGap
from qgen.gap.llm_gap import LlmGap, build_gap_messages, load_prompt
from qgen.gap.matrix import GapMatrix
from qgen.llm.client import LLMClient, RunContext
from qgen.llm.cost import estimate_call_cost_usd
from qgen.llm.tokens import count_chat_tokens
from qgen.profiling.build import build_extractor

SPAN_CACHE = Path("data") / "interim" / "gap_spans"


def _span_cache_path(root: Path, extractor: str, doc_id: str) -> Path:
    digest = hashlib.sha256(doc_id.encode("utf-8")).hexdigest()[:16]
    return root / SPAN_CACHE / extractor / f"{digest}.json"


def extract_doc_spans(
    extractor: Extractor,
    *,
    root: Path,
    doc_id: str,
    text: str,
) -> list[tuple[dict[str, Any], list[Span]]]:
    cache_path = _span_cache_path(root, extractor.name, doc_id)
    text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if cache_path.is_file():
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        if payload.get("text_hash") == text_hash:
            restored: list[tuple[dict[str, Any], list[Span]]] = []
            for sentence, spans in payload["items"]:
                restored.append(
                    (
                        sentence,
                        [Span(**span) for span in spans],
                    )
                )
            return restored
    sentences = split_jd_sentences(text)
    predicted = extractor.extract(sentences)
    items = []
    restored = []
    for sentence, spans in zip(sentences, predicted, strict=True):
        span_rows = [span.as_dict() for span in spans]
        items.append((dict(sentence), span_rows))
        restored.append((dict(sentence), list(spans)))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps({"doc_id": doc_id, "text_hash": text_hash, "items": items}, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    return restored


def requirements_for_pair(
    extractor: Extractor,
    *,
    root: Path,
    pair_id: str,
    doc_id: str,
    jd_text: str,
) -> list[Requirement]:
    spans = extract_doc_spans(extractor, root=root, doc_id=doc_id, text=jd_text)
    rows = spans_to_requirements(pair_id, jd_text, spans)
    return [Requirement(str(row["requirement_id"]), str(row["requirement_text"])) for row in rows]


def _compact_cv(root: Path, cv_id: str, fallback: str) -> str:
    path = root / "data" / "processed" / "profiles" / "cv" / f"{cv_id}.json"
    if not path.is_file():
        return fallback
    payload = json.loads(path.read_text(encoding="utf-8"))
    skills = payload.get("skills") or []
    names = [str(item.get("name") or "") for item in skills if item.get("name")]
    return "; ".join(names) if names else fallback


def _importance_for_requirements(root: Path, jd_id: str, requirements: Sequence[Requirement]) -> dict[str, float]:
    path = root / "data" / "processed" / "profiles" / "jd" / f"{jd_id}.json"
    if not path.is_file():
        return {row.requirement_id: 1.0 for row in requirements}
    payload = json.loads(path.read_text(encoding="utf-8"))
    by_text = {
        str(item.get("text") or "").strip().lower(): 1.0 if item.get("priority") == "must" else 0.5
        for item in (payload.get("requirements") or [])
    }
    return {
        row.requirement_id: float(by_text.get(row.text.strip().lower(), 1.0)) for row in requirements
    }


def estimate_llm_calls(
    *,
    pairs: Sequence[GapInput],
    prompt: str,
    prompt_hash: str,
    max_tokens: int | None,
    price: Any,
) -> dict[str, Any]:
    per_call_tokens: list[int] = []
    for pair in pairs:
        messages = build_gap_messages(
            prompt,
            pair_id=pair.pair_id,
            prompt_hash=prompt_hash,
            cv_text=pair.compact_cv(),
            requirements=pair.requirements,
        )
        per_call_tokens.append(count_chat_tokens("gpt-6-luna", messages))
    input_tokens = int(sum(per_call_tokens))
    input_only = (input_tokens / 1_000_000.0) * float(price.input_per_1m)
    output_bound = None if max_tokens is None else max_tokens * len(pairs)
    usd = None
    if max_tokens is not None:
        usd = sum(
            estimate_call_cost_usd(price, input_tokens=tokens, max_output_tokens=max_tokens)
            for tokens in per_call_tokens
        )
    return {
        "calls": len(pairs),
        "input_tokens": input_tokens,
        "mean_input_tokens": (input_tokens / len(pairs)) if pairs else 0.0,
        "output_tokens_upper_bound": output_bound,
        "input_only_usd": input_only,
        "estimated_usd": usd,
        "max_tokens": max_tokens,
    }


def _scale_estimate(estimate: Mapping[str, Any], factor: int) -> dict[str, Any]:
    scaled = dict(estimate)
    for key in ("calls", "input_tokens", "output_tokens_upper_bound"):
        if scaled.get(key) is not None:
            scaled[key] = scaled[key] * factor
    for key in ("input_only_usd", "estimated_usd"):
        if scaled.get(key) is not None:
            scaled[key] = scaled[key] * factor
    return scaled


def build_gold_inputs(
    root: Path,
    extractor: Extractor,
    pairs: pd.DataFrame,
) -> list[GapInput]:
    gold_ids = set(gold_dev_pair_ids(pairs))
    gold_pairs = pairs[pairs["pair_id"].astype(str).isin(gold_ids)]
    inputs: list[GapInput] = []
    total = len(gold_pairs)
    for index, row in enumerate(gold_pairs.itertuples(index=False), start=1):
        print(f"gold requirements {index}/{total}", file=sys.stderr)
        requirements = requirements_for_pair(
            extractor,
            root=root,
            pair_id=str(row.pair_id),
            doc_id=str(row.jd_id),
            jd_text=str(row.jd_text_llm),
        )
        cv_text = str(row.cv_text_llm)
        inputs.append(
            GapInput(
                pair_id=str(row.pair_id),
                cv_text=cv_text,
                jd_text=str(row.jd_text_llm),
                requirements=requirements,
                cv_compact=_compact_cv(root, str(row.cv_id), cv_text),
            )
        )
    return inputs


def build_jobfit_inputs(root: Path, extractor: Extractor, split: str) -> tuple[pd.DataFrame, list[GapInput]]:
    require_jobfit_dev_split(split)
    frame = load_jobfit_split(root, split)
    inputs: list[GapInput] = []
    total = len(frame)
    for index, row in enumerate(frame.itertuples(index=False), start=1):
        if index == 1 or index % 25 == 0 or index == total:
            print(f"jobfit requirements {index}/{total}", file=sys.stderr)
        requirements = requirements_for_pair(
            extractor,
            root=root,
            pair_id=str(row.pair_id),
            doc_id=str(row.job_id),
            jd_text=str(row.job_text),
        )
        cv_text = str(row.cv_text)
        inputs.append(
            GapInput(
                pair_id=str(row.pair_id),
                cv_text=cv_text,
                jd_text=str(row.job_text),
                requirements=requirements,
                cv_compact=cv_text,
            )
        )
    return frame, inputs


def make_computer(
    method: str,
    config: Mapping[str, Any],
    *,
    llm: LlmGap | None = None,
    encoder: Any = None,
) -> Any:
    if method == "lexical":
        return LexicalGap(config)
    if method == "embedding":
        return EmbeddingGap(config, encoder=encoder)
    if method == "llm":
        if llm is None:
            raise GapEvalError("LLM gap evaluation needs a client.")
        return llm
    if method == "hybrid":
        if llm is None:
            raise GapEvalError("Hybrid gap evaluation needs a client.")
        return HybridGap(config, LexicalGap(config), llm)
    raise GapEvalError(f"Unknown gap method {method!r}.")


def _score_gold_matrices(
    matrices: Sequence[GapMatrix],
    labels: pd.DataFrame,
    *,
    n_draws: int,
    seed: int,
) -> dict[str, Any]:
    y_true: list[str] = []
    y_pred: list[str] = []
    pair_ids: list[str] = []
    shares: list[float] = []
    for matrix in matrices:
        shares.append(matrix.llm_call_share)
        from qgen.gap.eval_gold import align_matrix_to_gold

        truth, pred, ids = align_matrix_to_gold(matrix, labels)
        y_true.extend(truth)
        y_pred.extend(pred)
        pair_ids.extend(ids)
    report = score_predictions(y_true, y_pred, pair_ids, n_draws=n_draws, seed=seed)
    report["mean_llm_call_share"] = float(sum(shares) / len(shares)) if shares else 0.0
    return report


def _write_gap_yaml(root: Path, winner: Mapping[str, Any], run_id: str) -> None:
    path = root / "configs" / "gap.yaml"
    config = load_gap_config(root)
    cell = dict(winner.get("cell") or {})
    merged = apply_grid_cell(config, cell)
    merged["chosen_method"] = winner["method"]
    merged["chosen_on"] = "dev-gold"
    merged["chosen_run_id"] = run_id
    path.write_text(yaml.safe_dump(merged, sort_keys=False), encoding="utf-8")


def run_eval_gap(
    root: Path,
    *,
    split: str,
    methods: Sequence[str],
    live: bool,
    max_tokens: int | None,
    include_jobfit: bool = True,
) -> dict[str, Any]:
    require_dev_split(split)
    config = load_config(root)
    gap_cfg = load_gap_config(root)
    prompt, prompt_hash = load_prompt(root)
    cap = max_tokens
    if cap is None and not is_unset(config.models_raw.get("extraction", {}).get("max_tokens")):
        cap = int(config.role_settings("extraction").max_tokens)
    if live:
        if cap is None:
            raise ConfigError("extraction.max_tokens is TBD. Live gap evaluation is refused.")
        load_adjudicated_labels(root)
        load_selection_rule(root)
    extraction_cfg = load_extraction_config(root)
    chosen = require_chosen_extractor(extraction_cfg)
    extractor = build_extractor(root, chosen, extraction_cfg)
    pairs = load_pairs_with_llm_texts(root)
    gold_inputs = build_gold_inputs(root, extractor, pairs)
    jobfit_split = str((gap_cfg.get("eval") or {}).get("jobfit_split") or "val")
    require_jobfit_dev_split(jobfit_split)
    jobfit_frame = pd.DataFrame()
    jobfit_inputs: list[GapInput] = []
    if include_jobfit:
        jobfit_frame, jobfit_inputs = build_jobfit_inputs(root, extractor, jobfit_split)
    price = config.model_price("gpt-6-luna")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    gold_run_id = f"{stamp}-p2-gapdev"
    jobfit_run_id = f"{stamp}-p2-jobfit-dev"
    gold_run = root / "experiments" / gold_run_id
    jobfit_run = root / "experiments" / jobfit_run_id
    gold_run.mkdir(parents=True, exist_ok=True)
    jobfit_run.mkdir(parents=True, exist_ok=True)
    grid = build_grid(gap_cfg)
    gold_llm = estimate_llm_calls(
        pairs=gold_inputs if "llm" in methods else [],
        prompt=prompt,
        prompt_hash=prompt_hash,
        max_tokens=cap,
        price=price,
    )
    n_hybrid = sum(1 for cell in grid if cell["method"] == "hybrid") if "hybrid" in methods else 0
    gold_hybrid = _scale_estimate(
        estimate_llm_calls(
            pairs=gold_inputs if "hybrid" in methods else [],
            prompt=prompt,
            prompt_hash=prompt_hash,
            max_tokens=cap,
            price=price,
        ),
        max(n_hybrid, 0),
    )
    jobfit_llm = estimate_llm_calls(
        pairs=jobfit_inputs if "llm" in methods else [],
        prompt=prompt,
        prompt_hash=prompt_hash,
        max_tokens=cap,
        price=price,
    )
    jobfit_hybrid = estimate_llm_calls(
        pairs=jobfit_inputs if "hybrid" in methods else [],
        prompt=prompt,
        prompt_hash=prompt_hash,
        max_tokens=cap,
        price=price,
    )
    payload = {
        "split": split,
        "methods": list(methods),
        "n_dev_gold_pairs": len(gold_inputs),
        "n_gold_requirements": sum(len(item.requirements) for item in gold_inputs),
        "n_jobfit_pairs": len(jobfit_inputs),
        "n_jobfit_jobs": int(jobfit_frame["job_id"].nunique()) if include_jobfit else 0,
        "jobfit_split": jobfit_split,
        "grid_configs": len(grid),
        "gold_llm_estimate": gold_llm,
        "gold_hybrid_worst_case_estimate": gold_hybrid,
        "jobfit_llm_estimate": jobfit_llm,
        "jobfit_hybrid_worst_case_estimate": jobfit_hybrid,
        "gold_labels_present": (root / "data/annotations/gap_labels.parquet").is_file(),
        "preregistration_present": (root / "docs/preregistration_phase2.md").is_file(),
        "live": bool(live),
        "gold_run_id": gold_run_id,
        "jobfit_run_id": jobfit_run_id,
        "note": (
            "Dry-run estimate. Hybrid counts assume one call per pair with every "
            "requirement in band. Gold metrics and method selection wait on labels, "
            "preregistration, max_tokens, and approval."
        ),
    }
    write_json(gold_run / "dry_run_estimate.json", payload)
    write_json(jobfit_run / "dry_run_estimate.json", payload)
    write_json(gold_run / "grid_configs.json", grid)
    write_json(jobfit_run / "jobfit_ceiling.json", load_double_rated_ceiling(root))
    estimate_rows = [
        {"stage": "gold_llm", **gold_llm},
        {"stage": "gold_hybrid_worst_case", **gold_hybrid},
        {"stage": "jobfit_llm", **jobfit_llm},
        {"stage": "jobfit_hybrid_worst_case", **jobfit_hybrid},
    ]
    estimate_fields = [
        "stage",
        "calls",
        "input_tokens",
        "mean_input_tokens",
        "output_tokens_upper_bound",
        "input_only_usd",
        "estimated_usd",
        "max_tokens",
    ]
    write_csv(gold_run / "estimate_table.csv", estimate_rows, estimate_fields)
    write_csv(jobfit_run / "estimate_table.csv", estimate_rows, estimate_fields)
    if not live:
        return payload
    labels = restrict_labels_to_pairs(load_adjudicated_labels(root), gold_dev_pair_ids(pairs))
    rule = load_selection_rule(root)
    n_draws = int((gap_cfg.get("eval") or {}).get("bootstrap_draws") or 10_000)
    seed = int((gap_cfg.get("eval") or {}).get("bootstrap_seed") or 42)
    encoder = load_sentence_encoder(str((gap_cfg.get("embedding") or {}).get("model")))
    gold_rows: list[dict[str, Any]] = []
    matrices_by_cell: dict[str, list[GapMatrix]] = {}
    with RunContext(
        gold_run_id, "p2", "gapdev", "gap", experiments_dir=config.experiments_dir, dry_run=False
    ) as run:
        client = LLMClient(run, config=config)
        llm = LlmGap(client, prompt, prompt_hash, max_tokens=cap)
        for index, cell in enumerate(grid):
            method = str(cell["method"])
            if method not in methods:
                continue
            cell_id = f"{index:02d}-{method}"
            merged = apply_grid_cell(gap_cfg, cell)
            computer = make_computer(method, merged, llm=llm, encoder=encoder)
            matrices = [computer.compute(pair) for pair in gold_inputs]
            matrices_by_cell[cell_id] = matrices
            for matrix in matrices:
                matrix.write_parquet(gold_run / "matrices" / cell_id / f"{matrix.pair_id}.parquet")
            report = _score_gold_matrices(matrices, labels, n_draws=n_draws, seed=seed)
            report.update(
                {
                    "cell_id": cell_id,
                    "method": method,
                    "cell": cell,
                    "cost_usd": 0.0,
                    "llm_call_share": report["mean_llm_call_share"],
                }
            )
            gold_rows.append(report)
            write_json(gold_run / "cells" / f"{cell_id}.json", report)
        summary = run.close()
    cost = float((summary or {}).get("total_cost_usd") or 0.0)
    for row in gold_rows:
        row["cost_usd"] = cost / max(len(gold_inputs), 1) if row["method"] in {"llm", "hybrid"} else 0.0
    write_json(gold_run / "grid_results.json", gold_rows)
    write_csv(
        gold_run / "grid_results.csv",
        [
            {
                "cell_id": row["cell_id"],
                "method": row["method"],
                "macro_f1": row["macro_f1"],
                "gap_recall": row["gap_recall"],
                "kappa": row["kappa"],
                "ci_width": row["ci_width"],
                "llm_call_share": row["llm_call_share"],
                "cost_usd": row["cost_usd"],
            }
            for row in gold_rows
        ],
        ["cell_id", "method", "macro_f1", "gap_recall", "kappa", "ci_width", "llm_call_share", "cost_usd"],
    )
    winner = select_gap_method(gold_rows, rule)
    write_json(gold_run / "selection.json", winner)
    _write_gap_yaml(root, winner, gold_run_id)
    if include_jobfit:
        with RunContext(
            jobfit_run_id, "p2", "jobfit-dev", "gap", experiments_dir=config.experiments_dir, dry_run=False
        ) as run:
            client = LLMClient(run, config=config)
            llm = LlmGap(client, prompt, prompt_hash, max_tokens=cap)
            jobfit_reports = []
            for method in methods:
                method_cells = [row for row in gold_rows if row["method"] == method]
                if not method_cells:
                    continue
                best = select_gap_method(method_cells, rule)
                merged = apply_grid_cell(load_gap_config(root), best.get("cell") or {"method": method})
                computer = make_computer(method, merged, llm=llm, encoder=encoder)
                matrices = [computer.compute(pair) for pair in jobfit_inputs]
                predicted = []
                components = []
                for matrix, pair, row in zip(matrices, jobfit_inputs, jobfit_frame.itertuples(index=False)):
                    importance = _importance_for_requirements(root, str(row.job_id), pair.requirements)
                    predicted.append(fit_score(matrix, importance=importance))
                    components.append(label_weight_components(matrix, importance=importance))
                    matrix.write_parquet(jobfit_run / "matrices" / method / f"{matrix.pair_id}.parquet")
                comparison = compare_fit_scores(predicted, jobfit_frame, n_draws=n_draws, seed=seed)
                fitted = fit_label_weights(components, jobfit_frame["overall_fit_norm"].astype(float).tolist())
                comparison["method"] = method
                comparison["fitted_weights_overall_fit"] = fitted
                comparison["ceiling"] = load_double_rated_ceiling(root)
                jobfit_reports.append(comparison)
                write_json(jobfit_run / f"{method}.json", comparison)
            write_json(jobfit_run / "jobfit_results.json", jobfit_reports)
            write_csv(
                jobfit_run / "jobfit_results.csv",
                [
                    {
                        "method": item["method"],
                        "n_pairs": item["n_pairs"],
                        "n_cvs": item["n_cvs"],
                        **{
                            f"{column}_{metric}": item[column][metric]
                            for column in COMPARE_COLUMNS
                            for metric in ("spearman", "mae")
                        },
                    }
                    for item in jobfit_reports
                ],
                [
                    "method",
                    "n_pairs",
                    "n_cvs",
                    *[f"{column}_{metric}" for column in COMPARE_COLUMNS for metric in ("spearman", "mae")],
                ],
            )
    payload["live"] = True
    payload["selection"] = winner
    payload["note"] = "Live dev-gold grid search and JobFit validation completed. Test-gold and JobFit test were not used."
    write_json(gold_run / "run_report.json", payload)
    return payload

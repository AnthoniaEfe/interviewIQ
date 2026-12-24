"""Build CV and JD profiles for the frozen dev and test documents.

Serves: RO1 | Phase 2.1.

Documents are deduplicated by ``cv_id`` / ``jd_id``. A profile is reused when
the document hash, prompt hash, and extractor name still match.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from qgen.config import ConfigError, is_unset, load_config, load_yaml
from qgen.data.annotations import load_extraction_config, require_chosen_extractor
from qgen.data.pair_llm import load_pairs_with_llm_texts
from qgen.extraction.hybrid import make_jobbert_hybrid
from qgen.extraction.lexical import LexicalExtractor
from qgen.extraction.ner import make_ner_extractor
from qgen.extraction.schema import Extractor
from qgen.llm.client import LLMClient, RunContext, StructuredOutputError
from qgen.profiling.cv_profile import (
    build_cv_messages,
    doc_hash,
    extract_cv_profile,
    read_cached_cv_profile,
)
from qgen.profiling.cv_profile import load_prompt as load_cv_prompt
from qgen.profiling.cv_profile import profile_cache_path as cv_cache_path
from qgen.profiling.jd_profile import (
    build_jd_messages,
    extract_candidates,
    extract_jd_profile,
    read_cached_jd_profile,
)
from qgen.profiling.jd_profile import load_prompt as load_jd_prompt
from qgen.profiling.jd_profile import profile_cache_path as jd_cache_path
from qgen.profiling.schema import CV_LLM_SCHEMA, JD_LLM_SCHEMA, ProfileSchemaError


def load_profiling_config(root: Path) -> dict[str, Any]:
    return load_yaml(Path(root) / "configs" / "profiling.yaml")


def unique_documents(pairs: pd.DataFrame, splits: Sequence[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    subset = pairs[pairs["split"].isin(list(splits))].copy()
    cvs = subset[["cv_id", "cv_text_llm"]].drop_duplicates("cv_id").sort_values("cv_id")
    jds = subset[["jd_id", "jd_text_llm"]].drop_duplicates("jd_id").sort_values("jd_id")
    return cvs.reset_index(drop=True), jds.reset_index(drop=True)


def build_extractor(root: Path, name: str, config: Mapping[str, Any]) -> Extractor:
    if name == "lexical":
        return LexicalExtractor.from_lexicon_file(root / "data" / "processed" / "skillspan_lexicon.json")
    skill_model = str(config.get("skill_model") or "jjzha/jobbert_skill_extraction")
    knowledge_model = str(config.get("knowledge_model") or "jjzha/jobbert_knowledge_extraction")
    if name == "ner":
        return make_ner_extractor(project_root=root, skill_model=skill_model, knowledge_model=knowledge_model)
    if name == "hybrid":
        return make_jobbert_hybrid(project_root=root, skill_model=skill_model, knowledge_model=knowledge_model)
    raise ConfigError(f"Profile extraction does not support extractor {name!r} without a live LLM extractor.")


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def export_cv_spotcheck(
    root: Path,
    cvs: pd.DataFrame,
    *,
    n: int,
    seed: int,
    run_dir: Path,
) -> dict[str, str]:
    """Write 30 anonymised CVs and a blank field checklist for manual review."""
    rng = np.random.default_rng(seed)
    ids = cvs["cv_id"].astype(str).tolist()
    chosen = [ids[int(i)] for i in rng.choice(len(ids), size=min(n, len(ids)), replace=False)]
    chosen.sort()
    text_map = dict(zip(cvs["cv_id"].astype(str), cvs["cv_text_llm"].astype(str), strict=True))
    sample_path = run_dir / "cv_spotcheck_sample.jsonl"
    checklist_path = run_dir / "cv_spotcheck_checklist.csv"
    with sample_path.open("w", encoding="utf-8") as handle:
        for cv_id in chosen:
            profile_path = cv_cache_path(root, cv_id)
            profile = json.loads(profile_path.read_text(encoding="utf-8")) if profile_path.is_file() else None
            handle.write(
                json.dumps(
                    {"cv_id": cv_id, "cv_text": text_map[cv_id], "profile": profile},
                    ensure_ascii=False,
                )
                + "\n"
            )
    fields = [
        "cv_id",
        "skills_ok",
        "experience_ok",
        "education_ok",
        "responsibilities_ok",
        "domain_ok",
        "seniority_ok",
        "soft_skills_ok",
        "notes",
    ]
    with checklist_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for cv_id in chosen:
            writer.writerow({field: cv_id if field == "cv_id" else "" for field in fields})
    return {"sample": str(sample_path), "checklist": str(checklist_path), "n": str(len(chosen)), "seed": str(seed)}


def _mean(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return float(sum(values) / len(values))


def build_profiles(
    root: Path,
    *,
    live: bool = False,
    max_tokens: int | None = None,
    extractor: Extractor | None = None,
    client: LLMClient | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """Dry-run by default. Live calls require ``live=True`` and a set token cap."""
    root = Path(root)
    profiling = load_profiling_config(root)
    splits = list(profiling.get("splits") or ["dev", "test"])
    pairs = load_pairs_with_llm_texts(root)
    cvs, jds = unique_documents(pairs, splits)
    if limit is not None:
        cvs = cvs.head(limit)
        jds = jds.head(limit)
    extraction_cfg = load_extraction_config(root)
    chosen = require_chosen_extractor(extraction_cfg)
    cv_prompt, cv_prompt_hash = load_cv_prompt(root)
    jd_prompt, jd_prompt_hash = load_jd_prompt(root)
    config = load_config(root)
    cap = max_tokens
    if cap is None and not is_unset(config.models_raw.get("extraction", {}).get("max_tokens")):
        cap = int(config.role_settings("extraction").max_tokens)
    if live and cap is None:
        raise ConfigError(
            "extraction.max_tokens is TBD. Set it in configs/models.yaml or pass --max-tokens "
            "after a measured pilot. Live profiling is refused until then."
        )
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_id = f"{stamp}-p2-profile-{'live' if live else 'dry'}"
    run = RunContext(
        run_id,
        "p2",
        "profile",
        "treatment",
        experiments_dir=config.experiments_dir,
        dry_run=not live,
    )
    llm = client or LLMClient(run, config=config)
    jd_extractor = extractor or build_extractor(root, chosen, extraction_cfg)

    report: dict[str, Any] = {
        "run_id": run_id,
        "live": live,
        "max_tokens": cap,
        "n_pairs": int(pairs["split"].isin(splits).sum()),
        "n_cv": len(cvs),
        "n_jd": len(jds),
        "extractor": chosen,
        "prompt_cv_sha256": cv_prompt_hash,
        "prompt_jd_sha256": jd_prompt_hash,
        "schema_valid_cv": 0,
        "schema_valid_jd": 0,
        "schema_fail_cv": 0,
        "schema_fail_jd": 0,
        "retries": 0,
        "cache_hits": 0,
        "llm_added": 0,
        "requirements": 0,
        "must": 0,
        "nice": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "cost_usd": 0.0,
        "failures": [],
    }

    try:
        for row in cvs.itertuples(index=False):
            cv_id = str(row.cv_id)
            text = str(row.cv_text_llm)
            cached = None
            if live:
                cached = read_cached_cv_profile(
                    cv_cache_path(root, cv_id),
                    expected_hash=doc_hash(text),
                    prompt_hash=cv_prompt_hash,
                )
            if cached is not None:
                report["schema_valid_cv"] += 1
                report["cache_hits"] += 1
                continue
            try:
                if not live:
                    messages = build_cv_messages(cv_prompt, text)
                    overrides: dict[str, Any] = {"pair_id": cv_id}
                    if cap is not None:
                        overrides["max_tokens"] = cap
                    elif is_unset(config.models_raw.get("extraction", {}).get("max_tokens")):
                        # Count input tokens only; output cap is unknown.
                        from qgen.llm.tokens import count_chat_tokens

                        report["input_tokens"] += count_chat_tokens("gpt-6-luna", messages)
                        continue
                    result = llm.complete("extraction", messages, response_schema=CV_LLM_SCHEMA, **overrides)
                    report["input_tokens"] += result.input_tokens
                    report["output_tokens"] += result.output_tokens
                    report["cost_usd"] += result.cost_usd
                    continue
                profile, meta = extract_cv_profile(
                    llm,
                    cv_id=cv_id,
                    cv_text=text,
                    prompt_template=cv_prompt,
                    prompt_file_hash=cv_prompt_hash,
                    max_tokens=cap,
                )
                _write_json(cv_cache_path(root, cv_id), profile.model_dump())
                report["schema_valid_cv"] += 1
                report["input_tokens"] += int(meta["input_tokens"])
                report["output_tokens"] += int(meta["output_tokens"])
                report["cost_usd"] += float(meta["cost_usd"])
                if meta["cache_hit"]:
                    report["cache_hits"] += 1
            except (StructuredOutputError, ProfileSchemaError, TypeError, ValueError) as exc:
                report["schema_fail_cv"] += 1
                report["failures"].append({"doc_id": cv_id, "kind": "cv", "error": str(exc)})

        for row in jds.itertuples(index=False):
            jd_id = str(row.jd_id)
            text = str(row.jd_text_llm)
            if live:
                cached_jd = read_cached_jd_profile(
                    jd_cache_path(root, jd_id),
                    expected_hash=doc_hash(text),
                    prompt_hash=jd_prompt_hash,
                    extractor=chosen,
                )
                if cached_jd is not None:
                    report["schema_valid_jd"] += 1
                    report["cache_hits"] += 1
                    report["requirements"] += len(cached_jd.requirements)
                    report["must"] += sum(1 for item in cached_jd.requirements if item.priority == "must")
                    report["nice"] += sum(1 for item in cached_jd.requirements if item.priority == "nice")
                    report["llm_added"] += sum(1 for item in cached_jd.requirements if item.llm_added)
                    continue
            try:
                if not live:
                    candidates = extract_candidates(jd_extractor, jd_id, text)
                    messages = build_jd_messages(jd_prompt, text, candidates)
                    overrides = {"pair_id": jd_id}
                    if cap is not None:
                        overrides["max_tokens"] = cap
                    elif is_unset(config.models_raw.get("extraction", {}).get("max_tokens")):
                        from qgen.llm.tokens import count_chat_tokens

                        report["input_tokens"] += count_chat_tokens("gpt-6-luna", messages)
                        report["requirements"] += len(candidates)
                        continue
                    result = llm.complete("extraction", messages, response_schema=JD_LLM_SCHEMA, **overrides)
                    report["input_tokens"] += result.input_tokens
                    report["output_tokens"] += result.output_tokens
                    report["cost_usd"] += result.cost_usd
                    report["requirements"] += len(candidates)
                    continue
                profile, meta = extract_jd_profile(
                    llm,
                    extractor=jd_extractor,
                    jd_id=jd_id,
                    jd_text=text,
                    prompt_template=jd_prompt,
                    prompt_file_hash=jd_prompt_hash,
                    max_tokens=cap,
                )
                _write_json(jd_cache_path(root, jd_id), profile.model_dump())
                report["schema_valid_jd"] += 1
                report["input_tokens"] += int(meta["input_tokens"])
                report["output_tokens"] += int(meta["output_tokens"])
                report["cost_usd"] += float(meta["cost_usd"])
                report["requirements"] += len(profile.requirements)
                report["must"] += sum(1 for item in profile.requirements if item.priority == "must")
                report["nice"] += sum(1 for item in profile.requirements if item.priority == "nice")
                report["llm_added"] += sum(1 for item in profile.requirements if item.llm_added)
                if meta["cache_hit"]:
                    report["cache_hits"] += 1
            except (StructuredOutputError, ProfileSchemaError, TypeError, ValueError) as exc:
                report["schema_fail_jd"] += 1
                report["failures"].append({"doc_id": jd_id, "kind": "jd", "error": str(exc)})
    finally:
        run.close()

    calls_path = run.run_dir / "llm_calls.jsonl"
    if calls_path.is_file():
        attempts = []
        for line in calls_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("attempt"):
                attempts.append(int(row["attempt"]))
        report["retries"] = sum(1 for attempt in attempts if attempt > 1)

    n_req = report["requirements"]
    report["schema_valid_rate_cv"] = (
        report["schema_valid_cv"] / report["n_cv"] if live and report["n_cv"] else None
    )
    report["schema_valid_rate_jd"] = (
        report["schema_valid_jd"] / report["n_jd"] if live and report["n_jd"] else None
    )
    report["mean_requirements_per_jd"] = (n_req / report["n_jd"]) if report["n_jd"] and live else (
        n_req / report["n_jd"] if report["n_jd"] and not live else None
    )
    report["must_share"] = (report["must"] / n_req) if n_req and live else None
    report["nice_share"] = (report["nice"] / n_req) if n_req and live else None
    report["llm_added_share"] = (report["llm_added"] / n_req) if n_req and live else None
    report["spotcheck"] = export_cv_spotcheck(
        root,
        cvs if limit is None else unique_documents(pairs, splits)[0],
        n=int(profiling.get("spotcheck_n") or 30),
        seed=int(profiling.get("spotcheck_seed") or 42),
        run_dir=run.run_dir,
    )
    report["note"] = (
        "Dry-run counts tokens only. Live profiles, schema-valid rates, retries, "
        "must/nice share and llm_added share are TBD until an approved live run."
        if not live
        else "Live profile extraction."
    )
    _write_json(run.run_dir / "profile_report.json", report)
    if cap is not None and not live:
        estimate = {
            "calls": report["n_cv"] + report["n_jd"],
            "input_tokens": report["input_tokens"],
            "output_tokens_upper_bound": report["output_tokens"],
            "estimated_usd": report["cost_usd"],
            "max_tokens": cap,
        }
        _write_json(run.run_dir / "dry_run_estimate.json", estimate)
    return report

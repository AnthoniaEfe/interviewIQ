"""Dry-run or live candidate-pool generation for development pairs.

Serves: RO2 | Phase 2.4 / 2.6.

Calibration needs labelled development pools. Live generation is refused
unless the caller sets ``live=True`` after a dry-run estimate and approval.
The default calibration variant is ``nogap`` while the gap method is unselected.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from qgen.config import ConfigError, load_config
from qgen.data.pair_llm import load_pairs_with_llm_texts
from qgen.data.splits import verify_splits
from qgen.diversity.calibration import CalibrationError, require_dev_split
from qgen.diversity.redundancy import load_redundancy_config
from qgen.generation.pool import PoolGenerator
from qgen.llm.cache import LLMCache
from qgen.llm.client import LLMClient, RunContext
from qgen.prompting.gap_prompt import POOL_VARIANTS


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")


def _load_profile(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise CalibrationError(f"Missing profile {path}.")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise CalibrationError(f"Profile {path} is not a JSON object.")
    return payload


def load_dev_pairs(project_root: Path, *, limit: int | None = None) -> pd.DataFrame:
    root = Path(project_root)
    verify_splits(root / "data" / "splits")
    pairs = load_pairs_with_llm_texts(root)
    dev = pairs[pairs["split"].astype(str) == "dev"].copy()
    if dev.empty:
        raise CalibrationError("No development pairs found.")
    if limit is not None:
        dev = dev.head(int(limit))
    return dev.reset_index(drop=True)


def pool_dir(project_root: Path, variant: str) -> Path:
    return Path(project_root) / "data" / "processed" / "pools" / variant


def pools_exist(project_root: Path, variant: str, pair_ids: list[str]) -> bool:
    directory = pool_dir(project_root, variant)
    return all((directory / f"{pair_id}.jsonl").is_file() for pair_id in pair_ids)


def _pair_inputs(root: Path, row: Any, variant: str) -> dict[str, Any]:
    candidate = _load_profile(root / "data" / "processed" / "profiles" / "cv" / f"{row.cv_id}.json")
    job = _load_profile(root / "data" / "processed" / "profiles" / "jd" / f"{row.jd_id}.json")
    payload = {
        "pair_id": str(row.pair_id),
        "variant": variant,
        "candidate_profile": candidate,
        "job_profile": job,
        "cv_text": str(row.cv_text_llm),
        "jd_text": str(row.jd_text_llm),
        "gap_matrix": None,
    }
    return payload


def estimate_dev_pools(
    project_root: Path,
    *,
    variant: str,
    split: str = "dev",
    limit: int | None = None,
) -> dict[str, Any]:
    """Count tokens for the first pool call of each development pair."""
    require_dev_split(split)
    if variant not in POOL_VARIANTS:
        raise ConfigError(f"Unknown pool variant {variant!r}.")
    if variant in {"full", "nobudget"}:
        raise CalibrationError(
            "Gap-aware pool generation waits for a selected gap method. "
            "Calibration currently estimates the nogap variant."
        )
    root = Path(project_root)
    config = load_config(root)
    pairs = load_dev_pairs(root, limit=limit)
    run_id = f"{_stamp()}-p2-pool-{variant}-dry"
    estimates = []
    with RunContext(
        run_id,
        "p2",
        "pool",
        variant,
        experiments_dir=config.experiments_dir,
        dry_run=True,
    ) as run:
        client = LLMClient(run, config=config, cache=LLMCache(config.cache_dir))
        generator = PoolGenerator(client, project_root=root)
        for row in pairs.itertuples(index=False):
            estimates.append(generator.estimate(**_pair_inputs(root, row, variant)))
    total_calls = sum(int(item["calls"]) for item in estimates)
    input_tokens = sum(int(item["input_tokens"]) for item in estimates)
    max_out = sum(int(item["max_tokens"]) for item in estimates)
    usd = sum(float(item["estimated_usd"]) for item in estimates)
    # Regeneration can add up to max_regen extra calls. Report that upper bound.
    treatment_regen = 2
    payload = {
        "run_id": run_id,
        "split": split,
        "variant": variant,
        "n_pairs": len(pairs),
        "calls_first_pass": total_calls,
        "calls_upper_bound": total_calls * (1 + treatment_regen),
        "input_tokens": input_tokens,
        "max_output_tokens_first_pass": max_out,
        "estimated_usd_first_pass": usd,
        "estimated_usd_upper_bound": usd * (1 + treatment_regen),
        "live": False,
    }
    out = config.experiments_dir / run_id
    (out / "dry_run_estimate.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def generate_dev_pools(
    project_root: Path,
    *,
    variant: str,
    split: str = "dev",
    live: bool = False,
    approved: bool = False,
    limit: int | None = None,
) -> dict[str, Any]:
    """Generate development pools. Live calls require approval."""
    require_dev_split(split)
    if not live:
        return estimate_dev_pools(project_root, variant=variant, split=split, limit=limit)
    if not approved:
        raise CalibrationError("Live pool generation needs --live and --approved after the dry-run.")
    if variant in {"full", "nobudget"}:
        raise CalibrationError("Gap-aware pool generation waits for a selected gap method.")
    root = Path(project_root)
    config = load_config(root)
    settings = load_redundancy_config(root)
    repeat_id = int(settings.get("pool_repeat_id") or 1)
    pairs = load_dev_pairs(root, limit=limit)
    run_id = f"{_stamp()}-p2-pool-{variant}-live"
    directory = pool_dir(root, variant)
    directory.mkdir(parents=True, exist_ok=True)
    written = 0
    with RunContext(
        run_id,
        "p2",
        "pool",
        variant,
        experiments_dir=config.experiments_dir,
        dry_run=False,
    ) as run:
        client = LLMClient(run, config=config, cache=LLMCache(config.cache_dir))
        generator = PoolGenerator(client, project_root=root)
        for row in pairs.itertuples(index=False):
            pool = generator.generate(repeat_id=repeat_id, **_pair_inputs(root, row, variant))
            path = directory / f"{row.pair_id}.jsonl"
            path.write_text(json.dumps(pool.as_dict(), ensure_ascii=False) + "\n", encoding="utf-8")
            written += 1
        summary = run.close()
    return {
        "run_id": run_id,
        "variant": variant,
        "n_pairs": written,
        "pool_dir": str(directory),
        "cost_usd": float((summary or {}).get("total_cost_usd") or 0.0),
        "live": True,
    }

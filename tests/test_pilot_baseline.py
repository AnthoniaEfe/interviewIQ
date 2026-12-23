"""Phase 1.2 baseline runner and calibration pilot. No API calls."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from qgen.config import ConfigError
from qgen.pipeline.pilot_baseline import (
    choose_effort,
    estimate_pilot,
    recommended_max_tokens,
    resolve_arms,
    run_baseline,
    select_pairs,
    write_baseline_freeze,
)

ROOT = Path(__file__).resolve().parents[1]


def test_select_pairs_is_dev_only_and_nested() -> None:
    from qgen.data.pair_llm import load_pairs_with_llm_texts

    pairs = load_pairs_with_llm_texts(ROOT)
    ten = select_pairs(pairs, split="dev", limit=10, seed=42)
    again = select_pairs(pairs, split="dev", limit=10, seed=42)
    assert list(ten["pair_id"]) == list(again["pair_id"])
    assert set(ten["split"]) == {"dev"}
    assert len(ten) == 10
    assert resolve_arms("both") == ["baseline_naive", "baseline_instructed"]


def test_choose_effort_uses_predeclared_rule() -> None:
    none = [{"status": "ok", "finish_reason": "stop", "usage": {"cost_usd": 0.002}}]
    low = [{"status": "ok", "finish_reason": "stop", "usage": {"cost_usd": 0.001}}]
    assert choose_effort({"none": none, "low": low}) == "low"
    tied = [{"status": "ok", "finish_reason": "stop", "usage": {"cost_usd": 0.001}}]
    assert choose_effort({"none": tied, "low": tied}) == "none"
    failed_low = [{"status": "failed", "finish_reason": "stop", "usage": {"cost_usd": 0.0}}]
    assert choose_effort({"none": none, "low": failed_low}) == "none"
    assert recommended_max_tokens([200]) == 300


def test_dry_run_baseline_does_not_call_api(tmp_path: Path) -> None:
    manifest = run_baseline(
        ROOT,
        split="dev",
        limit=2,
        arm="both",
        repeat_id=0,
        seed=42,
        run_name="test-baseline",
        dry_run=True,
        pilot=True,
        reasoning_effort="none",
        record_cost=False,
        resume=False,
        concurrency=2,
    )
    run_dir = ROOT / "experiments" / manifest["run_id"]
    try:
        assert manifest["dry_run"] is True
        assert manifest["estimate"]["calls"] == 4
        assert manifest["estimate"]["estimated_usd"] > 0
        rows = [json.loads(line) for line in (run_dir / "all_sets.jsonl").read_text().splitlines()]
        assert {row["status"] for row in rows} == {"dry_run"}
        assert {row["split"] for row in rows} == {"dev"}
        assert len(list((run_dir / "sets").glob("*.json"))) == 4
        assert (run_dir / "config_snapshot" / "generation_common.yaml").is_file()
        assert "git_hash" in manifest
        assert manifest["seeds"] == [42]
        resumed = run_baseline(
            ROOT,
            split="dev",
            limit=2,
            arm="both",
            repeat_id=0,
            seed=42,
            run_name="test-baseline",
            dry_run=True,
            pilot=True,
            reasoning_effort="none",
            record_cost=False,
            resume=True,
            concurrency=2,
        )
        assert resumed["run_id"] == manifest["run_id"]
        assert resumed["resumed_sets"] == 4
    finally:
        import shutil
        shutil.rmtree(run_dir)


def test_freeze_refuses_unset_generation_settings() -> None:
    common = (ROOT / "configs" / "generation_common.yaml").read_text(encoding="utf-8")
    if "reasoning_effort: TBD" in common or "max_tokens: TBD" in common:
        with pytest.raises(ConfigError, match="TBD"):
            write_baseline_freeze(ROOT)


def test_live_pilot_refuses_test_split() -> None:
    with pytest.raises(ConfigError):
        run_baseline(
            ROOT,
            split="test",
            limit=1,
            arm="both",
            repeat_id=0,
            seed=42,
            run_name="test-refuse",
            dry_run=False,
            pilot=True,
            reasoning_effort="none",
            record_cost=False,
            resume=False,
        )


def test_estimate_pilot_counts_both_arms() -> None:
    estimate = estimate_pilot(ROOT, seed=42)
    assert estimate["split"] == "dev"
    assert len(estimate["confirm_pair_ids"]) == 10
    assert estimate["confirm_pair_ids"][:5] == estimate["compare_pair_ids"]
    assert estimate["full_pilot"]["calls"] > estimate["ten_dev_pairs_both_arms"]["calls"]
    assert estimate["within_per_run_cap"] is True


def test_draft_prompts_are_marked_pilot() -> None:
    for name in ("classify_competency_pilot.md", "judge_pilot.md"):
        text = (ROOT / "prompts" / name).read_text(encoding="utf-8")
        assert "status: pilot" in text
        assert "`items`" in text
        assert "`id`" in text
    judge = (ROOT / "prompts" / "judge_pilot.md").read_text(encoding="utf-8")
    assert "`coverage`" in judge and "`redundancy`" in judge

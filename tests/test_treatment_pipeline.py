"""Phase 2.8 treatment pipeline. Fake providers and fixture vectors only."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from qgen.pipeline.treatment import (
    ARM_NAMES,
    TreatmentError,
    assert_phase1_contracts,
    list_arm_configs,
    load_arm_config,
)
from qgen.pipeline.treatment_freeze import build_treatment_freeze

ROOT = Path(__file__).resolve().parents[1]


def test_phase1_contracts_hold_on_dev_and_test() -> None:
    dev = assert_phase1_contracts(ROOT, split="dev")
    test = assert_phase1_contracts(ROOT, split="test")
    assert dev["n_pairs"] == 100
    assert test["n_pairs"] == 200
    assert test["generation_common_sha256"]


def test_every_preregistered_arm_has_a_config() -> None:
    names = list_arm_configs(ROOT)
    assert names == list(ARM_NAMES)
    full = load_arm_config(ROOT, "treatment_full")
    instructed = load_arm_config(ROOT, "instructed_plus_filter")
    assert full["selection"] == "competency_weighted_mmr"
    assert instructed["selection"] == "first_n"
    assert instructed["classify_unlabelled"] is True


def test_unknown_arm_is_rejected() -> None:
    with pytest.raises(TreatmentError, match="Missing arm config"):
        load_arm_config(ROOT, "not_an_arm")


def test_freeze_stays_incomplete_while_winners_are_tbd() -> None:
    payload = build_treatment_freeze(ROOT)
    assert payload["status"] == "incomplete"
    assert any("chosen_method" in item for item in payload["blockers"])
    assert "configs/treatment_v1.yaml" in payload["sha256"]
    assert "configs/arms/treatment_full.yaml" in payload["sha256"]


def test_dry_run_pilot_pair_uses_cached_profiles_and_makes_no_live_questions() -> None:
    from qgen.config import load_config
    from qgen.llm.client import LLMClient, RunContext
    from qgen.pipeline.treatment import TreatmentPipeline, select_pairs

    pair = select_pairs(ROOT, split="dev", limit=1)[0]
    config = load_config(ROOT)
    run = RunContext(
        "treatment-test-dry",
        "p2",
        "treatment",
        "pilot",
        experiments_dir=config.experiments_dir,
        dry_run=True,
    )
    client = LLMClient(run, config=config)
    pipeline = TreatmentPipeline(client, project_root=ROOT)
    full = pipeline.generate(pair, "treatment_full", 1, dry_run=True, allow_proxy=True)
    instructed = pipeline.generate(pair, "instructed_plus_filter", 1, dry_run=True, allow_proxy=True)
    run.close()
    assert full.status == "dry_run"
    assert instructed.status == "dry_run"
    assert full.questions == []
    assert full.provenance["extraction_calls"] == 0
    assert full.usage["generation"]["calls"] == 1
    assert instructed.provenance["classifier_estimate"]["calls"] >= 1
    assert json.dumps(full.as_dict())

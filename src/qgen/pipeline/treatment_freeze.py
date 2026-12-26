"""Hash the Phase 2.8 treatment spec.

Serves: RO3 | Phase 2.8.

The freeze records SHA-256 hashes of the treatment configs, arm files, and
prompts. Status stays ``incomplete`` while the live pilot, gap method,
thresholds, or selector winners are still TBD.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from qgen.config import is_unset, load_yaml
from qgen.diversity.redundancy import load_thresholds
from qgen.evaluation.baseline_freeze import file_sha256, git_dirty, git_head
from qgen.gap.base import load_gap_config

PROMPT_FILES = (
    "prompts/treatment_pool_v1.md",
    "prompts/treatment_nogap_v1.md",
    "prompts/baseline_instructed_v1.md",
    "prompts/gap_llm_v1.md",
    "prompts/classify_competency_v2.md",
    "prompts/judge_relevance_v1.md",
)
CONFIG_FILES = (
    "configs/treatment_v1.yaml",
    "configs/treatment.yaml",
    "configs/gap.yaml",
    "configs/thresholds.yaml",
    "configs/generation_common.yaml",
    "configs/competencies.yaml",
    "configs/metrics.yaml",
)


def freeze_blockers(root: Path) -> list[str]:
    blockers: list[str] = []
    spec = load_yaml(root / "configs" / "treatment_v1.yaml")
    if str(spec.get("status")) != "frozen":
        blockers.append("configs/treatment_v1.yaml status is not frozen")
    if is_unset(load_gap_config(root).get("chosen_method")):
        blockers.append("gap.chosen_method is TBD")
    thresholds = load_thresholds(root)
    if str(thresholds.get("status") or "TBD").upper() == "TBD" or is_unset(thresholds.get("global_tau")):
        blockers.append("redundancy thresholds are TBD")
    selection = dict(load_yaml(root / "configs" / "treatment.yaml").get("selection") or {})
    for key in ("selector", "lambda", "weight_set"):
        if is_unset(selection.get(key)):
            blockers.append(f"selection.{key} is TBD")
    return blockers


def build_treatment_freeze(root: Path, *, live_pilot_run: str | None = None) -> dict[str, Any]:
    root = Path(root)
    files = list(CONFIG_FILES) + list(PROMPT_FILES)
    files.extend(sorted(str(path.relative_to(root)) for path in (root / "configs" / "arms").glob("*.yaml")))
    hashes = {}
    for relative in files:
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(f"Missing freeze input: {relative}")
        hashes[relative] = file_sha256(path)
    blockers = freeze_blockers(root)
    if not live_pilot_run:
        blockers.append("live Phase 2.8 pilot has not been approved or run")
    status = "frozen" if not blockers else "incomplete"
    return {
        "name": "treatment-v1",
        "status": status,
        "frozen_on": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "git_hash": git_head(root),
        "dirty": git_dirty(root),
        "live_pilot_run": live_pilot_run,
        "blockers": blockers,
        "sha256": hashes,
        "notes": [
            "This freeze does not create a git tag.",
            "Incomplete means hashes are recorded, but the test run must not start.",
        ],
    }


def write_treatment_freeze(root: Path, *, live_pilot_run: str | None = None) -> Path:
    payload = build_treatment_freeze(root, live_pilot_run=live_pilot_run)
    path = Path(root) / "configs" / "treatment_v1.freeze.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path

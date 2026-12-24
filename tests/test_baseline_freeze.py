"""Phase 1.9 baseline freeze verification. No API calls."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from qgen.evaluation.baseline_freeze import BaselineFreezeError, verify_freeze, write_freeze

ROOT = Path(__file__).resolve().parents[1]


def test_live_baseline_freeze_round_trip(tmp_path: Path) -> None:
    freeze = write_freeze(ROOT)
    payload = json.loads(freeze.read_text(encoding="utf-8"))
    assert payload["name"] == "baseline-v1"
    assert "prompts/baseline_v1.md" in payload["sha256"]
    assert "src/qgen/evaluation/metrics.py" in payload["git_blob"]
    result = verify_freeze(ROOT)
    assert result["ok"] is True
    assert result["n_runs"] == 6


def test_verify_script_runs_without_third_party_packages() -> None:
    import os
    import subprocess
    import sys

    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    result = subprocess.run(
        [sys.executable, "-S", str(ROOT / "scripts" / "verify_baseline_freeze.py")],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["ok"] is True


def test_verify_fails_when_a_prompt_hash_changes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write_freeze(ROOT)
    freeze = ROOT / "experiments" / "BASELINE_FREEZE.json"
    payload = json.loads(freeze.read_text(encoding="utf-8"))
    payload["sha256"]["prompts/baseline_v1.md"] = "0" * 64
    freeze.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    try:
        with pytest.raises(BaselineFreezeError, match="mismatch"):
            verify_freeze(ROOT)
    finally:
        write_freeze(ROOT)

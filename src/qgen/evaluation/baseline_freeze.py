"""Phase 1 baseline freeze and verification.

Serves: RO3 | Phase 1.9.

A *freeze file* records SHA-256 hashes of the baseline prompts, configs,
split manifest, and live main/repeat outputs. A later verify step recomputes
those hashes and fails if any file changed. Git blob hashes are recorded for
the metric and scorer modules so a code change is visible even when the
outputs have not yet been regenerated.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

FREEZE_NAME = "BASELINE_FREEZE.json"
SPEC_FILES = (
    "prompts/baseline_v1.md",
    "prompts/baseline_instructed_v1.md",
    "configs/generation_common.yaml",
    "configs/baseline_v1.yaml",
    "configs/models.yaml",
    "configs/pricing.yaml",
    "configs/metrics.yaml",
    "prompts/judge_relevance_v1.md",
    "prompts/classify_competency_pilot.md",
    "prompts/classify_competency_v2.md",
    "data/splits/manifest.json",
)
BLOB_FILES = (
    "src/qgen/evaluation/metrics.py",
    "src/qgen/evaluation/score_sets.py",
    "scripts/score_sets.py",
)
RUN_MARKERS = (
    "p1-naive-main-live",
    "p1-instructed-main-live",
    "p1-naive-r2-live",
    "p1-naive-r3-live",
    "p1-instructed-r2-live",
    "p1-instructed-r3-live",
)
OUTPUT_NAMES = (
    "all_sets.jsonl",
    "metrics_per_set.csv",
    "judge_scores.csv",
    "cost_summary.json",
)


class BaselineFreezeError(RuntimeError):
    """Raised when the baseline freeze cannot be written or verified."""


def file_sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file.

    This duplicates the preprocessing helper so freeze verification stays on
    the standard library and does not import NumPy, pandas, or YAML.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def freeze_path(root: Path) -> Path:
    return Path(root) / "experiments" / FREEZE_NAME


def git_blob_hash(root: Path, relative: str) -> str:
    """Return the git blob hash of the working-tree file."""
    path = Path(root) / relative
    if not path.is_file():
        raise BaselineFreezeError(f"Missing file for git blob hash: {relative}")
    result = subprocess.run(
        ["git", "hash-object", str(path)],
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise BaselineFreezeError(result.stderr.strip() or f"git hash-object failed for {relative}")
    return result.stdout.strip()


def git_head(root: Path) -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def git_dirty(root: Path) -> bool:
    result = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return True
    return bool(result.stdout.strip())


def discover_live_runs(root: Path) -> list[Path]:
    experiments = Path(root) / "experiments"
    found: list[Path] = []
    for marker in RUN_MARKERS:
        matches = sorted(path for path in experiments.glob(f"*{marker}") if path.is_dir())
        live = [path for path in matches if (path / "baseline_manifest.json").is_file()]
        chosen = []
        for path in live:
            manifest = json.loads((path / "baseline_manifest.json").read_text(encoding="utf-8"))
            if manifest.get("dry_run"):
                continue
            chosen.append(path)
        if len(chosen) != 1:
            raise BaselineFreezeError(f"Expected one live run for {marker}, found {len(chosen)}.")
        found.append(chosen[0])
    return found


def _locate_output(run_dir: Path, name: str) -> Path | None:
    direct = run_dir / name
    nested = run_dir / "analysis" / name
    if direct.is_file():
        return direct
    if nested.is_file():
        return nested
    return None


def collect_run_outputs(run_dir: Path) -> dict[str, Any]:
    is_main = "main-live" in run_dir.name
    outputs: dict[str, Any] = {}
    for name in OUTPUT_NAMES:
        path = _locate_output(run_dir, name)
        required = name in {"all_sets.jsonl", "cost_summary.json", "metrics_per_set.csv"} or (
            is_main and name == "judge_scores.csv"
        )
        if path is None:
            if required:
                raise BaselineFreezeError(f"{run_dir.name} is missing required output {name}.")
            outputs[name] = {"present": False, "path": None, "sha256": None}
            continue
        relative = str(path.relative_to(run_dir.parent.parent))
        outputs[name] = {"present": True, "path": relative, "sha256": file_sha256(path)}
    return outputs


def build_freeze(root: Path) -> dict[str, Any]:
    root = Path(root)
    files: dict[str, str] = {}
    for relative in SPEC_FILES:
        path = root / relative
        if not path.is_file():
            raise BaselineFreezeError(f"Missing freeze input: {relative}")
        files[relative] = file_sha256(path)
    blobs = {relative: git_blob_hash(root, relative) for relative in BLOB_FILES}
    runs = {}
    for run_dir in discover_live_runs(root):
        runs[run_dir.name] = collect_run_outputs(run_dir)
    return {
        "name": "baseline-v1",
        "frozen_on": "2026-12-24",
        "git_hash": git_head(root),
        "dirty": git_dirty(root),
        "sha256": files,
        "git_blob": blobs,
        "runs": runs,
        "notes": [
            "Repeat runs were not judged, so a missing judge_scores.csv is recorded as absent.",
            "This freeze does not create a git tag.",
        ],
    }


def write_freeze(root: Path) -> Path:
    payload = build_freeze(root)
    path = freeze_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def verify_freeze(root: Path) -> dict[str, Any]:
    root = Path(root)
    path = freeze_path(root)
    if not path.is_file():
        raise BaselineFreezeError(f"Baseline freeze file not found: {path}")
    recorded = json.loads(path.read_text(encoding="utf-8"))
    current = build_freeze(root)
    mismatches: list[str] = []
    for relative, expected in (recorded.get("sha256") or {}).items():
        actual = (current.get("sha256") or {}).get(relative)
        if actual != expected:
            mismatches.append(f"{relative}: expected {expected}, found {actual}")
    for relative, expected in (recorded.get("git_blob") or {}).items():
        actual = (current.get("git_blob") or {}).get(relative)
        if actual != expected:
            mismatches.append(f"git blob {relative}: expected {expected}, found {actual}")
    recorded_runs = recorded.get("runs") or {}
    current_runs = current.get("runs") or {}
    if set(recorded_runs) != set(current_runs):
        mismatches.append(
            "run folders differ: "
            f"expected {sorted(recorded_runs)}, found {sorted(current_runs)}"
        )
    for run_id, outputs in recorded_runs.items():
        current_outputs = current_runs.get(run_id) or {}
        for name, expected in outputs.items():
            actual = current_outputs.get(name) or {}
            if bool(expected.get("present")) != bool(actual.get("present")):
                mismatches.append(f"{run_id}/{name}: presence changed")
                continue
            if expected.get("sha256") != actual.get("sha256"):
                mismatches.append(
                    f"{run_id}/{name}: expected {expected.get('sha256')}, found {actual.get('sha256')}"
                )
    if mismatches:
        raise BaselineFreezeError("Baseline freeze mismatch:\n" + "\n".join(mismatches))
    return {"ok": True, "freeze": str(path), "n_files": len(recorded.get("sha256") or {}), "n_runs": len(recorded_runs)}

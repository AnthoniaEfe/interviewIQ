"""Write a preprocessing manifest for reproducibility.

Serves: RO3 | Phase 0 preprocessing.

A *manifest* records the inputs, config, git commit, stepwise row counts, and
output hashes of a cleaning run so a later reader can check that the same
artefacts were produced.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def config_hash(config: Mapping[str, Any] | Path) -> str:
    if isinstance(config, Path):
        payload = config.read_bytes()
    else:
        payload = json.dumps(config, sort_keys=True, ensure_ascii=False, default=str).encode()
    return hashlib.sha256(payload).hexdigest()


def git_commit(project_root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return None
    if result.returncode != 0:
        return None
    value = result.stdout.strip()
    return value or None


def write_manifest(
    path: Path,
    *,
    project_root: Path,
    input_files: Sequence[Path],
    output_files: Sequence[Path],
    config: Mapping[str, Any] | Path,
    step_counts: Sequence[Mapping[str, Any]],
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write ``path`` and return the manifest mapping."""
    manifest = {
        "git_commit": git_commit(project_root),
        "config_hash": config_hash(config),
        "inputs": [
            {"path": str(file), "sha256": file_sha256(file) if file.is_file() else None}
            for file in input_files
        ],
        "steps": [dict(step) for step in step_counts],
        "outputs": [
            {"path": str(file), "sha256": file_sha256(file) if file.is_file() else None}
            for file in output_files
        ],
    }
    if extra:
        manifest["extra"] = dict(extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest

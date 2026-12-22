"""Verify frozen preprocessing output hashes.

Serves: RO3 | Phase 0 preprocessing.

A *freeze file* records SHA-256 hashes of processed artefacts. Later scripts
must call :func:`verify_preprocessing_freeze` before reading those artefacts
and must stop if any hash differs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from qgen.config import find_project_root
from qgen.data.prep.manifest import file_sha256

FREEZE_NAME = "PREPROCESSING_FREEZE.json"


class FreezeMismatchError(RuntimeError):
    """Raised when a processed file no longer matches the freeze hashes."""


def freeze_path(project_root: Path | None = None) -> Path:
    root = Path(project_root) if project_root is not None else find_project_root()
    return root / "data" / "processed" / FREEZE_NAME


def load_freeze(project_root: Path | None = None) -> dict[str, Any]:
    path = freeze_path(project_root)
    if not path.is_file():
        raise FreezeMismatchError(f"Preprocessing freeze file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def write_freeze(
    project_root: Path,
    *,
    files: list[Path],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write ``data/processed/PREPROCESSING_FREEZE.json`` for ``files``."""
    root = Path(project_root)
    payload: dict[str, Any] = {
        "files": [
            {
                "path": str(path.relative_to(root)),
                "sha256": file_sha256(path) if path.is_file() else None,
                "exists": path.is_file(),
            }
            for path in files
        ]
    }
    if extra:
        payload.update(extra)
    path = freeze_path(root)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def verify_preprocessing_freeze(project_root: Path | None = None) -> dict[str, Any]:
    """Fail if any frozen processed file is missing or its hash changed."""
    root = Path(project_root) if project_root is not None else find_project_root()
    freeze = load_freeze(root)
    mismatches: list[str] = []
    for item in freeze.get("files", []):
        relative = str(item["path"])
        path = root / relative
        expected = item.get("sha256")
        if not path.is_file():
            mismatches.append(f"{relative}: missing")
            continue
        actual = file_sha256(path)
        if actual != expected:
            mismatches.append(f"{relative}: expected {expected}, found {actual}")
    if mismatches:
        raise FreezeMismatchError(
            "Processed files do not match PREPROCESSING_FREEZE.json:\n" + "\n".join(mismatches)
        )
    return freeze

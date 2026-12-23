"""Sidecar of Step B LLM texts for the frozen CV-JD pairs.

Serves: RO3 | Phase 0.

The frozen pair table is left unchanged. This sidecar stores the processed
cleaned texts that baseline prompts read, keyed by ``pair_id``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from qgen.config import ConfigError, find_project_root
from qgen.data.prep.manifest import file_sha256
from qgen.data.splits import pair_ids_sha256, verify_splits

SIDECAR_NAME = "pair_llm_texts.parquet"
SIDECAR_MANIFEST = "pair_llm_texts.manifest.json"


def _root(project_root: Path | None) -> Path:
    return Path(project_root) if project_root is not None else find_project_root()


def build_pair_llm_texts(project_root: Path | None = None) -> dict[str, Any]:
    root = _root(project_root)
    splits = root / "data" / "splits"
    before = file_sha256(splits / "pairs.parquet")
    verify_splits(splits)
    pairs = pd.read_parquet(splits / "pairs.parquet")
    cvs = pd.read_parquet(root / "data" / "processed" / "djinni_cvs.parquet")
    jds = pd.read_parquet(root / "data" / "processed" / "djinni_jds.parquet")
    if "cv_text_llm" not in cvs.columns or "jd_text_llm" not in jds.columns:
        raise ConfigError("Processed Djinni tables do not contain Step B llm texts.")
    cv_map = dict(zip(cvs["id"].astype(str), cvs["cv_text_llm"].astype(str), strict=True))
    jd_map = dict(zip(jds["id"].astype(str), jds["jd_text_llm"].astype(str), strict=True))
    rows = []
    for row in pairs.itertuples(index=False):
        cv_id, jd_id = str(row.cv_id), str(row.jd_id)
        if cv_id not in cv_map or jd_id not in jd_map:
            raise ConfigError(f"Frozen pair {row.pair_id} is missing a Step B document.")
        rows.append(
            {
                "pair_id": str(row.pair_id),
                "cv_text_llm": cv_map[cv_id],
                "jd_text_llm": jd_map[jd_id],
            }
        )
    sidecar = pd.DataFrame(rows, columns=["pair_id", "cv_text_llm", "jd_text_llm"])
    sidecar_path = splits / SIDECAR_NAME
    sidecar.to_parquet(sidecar_path, index=False)
    after = file_sha256(splits / "pairs.parquet")
    if before != after:
        raise ConfigError("Frozen pairs.parquet changed while writing the llm-text sidecar.")
    manifest = {
        "n_pairs": int(len(sidecar)),
        "pair_ids_sha256": pair_ids_sha256(sidecar["pair_id"].astype(str).tolist()),
        "sidecar_sha256": file_sha256(sidecar_path),
        "frozen_pairs_sha256": before,
        "source_cv": "data/processed/djinni_cvs.parquet:cv_text_llm",
        "source_jd": "data/processed/djinni_jds.parquet:jd_text_llm",
    }
    (splits / SIDECAR_MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def load_pairs_with_llm_texts(project_root: Path | None = None) -> pd.DataFrame:
    """Join frozen pairs with the llm-text sidecar on pair_id."""
    root = _root(project_root)
    splits = root / "data" / "splits"
    pairs = pd.read_parquet(splits / "pairs.parquet")
    sidecar_path = splits / SIDECAR_NAME
    if not sidecar_path.is_file():
        raise ConfigError(f"Missing {sidecar_path}.")
    sidecar = pd.read_parquet(sidecar_path)
    manifest_path = splits / SIDECAR_MANIFEST
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if file_sha256(sidecar_path) != manifest.get("sidecar_sha256"):
            raise ConfigError("pair_llm_texts.parquet does not match its manifest hash.")
        if file_sha256(splits / "pairs.parquet") != manifest.get("frozen_pairs_sha256"):
            raise ConfigError("Frozen pairs.parquet does not match the llm-text sidecar manifest.")
    if sidecar["pair_id"].astype(str).duplicated().any():
        raise ConfigError("pair_llm_texts.parquet has duplicate pair_id values.")
    if set(sidecar["pair_id"].astype(str)) != set(pairs["pair_id"].astype(str)):
        raise ConfigError("pair_llm_texts.parquet pair ids differ from the frozen pairs.")
    merged = pairs.merge(sidecar, on="pair_id", how="left", validate="one_to_one")
    if merged["cv_text_llm"].isna().any() or merged["jd_text_llm"].isna().any():
        raise ConfigError("Joined pairs are missing cv_text_llm or jd_text_llm.")
    return merged

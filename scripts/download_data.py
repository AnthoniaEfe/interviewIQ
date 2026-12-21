#!/usr/bin/env python3
"""Download Phase 0.2 source datasets into data/raw/ and mark them read-only.

Serves: RO1, RO3.

No transformation is applied. After a successful download the files under each
dataset directory are made read-only so later steps cannot accidentally edit
the source copies.

Usage:
    python scripts/download_data.py
    python scripts/download_data.py --force
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qgen.data.loaders import (
    DJINNI_CV_REPO,
    DJINNI_JD_REPO,
    JOBFIT_REPO,
    SKILLSPAN_REPO_URL,
    SKILLSPAN_ZIP_URL,
    dataset_dir,
    raw_root,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _make_writable(path: Path) -> None:
    if not path.exists():
        return
    for dirpath, dirnames, filenames in os.walk(path):
        os.chmod(dirpath, stat.S_IRWXU | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)
        for name in filenames:
            os.chmod(
                Path(dirpath) / name,
                stat.S_IRUSR | stat.S_IWUSR | stat.S_IRGRP | stat.S_IROTH,
            )


def _make_readonly(path: Path) -> None:
    """Drop write bits so data/raw copies stay immutable after download."""
    for dirpath, dirnames, filenames in os.walk(path):
        for name in filenames:
            file_path = Path(dirpath) / name
            mode = file_path.stat().st_mode
            os.chmod(file_path, mode & ~stat.S_IWUSR & ~stat.S_IWGRP & ~stat.S_IWOTH)
        os.chmod(
            dirpath,
            stat.S_IRUSR
            | stat.S_IXUSR
            | stat.S_IRGRP
            | stat.S_IXGRP
            | stat.S_IROTH
            | stat.S_IXOTH,
        )


def _write_manifest(directory: Path, payload: dict) -> None:
    manifest = directory / "SOURCE.json"
    if manifest.exists():
        os.chmod(manifest, stat.S_IRUSR | stat.S_IWUSR)
    manifest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _already_present(directory: Path, marker: str) -> bool:
    return directory.is_dir() and any(directory.rglob(marker))


def download_hf_dataset(repo_id: str, dest: Path, *, force: bool) -> None:
    from huggingface_hub import snapshot_download

    if dest.exists() and not force and _already_present(dest, "*.parquet"):
        print(f"skip {repo_id}: already present at {dest}")
        return
    if dest.exists() and force:
        _make_writable(dest)
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(dest),
    )
    _write_manifest(
        dest,
        {
            "source": f"https://huggingface.co/datasets/{repo_id}",
            "repo_id": repo_id,
            "downloaded_at": _utc_now(),
            "read_only": True,
        },
    )
    _make_readonly(dest)
    print(f"downloaded {repo_id} -> {dest}")


def download_jobfit(dest: Path, *, force: bool) -> None:
    from huggingface_hub import snapshot_download

    marker_ok = dest.is_dir() and (dest / "questions.json").is_file()
    if marker_ok and not force:
        print(f"skip {JOBFIT_REPO}: already present at {dest}")
        return
    if dest.exists() and force:
        _make_writable(dest)
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=JOBFIT_REPO,
        repo_type="dataset",
        local_dir=str(dest),
    )
    _write_manifest(
        dest,
        {
            "source": f"https://huggingface.co/datasets/{JOBFIT_REPO}",
            "repo_id": JOBFIT_REPO,
            "license": "AGPL-3.0-or-later",
            "downloaded_at": _utc_now(),
            "read_only": True,
        },
    )
    _make_readonly(dest)
    print(f"downloaded {JOBFIT_REPO} -> {dest}")


def download_skillspan(dest: Path, *, force: bool) -> None:
    json_marker = dest / "json" / "train.json"
    if json_marker.is_file() and not force:
        print(f"skip SkillSpan: already present at {dest}")
        return
    if dest.exists() and force:
        _make_writable(dest)
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    zip_path = dest / "_skillspan_main.zip"
    print(f"fetching {SKILLSPAN_ZIP_URL}")
    urlretrieve(SKILLSPAN_ZIP_URL, zip_path)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(dest / "_extract")
    extracted_roots = [p for p in (dest / "_extract").iterdir() if p.is_dir()]
    if not extracted_roots:
        raise RuntimeError("SkillSpan zip did not contain a repository folder.")
    repo_root = extracted_roots[0]
    data_dir = repo_root / "data"
    if not data_dir.is_dir():
        raise RuntimeError("SkillSpan archive has no data/ directory.")
    for name in ("conll", "json"):
        src = data_dir / name
        if src.is_dir():
            shutil.copytree(src, dest / name, dirs_exist_ok=True)
    for extra in ("LICENSE", "README.md"):
        src = repo_root / extra
        if src.is_file():
            shutil.copy2(src, dest / extra)
    zip_path.unlink()
    shutil.rmtree(dest / "_extract")
    _write_manifest(
        dest,
        {
            "source": SKILLSPAN_REPO_URL,
            "zip_url": SKILLSPAN_ZIP_URL,
            "license": "MIT",
            "downloaded_at": _utc_now(),
            "note": (
                "Official SkillSpan GitHub repo used because the task did not include a URL. "
                "TECH subset is derived from StackOverflow (CC BY-SA); HOUSE is de-identified."
            ),
            "read_only": True,
        },
    )
    _make_readonly(dest)
    print(f"downloaded SkillSpan -> {dest}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download Phase 0.2 raw datasets")
    parser.add_argument("--force", action="store_true", help="Re-download even if present")
    args = parser.parse_args(argv)

    # Keep Hub cache inside the repo so downloads do not depend on a writable home cache.
    os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))
    raw_root(ROOT).mkdir(parents=True, exist_ok=True)
    download_hf_dataset(DJINNI_CV_REPO, dataset_dir("djinni_cv", ROOT), force=args.force)
    download_hf_dataset(DJINNI_JD_REPO, dataset_dir("djinni_jd", ROOT), force=args.force)
    download_jobfit(dataset_dir("jobfit_jevbench", ROOT), force=args.force)
    download_skillspan(dataset_dir("skillspan", ROOT), force=args.force)
    print("All requested raw datasets are in data/raw/ (read-only).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

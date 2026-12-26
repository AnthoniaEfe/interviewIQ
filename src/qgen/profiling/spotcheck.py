"""Build the 30-CV profile spot-check review page.

Serves: RO1 | Phase 2.1.

The page shows each sampled CV beside its extracted profile so a reviewer can
mark whether skills, experience, education, responsibilities, domain,
seniority, and soft skills are faithful to the CV. Profiles stay blank until
live extraction has written them.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from qgen.data.annotations import load_human_annotation_cap, require_human_row_cap
from qgen.profiling.cv_profile import profile_cache_path

TEMPLATE = Path(__file__).with_name("cv_spotcheck.html")
PLACEHOLDER = '{"items":[],"source":""}'
CHECK_FIELDS = (
    "skills_ok",
    "experience_ok",
    "education_ok",
    "responsibilities_ok",
    "domain_ok",
    "seniority_ok",
    "soft_skills_ok",
)


def load_spotcheck_items(root: Path, sample_path: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for line in Path(sample_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        cv_id = str(row["cv_id"])
        profile = row.get("profile")
        cache_path = profile_cache_path(root, cv_id)
        if cache_path.is_file():
            profile = json.loads(cache_path.read_text(encoding="utf-8"))
        items.append(
            {
                "cv_id": cv_id,
                "cv_text": str(row.get("cv_text") or ""),
                "profile": profile,
            }
        )
    if not items:
        raise ValueError(f"No spot-check rows in {sample_path}.")
    return items


def render_spotcheck_html(items: list[dict[str, Any]], *, source: str) -> str:
    template = TEMPLATE.read_text(encoding="utf-8")
    if PLACEHOLDER not in template:
        raise ValueError("Spot-check HTML template is missing the data placeholder.")
    payload = json.dumps({"items": items, "source": source, "fields": list(CHECK_FIELDS)}, ensure_ascii=False)
    return template.replace(PLACEHOLDER, payload)


def write_spotcheck_html(root: Path, sample_path: Path, output_path: Path) -> Path:
    items = load_spotcheck_items(root, sample_path)
    require_human_row_cap(len(items), load_human_annotation_cap(root))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        render_spotcheck_html(items, source=str(sample_path)),
        encoding="utf-8",
    )
    return output_path

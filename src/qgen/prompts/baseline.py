"""Baseline prompt rendering.

Serves: RO3 | Phase 1.

``baseline_instructed`` is the primary comparator. It receives the cleaned CV
and JD plus an instruction to cover the five competency types, probe matches
and shortfalls, and avoid repetition. It does not receive a gap matrix,
competency budget, redundancy filter, or MMR.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from qgen.config import ConfigError, is_unset

INSTRUCTED_ARM = "baseline_instructed"
NAIVE_ARM = "baseline_naive"
PLACEHOLDERS = ("{N}", "{jd_text_llm}", "{cv_text_llm}")

# The instructed prompt returns a list of question strings.
INSTRUCTED_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["questions"],
    "properties": {
        "questions": {
            "type": "array",
            "items": {"type": "string", "minLength": 1},
        }
    },
}


def prompt_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_generation_common(project_root: Path) -> dict[str, Any]:
    path = project_root / "configs" / "generation_common.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ConfigError("configs/generation_common.yaml must be a mapping.")
    return raw


def split_prompt_file(text: str) -> tuple[dict[str, str], str]:
    """Separate the version header from the prompt body."""
    marker = "SYSTEM:"
    index = text.find(marker)
    if index < 0:
        raise ConfigError("Baseline prompt body must start with SYSTEM:.")
    header: dict[str, str] = {}
    for line in text[:index].splitlines():
        if not line.strip():
            continue
        if ":" not in line:
            raise ConfigError(f"Invalid prompt header line: {line}")
        key, value = line.split(":", 1)
        header[key.strip()] = value.strip()
    return header, text[index:]


def load_arm_prompt(project_root: Path, arm: str) -> tuple[str, str]:
    """Load a recorded baseline prompt body and verify its stored body SHA-256."""
    config = load_generation_common(project_root)
    arms = config.get("arms") or {}
    if arm not in arms:
        raise ConfigError(f"Unknown baseline arm {arm!r}.")
    arm_cfg = arms[arm] or {}
    prompt_path = arm_cfg.get("prompt")
    expected = arm_cfg.get("prompt_sha256")
    if is_unset(prompt_path) or is_unset(expected):
        raise ConfigError(f"Arm {arm!r} has no recorded prompt.")
    path = project_root / str(prompt_path)
    header, body = split_prompt_file(path.read_text(encoding="utf-8"))
    digest = prompt_sha256(body)
    if digest != str(expected):
        raise ConfigError(
            f"Prompt hash mismatch for {arm}: expected {expected}, found {digest}."
        )
    header_hash = header.get("body_sha256")
    if header_hash is not None and header_hash != digest:
        raise ConfigError(
            f"Prompt header hash mismatch for {arm}: header {header_hash}, body {digest}."
        )
    return body, digest


def split_system_user(template: str) -> tuple[str, str]:
    """Split a prompt file that starts with SYSTEM: and then USER:."""
    if not template.startswith("SYSTEM:") and "\nSYSTEM:" in template:
        _, template = split_prompt_file(template)
    if not template.startswith("SYSTEM:"):
        raise ConfigError("Baseline prompt must start with SYSTEM:.")
    marker = "\nUSER:"
    if marker not in template:
        raise ConfigError("Baseline prompt must contain a USER: section.")
    system_part, user_part = template.split(marker, 1)
    system = system_part[len("SYSTEM:") :].strip()
    user = user_part.lstrip(" ")
    if user.endswith("\n"):
        user = user[:-1]
    if not system or not user.strip():
        raise ConfigError("Baseline prompt SYSTEM and USER sections must be non-empty.")
    return system, user


def build_baseline_messages(
    template: str,
    *,
    cv_text: str,
    jd_text: str,
    n_questions: int,
) -> list[dict[str, str]]:
    """Fill a baseline prompt. Documents are inserted in one pass with N."""
    if int(n_questions) < 1:
        raise ConfigError("N must be a positive integer.")
    system, user = split_system_user(template)
    for placeholder in PLACEHOLDERS:
        if placeholder not in user:
            raise ConfigError(f"Baseline prompt is missing {placeholder}.")
    values = {
        "{N}": str(int(n_questions)),
        "{jd_text_llm}": str(jd_text),
        "{cv_text_llm}": str(cv_text),
    }
    # One pass, so braces inside the CV or JD are not substituted again.
    rendered = re.sub(
        r"\{N\}|\{jd_text_llm\}|\{cv_text_llm\}",
        lambda match: values[match.group(0)],
        user,
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": rendered},
    ]


build_instructed_messages = build_baseline_messages


def pair_documents(pair: Mapping[str, Any], config: Mapping[str, Any]) -> tuple[str, str]:
    """Read the cleaned CV and JD fields named in generation_common.yaml."""
    cv_field = str(config.get("cv_field") or "cv_text")
    jd_field = str(config.get("jd_field") or "jd_text")
    if cv_field not in pair or jd_field not in pair:
        raise ConfigError(f"Pair is missing {cv_field} or {jd_field}.")
    return str(pair[cv_field]), str(pair[jd_field])


def word_count(text: str) -> int:
    return len(re.findall(r"\S+", text))


def validate_instructed_questions(
    payload: Mapping[str, Any],
    *,
    n_questions: int,
    max_question_words: int,
) -> list[str]:
    """Check count and the per-question word limit. Do not silently drop items."""
    questions = payload.get("questions")
    if not isinstance(questions, Sequence) or isinstance(questions, (str, bytes)):
        raise ConfigError("Instructed baseline output must contain a questions list.")
    cleaned: list[str] = []
    for index, item in enumerate(questions, start=1):
        if not isinstance(item, str) or not item.strip():
            raise ConfigError(f"Question {index} is empty or not a string.")
        if word_count(item) > int(max_question_words):
            raise ConfigError(
                f"Question {index} has {word_count(item)} words; limit is {max_question_words}."
            )
        cleaned.append(item)
    if len(cleaned) != int(n_questions):
        raise ConfigError(f"Expected {n_questions} questions, found {len(cleaned)}.")
    return cleaned

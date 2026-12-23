"""Instructed baseline prompt. No API calls."""

from __future__ import annotations

from pathlib import Path

import pytest

from qgen.config import ConfigError
from qgen.prompts.baseline import (
    INSTRUCTED_SCHEMA,
    build_instructed_messages,
    load_arm_prompt,
    load_generation_common,
    pair_documents,
    validate_instructed_questions,
)

ROOT = Path(__file__).resolve().parents[1]


def test_instructed_prompt_hash_and_roles() -> None:
    template, digest = load_arm_prompt(ROOT, "baseline_instructed")
    config = load_generation_common(ROOT)
    assert digest == config["arms"]["baseline_instructed"]["prompt_sha256"]
    messages = build_instructed_messages(
        template,
        cv_text="Built Python services.",
        jd_text="Need Python.",
        n_questions=6,
    )
    assert messages[0] == {"role": "system", "content": "You are an experienced interviewer."}
    user = messages[1]["content"]
    assert messages[1]["role"] == "user"
    assert "Write 6 interview questions" in user
    assert "## Job description\nNeed Python." in user
    assert "## Candidate CV\nBuilt Python services." in user
    assert "{N}" not in user
    assert "{jd_text_llm}" not in user
    assert "{cv_text_llm}" not in user
    assert "Cover a balanced mix of technical, behavioural, situational," in user
    assert "Avoid repeating or" in user
    assert "at most 40 words" in user
    assert '{"questions": ["...", "..."]}' in user
    assert INSTRUCTED_SCHEMA["properties"]["questions"]["items"]["type"] == "string"


def test_document_braces_are_not_rewritten() -> None:
    template, _ = load_arm_prompt(ROOT, "baseline_instructed")
    messages = build_instructed_messages(
        template,
        cv_text="CV mentions {N}",
        jd_text="JD mentions {cv_text_llm}",
        n_questions=4,
    )
    user = messages[1]["content"]
    assert "CV mentions {N}" in user
    assert "JD mentions {cv_text_llm}" in user


def test_naive_arm_and_shared_n() -> None:
    config = load_generation_common(ROOT)
    assert config["n_questions"] == 10
    template, digest = load_arm_prompt(ROOT, "baseline_naive")
    assert digest == config["arms"]["baseline_naive"]["prompt_sha256"]
    messages = build_instructed_messages(
        template,
        cv_text="Built Python services.",
        jd_text="Need Python.",
        n_questions=int(config["n_questions"]),
    )
    assert messages[0] == {"role": "system", "content": "You are an experienced interviewer."}
    user = messages[1]["content"]
    assert "Write 10 interview questions" in user
    assert "Cover a balanced mix" not in user
    assert "Avoid repeating" not in user
    assert "at most 40 words" in user
    assert "## Job description\nNeed Python." in user
    assert "## Candidate CV\nBuilt Python services." in user
    cv, jd = pair_documents({"cv_text_llm": "cv", "jd_text_llm": "jd"}, config)
    assert (cv, jd) == ("cv", "jd")
    assert config["max_words_per_question"] == 40


def test_baseline_prompts_differ_only_in_instruction_sentences() -> None:
    naive, _ = load_arm_prompt(ROOT, "baseline_naive")
    instructed, _ = load_arm_prompt(ROOT, "baseline_instructed")
    instruction = (
        "Cover a balanced mix of technical, behavioural, situational, "
        "cultural/motivational and role-specific topics. Tailor the questions to this candidate: probe areas "
        "where their experience matches the job requirements and areas where it falls short. Avoid repeating or "
        "paraphrasing earlier questions. "
    )
    instructed_flat = " ".join(instructed.split())
    naive_flat = " ".join(naive.split())
    assert instruction in instructed_flat
    assert instruction not in naive_flat
    assert instructed_flat.replace(instruction, "") == naive_flat
    assert naive != instructed


def test_prompt_headers_record_body_hash() -> None:
    from qgen.prompts.baseline import prompt_sha256, split_prompt_file

    for name in ("baseline_v1", "baseline_instructed_v1"):
        text = (ROOT / "prompts" / f"{name}.md").read_text(encoding="utf-8")
        header, body = split_prompt_file(text)
        assert header["version"] == name
        assert header["placeholders"] == "{N}, {jd_text_llm}, {cv_text_llm}"
        assert header["body_sha256"] == prompt_sha256(body)


def test_instructed_output_validation() -> None:
    ok = validate_instructed_questions(
        {"questions": ["What did you build?", "How did you test it?"]},
        n_questions=2,
        max_question_words=40,
    )
    assert ok == ["What did you build?", "How did you test it?"]
    with pytest.raises(ConfigError, match="Expected 2"):
        validate_instructed_questions({"questions": ["Only one?"]}, n_questions=2, max_question_words=40)
    long_question = " ".join(["word"] * 41)
    with pytest.raises(ConfigError, match="limit is 40"):
        validate_instructed_questions({"questions": [long_question]}, n_questions=1, max_question_words=40)

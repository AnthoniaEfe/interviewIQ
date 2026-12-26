"""Phase 2.4 pool generation. Fake provider only; no network."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import yaml

from qgen.config import load_config
from qgen.generation.pool import PoolGenerator, pool_max_tokens
from qgen.llm.cache import LLMCache
from qgen.llm.client import LLMClient, RunContext
from qgen.prompting.gap_prompt import DIMENSIONS, build_pool_messages
from tests.conftest import FILLED_BUDGET, FakeProvider, write_project

ROOT = Path(__file__).resolve().parents[1]
RAW_CV = "RAW_CV_FULL_TEXT_SHOULD_NOT_APPEAR"
RAW_JD = "RAW_JD_FULL_TEXT_SHOULD_NOT_APPEAR"


def _budget() -> dict[str, int]:
    raw = yaml.safe_load((ROOT / "configs" / "competencies.yaml").read_text(encoding="utf-8"))
    return {dimension: 2 * int(raw["budget"][dimension]) for dimension in DIMENSIONS}


def _questions_for(counts: dict[str, int]) -> str:
    rows = []
    index = 1
    for dimension, n in counts.items():
        for _ in range(n):
            rows.append({"text": f"{dimension} question {index}?", "dimension": dimension})
            index += 1
    return json.dumps({"questions": rows})


def _instructed(n: int) -> str:
    return json.dumps({"questions": [f"Instructed question {i}?" for i in range(n)]})


def _profiles() -> tuple[dict, dict, dict]:
    candidate = {
        "cv_id": "cv1",
        "doc_hash": "a",
        "prompt_hash": "b",
        "skills": [{"name": "Python", "category": "knowledge", "level": None, "years": 3}],
        "experience": [
            {
                "title": "Engineer",
                "organisation": "Acme",
                "start": None,
                "end": None,
                "years": 3,
                "responsibilities": ["built APIs"],
            }
        ],
        "education": [],
        "responsibilities": ["built APIs"],
        "domain": "software",
        "seniority": "mid",
        "soft_skills": ["communication"],
    }
    job = {
        "jd_id": "jd1",
        "doc_hash": "c",
        "prompt_hash": "d",
        "extractor": "hybrid",
        "role": "Backend engineer",
        "domain": "software",
        "seniority": "mid",
        "requirements": [
            {
                "requirement_id": "r1",
                "text": "Python",
                "type": "KNOWLEDGE",
                "priority": "must",
                "min_years": 2,
                "level": None,
                "llm_added": False,
                "jd_start": 0,
                "jd_end": 6,
            }
        ],
    }
    gap = {
        "pair_id": "p1",
        "method": "lexical",
        "llm_call_share": 0.0,
        "rows": [
            {
                "pair_id": "p1",
                "requirement_id": "r1",
                "requirement_text": "Python",
                "label": "STRENGTH",
                "score": 0.9,
                "evidence": "Built Python services.",
                "method": "lexical",
                "decided_by": "lexical",
            }
        ],
    }
    return candidate, job, gap


def _project(tmp_path: Path) -> Path:
    root = write_project(tmp_path, budget={**FILLED_BUDGET, "phase_caps": {"p0": 5, "p1": 5, "p2": 5, "p3": 5}})
    for name in (
        "generation_common.yaml",
        "competencies.yaml",
        "treatment.yaml",
        "models.yaml",
        "pricing.yaml",
    ):
        shutil.copy(ROOT / "configs" / name, root / "configs" / name)
    shutil.copytree(ROOT / "prompts", root / "prompts")
    return root


def _generator(tmp_path: Path, replies: list[str], *, dry_run: bool = False):
    root = _project(tmp_path)
    config = load_config(root)
    run = RunContext(
        "pool-test",
        "p2",
        "pool",
        "treatment",
        experiments_dir=config.experiments_dir,
        dry_run=dry_run,
    )
    provider = FakeProvider(replies)
    client = LLMClient(
        run,
        config=config,
        providers={"openai": provider, "glm": FakeProvider(["unused"])},
        cache=LLMCache(root / ".cache" / "llm"),
    )
    return PoolGenerator(client, project_root=root), provider, run, root


def test_token_estimate_scales_max_tokens_with_pool_size(tmp_path: Path) -> None:
    generator, provider, _, root = _generator(tmp_path, [], dry_run=True)
    candidate, job, gap = _profiles()
    estimate = generator.estimate(
        pair_id="p1",
        variant="full",
        candidate_profile=candidate,
        job_profile=job,
        gap_matrix=gap,
        cv_text=RAW_CV,
        jd_text=RAW_JD,
    )
    common = yaml.safe_load((root / "configs" / "generation_common.yaml").read_text(encoding="utf-8"))
    total = sum(_budget().values())
    assert estimate["total"] == total
    assert estimate["max_tokens"] == pool_max_tokens(common, total)
    assert estimate["max_tokens"] == math.ceil((common["max_tokens"] / common["n_questions"]) * total)
    assert estimate["input_tokens"] > 0
    assert estimate["estimated_usd"] > 0
    assert provider.calls == []
    messages, _ = build_pool_messages(
        root,
        "full",
        candidate_profile=candidate,
        job_profile=job,
        gap_matrix=gap,
        cv_text=RAW_CV,
        jd_text=RAW_JD,
        counts=_budget(),
        total=total,
        max_words=40,
    )
    rendered = messages[1]["content"]
    assert RAW_CV not in rendered
    assert RAW_JD not in rendered
    assert "Built Python services." in rendered
    assert "Python" in rendered


def test_quota_validation_accepts_full_budgeted_pool(tmp_path: Path) -> None:
    counts = _budget()
    generator, provider, run, _ = _generator(tmp_path, [_questions_for(counts)])
    candidate, job, gap = _profiles()
    pool = generator.generate(
        pair_id="p1",
        variant="full",
        repeat_id=1,
        candidate_profile=candidate,
        job_profile=job,
        gap_matrix=gap,
        cv_text=RAW_CV,
        jd_text=RAW_JD,
    )
    run.close()
    assert pool.status == "ok"
    assert pool.counts == counts
    assert pool.shortfalls == {dimension: 0 for dimension in DIMENSIONS}
    assert len(pool.questions) == sum(counts.values())
    assert provider.calls[0]["max_tokens"] == pool.max_tokens
    assert provider.calls[0]["temperature"] == 1.0
    assert provider.calls[0]["reasoning_effort"] == "none"
    user = provider.calls[0]["messages"][1]["content"]
    assert RAW_CV not in user
    assert RAW_JD not in user


def test_underfilled_dimension_is_regenerated_only(tmp_path: Path) -> None:
    counts = _budget()
    short = dict(counts)
    short["technical"] = counts["technical"] - 2
    missing = {dimension: 0 for dimension in DIMENSIONS}
    missing["technical"] = 2
    generator, provider, run, _ = _generator(
        tmp_path,
        [_questions_for(short), _questions_for(missing)],
    )
    candidate, job, gap = _profiles()
    pool = generator.generate(
        pair_id="p1",
        variant="full",
        repeat_id=1,
        candidate_profile=candidate,
        job_profile=job,
        gap_matrix=gap,
    )
    run.close()
    assert pool.status == "ok"
    assert pool.attempts == 2
    assert pool.counts["technical"] == counts["technical"]
    assert len(provider.calls) == 2
    second = provider.calls[1]["messages"][1]["content"]
    assert "- technical: 2" in second
    assert "- behavioural: 0" in second
    assert "technical question" in second


def test_persistent_shortfall_is_logged(tmp_path: Path) -> None:
    counts = _budget()
    short = dict(counts)
    short["role_specific"] = 0
    generator, _, run, _ = _generator(tmp_path, [_questions_for(short)] * 3)
    candidate, job, _gap = _profiles()
    pool = generator.generate(
        pair_id="p1",
        variant="nogap",
        repeat_id=1,
        candidate_profile=candidate,
        job_profile=job,
    )
    run.close()
    assert pool.status == "shortfall"
    assert pool.shortfalls["role_specific"] == counts["role_specific"]
    log = (run.run_dir / "pool_shortfalls.jsonl").read_text(encoding="utf-8")
    assert "role_specific" in log
    assert "nogap" in log


def test_cache_key_includes_variant_and_repeat(tmp_path: Path) -> None:
    counts = _budget()
    generator, provider, run, _ = _generator(
        tmp_path,
        [_questions_for(counts), _questions_for(counts), _questions_for(counts)],
    )
    # Cached repeat does not consume a reply. Repeat 2 and nobudget each need one.
    candidate, job, gap = _profiles()
    kwargs = {
        "pair_id": "p1",
        "candidate_profile": candidate,
        "job_profile": job,
        "gap_matrix": gap,
    }
    first = generator.generate(variant="full", repeat_id=1, **kwargs)
    cached = generator.generate(variant="full", repeat_id=1, **kwargs)
    other_repeat = generator.generate(variant="full", repeat_id=2, **kwargs)
    other_variant = generator.generate(
        pair_id="p1",
        variant="nobudget",
        repeat_id=1,
        candidate_profile=candidate,
        job_profile=job,
        gap_matrix=gap,
    )
    run.close()
    assert first.status == "ok"
    assert cached.usage["cache_hit"] is True
    assert other_repeat.usage["cache_hit"] is False
    assert other_variant.usage["cache_hit"] is False
    assert len(provider.calls) == 3


def test_instructed_variant_asks_for_m_and_uses_raw_documents(tmp_path: Path) -> None:
    total = sum(_budget().values())
    generator, provider, run, _ = _generator(tmp_path, [_instructed(total)])
    pool = generator.generate(
        pair_id="p1",
        variant="instructed",
        repeat_id=1,
        cv_text=RAW_CV,
        jd_text=RAW_JD,
    )
    run.close()
    assert pool.status == "ok"
    assert len(pool.questions) == total
    user = provider.calls[0]["messages"][1]["content"]
    assert RAW_CV in user
    assert RAW_JD in user
    assert f"Write {total} interview questions" in user

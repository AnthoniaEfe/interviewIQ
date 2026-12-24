"""Phase 2.1 profile extraction. Fake provider and extractor only; no network."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

from qgen.extraction.schema import Span
from qgen.llm.cache import LLMCache
from qgen.llm.client import LLMClient, RunContext
from qgen.profiling.build import build_profiles, unique_documents
from qgen.profiling.cv_profile import load_prompt as load_cv_prompt
from qgen.profiling.jd_profile import extract_candidates, merge_jd_requirements
from qgen.profiling.jd_profile import load_prompt as load_jd_prompt
from qgen.profiling.schema import CV_LLM_SCHEMA, JD_LLM_SCHEMA
from tests.conftest import FILLED_BUDGET, FILLED_MODELS, FILLED_PRICING, FakeProvider, write_project


class FakeExtractor:
    name = "hybrid"

    def extract(self, sentences):
        output = []
        for sentence in sentences:
            text = str(sentence["text"])
            spans = []
            for needle, span_type in (("Python", "KNOWLEDGE"), ("communication", "SKILL")):
                start = text.find(needle)
                if start >= 0:
                    spans.append(Span(text=needle, start=start, end=start + len(needle), type=span_type))
            output.append(spans)
        return output


CV_REPLY = {
    "skills": [{"name": "Python", "category": "knowledge", "level": None, "years": 3}],
    "experience": [
        {
            "title": "Engineer",
            "organisation": None,
            "start": None,
            "end": None,
            "years": 3,
            "responsibilities": ["built APIs"],
        }
    ],
    "education": [{"degree": "BSc", "field": "CS", "institution": None}],
    "responsibilities": ["built APIs"],
    "domain": "software",
    "seniority": "mid",
    "soft_skills": ["communication"],
}

JD_TEXT = "We need Python and Kubernetes. communication is required."


def _jd_reply(candidate_id: str) -> dict:
    return {
        "role": "Backend engineer",
        "domain": "software",
        "seniority": "mid",
        "requirements": [
            {
                "candidate_id": candidate_id,
                "text": "Python",
                "type": "KNOWLEDGE",
                "priority": "must",
                "min_years": 2,
                "level": "mid",
            },
            {
                "candidate_id": None,
                "text": "Kubernetes",
                "type": "KNOWLEDGE",
                "priority": "nice",
                "min_years": None,
                "level": None,
            },
            {
                "candidate_id": None,
                "text": "Docker",
                "type": "KNOWLEDGE",
                "priority": "nice",
                "min_years": None,
                "level": None,
            },
        ],
    }


def _write_profile_project(tmp_path: Path) -> Path:
    root = write_project(tmp_path, models=FILLED_MODELS, pricing=FILLED_PRICING, budget=FILLED_BUDGET)
    repo = Path(__file__).resolve().parents[1]
    (root / "prompts").mkdir()
    (root / "prompts" / "profile_cv_v1.md").write_text(
        (repo / "prompts" / "profile_cv_v1.md").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (root / "prompts" / "profile_jd_v1.md").write_text(
        (repo / "prompts" / "profile_jd_v1.md").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (root / "configs" / "profiling.yaml").write_text(
        yaml.safe_dump(
            {
                "prompt_cv": "prompts/profile_cv_v1.md",
                "prompt_jd": "prompts/profile_jd_v1.md",
                "spotcheck_n": 1,
                "spotcheck_seed": 42,
                "splits": ["dev", "test"],
            }
        ),
        encoding="utf-8",
    )
    (root / "configs" / "extraction.yaml").write_text(
        yaml.safe_dump({"chosen_extractor": "hybrid", "allowed_extractors": ["hybrid"]}),
        encoding="utf-8",
    )
    splits = root / "data" / "splits"
    splits.mkdir(parents=True)
    pairs = pd.DataFrame(
        [
            {
                "pair_id": "p1",
                "cv_id": "cv1",
                "jd_id": "jd1",
                "split": "dev",
                "cv_text": "cv",
                "jd_text": "jd",
            }
        ]
    )
    pairs.to_parquet(splits / "pairs.parquet", index=False)
    sidecar = pd.DataFrame(
        [{"pair_id": "p1", "cv_text_llm": "Python engineer with communication skills.", "jd_text_llm": JD_TEXT}]
    )
    sidecar.to_parquet(splits / "pair_llm_texts.parquet", index=False)
    return root


def test_prompt_files_are_hashed() -> None:
    root = Path(__file__).resolve().parents[1]
    _, cv_hash = load_cv_prompt(root)
    _, jd_hash = load_jd_prompt(root)
    assert len(cv_hash) == 64
    assert len(jd_hash) == 64
    assert cv_hash != jd_hash


def test_merge_keeps_verbatim_addition_and_drops_invention() -> None:
    candidates = extract_candidates(FakeExtractor(), "jd1", JD_TEXT)
    assert [row["text"] for row in candidates] == ["Python", "communication"]
    merged, stats = merge_jd_requirements(
        jd_id="jd1",
        jd_text=JD_TEXT,
        candidates=candidates,
        llm_rows=_jd_reply(candidates[0]["id"])["requirements"],
    )
    texts = {row.text: row for row in merged}
    assert texts["Python"].llm_added is False
    assert texts["Kubernetes"].llm_added is True
    assert "Docker" not in texts
    assert texts["communication"].llm_added is False
    assert stats["rejected_nonverbatim"] == 1
    assert stats["llm_added"] == 1


def test_live_profiles_one_call_per_document_and_cache(tmp_path: Path) -> None:
    root = _write_profile_project(tmp_path)
    candidates = extract_candidates(FakeExtractor(), "jd1", JD_TEXT)
    provider = FakeProvider([json.dumps(CV_REPLY), json.dumps(_jd_reply(candidates[0]["id"]))])
    config_root = root
    from qgen.config import load_config

    config = load_config(config_root)
    run = RunContext("20261224-0000-p2-profile-test", "p2", "profile", "treatment", experiments_dir=config.experiments_dir)
    client = LLMClient(run, config=config, providers={"openai": provider, "glm": FakeProvider()}, cache=LLMCache(root / ".cache" / "llm"))
    report = build_profiles(root, live=True, max_tokens=256, extractor=FakeExtractor(), client=client)
    run.close()
    assert report["schema_valid_cv"] == 1
    assert report["schema_valid_jd"] == 1
    assert report["llm_added"] == 1
    assert len(provider.calls) == 2
    assert all(call["response_schema"] in (CV_LLM_SCHEMA, JD_LLM_SCHEMA) for call in provider.calls)
    cv_profile = json.loads((root / "data/processed/profiles/cv/cv1.json").read_text(encoding="utf-8"))
    jd_profile = json.loads((root / "data/processed/profiles/jd/jd1.json").read_text(encoding="utf-8"))
    assert cv_profile["seniority"] == "mid"
    assert any(row["text"] == "Kubernetes" and row["llm_added"] for row in jd_profile["requirements"])
    assert all(row["text"] != "Docker" for row in jd_profile["requirements"])

    provider2 = FakeProvider([])
    run2 = RunContext("20261224-0001-p2-profile-test", "p2", "profile", "treatment", experiments_dir=config.experiments_dir)
    client2 = LLMClient(run2, config=config, providers={"openai": provider2, "glm": FakeProvider()}, cache=LLMCache(root / ".cache" / "llm"))
    report2 = build_profiles(root, live=True, max_tokens=256, extractor=FakeExtractor(), client=client2)
    run2.close()
    assert report2["cache_hits"] == 2
    assert provider2.calls == []


def test_spotcheck_html_embeds_sample_and_cached_profile(tmp_path: Path) -> None:
    from qgen.profiling.spotcheck import write_spotcheck_html

    sample = tmp_path / "sample.jsonl"
    sample.write_text(
        json.dumps({"cv_id": "cv1", "cv_text": "Python engineer.", "profile": None}) + "\n",
        encoding="utf-8",
    )
    cache = tmp_path / "data" / "processed" / "profiles" / "cv"
    cache.mkdir(parents=True)
    (cache / "cv1.json").write_text(json.dumps({**CV_REPLY, "cv_id": "cv1", "doc_hash": "x", "prompt_hash": "y"}), encoding="utf-8")
    output = tmp_path / "spotcheck.html"
    write_spotcheck_html(tmp_path, sample, output)
    html = output.read_text(encoding="utf-8")
    assert "cv1" in html
    assert "Python engineer." in html
    assert "CV profile spot-check" in html
    assert '"profile": {' in html or '"profile":{' in html


def test_unique_documents_deduplicates_ids() -> None:
    pairs = pd.DataFrame(
        [
            {"cv_id": "cv1", "jd_id": "jd1", "split": "dev", "cv_text_llm": "a", "jd_text_llm": "b"},
            {"cv_id": "cv1", "jd_id": "jd2", "split": "test", "cv_text_llm": "a", "jd_text_llm": "c"},
            {"cv_id": "cv2", "jd_id": "jd2", "split": "gold", "cv_text_llm": "d", "jd_text_llm": "c"},
        ]
    )
    cvs, jds = unique_documents(pairs, ["dev", "test"])
    assert list(cvs["cv_id"]) == ["cv1"]
    assert list(jds["jd_id"]) == ["jd1", "jd2"]

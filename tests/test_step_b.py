"""Djinni Step B and the pair_id llm-text sidecar. No LLM calls."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from qgen.data.pair_llm import load_pairs_with_llm_texts
from qgen.data.step_b import apply_cv_step_b, apply_jd_step_b, jd_llm_text, truncate_tokens

ROOT = Path(__file__).resolve().parents[1]
FROZEN_PAIR_HASH = "a3ab68bcad2f3d0eb1cf1bf26a2dff07ecf921345dbd0c05bc423fafce5f6311"

CONFIG = {
    "seed": 42,
    "cv_max_tokens": 8,
    "jd_max_tokens": 40,
    "cv_near_dup_threshold": 0.85,
    "jd_near_dup_threshold": 0.92,
    "jd_boilerplate_sections": ["benefits", "company_blurb"],
    "jd_repost_rule": "company_and_title",
    "spacy_model": "en_core_web_sm",
    "shingle_size": 3,
}


def test_truncate_tokens_caps_length() -> None:
    text = "one two three four five six seven eight nine ten"
    clipped, count, truncated = truncate_tokens(text, 4)
    assert truncated is True
    assert count == 4
    assert len(clipped.split()) <= 4


def test_jd_llm_text_excludes_boilerplate() -> None:
    text = (
        "Backend engineer\n"
        "We need a Python developer.\n"
        "Requirements\n"
        "Python and Django\n"
        "Benefits\n"
        "Free lunch and a gym membership\n"
    )
    llm, sections = jd_llm_text(text, ["benefits", "company_blurb"])
    assert "Python and Django" in llm
    assert "Free lunch" not in llm
    assert "Free lunch" in sections["benefits"]
    assert llm.startswith("Backend engineer")


def test_cv_step_b_keeps_frozen_near_duplicate() -> None:
    shared = "python django backend developer building services with postgresql and redis every day"
    cvs = pd.DataFrame(
        [
            {"id": "cv_a", "cv_text": shared, "primary_keyword": "Python", "experience_years": 4},
            {"id": "cv_b", "cv_text": shared, "primary_keyword": "Python", "experience_years": 4},
            {"id": "cv_c", "cv_text": "kotlin android mobile applications", "primary_keyword": "Android", "experience_years": 1},
        ]
    )
    config = dict(CONFIG, cv_max_tokens=1024)
    frame, report = apply_cv_step_b(cvs, config, protected={"cv_b"}, use_spacy=False)
    assert "cv_text_llm" in frame.columns
    assert "cv_b" in set(frame["id"].astype(str))
    assert report["frozen_near_duplicate_exceptions"] == ["cv_b"]


def test_jd_step_b_keeps_frozen_repost() -> None:
    jds = pd.DataFrame(
        [
            {"id": "jd_a", "source_id": "1", "jd_text": "Backend engineer\nRequirements\nPython Django services"},
            {"id": "jd_b", "source_id": "2", "jd_text": "Backend engineer\nRequirements\nPython"},
        ]
    )
    frame, report = apply_jd_step_b(
        jds,
        CONFIG,
        protected={"jd_b"},
        companies={"1": "Acme", "2": "Acme"},
        titles={"1": "Backend engineer", "2": "Backend engineer"},
        use_spacy=False,
    )
    assert set(frame["id"].astype(str)) == {"jd_a", "jd_b"}
    assert report["frozen_repost_exceptions"] == ["jd_b"]
    assert "jd_text_llm" in frame.columns


def test_sidecar_matches_frozen_pairs() -> None:
    sidecar = ROOT / "data" / "splits" / "pair_llm_texts.parquet"
    if not sidecar.is_file():
        return
    manifest = json.loads((ROOT / "data" / "splits" / "pair_llm_texts.manifest.json").read_text(encoding="utf-8"))
    joined = load_pairs_with_llm_texts(ROOT)
    assert len(joined) == 300
    assert joined["pair_id"].astype(str).nunique() == 300
    assert manifest["pair_ids_sha256"] == FROZEN_PAIR_HASH
    assert joined["cv_text_llm"].astype(str).str.strip().ne("").all()
    assert joined["jd_text_llm"].astype(str).str.strip().ne("").all()
    frozen = pd.read_parquet(ROOT / "data" / "splits" / "pairs.parquet")
    assert "cv_text_llm" not in frozen.columns
    assert list(joined["pair_id"].astype(str)) == list(frozen["pair_id"].astype(str))


def test_both_baseline_arms_see_the_same_sidecar_texts(tmp_path: Path) -> None:
    sidecar = ROOT / "data" / "splits" / "pair_llm_texts.parquet"
    if not sidecar.is_file():
        return
    from tests.test_baseline_pipeline import _generator, _questions

    joined = load_pairs_with_llm_texts(ROOT)
    pair = joined.iloc[0].to_dict()
    generator, provider, _ = _generator(tmp_path, [_questions(), _questions()])
    naive = generator.generate(pair, "baseline_naive", 0)
    instructed = generator.generate(pair, "baseline_instructed", 0)
    assert naive.status == "ok"
    assert instructed.status == "ok"
    naive_user = provider.calls[0]["messages"][1]["content"]
    instructed_user = provider.calls[1]["messages"][1]["content"]
    cv = str(pair["cv_text_llm"])
    jd = str(pair["jd_text_llm"])
    assert cv in naive_user and cv in instructed_user
    assert jd in naive_user and jd in instructed_user
    assert naive.pair_id == instructed.pair_id == str(pair["pair_id"])

"""Synthetic tests for Phase 0 preprocessing utilities. No real CV/JD text."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from qgen.data.prep.dedupe import dedupe_records, exact_dedupe, near_duplicate_clusters
from qgen.data.prep.lang import detect_language
from qgen.data.prep.manifest import write_manifest
from qgen.data.prep.pii import scan_for_pii, scrub_pii
from qgen.data.prep.text import lexical_form, light_clean, normalise_unicode, strip_html_markdown
from qgen.data.prep.tokens import count_tokens


def test_normalise_unicode_nfkc_and_mojibake() -> None:
    assert "ﬁ" not in normalise_unicode("ﬁle")
    repaired = normalise_unicode("cafÃ©")
    assert "Ã" not in repaired
    assert "caf" in repaired


def test_light_clean_preserves_case_and_strips_markup() -> None:
    raw = "<p>Hello  <b>World</b></p>\n\n\n[Docs](https://example.com)"
    cleaned = light_clean(raw)
    assert "Hello" in cleaned
    assert "World" in cleaned
    assert "<" not in cleaned
    assert "https://" not in cleaned
    assert strip_html_markdown("**Lead** engineer").strip() == "Lead engineer"


def test_lexical_form_aliases_and_punctuation() -> None:
    aliases = {"js": "javascript", "k8s": "kubernetes"}
    form = lexical_form("JS, K8s, and C++!", aliases=aliases)
    assert "javascript" in form
    assert "kubernetes" in form
    assert "cplusplus" in form
    assert "," not in form


def test_detect_language_english_and_mixed_are_deterministic() -> None:
    english = "The developer has experience with Python and SQL."
    mixed = "Python developer. Досвід роботи з базами даних."
    first = detect_language(english, seed=42)
    second = detect_language(english, seed=42)
    assert first == second
    assert first[0] == "en"
    assert 0.0 <= first[1] <= 1.0
    mixed_lang, mixed_conf = detect_language(mixed, seed=42)
    assert mixed_lang in {"en", "uk", "ru"}
    assert 0.0 <= mixed_conf <= 1.0
    assert detect_language(mixed, seed=42) == (mixed_lang, mixed_conf)


def test_scrub_pii_emails_phones_urls_handles_and_names() -> None:
    text = (
        "Name: Ada Lovelace. Email ada.lovelace@example.com or +380 (67) 123-45-67. "
        "US phone 415-555-2671. Site https://example.com/cv handle @ada_lovelace "
        "skype: ada.lovelace"
    )
    scrubbed, counts = scrub_pii(text, use_spacy=False)
    assert "ada.lovelace@example.com" not in scrubbed
    assert "123-45-67" not in scrubbed
    assert "415-555-2671" not in scrubbed
    assert "https://example.com/cv" not in scrubbed
    assert "@ada_lovelace" not in scrubbed
    assert "Ada Lovelace" not in scrubbed
    assert counts["EMAIL"] >= 1
    assert counts["PHONE"] >= 2
    assert counts["URL"] >= 1
    assert counts["HANDLE"] >= 1
    assert counts["NAME"] >= 1
    again, _ = scrub_pii(text, use_spacy=False)
    assert again == scrubbed


def test_spacy_person_names_are_redacted_when_model_is_installed() -> None:
    spacy = pytest.importorskip("spacy")
    try:
        spacy.load("en_core_web_sm")
    except OSError:
        pytest.skip("en_core_web_sm is not installed")
    scrubbed, counts = scrub_pii("Ada Lovelace wrote the notes.", use_spacy=True)
    assert "Ada Lovelace" not in scrubbed
    assert counts["NAME"] >= 1
    assert "[NAME]" in scrubbed


def test_scan_for_pii_reports_matches_without_rewriting() -> None:
    text = "Write to recruiter@example.org"
    report = scan_for_pii(text, use_spacy=False)
    assert report["counts"]["EMAIL"] == 1
    assert "recruiter@example.org" in report["findings"]["EMAIL"]
    assert report["total"] >= 1


def test_messenger_regex_ignores_technology_compounds() -> None:
    text = "Built Signal-R hubs and signal-slot handlers. Skype\n\n- English"
    report = scan_for_pii(text, use_spacy=False)
    assert report["counts"]["MESSENGER"] == 0
    contact = scan_for_pii("skype: ada.lovelace\ntelegram - ada_lovelace", use_spacy=False)
    assert contact["counts"]["MESSENGER"] >= 2


def test_masked_phone_with_single_digit_group_is_redacted() -> None:
    scrubbed, counts = scrub_pii("Call +61 4XX XXX XXX today.", use_spacy=False)
    assert "+61 4XX XXX XXX" not in scrubbed
    assert "[PHONE]" in scrubbed
    assert counts["PHONE"] >= 1


def test_phone_scan_ignores_year_ranges() -> None:
    scrubbed, counts = scrub_pii("Worked 2018-2022 with Python 3.11.2", use_spacy=False)
    assert counts["PHONE"] == 0
    assert "2018-2022" in scrubbed


def test_exact_and_near_duplicate_clusters() -> None:
    records = [
        {"id": "a", "text": "Python backend engineer with Django and PostgreSQL experience."},
        {"id": "b", "text": "Python backend engineer with Django and PostgreSQL experience."},
        {"id": "c", "text": "Python backend engineer with Django and PostgreSQL experience!"},
        {"id": "d", "text": "Graphic designer focused on brand illustration and typography."},
    ]
    kept, clusters = exact_dedupe(records)
    assert len(kept) == 3
    assert clusters and clusters[0]["size"] == 2
    near = near_duplicate_clusters(kept, threshold=0.8, method="tfidf")
    member_sets = [set(cluster["member_ids"]) for cluster in near]
    assert any({"a", "c"} <= members or {"b", "c"} <= members for members in member_sets)
    result = dedupe_records(records, threshold=0.8)
    kept_ids = {row["id"] for row in result["kept"]}
    assert "d" in kept_ids
    assert len(kept_ids) < 4
    # Representative choice is deterministic.
    assert dedupe_records(records, threshold=0.8)["kept"] == result["kept"]


def test_minhash_near_duplicates() -> None:
    records = [
        {"id": "a", "text": "senior python developer django rest api postgres"},
        {"id": "b", "text": "senior python developer django rest api postgres cloud"},
        {"id": "c", "text": "pastry chef sourdough bakery menu design"},
    ]
    clusters = near_duplicate_clusters(
        records, threshold=0.5, method="minhash", shingle_size=2, seed=42
    )
    assert any(set(cluster["member_ids"]) >= {"a", "b"} for cluster in clusters)


def test_count_tokens_openai_and_approx_models() -> None:
    text = "Interview question about Python testing."
    openai_count = count_tokens(text, model="gpt-6-luna")
    glm_count = count_tokens(text, model="glm-5.3-flash")
    assert openai_count > 0
    assert glm_count > 0
    assert count_tokens(text, model="gpt-6-luna") == openai_count


def test_manifest_records_hashes_and_step_counts(tmp_path: Path) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "models.yaml").write_text("generation: {}\n", encoding="utf-8")
    source = tmp_path / "in.txt"
    output = tmp_path / "out.txt"
    source.write_text("hello", encoding="utf-8")
    output.write_text("HELLO", encoding="utf-8")
    manifest_path = tmp_path / "manifest.json"
    manifest = write_manifest(
        manifest_path,
        project_root=tmp_path,
        input_files=[source],
        output_files=[output],
        config={"seed": 42},
        step_counts=[{"step": "load", "rows": 1}, {"step": "clean", "rows": 1}],
    )
    loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert loaded["inputs"][0]["sha256"] == manifest["inputs"][0]["sha256"]
    assert loaded["outputs"][0]["sha256"]
    assert loaded["config_hash"]
    assert loaded["steps"][1]["rows"] == 1

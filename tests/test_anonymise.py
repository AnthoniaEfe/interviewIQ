"""Synthetic anonymisation tests. No real CV/JD text."""

from __future__ import annotations

from qgen.data.anonymise import anonymise_text


def test_email_url_handle_and_phone_are_redacted() -> None:
    text = (
        "Contact jane.doe@example.com or +380 67 123 4567. "
        "Site https://example.com/cv and ping @janedoe on skype: jane.doe"
    )
    cleaned = anonymise_text(text)
    assert "[EMAIL]" in cleaned
    assert "[PHONE]" in cleaned
    assert "[URL]" in cleaned
    assert "[HANDLE]" in cleaned
    assert "jane.doe@example.com" not in cleaned
    assert "example.com/cv" not in cleaned
    assert "@janedoe" not in cleaned
    assert "67 123 4567" not in cleaned


def test_years_and_versions_are_not_treated_as_phones() -> None:
    text = "Worked 2018-2022 with Python 3.11.2 and scored 95%."
    assert anonymise_text(text) == text


def test_labelled_and_honorific_names_are_redacted() -> None:
    text = "Name: Ada Lovelace. Dr. Grace Hopper reviewed the notes."
    cleaned = anonymise_text(text)
    assert "Ada Lovelace" not in cleaned
    assert "Grace Hopper" not in cleaned
    assert cleaned.count("[NAME]") >= 2


def test_header_person_name_is_redacted_but_product_names_are_kept() -> None:
    text = "Alan Turing\nSenior Developer used Spring Boot and Adobe Photoshop."
    cleaned = anonymise_text(text)
    assert cleaned.startswith("[NAME]")
    assert "Alan Turing" not in cleaned
    assert "Senior Developer" in cleaned
    assert "Spring Boot" in cleaned
    assert "Adobe Photoshop" in cleaned


def test_company_literal_is_redacted() -> None:
    text = "Join Acme Robotics as a Python engineer at Acme Robotics."
    cleaned = anonymise_text(text, extra_literals=["Acme Robotics"])
    assert "Acme Robotics" not in cleaned
    assert cleaned.count("[COMPANY]") == 2


def test_anonymise_is_deterministic() -> None:
    text = "Email a.person@example.org"
    assert anonymise_text(text) == anonymise_text(text)

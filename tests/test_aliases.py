"""Alias application tests: idempotence and ordinary-word safety."""

from __future__ import annotations

from qgen.data.prep.aliases import apply_aliases, cluster_key, cluster_variants
from qgen.data.prep.text import lexical_form

APPROVED = {
    "js": "javascript",
    "k8s": "kubernetes",
    "postgres": "postgresql",
    "golang": "golang",
}


def test_alias_application_is_idempotent() -> None:
    text = "js k8s postgres developer"
    once = apply_aliases(text, APPROVED)
    twice = apply_aliases(once, APPROVED)
    assert once == twice
    assert "javascript" in once
    assert "kubernetes" in once
    assert "postgresql" in once


def test_go_verb_is_not_rewritten_to_golang() -> None:
    text = "We go to production every week and use Go on the backend."
    aliases = {"go": "golang", "golang": "golang"}
    applied = apply_aliases(text, aliases)
    assert "We go to production" in applied
    assert "use Go on the backend" in applied
    lexical = lexical_form(text, aliases=aliases)
    assert "go to production" in lexical
    assert "golang" not in lexical.split()


def test_unrelated_words_are_not_corrupted() -> None:
    aliases = {"js": "javascript", "ts": "typescript"}
    text = "jobs and tsunamis stay unchanged"
    assert apply_aliases(text, aliases) == text


def test_cluster_key_folds_case_and_punctuation() -> None:
    assert cluster_key("Node.js") == cluster_key("nodejs")
    assert cluster_key("CI/CD") == cluster_key("ci-cd")
    clusters = cluster_variants({"JavaScript": 4, "javascript": 2, "JS": 3, "Python": 5})
    sizes = sorted(len(members) for members in clusters.values())
    assert 3 in sizes

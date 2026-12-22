"""Skill alias candidates, approval, and lexical application.

Serves: RO1, RO4-i | Phase 0 preprocessing.

An *alias* is a surface variant of a skill name, such as ``js`` for
``javascript``. Aliases are applied only to the lexical matching form and to
later evaluation matching. Text sent to an LLM keeps the original wording.
Candidate rows stay in a review CSV until the user marks them approved.
"""

from __future__ import annotations

import csv
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from qgen.config import find_project_root, load_yaml
from qgen.data.loaders import load_skillspan_json

CANDIDATE_COLUMNS = ("canonical", "variant", "count", "source", "approved")
SKILLSPAN_TOP_N = 250
DJINNI_TOP_N = 300
MIN_DJINNI_COUNT = 8
SIMILARITY_THRESHOLD = 0.92

# Abbreviation groups are candidates only. They enter the YAML after approval.
# Bare "go" is intentionally absent: it is also an English verb.
ABBREVIATION_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("javascript", ("js", "java script", "java-script")),
    ("typescript", ("ts",)),
    ("kubernetes", ("k8s", "k8")),
    ("postgresql", ("postgres", "postgre", "psql")),
    ("golang", ("go lang", "go-lang", "golang")),
    ("csharp", ("c#", "c sharp", "csharp")),
    ("cplusplus", ("c++", "cpp", "c plus plus")),
    ("nodejs", ("node.js", "node js", "nodejs")),
    ("react", ("reactjs", "react.js", "react js")),
    ("cicd", ("ci/cd", "ci-cd", "ci cd", "cicd")),
    ("amazon web services", ("aws", "amazon-web-services", "amazon web services")),
    ("dotnet", (".net", "dot net", "dotnet")),
    ("asp.net", ("asp net", "asp.net")),
)

# Never rewrite these short tokens; they collide with ordinary English.
BLOCKED_VARIANTS = frozenset({"go", "c", "r", "it", "as", "or", "to", "in", "on", "be"})

STOP_CAPITALISED = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "you",
        "our",
        "this",
        "that",
        "from",
        "will",
        "your",
        "are",
        "have",
        "has",
        "was",
        "were",
        "not",
        "but",
        "all",
        "any",
        "can",
        "job",
        "work",
        "team",
        "role",
        "company",
        "experience",
        "requirements",
        "responsibilities",
        "english",
        "ukraine",
        "kyiv",
        "remote",
        "office",
        "looking",
        "required",
        "plus",
        "offer",
        "about",
        "what",
        "who",
        "why",
        "how",
        "we",
        "us",
    }
)

_TECH_TOKEN_RE = re.compile(
    r"(?:\.NET|C\+\+|C#|[A-Za-z][A-Za-z0-9]*(?:[.+#/\-][A-Za-z0-9]+)*\+*)",
    re.IGNORECASE,
)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9+#]+")


def skill_aliases_path(project_root: Path | None = None) -> Path:
    root = Path(project_root) if project_root is not None else find_project_root()
    return root / "configs" / "skill_aliases.yaml"


def candidate_csv_path(project_root: Path | None = None) -> Path:
    root = Path(project_root) if project_root is not None else find_project_root()
    return root / "data" / "interim" / "alias_candidates.csv"


def cluster_key(text: str) -> str:
    """Case-, punctuation-, and spacing-insensitive key used for clustering."""
    value = str(text).strip().lower().replace("’", "'")
    if value in {"c++", "cpp"}:
        return "cplusplus"
    if value in {"c#", "csharp", "c sharp"}:
        return "csharp"
    if value in {".net", "dotnet", "dot net"}:
        return "dotnet"
    return _NON_ALNUM_RE.sub("", value)


def load_approved_aliases(project_root: Path | None = None) -> dict[str, str]:
    """Load only approved alias rows from ``configs/skill_aliases.yaml``."""
    path = skill_aliases_path(project_root)
    if not path.is_file():
        return {}
    raw = load_yaml(path)
    mapping = raw.get("aliases") or {}
    if not isinstance(mapping, dict):
        return {}
    approved: dict[str, str] = {}
    for variant, canonical in mapping.items():
        source = str(variant).strip().lower()
        target = str(canonical).strip().lower()
        if not source or not target or source in BLOCKED_VARIANTS:
            continue
        if source == target:
            continue
        approved[source] = target
    return approved


def apply_aliases(text: str | None, aliases: Mapping[str, str] | None = None) -> str:
    """Replace approved variants with canonical forms on word boundaries."""
    value = "" if text is None else str(text)
    mapping = dict(aliases) if aliases is not None else load_approved_aliases()
    if not mapping or not value:
        return value
    # Longer keys first so "node.js" wins over "node".
    for source, target in sorted(mapping.items(), key=lambda item: len(item[0]), reverse=True):
        if source in BLOCKED_VARIANTS or not source:
            continue
        pattern = re.compile(rf"(?<!\w){re.escape(source)}(?!\w)", re.IGNORECASE)
        value = pattern.sub(target, value)
    return value


def apply_aliases_for_matching(text: str | None, aliases: Mapping[str, str] | None = None) -> str:
    """Alias form reserved for lexical matching and later evaluation, not LLM prompts."""
    return apply_aliases(text, aliases)


def _skillspan_spans(project_root: Path | None = None) -> Counter[str]:
    counts: Counter[str] = Counter()
    for row in load_skillspan_json("train", project_root):
        tokens = list(row.get("tokens") or [])
        for tag_key in ("tags_skill", "tags_knowledge"):
            tags = list(row.get(tag_key) or [])
            current: list[str] = []
            for token, tag in zip(tokens, tags, strict=False):
                label = str(tag)
                if label == "B" or label.startswith("B-"):
                    if current:
                        span = " ".join(current).strip()
                        if span and not span.startswith("<"):
                            counts[span] += 1
                    current = [str(token)]
                elif (label == "I" or label.startswith("I-")) and current:
                    current.append(str(token))
                else:
                    if current:
                        span = " ".join(current).strip()
                        if span and not span.startswith("<"):
                            counts[span] += 1
                        current = []
            if current:
                span = " ".join(current).strip()
                if span and not span.startswith("<"):
                    counts[span] += 1
    return counts


def _is_technical_token(token: str, skill_vocab: set[str]) -> bool:
    value = token.strip()
    if len(value) < 2:
        return False
    lower = value.lower()
    if lower in STOP_CAPITALISED:
        return False
    if lower in skill_vocab:
        return True
    if any(char in value for char in "+#./") or any(char.isdigit() for char in value):
        return True
    if value.isupper() and 2 <= len(value) <= 6:
        return True
    if any(char.isupper() for char in value[1:]):
        return True
    return value[0].isupper() and lower not in STOP_CAPITALISED


def _djinni_technical_counts(
    texts: Iterable[str],
    skill_vocab: set[str],
) -> Counter[str]:
    counts: Counter[str] = Counter()
    for text in texts:
        for match in _TECH_TOKEN_RE.finditer(str(text)):
            token = match.group(0).strip("()[]{};:\"'")
            if _is_technical_token(token, skill_vocab):
                counts[token] += 1
    return counts


def _choose_canonical(members: list[tuple[str, int]]) -> str:
    # Prefer an expanded abbreviation target when the group is known.
    member_keys = {surface.lower() for surface, _ in members} | {cluster_key(surface) for surface, _ in members}
    for canonical, variants in ABBREVIATION_GROUPS:
        keys = {canonical, *variants, cluster_key(canonical)}
        if member_keys & keys:
            return canonical
    ranked = sorted(members, key=lambda item: (-item[1], -len(item[0]), item[0].lower()))
    return ranked[0][0].lower()


def _looks_technical(token: str) -> bool:
    value = token.strip()
    if any(char in value for char in "+#./") or any(char.isdigit() for char in value):
        return True
    if value.isupper() and 2 <= len(value) <= 6:
        return True
    return any(char.isupper() for char in value[1:])


def _inflected_english(left: str, right: str) -> bool:
    """True when two tokens differ only by a common English ending."""
    a = cluster_key(left)
    b = cluster_key(right)
    shorter, longer = (a, b) if len(a) <= len(b) else (b, a)
    if not shorter or not longer.startswith(shorter):
        return False
    suffix = longer[len(shorter) :]
    return suffix in {"s", "es", "ed", "ing", "d"}


def _similar(left: str, right: str) -> bool:
    a = cluster_key(left)
    b = cluster_key(right)
    if not a or not b:
        return False
    if a == b:
        return True
    if _inflected_english(left, right):
        return False
    if not (_looks_technical(left) or _looks_technical(right)):
        return False
    if min(len(a), len(b)) < 5:
        return False
    if min(len(a), len(b)) / max(len(a), len(b)) < 0.75:
        return False
    return SequenceMatcher(None, a, b).ratio() >= SIMILARITY_THRESHOLD


def cluster_variants(surface_counts: Mapping[str, int]) -> dict[str, list[str]]:
    """Cluster surface forms by normalisation, abbreviations, then string similarity."""
    surfaces = [surface for surface, count in surface_counts.items() if surface and count > 0]
    parent = {surface: surface for surface in surfaces}

    def find(item: str) -> str:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(left: str, right: str) -> None:
        root_l, root_r = find(left), find(right)
        if root_l != root_r:
            parent[root_r] = root_l

    by_key: dict[str, list[str]] = defaultdict(list)
    for surface in surfaces:
        by_key[cluster_key(surface)].append(surface)
    for group in by_key.values():
        for other in group[1:]:
            union(group[0], other)

    lower_index = {surface.lower(): surface for surface in surfaces}
    key_index = {cluster_key(surface): surface for surface in surfaces}
    for canonical, variants in ABBREVIATION_GROUPS:
        present = []
        for item in (canonical, *variants):
            if item.lower() in lower_index:
                present.append(lower_index[item.lower()])
            elif cluster_key(item) in key_index:
                present.append(key_index[cluster_key(item)])
        for other in present[1:]:
            union(present[0], other)

    # Similarity only among remaining distinct keys; O(n^2) on a few hundred strings.
    unique_roots = []
    seen_roots = set()
    for surface in surfaces:
        root = find(surface)
        if root not in seen_roots:
            seen_roots.add(root)
            unique_roots.append(surface)
    for i, left in enumerate(unique_roots):
        for right in unique_roots[i + 1 :]:
            if find(left) == find(right):
                continue
            if _similar(left, right):
                union(left, right)

    clusters: dict[str, list[str]] = defaultdict(list)
    for surface in surfaces:
        clusters[find(surface)].append(surface)
    return dict(clusters)


def build_candidate_rows(project_root: Path | None = None) -> list[dict[str, Any]]:
    """Mine alias candidates from SkillSpan train and processed Djinni text."""
    root = Path(project_root) if project_root is not None else find_project_root()
    skill_counts = _skillspan_spans(root)
    top_skill = skill_counts.most_common(SKILLSPAN_TOP_N)
    skill_vocab = {span.lower() for span, _ in top_skill}
    skill_vocab.update(cluster_key(span) for span, _ in top_skill)

    cv_path = root / "data" / "processed" / "djinni_cvs.parquet"
    jd_path = root / "data" / "processed" / "djinni_jds.parquet"
    if not cv_path.is_file() or not jd_path.is_file():
        raise FileNotFoundError("Processed Djinni tables are required to mine alias candidates.")
    cvs = pd.read_parquet(cv_path, columns=["cv_text"])
    jds = pd.read_parquet(jd_path, columns=["jd_text"])
    cv_counts = _djinni_technical_counts(cvs["cv_text"].fillna("").astype(str), skill_vocab)
    jd_counts = _djinni_technical_counts(jds["jd_text"].fillna("").astype(str), skill_vocab)
    alias_vocab = {item.lower() for canonical, variants in ABBREVIATION_GROUPS for item in (canonical, *variants)}

    def _keep_djinni(counts: Counter[str]) -> Counter[str]:
        kept = {
            token: count
            for token, count in counts.most_common(DJINNI_TOP_N)
            if count >= MIN_DJINNI_COUNT
        }
        for token, count in counts.items():
            if token.lower() in alias_vocab or cluster_key(token) in {cluster_key(item) for item in alias_vocab}:
                kept[token] = count
        return Counter(kept)

    source_counts: dict[str, Counter[str]] = {
        "skillspan_train": Counter(dict(top_skill)),
        "djinni_cv": _keep_djinni(cv_counts),
        "djinni_jd": _keep_djinni(jd_counts),
    }

    combined: Counter[str] = Counter()
    surface_sources: dict[str, set[str]] = defaultdict(set)
    original_surface: dict[str, str] = {}
    for source, counts in source_counts.items():
        for surface, count in counts.items():
            if any(char in surface for char in "()[]<>"):
                continue
            key = surface.lower()
            combined[key] += int(count)
            surface_sources[key].add(source)
            original_surface.setdefault(key, surface)

    # Ensure abbreviation counterparts appear even if one side is rare.
    for canonical, variants in ABBREVIATION_GROUPS:
        for item in (canonical, *variants):
            combined.setdefault(item.lower(), 0)
            original_surface.setdefault(item.lower(), item)

    clusters = cluster_variants(combined)
    rows: list[dict[str, Any]] = []
    for members in clusters.values():
        member_counts = [(surface, int(combined[surface])) for surface in members]
        if len(members) < 2 and all(count == 0 for _, count in member_counts):
            continue
        # Keep singleton frequent skills only when they are not part of a variant cluster.
        if len(members) < 2:
            continue
        canonical = _choose_canonical(member_counts)
        for surface, count in sorted(member_counts, key=lambda item: (-item[1], item[0])):
            sources = sorted(surface_sources.get(surface, set())) or ["abbreviation_lexicon"]
            for source in sources:
                source_count = int(source_counts.get(source, Counter()).get(original_surface.get(surface, surface), 0))
                if source in source_counts:
                    # Counts in source_counts use original casing; fall back to combined.
                    matched = [
                        value
                        for token, value in source_counts[source].items()
                        if token.lower() == surface
                    ]
                    source_count = int(sum(matched)) if matched else count
                rows.append(
                    {
                        "canonical": canonical,
                        "variant": surface,
                        "count": source_count if source != "abbreviation_lexicon" else count,
                        "source": source,
                        "approved": "",
                    }
                )
    rows.sort(key=lambda row: (row["canonical"], -int(row["count"]), row["variant"], row["source"]))
    return rows


def write_candidate_csv(rows: list[dict[str, Any]], project_root: Path | None = None) -> Path:
    path = candidate_csv_path(project_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(CANDIDATE_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in CANDIDATE_COLUMNS})
    return path


def write_empty_approved_yaml(project_root: Path | None = None) -> Path:
    """Write the approved alias file. Unapproved candidates are not copied here."""
    path = skill_aliases_path(project_root)
    if path.is_file():
        existing = load_yaml(path)
        if existing.get("aliases"):
            return path
    payload = {
        "source_candidates": "data/interim/alias_candidates.csv",
        "note": "Only rows marked approved in the candidate CSV belong in aliases.",
        "aliases": {},
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def promote_approved_candidates(project_root: Path | None = None) -> dict[str, str]:
    """Copy CSV rows with approved=yes into configs/skill_aliases.yaml."""
    root = Path(project_root) if project_root is not None else find_project_root()
    csv_path = candidate_csv_path(root)
    aliases: dict[str, str] = {}
    if csv_path.is_file():
        with csv_path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                flag = str(row.get("approved") or "").strip().lower()
                if flag not in {"y", "yes", "true", "1", "approved"}:
                    continue
                variant = str(row.get("variant") or "").strip().lower()
                canonical = str(row.get("canonical") or "").strip().lower()
                if not variant or not canonical or variant in BLOCKED_VARIANTS or variant == canonical:
                    continue
                aliases[variant] = canonical
    path = skill_aliases_path(root)
    payload = {
        "source_candidates": "data/interim/alias_candidates.csv",
        "note": "Only rows marked approved in the candidate CSV belong in aliases.",
        "aliases": dict(sorted(aliases.items())),
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return aliases


def build_alias_candidates(project_root: Path | None = None) -> dict[str, Any]:
    rows = build_candidate_rows(project_root)
    csv_path = write_candidate_csv(rows, project_root)
    yaml_path = write_empty_approved_yaml(project_root)
    clusters = {(row["canonical"], row["variant"]) for row in rows}
    return {
        "n_rows": len(rows),
        "n_variant_pairs": len(clusters),
        "csv": str(csv_path),
        "yaml": str(yaml_path),
        "approved_aliases": 0,
    }

"""Approved Djinni Step B preprocessing.

Serves: RO1, RO3 | Phase 0 preprocessing.

Step B turns the Phase 0.3 cleaned CV and JD text into the text sent to an
LLM. *Boilerplate* is repeated non-job material, such as benefits or a company
blurb. *Near-duplicates* are documents that are almost the same. Frozen pair
members are never dropped, so the frozen CV-JD pairs stay intact.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from qgen.config import ConfigError, find_project_root, is_unset, load_yaml
from qgen.data.djinni_jd import _classify_heading
from qgen.data.loaders import load_djinni_jds
from qgen.data.prep.pii import scrub_pii
from qgen.data.prep.text import clean_whitespace, light_clean
from qgen.llm.tokens import encoding_for_model

TOKEN_MODEL = "gpt-6-luna"
SECTIONS = ("responsibilities", "requirements", "nice_to_have", "benefits", "company_blurb", "other")
_MINHASH_CONST = np.uint64(0x9E3779B97F4A7C15)


def _root(project_root: Path | None) -> Path:
    return Path(project_root) if project_root is not None else find_project_root()


def step_b_config(project_root: Path | None = None) -> dict[str, Any]:
    prep = load_yaml(_root(project_root) / "configs" / "prep.yaml")
    step = dict(prep.get("step_b") or {})
    truncation = dict(prep.get("truncation") or {})
    if step.get("approved") is not True:
        raise ConfigError("Djinni Step B is not approved in configs/prep.yaml.")
    for key in ("cv_max_tokens", "jd_max_tokens"):
        if is_unset(truncation.get(key)):
            raise ConfigError(f"prep.truncation.{key} is TBD.")
    return {
        "seed": int(prep.get("seed", 42)),
        "cv_max_tokens": int(truncation["cv_max_tokens"]),
        "jd_max_tokens": int(truncation["jd_max_tokens"]),
        "cv_near_dup_threshold": float(step.get("cv_near_dup_threshold", 0.85)),
        "jd_near_dup_threshold": float(step.get("jd_near_dup_threshold", 0.92)),
        "jd_boilerplate_sections": list(step.get("jd_boilerplate_sections") or ["benefits", "company_blurb"]),
        "jd_repost_rule": str(step.get("jd_repost_rule") or "company_and_title"),
        "preserve_frozen_pairs": bool(step.get("preserve_frozen_pairs", True)),
        "spacy_model": str((prep.get("pii") or {}).get("spacy_model") or "en_core_web_sm"),
        "shingle_size": int((prep.get("near_dup") or {}).get("shingle_size", 3)),
    }


def step_b_approved(project_root: Path | None = None) -> bool:
    path = _root(project_root) / "configs" / "prep.yaml"
    if not path.is_file():
        return False
    prep = load_yaml(path)
    return (prep.get("step_b") or {}).get("approved") is True


def truncate_tokens(text: str, limit: int) -> tuple[str, int, bool]:
    """Keep at most ``limit`` tokens. Return text, token count, and whether it was cut."""
    encoding, _ = encoding_for_model(TOKEN_MODEL)
    if encoding is None:
        pieces = re.findall(r"\S+\s*", text)
        if len(pieces) <= limit:
            return text, len(pieces), False
        return "".join(pieces[:limit]).rstrip(), limit, True
    ids = encoding.encode(text)
    if len(ids) <= limit:
        return text, len(ids), False
    return encoding.decode(ids[:limit]).rstrip(), limit, True


def _scrub(text: str, *, spacy_model: str, use_spacy: bool) -> str:
    cleaned, _ = scrub_pii(text, spacy_model=spacy_model, use_spacy=use_spacy)
    return cleaned


def cv_seniority(years: Any) -> str:
    if years is None or pd.isna(years):
        return "unknown"
    value = float(years)
    if value < 2:
        return "junior"
    if value < 5:
        return "middle"
    return "senior"


def keyword_consistency(text: str, keyword: str | None) -> bool:
    """True when the declared primary keyword appears in the CV text."""
    if keyword is None or not str(keyword).strip():
        return False
    needle = _lexical(str(keyword))
    hay = _lexical(text)
    return bool(needle) and needle in hay


def split_jd_sections(text: str) -> dict[str, str]:
    """Split a JD into heading sections after markup is removed."""
    stripped = clean_whitespace(text)
    buckets: dict[str, list[str]] = {name: [] for name in SECTIONS}
    current = "other"
    for line in stripped.splitlines():
        section = _classify_heading(line)
        if section is not None:
            current = section
            continue
        buckets[current].append(line)
    return {name: clean_whitespace("\n".join(lines)) for name, lines in buckets.items()}


def jd_llm_text(text: str, boilerplate: Iterable[str]) -> tuple[str, dict[str, str]]:
    """Build the JD text sent to the LLM, excluding boilerplate sections."""
    sections = split_jd_sections(text)
    excluded = set(boilerplate)
    # Keep the opening title and introduction ahead of later sections.
    order = ("other", "responsibilities", "requirements", "nice_to_have", "benefits", "company_blurb")
    kept = [sections[name] for name in order if name not in excluded and sections[name]]
    llm = clean_whitespace("\n\n".join(kept))
    if not llm:
        llm = light_clean(text)
    return llm, sections


def _lexical(text: str) -> str:
    """Lowercase matching form of text that is already light-cleaned."""
    value = text.lower()
    value = value.replace("c++", "cplusplus").replace("c#", "csharp")
    value = re.sub(r"[^\w\s.+#/-]", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def _shingles(text: str, size: int) -> set[str]:
    tokens = _lexical(text).split()
    if len(tokens) < size:
        return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[i : i + size]) for i in range(len(tokens) - size + 1)}


def _signature(shingles: set[str], permutations: int, seed: int) -> np.ndarray:
    if not shingles:
        return np.full(permutations, np.iinfo(np.uint64).max, dtype=np.uint64)
    bases = np.empty(len(shingles), dtype=np.uint64)
    for index, shingle in enumerate(shingles):
        digest = hashlib.blake2b(f"{seed}:{shingle}".encode(), digest_size=8).digest()
        bases[index] = int.from_bytes(digest, "little")
    perm_ids = np.arange(1, permutations + 1, dtype=np.uint64)
    mixed = bases[:, None] ^ (perm_ids[None, :] * _MINHASH_CONST)
    return mixed.min(axis=0)


def near_duplicate_groups(
    texts: Sequence[str],
    *,
    threshold: float,
    seed: int = 42,
    shingle_size: int = 3,
    permutations: int = 64,
    bands: int = 16,
) -> list[list[int]]:
    """Group near-duplicate texts with MinHash LSH and exact Jaccard checks."""
    n = len(texts)
    shingles = [_shingles(text, shingle_size) for text in texts]
    signatures = [_signature(item, permutations, seed) for item in shingles]
    rows = permutations // bands
    buckets: dict[tuple[int, tuple[int, ...]], list[int]] = defaultdict(list)
    for index, signature in enumerate(signatures):
        for band in range(bands):
            start = band * rows
            buckets[(band, tuple(int(v) for v in signature[start : start + rows]))].append(index)
    parent = list(range(n))

    def find(item: int) -> int:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    seen: set[tuple[int, int]] = set()
    for members in buckets.values():
        unique = sorted(set(members))
        if len(unique) < 2 or len(unique) > 200:
            continue
        for left_pos, left in enumerate(unique):
            for right in unique[left_pos + 1 :]:
                pair = (left, right)
                if pair in seen:
                    continue
                seen.add(pair)
                a, b = shingles[left], shingles[right]
                union = a | b
                score = 1.0 if not union else len(a & b) / len(union)
                if score >= threshold:
                    root_l, root_r = find(left), find(right)
                    if root_l != root_r:
                        parent[root_r] = root_l
    groups: dict[int, list[int]] = defaultdict(list)
    for index in range(n):
        groups[find(index)].append(index)
    return [members for members in groups.values() if len(members) > 1]


def _drop_near_duplicates(
    ids: Sequence[str],
    texts: Sequence[str],
    *,
    threshold: float,
    protected: set[str],
    seed: int,
    shingle_size: int,
) -> tuple[set[str], list[str]]:
    drop: set[str] = set()
    exceptions: list[str] = []
    for members in near_duplicate_groups(texts, threshold=threshold, seed=seed, shingle_size=shingle_size):
        ranked = sorted(members, key=lambda i: (-len(texts[i]), str(ids[i])))
        keep = ranked[0]
        for index in ranked[1:]:
            member_id = str(ids[index])
            if member_id in protected:
                exceptions.append(member_id)
                continue
            if str(ids[keep]) == member_id:
                continue
            drop.add(member_id)
    return drop, sorted(set(exceptions))


def _norm_key(value: Any) -> str:
    return re.sub(r"\s+", " ", "" if value is None else str(value).strip().lower())


def frozen_ids(project_root: Path) -> tuple[set[str], set[str]]:
    path = project_root / "data" / "splits" / "pairs.parquet"
    if not path.is_file():
        return set(), set()
    pairs = pd.read_parquet(path, columns=["cv_id", "jd_id"])
    return set(pairs["cv_id"].astype(str)), set(pairs["jd_id"].astype(str))


def scrub_many(texts: Sequence[str], *, spacy_model: str, use_spacy: bool) -> list[str]:
    """Scrub many documents. spaCy PERSON entities are applied in batches."""
    scrubbed = [_scrub(text, spacy_model=spacy_model, use_spacy=False) for text in texts]
    if not use_spacy:
        return scrubbed
    from qgen.data.prep.pii import _spacy_nlp

    nlp = _spacy_nlp(spacy_model)
    if nlp is None:
        return scrubbed
    out: list[str] = []
    disable = [name for name in nlp.pipe_names if name != "ner"]
    for text, doc in zip(scrubbed, nlp.pipe(scrubbed, batch_size=256, disable=disable)):
        spans = [(ent.start_char, ent.end_char) for ent in doc.ents if ent.label_ == "PERSON"]
        if not spans:
            out.append(text)
            continue
        pieces: list[str] = []
        cursor = 0
        for start, end in spans:
            pieces.append(text[cursor:start])
            pieces.append("[NAME]")
            cursor = end
        pieces.append(text[cursor:])
        out.append("".join(pieces))
    return out


def apply_cv_step_b(
    cvs: pd.DataFrame,
    config: Mapping[str, Any],
    *,
    protected: set[str],
    use_spacy: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    records = cvs.to_dict(orient="records")
    cleaned = scrub_many(
        [light_clean(record.get("cv_text")) for record in records],
        spacy_model=config["spacy_model"],
        use_spacy=use_spacy,
    )
    rows: list[dict[str, Any]] = []
    for record, full in zip(records, cleaned, strict=True):
        llm, n_tokens, truncated = truncate_tokens(full, int(config["cv_max_tokens"]))
        item = dict(record)
        item["cv_text"] = full
        item["cv_id"] = str(record["id"])
        item["cv_text_full"] = full
        item["cv_text_llm"] = llm
        item["text_lexical"] = _lexical(full)
        item["keyword_consistency_flag"] = keyword_consistency(full, record.get("primary_keyword"))
        item["seniority"] = cv_seniority(record.get("experience_years"))
        item["n_chars"] = len(full)
        item["n_tokens"] = n_tokens
        item["truncated"] = bool(truncated)
        rows.append(item)
    ids = [str(row["id"]) for row in rows]
    texts = [str(row["cv_text_llm"]) for row in rows]
    drop, exceptions = _drop_near_duplicates(
        ids,
        texts,
        threshold=float(config["cv_near_dup_threshold"]),
        protected=protected,
        seed=int(config["seed"]),
        shingle_size=int(config["shingle_size"]),
    )
    kept = [row for row in rows if str(row["id"]) not in drop]
    frame = pd.DataFrame(kept)
    report = {
        "input_rows": len(rows),
        "kept_rows": len(frame),
        "near_duplicate_dropped": len(drop),
        "truncated_rows": int(frame["truncated"].sum()) if len(frame) else 0,
        "protected_frozen_cvs": len(protected & set(ids)),
        "frozen_near_duplicate_exceptions": exceptions,
    }
    return frame, report


def apply_jd_step_b(
    jds: pd.DataFrame,
    config: Mapping[str, Any],
    *,
    protected: set[str],
    companies: Mapping[str, str],
    titles: Mapping[str, str],
    use_spacy: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    records = jds.to_dict(orient="records")
    cleaned = scrub_many(
        [light_clean(record.get("jd_text")) for record in records],
        spacy_model=config["spacy_model"],
        use_spacy=use_spacy,
    )
    rows: list[dict[str, Any]] = []
    for record, full in zip(records, cleaned, strict=True):
        source = str(record.get("source_id"))
        llm_source, sections = jd_llm_text(full, config["jd_boilerplate_sections"])
        llm, n_tokens, truncated = truncate_tokens(llm_source, int(config["jd_max_tokens"]))
        item = dict(record)
        item["jd_text"] = full
        item["jd_id"] = str(record["id"])
        item["jd_text_llm"] = llm
        item["text_lexical"] = _lexical(llm)
        for name in SECTIONS:
            item[name] = sections[name]
        item["n_chars"] = len(full)
        item["n_tokens"] = n_tokens
        item["truncated"] = bool(truncated)
        item["_company"] = _norm_key(companies.get(source, ""))
        item["_title"] = _norm_key(titles.get(source, ""))
        rows.append(item)

    repost_drop: set[str] = set()
    repost_exceptions: list[str] = []
    if config["jd_repost_rule"] == "company_and_title":
        groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            if row["_company"] and row["_title"]:
                groups[(row["_company"], row["_title"])].append(row)
        for members in groups.values():
            if len(members) < 2:
                continue
            ranked = sorted(members, key=lambda row: (-len(str(row["jd_text"])), str(row["id"])))
            for row in ranked[1:]:
                if str(row["id"]) in protected:
                    repost_exceptions.append(str(row["id"]))
                else:
                    repost_drop.add(str(row["id"]))
    after_repost = [row for row in rows if str(row["id"]) not in repost_drop]
    near_drop, near_exceptions = _drop_near_duplicates(
        [str(row["id"]) for row in after_repost],
        [str(row["jd_text_llm"]) for row in after_repost],
        threshold=float(config["jd_near_dup_threshold"]),
        protected=protected,
        seed=int(config["seed"]),
        shingle_size=int(config["shingle_size"]),
    )
    kept = []
    for row in after_repost:
        if str(row["id"]) in near_drop:
            continue
        row = dict(row)
        row.pop("_company", None)
        row.pop("_title", None)
        kept.append(row)
    frame = pd.DataFrame(kept)
    report = {
        "input_rows": len(rows),
        "kept_rows": len(frame),
        "repost_dropped": len(repost_drop),
        "near_duplicate_dropped": len(near_drop),
        "truncated_rows": int(frame["truncated"].sum()) if len(frame) else 0,
        "protected_frozen_jds": len(protected & {str(row["id"]) for row in rows}),
        "frozen_repost_exceptions": sorted(set(repost_exceptions)),
        "frozen_near_duplicate_exceptions": near_exceptions,
        "boilerplate_sections": list(config["jd_boilerplate_sections"]),
    }
    return frame, report


def apply_step_b(
    cvs: pd.DataFrame,
    jds: pd.DataFrame,
    project_root: Path | None = None,
    *,
    use_spacy: bool | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    root = _root(project_root)
    config = step_b_config(root)
    if use_spacy is None:
        prep = load_yaml(root / "configs" / "prep.yaml")
        use_spacy = bool((prep.get("pii") or {}).get("use_spacy", False))
    protected_cvs, protected_jds = frozen_ids(root) if config["preserve_frozen_pairs"] else (set(), set())
    raw_jds = load_djinni_jds(root)
    companies = dict(zip(raw_jds["id"].astype(str), raw_jds["Company Name"].fillna("").astype(str), strict=True))
    titles = dict(zip(raw_jds["id"].astype(str), raw_jds["Position"].fillna("").astype(str), strict=True))
    cv_out, cv_report = apply_cv_step_b(cvs, config, protected=protected_cvs, use_spacy=use_spacy)
    jd_out, jd_report = apply_jd_step_b(
        jds, config, protected=protected_jds, companies=companies, titles=titles, use_spacy=use_spacy
    )
    missing_cvs = sorted(protected_cvs - set(cv_out["id"].astype(str)))
    missing_jds = sorted(protected_jds - set(jd_out["id"].astype(str)))
    if missing_cvs or missing_jds:
        raise ConfigError(
            f"Step B dropped frozen documents: cvs={missing_cvs[:5]} jds={missing_jds[:5]}."
        )
    report = {"config": config, "cv": cv_report, "jd": jd_report, "use_spacy": use_spacy}
    return cv_out, jd_out, report


def write_step_b_report(report: Mapping[str, Any], project_root: Path | None = None) -> Path:
    path = _root(project_root) / "data" / "processed" / "step_b_report.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path

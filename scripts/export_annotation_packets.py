#!/usr/bin/env python3
"""Export blinded gap-annotation packets for the gold subset.

Serves: RO1 | Phase 0.6.

Uses the extractor recorded in configs/extraction.yaml. The recorded JobBERT
hybrid needs no LLM. This script never labels STRENGTH/PARTIAL/GAP with a model.

Usage:
    python scripts/export_annotation_packets.py --dry-run
    python scripts/export_annotation_packets.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qgen.config import ConfigError, ModelPrice, load_yaml
from qgen.data.annotations import (
    AnnotationError,
    assign_annotators,
    batch_rows,
    build_packet_rows,
    cache_key,
    load_extraction_config,
    load_gold_pairs,
    require_chosen_extractor,
    spans_to_requirements,
    split_jd_sentences,
    write_packet,
)
from qgen.data.freeze import FreezeMismatchError, verify_preprocessing_freeze
from qgen.data.splits import SplitError, verify_splits
from qgen.extraction.lexical import LexicalExtractor
from qgen.extraction.llm_extractor import DEFAULT_BATCH_SIZE, DEFAULT_MAX_TOKENS, LlmExtractor, load_prompt
from qgen.extraction.hybrid import make_jobbert_hybrid
from qgen.extraction.ner import make_ner_extractor
from qgen.extraction.schema import Span
from qgen.llm.cost import estimate_call_cost_usd
from qgen.llm.tokens import count_chat_tokens


def _build_extractor(name: str, config: dict | None = None):
    lexical = LexicalExtractor.from_lexicon_file(ROOT / "data" / "processed" / "skillspan_lexicon.json")
    settings = config or {}
    skill_model = str(settings.get("skill_model") or "jjzha/jobbert_skill_extraction")
    knowledge_model = str(settings.get("knowledge_model") or "jjzha/jobbert_knowledge_extraction")
    if name == "lexical":
        return lexical
    if name == "ner":
        return make_ner_extractor(
            project_root=ROOT,
            skill_model=skill_model,
            knowledge_model=knowledge_model,
        )
    if name == "hybrid":
        components = list(settings.get("hybrid_components") or ["skill_ner", "knowledge_ner"])
        if components != ["skill_ner", "knowledge_ner"]:
            raise ConfigError(
                "Packet export currently supports hybrid_components "
                "[skill_ner, knowledge_ner] only. LLM hybrid extraction is not approved."
            )
        return make_jobbert_hybrid(
            project_root=ROOT,
            skill_model=skill_model,
            knowledge_model=knowledge_model,
        )
    raise ConfigError(
        f"Extractor {name!r} needs a live LLM. Phase 0.6 forbids LLM labelling, "
        "and live extraction is not approved. Choose lexical, ner, or the JobBERT hybrid."
    )


def _dry_run_llm_cost(gold: pd.DataFrame) -> dict:
    prompt, prompt_hash = load_prompt(ROOT)
    sentences = []
    for row in gold.drop_duplicates("jd_id").itertuples(index=False):
        sentences.extend(split_jd_sentences(str(row.jd_text)))
    dummy = LlmExtractor(
        client=None,  # type: ignore[arg-type]
        prompt_template=prompt,
        prompt_hash=prompt_hash,
        batch_size=DEFAULT_BATCH_SIZE,
        max_tokens=DEFAULT_MAX_TOKENS,
    )
    planned = dummy.planned_calls(sentences)
    models = load_yaml(ROOT / "configs" / "models.yaml")
    pricing = load_yaml(ROOT / "configs" / "pricing.yaml")
    model = str(models["extraction"]["model"])
    price_row = pricing[model]
    price = ModelPrice(
        model=model,
        input_per_1m=float(price_row["input_per_1m"]),
        cached_input_per_1m=float(price_row["cached_input_per_1m"]),
        output_per_1m=float(price_row["output_per_1m"]),
        currency=str(price_row["currency"]),
        source_url=str(price_row["source_url"]),
        retrieved_on=str(price_row["retrieved_on"]),
    )
    input_tokens = 0
    cost = 0.0
    for call in planned:
        counted = count_chat_tokens(model, call["messages"])
        input_tokens += counted
        cost += estimate_call_cost_usd(price, input_tokens=counted, max_output_tokens=DEFAULT_MAX_TOKENS)
    budget = load_yaml(ROOT / "configs" / "budget.yaml")
    return {
        "extractor_if_llm": True,
        "n_unique_jds": int(gold["jd_id"].nunique()),
        "n_sentences": len(sentences),
        "n_calls": len(planned),
        "input_tokens": input_tokens,
        "output_tokens_upper_bound": len(planned) * DEFAULT_MAX_TOKENS,
        "cost_usd_upper_bound": cost,
        "model": model,
        "prompt_file_hash": prompt_hash,
        "budget_caps_set": str(budget.get("per_run_cap", "TBD")).upper() != "TBD",
        "note": "Upper bound only. No LLM call was made. Gap labels are never model-assigned.",
    }


def _extract_gold_requirements(gold: pd.DataFrame, extractor_name: str, extractor) -> dict[str, list[dict]]:
    cache_dir = ROOT / "data" / "annotations" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    by_pair: dict[str, list[dict]] = {}
    jd_cache: dict[str, list[tuple[dict, list[Span]]]] = {}
    unique = gold.drop_duplicates("jd_id")
    for row in unique.itertuples(index=False):
        jd_id = str(row.jd_id)
        jd_text = str(row.jd_text)
        key = cache_key(extractor_name, jd_id, jd_text)
        cache_path = cache_dir / f"{key}.json"
        sentences = split_jd_sentences(jd_text)
        if cache_path.is_file():
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
            sentence_spans = [
                (
                    item["sentence"],
                    [Span(**span) for span in item["spans"]],
                )
                for item in payload
            ]
        else:
            predicted = extractor.extract(sentences)
            sentence_spans = list(zip(sentences, predicted))
            cache_path.write_text(
                json.dumps(
                    [
                        {"sentence": sentence, "spans": [span.as_dict() for span in spans]}
                        for sentence, spans in sentence_spans
                    ],
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
        jd_cache[jd_id] = sentence_spans
    for row in gold.itertuples(index=False):
        pair_id = str(row.pair_id)
        jd_text = str(row.jd_text)
        by_pair[pair_id] = spans_to_requirements(pair_id, jd_text, jd_cache[str(row.jd_id)])
    return by_pair


def main() -> int:
    parser = argparse.ArgumentParser(description="Export blinded gap-annotation packets.")
    parser.add_argument("--dry-run", action="store_true", help="Estimate extraction cost and stop.")
    parser.add_argument("--extractor", default=None, help="Override configs/extraction.yaml for a dry-run only.")
    args = parser.parse_args()

    try:
        verify_preprocessing_freeze(ROOT)
        verify_splits(ROOT / "data" / "splits")
        config = load_extraction_config(ROOT)
        if args.extractor and not args.dry_run:
            raise ConfigError(
                "--extractor may be used only with --dry-run. "
                "Record the Phase 0.5 choice in configs/extraction.yaml before exporting packets."
            )
        gold = load_gold_pairs(ROOT)
        llm_estimate = _dry_run_llm_cost(gold)
        chosen_preview = args.extractor or config.get("chosen_extractor")
        jobbert_hybrid = (
            str(chosen_preview) == "hybrid"
            and list(config.get("hybrid_components") or []) == ["skill_ner", "knowledge_ner"]
        )
        local_estimate = {
            "n_gold_pairs": int(len(gold)),
            "n_double_annotated": int(gold["double_annotated"].astype(bool).sum()),
            "chosen_extractor": chosen_preview,
            "local_extraction_cost_usd": 0.0,
            "jobbert_hybrid": jobbert_hybrid,
            "llm_if_chosen_upper_bound": llm_estimate,
        }
        print(json.dumps(local_estimate, indent=2))
        if args.dry_run:
            return 0
        extractor_name = require_chosen_extractor(config, args.extractor)
        if extractor_name == "llm":
            raise ConfigError(
                "LLM extraction is not approved for packet export, and "
                "gap labels must not be produced by an LLM."
            )
        extractor = _build_extractor(extractor_name, config)
        requirements = _extract_gold_requirements(gold, extractor_name, extractor)
        internal_path = ROOT / "data" / "annotations" / "gap_requirements.jsonl"
        with internal_path.open("w", encoding="utf-8") as handle:
            for pair_id, rows in requirements.items():
                for row in rows:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        assignment = assign_annotators(gold, config["annotators"])
        packet_dir = ROOT / "data" / "annotations" / "packets"
        written = []
        for annotator, frame in assignment.items():
            seed = int(config["packet_seed"]) + (0 if annotator == config["annotators"][0] else 1)
            rows = build_packet_rows(frame, requirements, seed=seed)
            for batch_index, batch in enumerate(batch_rows(rows, int(config["batch_size"])), start=1):
                stem = packet_dir / f"{annotator}_batch{batch_index:02d}"
                jsonl_path, csv_path = write_packet(stem, batch)
                written.append({"annotator": annotator, "jsonl": str(jsonl_path), "csv": str(csv_path), "n": len(batch)})
        manifest = {
            "extractor": extractor_name,
            "n_gold_pairs": int(len(gold)),
            "n_requirements": int(sum(len(rows) for rows in requirements.values())),
            "packets": written,
            "seed": config["packet_seed"],
        }
        (ROOT / "data" / "annotations" / "packet_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(manifest, indent=2))
        return 0
    except (ConfigError, AnnotationError, FileNotFoundError, FreezeMismatchError, SplitError) as exc:
        print(f"Packet export failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

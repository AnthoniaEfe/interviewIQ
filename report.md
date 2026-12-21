# Hybrid Profile-Gap Analysis Framework for Personalized and Competency-Balanced LLM Interview Question Generation

## 1. Abstract
TBD

## 2. Introduction & motivation
TBD

## 3. Background / related work
TBD

## 4. Methodology

### 4.1 Source data (Phase 0.2)

A *data card* is a short record of a dataset’s schema, license, size, and known defects. Four sources were downloaded into read-only storage and inspected without transformation. The Djinni English tables provide candidate profiles and job descriptions. Both tables contain a `Primary Keyword` category, so coarse role matching is possible. The release does not contain a CV–JD link or overlapping identifiers, so later pairs must be constructed. SkillSpan provides expert skill and knowledge span labels on job-post sentences, with train/dev/test splits and HOUSE/TECH subsets. JobFit-JevBench provides synthetic CVs, public job posts, and LLM-judge fit scores for a later aggregate check. Measured counts and quirks are recorded in `docs/data_cards/`. No pairs or frozen splits exist yet.


## 5. Implementation

### 5.1 Shared LLM wrapper (Phase 0.1)

A single client, `LLMClient.complete`, is the only path to a language-model API. A *language-model API* is a paid remote service that returns text given a prompt. Centralising calls is required for RO3 so that baseline and treatment arms share the same model, logging, caching, and budget rules.

The client reads provider and model names from `configs/models.yaml`, prices from `configs/pricing.yaml`, and USD caps from `configs/budget.yaml`. A value marked `TBD` is rejected rather than replaced with a guessed default. Responses are stored in a disk cache keyed by model, decoding parameters, and a hash of the prompt. A cache hit is logged with `cache_hit=true` and `cost_usd=0`. Every call is appended to `experiments/<run_id>/llm_calls.jsonl`; each run writes `cost_summary.json`. Dry-run mode counts tokens and estimates cost without contacting a provider. Structured JSON answers are checked against a schema, with at most two retries.

No experimental metrics are reported in this subsection. Live smoke-test cost remains TBD until model names, prices, and budget caps are filled from official sources.

### 5.2 Raw data access (Phase 0.2)

`scripts/download_data.py` fetches the four source collections into `data/raw/` and marks the copies read-only. `src/qgen/data/loaders.py` reads those files without filtering or rewriting them. This separation keeps later anonymisation and pairing steps from editing the original dumps.


## 6. Results
TBD

## 7. Discussion
TBD

## 8. Threats to validity
TBD

## 9. Conclusion & future work
TBD

## 10. References
TBD


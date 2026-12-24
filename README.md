# interviewIQ

Thesis code for **Hybrid Profile-Gap Analysis Framework for Personalized and Competency-Balanced LLM Interview Question Generation**.

The experiment asks whether a structured, profile-aware pipeline can produce interview questions that are more relevant, more balanced across competency types, and less repetitive than questions written by a language model from the raw CV and job description.

A *baseline* is an ordinary prompt that asks the model for questions. The *treatment* is the planned pipeline: extract profiles, measure gaps between the CV and the job, then enforce competency balance and reduce repetition. Treatment code is not implemented yet.

## Research objectives

- **RO1.** Extract structured profiles from CVs and job descriptions, then compute a gap matrix: strength, partial match, or gap.
- **RO2.** Balance questions across five competency types, and reduce semantic repetition.
- **RO3.** Compare baseline and treatment question sets on relevance, competency coverage, redundancy, and human preference.
- **RO4.** Measure three planned contributions with a blind human study: hybrid gap scoring, adaptive similarity thresholds, and competency-weighted selection.

Human ratings are the primary evidence. Automatic scores and LLM judge scores are supporting signals.

## Current status

Phase 0 foundations are complete. Phase 1 baselines are in progress.

| item | status |
|---|---|
| Frozen CV–JD pairs | 300 pairs; 100 development, 200 test |
| Baseline prompts | `baseline_naive` and `baseline_instructed` frozen as `baseline-v1` |
| Main test generation | 200 sets per arm, repeat 1 |
| Repeat generation | repeats 2 and 3 on 20 test pairs |
| Judge scores | completed for the main test runs; secondary only |
| Phase 1.7 summary | not written |
| Treatment pipeline | not started |
| Blind human study | not started |

Track the living status in `progress.md`. The thesis narrative is `report.md`. The module map and decision log are `docs/ARCHITECTURE.md`. Cumulative API spend is `docs/costs.md`.

## Models

Only two remote models are used.

| role | model | provider |
|---|---|---|
| generation, extraction, gap | `gpt-6-luna` | OpenAI |
| judge, competency classifier | `glm-5.3-flash` | Z.ai |

Pins, temperatures, and output caps live in `configs/models.yaml`. Official prices live in `configs/pricing.yaml`. Budget caps live in `configs/budget.yaml`. Every paid call goes through `LLMClient.complete`, which logs tokens, cost, and cache hits.

Local sentence embeddings use `sentence-transformers/all-MiniLM-L6-v2` for pairing. Evaluation embeddings use a different model, `BAAI/bge-large-en-v1.5`, so scoring is not circular.

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

Put `OPENAI_API_KEY` and `ZAI_API_KEY` in `.env`. Do not commit that file.

Raw source data stays in `data/raw/` and is read-only after download. Processed tables and experiment outputs are local artifacts.

## Common commands

Dry-run is the default for paid work. A dry-run counts tokens and estimates USD without calling a provider. A live call requires `--live`.

```bash
# Tests
.venv/bin/python -m pytest -q

# Verify the frozen splits
.venv/bin/python scripts/verify_splits.py

# Estimate baseline generation
.venv/bin/python scripts/run_baseline.py --split test --arm both --repeat-id 1 --seed 42 --run-name p1-baseline --dry-run

# Score question sets locally, with no classifier calls
.venv/bin/python scripts/score_sets.py --run-dir experiments/<run_id> --local-only

# Estimate judge cost
.venv/bin/python scripts/judge_sets.py --run-dir experiments/<run_id> --role judge --repeat-id 1 --dry-run
```

Live generation, classification, or judging spends API credit. Check the dry-run estimate against `configs/budget.yaml` first.

## Repository layout

```
src/qgen/          Python package: data, LLM wrapper, prompts, baseline pipeline, evaluation
scripts/           Command-line entry points
configs/           Models, prices, budgets, prompts settings, metrics
prompts/           Versioned generation, classifier, and judge prompts
data/              Raw, processed, split, and annotation files
experiments/<run>/ Immutable outputs for one run
analysis/          Figure and table scripts; render only on request
docs/              Architecture, costs, data cards, pilot report
tests/             Unit tests
progress.md        Living project tracker
report.md          Thesis-style write-up
```

## Experiment arms

Phase 1 compares two baselines. Neither arm uses a gap matrix, a competency budget, or a redundancy filter.

- `baseline_naive` asks for N questions from the CV and job description.
- `baseline_instructed` uses the same inputs and additionally asks for coverage of the five competency types, probes of strengths and gaps, and avoidance of repetition.

The primary later comparison is treatment against `baseline_instructed`. The thesis claim holds only if the treatment beats that instructed baseline.

Both arms share the settings in `configs/generation_common.yaml`: model `gpt-6-luna`, `reasoning_effort=none`, temperature `1.0`, `max_tokens=559`, and 10 questions of at most 40 words. The provider seed is `42 + repeat_id`.

## Data

The main experiment uses anonymised Djinni CVs and job descriptions. SkillSpan is used to validate skill extraction. JobFit-JevBench is an external fit benchmark. Pair membership is frozen in `data/splits/manifest.json`. The hash of the 300 pair ids is `a3ab68bcad2f3d0eb1cf1bf26a2dff07ecf921345dbd0c05bc423fafce5f6311`.

Processed CV and JD text used by the baselines is stored in `data/splits/pair_llm_texts.parquet` as `cv_text_llm` and `jd_text_llm`.

## Figures and tables

Scripts under `analysis/figures/` and `analysis/tables/` read experiment outputs. They are not rendered unless someone asks for the figure or table.

## License and use

This repository is thesis research code. Source datasets remain subject to their original terms. Do not place API keys, raw personal data, or secrets in commits, logs, or reports.

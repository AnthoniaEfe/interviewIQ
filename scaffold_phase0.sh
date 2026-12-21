#!/usr/bin/env bash
# Creates the Phase 0 project skeleton. Run once from the repo root: bash scaffold_phase0.sh
# Only Phase 0 directories are created; later modules (gap, diversity, pipeline, humaneval)
# are added in their own phases.
set -euo pipefail

mkdir -p .cursor/rules configs docs/data_cards docs/annotation_guidelines docs/agent_prompts \
  data/raw data/interim data/processed data/splits data/annotations \
  src/qgen/{llm,data,extraction,evaluation} prompts scripts tests experiments \
  analysis/figures analysis/tables analysis/outputs

touch src/qgen/__init__.py src/qgen/{llm,data,extraction,evaluation}/__init__.py
for d in data/raw data/interim data/processed data/splits data/annotations experiments analysis/outputs; do
  touch "$d/.gitkeep"
done

cat > .gitignore << 'EOF'
.env
__pycache__/
*.pyc
.venv/
.pytest_cache/
.ruff_cache/
.cache/
data/raw/*
data/interim/*
data/processed/*
!data/**/.gitkeep
data/annotations/*
!data/annotations/.gitkeep
analysis/outputs/*
!analysis/outputs/.gitkeep
experiments/*/llm_cache/
*.parquet
EOF

cat > .env.example << 'EOF'
OPENAI_API_KEY=
KIMI_API_KEY=
EOF

cat > pyproject.toml << 'EOF'
[project]
name = "qgen"
version = "0.1.0"
description = "Hybrid Profile-Gap Analysis Framework for LLM interview question generation (thesis code)"
requires-python = ">=3.10"
dependencies = [
  "pandas", "pyarrow", "numpy", "scipy", "scikit-learn", "pydantic>=2", "pyyaml",
  "python-dotenv", "tenacity", "diskcache", "jsonschema",
  "openai", "tiktoken",
  "datasets", "huggingface_hub",
  "sentence-transformers", "rank-bm25", "spacy", "seqeval",
]
[project.optional-dependencies]
dev = ["pytest", "ruff"]
[tool.setuptools.packages.find]
where = ["src"]
[tool.pytest.ini_options]
testpaths = ["tests"]
[tool.ruff]
line-length = 100
EOF

cat > configs/models.yaml << 'EOF'
# Pin exact model names; never use "latest". Confirm from official docs before filling.
generation:   {provider: openai, model: TBD, temperature: 0.7, max_tokens: TBD, seed: 42}
extraction:   {provider: openai, model: TBD, temperature: 0.0, max_tokens: TBD}
judge:        {provider: kimi,   model: TBD, temperature: 0.0, max_tokens: TBD}
classifier:   {provider: kimi,   model: TBD, temperature: 0.0, max_tokens: TBD}
providers:
  openai: {base_url: null,  api_key_env: OPENAI_API_KEY}
  kimi:   {base_url: TBD,   api_key_env: KIMI_API_KEY}   # OpenAI-compatible; confirm URL in official docs
embeddings:
  filter_model: TBD      # used by the treatment redundancy filter
  eval_model: TBD        # DIFFERENT model used only for evaluation (avoid circularity)
EOF

cat > configs/pricing.yaml << 'EOF'
# Fill ONLY from official pricing pages. Record source and date.
# model_name: {input_per_1m: TBD, cached_input_per_1m: TBD, output_per_1m: TBD, currency: USD, source_url: TBD, retrieved_on: TBD}
EOF

cat > configs/budget.yaml << 'EOF'
currency: USD
per_run_cap: TBD
phase_caps: {p0: TBD, p1: TBD, p2: TBD, p3: TBD}
retry_cap: 2
EOF

cat > configs/data.yaml << 'EOF'
seed: 42
djinni:
  min_cv_chars: 300
  it_keywords: TBD          # list of Primary Keyword values treated as IT roles
  anonymise: true
pairs: {total: 300, per_tier: 100, dev: 100, test: 200}
gold: {n_pairs: 100, from_dev: 40, from_test: 60, double_annotated: 30}
human_eval: {n_pairs: 50}
EOF

cat > docs/ARCHITECTURE.md << 'EOF'
# Architecture
(see .cursor/rules/01-architecture-tracking.mdc for required sections)
## Overview
TBD
## Module map
| module | responsibility | RO | inputs | outputs | novel |
|---|---|---|---|---|---|
## Data contracts
TBD
## Config reference
TBD
## Variants
TBD
## Decision log
- Layout: modules live under `src/qgen/<module>`; `progress.md` and `report.md` live at repo root.
## Change log
EOF

cat > docs/costs.md << 'EOF'
# API cost ledger
| date | run_id | phase | stage | arm | calls | in tok | out tok | USD | cumulative USD | phase budget | remaining |
|---|---|---|---|---|---|---|---|---|---|---|---|
EOF

cat > progress.md << 'EOF'
# Progress
## Status snapshot
Phase: P0 (Foundations) | Gate: open | Cost: $0 / TBD
## Objective checklist
- [ ] RO1  - [ ] RO2  - [ ] RO3  - [ ] RO4
## Phase log
## Open questions / risks
## Experiment index
| run_id | purpose | arms | N | status | report section |
|---|---|---|---|---|---|
EOF

cat > report.md << 'EOF'
# Hybrid Profile-Gap Analysis Framework for Personalized and Competency-Balanced LLM Interview Question Generation
(skeleton per .cursor/rules/04-progress-and-report.mdc)
1. Introduction  2. Background  3. Methodology  4. Implementation  5. Results  6. Discussion  7. Threats to validity  8. Conclusion
EOF

echo "Scaffold created. Next: copy rules into .cursor/rules, create venv, pip install -e '.[dev]', then follow docs/phase0_plan.md"

# Phase 2 preregistration

Serves: RO1, RO2, RO3, RO4 | Phase 2.0 / 2.3.

This document freezes the Phase 2 analysis protocol **before** any treatment test run and **before** gold-gap scores are inspected. Ablations are exploratory. The treatment claim is supported only if `treatment_full` beats `baseline_instructed` on the primary human comparison. Numbers that have not been measured are `TBD`.

Frozen split hash: `a3ab68bcad2f3d0eb1cf1bf26a2dff07ecf921345dbd0c05bc423fafce5f6311`.
Baseline freeze: `experiments/BASELINE_FREEZE.json`; tag `baseline-v1` on `76959c7f2b88ab6d3d155d3e21b8a0c5107d0225`.
Generation settings: `configs/generation_common.yaml` (`gpt-6-luna`, `reasoning_effort=none`, `temperature=1.0`, `N=10`, `max_tokens=559`).
Judge/classifier: `glm-5.3-flash`. Gap/extraction/generation: `gpt-6-luna`.

## What is already frozen

- Pair membership, gold flags, and human-eval flags in `data/splits/pairs.parquet`.
- Phase 1 prompts, outputs, scorer, classifier, judge, and metric definitions.
- `chosen_extractor: hybrid` (JobBERT skill + knowledge heads).
- Gap prompt `prompts/gap_llm_v1.md` (SHA-256 `7706d5b6b910687134f3e3ddb5b53e3a350bd87970ab6e62a15194c0eb937a67`).

## What is still unmeasured at registration time

- Adjudicated gold gap labels and kappa.
- Selected gap method and tuned thresholds.
- All Phase 2 question-set results.

Live CV/JD profiles were still unmeasured when this protocol was written. They were extracted afterwards in Phase 2.1 and are not used to choose the gap method.

## Arms

| Arm | Gap method | Gap-aware prompt | Budget | Redundancy filter | Selection |
|---|---|---|---|---|---|
| `treatment_full` | selected on dev-gold | yes | yes | adaptive τ | competency-weighted MMR |
| `abl_gap_lexical` | lexical only | yes | yes | adaptive | CW-MMR |
| `abl_gap_embedding` | embedding only | yes | yes | adaptive | CW-MMR |
| `abl_gap_llm` | LLM only | yes | yes | adaptive | CW-MMR |
| `abl_no_gap_prompt` | none | no | yes | adaptive | CW-MMR with uniform weights |
| `abl_fixed_threshold` | as full | yes | yes | fixed τ | CW-MMR |
| `abl_plain_mmr` | as full | yes | yes | adaptive | plain MMR |
| `abl_no_mmr` | as full | yes | yes | adaptive | greedy budget fill |
| `abl_no_budget` | as full | yes | no | adaptive | CW-MMR without quotas |
| `instructed_plus_filter` | none | no | no | adaptive | first N after filtering |

Primary comparator: `baseline_instructed`. Secondary comparator: `baseline_naive`.
Pool size M = α·N per budget cell, default α = 2.

## Tuning protocol

1. Tune only on development material. Touch test pairs, test-gold, and JobFit test once, in Phase 2.9 / 2.10.
2. Gap-method choice, lexical/embedding thresholds, hybrid band, redundancy τ, MMR λ, and competency weights are fixed on dev and hashed in `configs/treatment_v1.yaml` before the test run.
3. Phase 1 outputs, splits, and metric definitions stay read-only.
4. Cache extraction per document and gap matrices per `(pair, method)`.
5. Do not retune a baseline after seeing treatment results.

## Gap-method evaluation (Phase 2.3)

Development gold pairs remain the 40 frozen gold-dev pairs. After the 2026-12-26 deviation, human gold labels for Phase 2.3 are a seeded 50-requirement sample from those pairs. Test-gold (60 pairs) is reserved for Phase 2.9 and, if labelled, is a separate task of at most 50 rows.

Gold metrics: per-class precision/recall/F1, macro-F1, GAP recall, Cohen's kappa versus adjudicated labels, confusion matrix, cost per pair, hybrid LLM-call share. Metrics are computed on the labelled sample, not on every extracted requirement. Bootstrap 95% intervals resample pairs, 10,000 draws, seed 42. Because the labelled sample is small, CI widths are reported and the winning cell is treated as an overfitting risk rather than a confirmed ranking.

The search grid is capped at 30 configs and every cell is logged. The registered grid is the list returned by `qgen.gap.eval_gold.build_grid`. It includes TF-IDF and BM25 lexical variants, a small threshold grid, hybrid bands, the LLM-only method, and two user-supplied initial calibration cells that prioritise avoiding false-positive STRENGTH labels:

- lexical TF-IDF: strength 0.75, partial 0.40
- embedding MiniLM: strength 0.82, partial 0.68

Those two cells are candidates, not chosen values.

JobFit validation (`split=val` only) maps each matrix to
`fit = sum(w_label * importance) / sum(importance)` with default
`w = {STRENGTH: 1, PARTIAL: 0.5, GAP: 0}`. Compare with Spearman and MAE against `skills_match`, `experience_level_match`, and `overall_fit`. Bootstrap over CVs. Report the PP-5 double-rated ceiling from `data/processed/jobfit_agreement.json`. JobFit scores do **not** select the gap method.

### Gap-method selection rule

The live Phase 2.3 runner reads the YAML block below. Selection uses **dev-gold only**.

```yaml
selection_rule:
  primary: macro_f1
  maximize: true
  tie_break:
    - gap_recall
    - -llm_call_share
    - -cost_usd
```

Procedure:

1. Score every logged grid cell against the adjudicated 50-row gold-dev sample. The gap methods may still run on the 40 gold-dev pairs; only labelled rows enter F1.
2. Choose the cell with the highest macro-F1.
3. Break remaining ties by higher GAP recall, then lower mean LLM-call share, then lower cost per pair.
4. If the top two cells have overlapping macro-F1 bootstrap intervals, still apply the point-estimate rule and record the overlap as an overfitting warning.
5. Write the winning method and parameters to `configs/gap.yaml` and the architecture decision log.
6. Do not change this rule after gold scores are seen.

Hypothesis, not a selection shortcut: the hybrid method is expected to be competitive, but it wins only if the rule selects it.

## Selection tuning (Phase 2.7)

Selectors are tuned on cached development pools only. Test pairs are not used. The selector grid is greedy budget fill, plain MMR at λ ∈ {0.5, 0.6, 0.7, 0.8, 0.9}, and competency-weighted MMR at those five λ values with the four priority-weight sets in `configs/treatment.yaml` (`uniform`, `quota`, `gap_first`, `must_first`). Automatic metrics for the shortlist use `embeddings.filter_model`. The top five cells by the automatic composite below are then judged on a seeded 40-pair development subset (`seed=42`) with role `judge`. Judge scoring is dry-run first and needs approval before a live call.

Registered composites, maximised:

- automatic: `0.5 * (relevance_jd + relevance_cv) + coverage_fraction - redundancy_tau_0.8 - l1_budget_deviation / (2N)`
- judge: `mean_relevance / 5 + (5 - set_redundancy) / 5 + coverage_fraction`

If judge composites tie, the higher automatic composite wins, then selector name, then λ, then weight-set name. The winning selector, λ, and weight set are written to `configs/treatment.yaml` only after those judge scores exist. Until then those three fields stay `TBD`. This rule was registered before any selection scores were computed.

## Primary and secondary comparisons (Phase 3)

Human ratings are primary. GLM-5.3-Flash scores are secondary and must be validated against humans.

Primary family: `treatment_full` versus `baseline_instructed` on relevance, competency coverage, redundancy rate, and overall human preference.

Secondary family: `treatment_full` versus `baseline_naive` on the same four outcomes.

Paired tests, effect sizes, and bootstrap CIs. Holm correction within each family. Ablation deltas are exploratory. Also report how much of any instructed-versus-naive gap is explained by prompting alone.

## Human evaluation

Blind packets contain three anonymised, randomised sets per human-eval pair: naive, instructed, and treatment. Raters do not see arm names. Primary preference is treatment versus instructed. Each human evaluation packet or labelling page is capped at 50 rows. If the frozen 50-pair study needs more rows than that, it is split into separate tasks of at most 50 rows.

## Cost

Report USD, tokens, cost per question set, and overhead of extraction, gap, pool generation, and judging. Treatment over-generation cost is reported, not hidden. Baseline and treatment share model, temperature, per-question `max_tokens`, and N.

## Deviations

Any change to this protocol after registration is a dated deviation in `docs/ARCHITECTURE.md`. Gold labels, once adjudicated, are not edited to favour a method.

- 2026-12-26: Human annotation tasks are capped at 50 rows. Phase 2.3 gold-dev scoring uses a seeded 50-requirement sample from the 40 gold-dev pairs, labelled by both annotators. The earlier plan to label every requirement on 40 dev-gold and 60 test-gold pairs is replaced for human work. Test-gold, if labelled later, is a separate task of at most 50 rows. This change was made before any gold labels existed.
- 2026-12-26: Phase 2.6 redundancy calibration still draws an internal stratified sample of about 300 same-dimension question pairs. Human labelling of that sample is capped at 50 rows, labelled by both annotators. Thresholds remain TBD until those labels exist. This change was made before any redundancy labels existed.
- 2026-12-26: Phase 2.7 selection composites, the λ grid, and the four priority-weight sets were registered before any selector scores existed. Winners stay TBD until cached development pools exist and the shortlisted cells are judged.

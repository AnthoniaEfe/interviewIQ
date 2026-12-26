# Phase 2 – Treatment: Plan and Coding-Agent Prompts

Goal: implement and evaluate the profile-aware pipeline (RO1, RO2, RO4) on the **same test pairs and generation settings as Phase 1**, with pre-registered ablations, so Phase 3 can test whether it beats `baseline_instructed` (primary) and `baseline_naive` (secondary).
Git: no step runs git write commands (rule 10). Where a step says "tag", the agent prints suggested commands for you to run.

## Dependencies (all must be true before 2.1)
- Phase 1 gate passed; `scripts/verify_baseline_freeze.py` passes; you have created tag `baseline-v1` yourself.
- Step 0.5 done: `chosen_extractor` recorded (currently TBD) with SkillSpan dev results.
- Step 0.6 done: gold gap set annotated and adjudicated. After the 2026-12-26 deviation, Phase 2.3 uses a 50-row gold-dev sample labelled by both annotators, with kappa reported. Test-gold labelling, if done, is a later task of at most 50 rows.
- JobFit-JevBench preprocessed (PP-5); alias map approved (PP-3); `pricing.yaml` filled for both models.

## Principles
1. **Tune on dev only; touch test once.** Gap-method choice, hybrid parameters, thresholds, λ and weights are fixed on dev material. `configs/treatment_v1.yaml` is hashed before any test run and never changed afterwards.
2. **Same inputs and settings as Phase 1:** identical test pair ids, model (`gpt-6-luna`), `reasoning_effort`, temperature, N and per-question length limit from `configs/generation_common.yaml` (import it; do not override). Only `max_tokens` scales with the number of questions requested per call, using the same per-question cap.
3. **Scorer, classifier, judge and metrics code are the Phase 1 ones, unchanged** (assert hashes against `BASELINE_FREEZE.json`).
4. **Pre-register** arms, tuning protocol and primary comparisons in `docs/preregistration_phase2.md` before the test run. Ablations are exploratory; no best-of selection.
5. **Cache everything:** extraction once per document; gap matrices once per (pair, method); candidate pools once per (pair, pool-prompt); selection variants re-run offline on cached pools at $0.
6. **Fair information:** the treatment prompt uses structured fields, not the full CV/JD text, which is intended (that is the pipeline) but is a possible information-loss risk; report it as a limitation and keep evidence snippets in the matrix.
7. Phase 1 outputs, splits and metric definitions are read-only.

## Pre-registered arms
| Arm | Gap method | Gap-aware prompt | Budget | Redundancy filter | Selection |
|---|---|---|---|---|---|
| `treatment_full` | selected on dev (hypothesis: hybrid) | yes | yes | adaptive τ | competency-weighted MMR |
| `abl_gap_lexical` | lexical only | yes | yes | adaptive | CW-MMR |
| `abl_gap_embedding` | embedding only | yes | yes | adaptive | CW-MMR |
| `abl_gap_llm` | LLM only | yes | yes | adaptive | CW-MMR |
| `abl_no_gap_prompt` | none (generic prompt + budget) | no | yes | adaptive | CW-MMR (uniform weights) |
| `abl_fixed_threshold` | as full | yes | yes | fixed τ | CW-MMR |
| `abl_plain_mmr` | as full | yes | yes | adaptive | plain MMR |
| `abl_no_mmr` | as full | yes | yes | adaptive | greedy budget fill |
| `abl_no_budget` | as full | yes | no | adaptive | CW-MMR without quotas |
| `instructed_plus_filter` | none | no | no | adaptive | first N after filtering |

Candidate pools are generated once per distinct pool prompt: P_full (shared by full, fixed-threshold, plain-MMR, no-MMR), P_lex, P_emb, P_llm, P_nogap, P_nobudget, P_instructed. Pool size M = α·N per budget cell (default α = 2, config).

## Steps

| Step | What | Output | Gate |
|---|---|---|---|
| 2.0 | Preconditions + pre-registration | checklist, `docs/preregistration_phase2.md` | all dependencies green |
| 2.1 | Profile extraction (CV + JD → JSON) | profiles cache, validation report | schema-valid rate; CV spot-check |
| 2.2 | Gap methods implemented | `gap/` module + tests | all four methods run via one interface |
| 2.3 | Gap-method evaluation (dev) | tuned hybrid params, selected method | selection rule applied, recorded |
| 2.4 | Gap-aware prompt + candidate pool generator | prompt builder, pool cache | pool parse rate; token estimate |
| 2.5 | Competency budget layer | `diversity/budget.py` | budget tests, shortfall handling |
| 2.6 | Redundancy layer: calibration + filter | thresholds fixed/adaptive | calibration set labelled; thresholds frozen |
| 2.7 | Competency-weighted MMR + selectors | `diversity/mmr.py`, `select.py` | unit tests; λ/weights tuned on dev |
| 2.8 | Pipeline + arm configs + pilot (dev) | `treatment_v1.yaml`, pilot report | config hashed and frozen |
| 2.9 | Gap-method final evaluation (test-gold + JobFit) | gap results tables | run once |
| 2.10 | Full test run, all arms + 3-seed repeat | `p2-*` runs | all sets produced; failures logged |
| 2.11 | Scoring (Phase 1 scorer + judge) | metrics, judge scores | hashes match Phase 1 |
| 2.12 | Treatment analysis summary | summary, ablation deltas, cost overhead | descriptive only |
| 2.13 | Report section | `report.md` | every number has a run ID |
| 2.14 | Freeze + propose tag | `TREATMENT_FREEZE.json`, suggested commands | gate checklist |

Run IDs: `<ts>-p2-gapdev`, `-p2-gaptest`, `-p2-jobfit`, `-p2-pilot`, `-p2-tune-*`, `-p2-main`, `-p2-repeat`, `-p2-score`, `-p2-judge`.
```text
Serves: RO3 | Phase 2.14. No API calls. No git write commands (rule 10).
Write scripts/freeze_treatment.py -> experiments/TREATMENT_FREEZE.json (sha256 of configs, prompts, thresholds,
arm configs, calibration labels, gap/profile caches' manifests, every p2-* output, scorer hashes) and
scripts/verify_treatment_freeze.py. Verify Phase 1 freeze still passes. Walk the Phase 2 gate checklist in
docs/phase2_plan.md with evidence; update progress.md and costs.md (Phase 2 total vs cap). If every item is green,
end your reply with "Suggested git commands (not run)": commit message and tag treatment-v1. Do not start Phase 3.
```

## Phase 2 gate checklist
- [ ] Preregistration written before the test run; arm list matches the run
- [ ] Profiles validated; CV spot-check done
- [ ] Gap methods evaluated on dev-gold (selection recorded) and once on test-gold + JobFit test; ceilings reported
- [ ] Redundancy calibration labelled, thresholds (fixed and adaptive) derived and frozen; agreement reported
- [ ] λ and weights tuned on dev only; `treatment_v1` configs hashed before test run
- [ ] All arms produced for 200 test pairs; repeat 20 × 3 for `treatment_full`; failures reported
- [ ] Scoring used Phase 1 scorer/classifier/judge hashes unchanged
- [ ] Descriptive summary + ablation deltas + cost overhead done; report section written
- [ ] Phase 1 freeze still verifies; Phase 2 freeze verifies; Phase 2 cost within cap
- [ ] Suggested tag commands printed for you to run

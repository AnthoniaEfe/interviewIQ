# Gap-label annotation guidelines

Serves: RO1 | Phase 0.6.

These guidelines tell a human annotator how to label one job requirement against one CV. The labels are **STRENGTH**, **PARTIAL**, and **GAP**. They describe the candidate–requirement fit. They are not the pair-sampling tiers `strong` / `partial` / `weak`.

The examples below are **synthetic**. They are not copied from Djinni or any other project record.

## What you receive

Each human annotation task has at most 50 rows. The current gold task is a seeded sample of 50 requirements from the gold-dev pairs. Both annotators label the same 50 rows.

Each packet row contains:

- `pair_id`: anonymised pair identifier
- `requirement_id`: stable identifier for one job requirement
- `requirement_text`: the requirement wording
- `cv_text`: the anonymised CV
- blank `label`, `evidence_span`, and `added_by_annotator`

Do not try to infer a sampling tier or a model prediction. None is shown.

If a job requirement is missing from the packet, add a new row. Set `added_by_annotator` to `true`, invent a new `requirement_id` that starts with `added-`, copy the same `pair_id` and `cv_text`, and fill the label fields.

## Label definitions

**STRENGTH.** The CV shows clear, direct evidence that the candidate already has this requirement. The evidence can be a named tool, a matching responsibility, or a project that used the same skill at a comparable level.

**PARTIAL.** The CV shows related but incomplete evidence. Examples: a neighbouring technology, a shorter or junior use of the skill, a skill mentioned only as exposure, or a transferable duty that is not the same requirement.

**GAP.** The CV does not show the requirement, or it only mentions the topic as something the candidate wants to learn. Absence of evidence is a GAP, not a PARTIAL.

## Evidence

Copy a short span from the CV into `evidence_span` for STRENGTH and PARTIAL. For GAP, leave `evidence_span` blank unless a CV sentence explicitly shows the skill is missing or only desired.

Use the CV only. Do not use outside knowledge about employers, schools, or typical career paths.

## Worked examples

### Example 1 — STRENGTH, named technology

- Requirement: `Python`
- Synthetic CV: `Built data pipelines in Python and pandas for three years.`
- Label: `STRENGTH`
- Evidence: `Python`
- Why: the CV names the same technology and shows use, not only interest.

### Example 2 — STRENGTH, matching responsibility

- Requirement: `lead a small engineering team`
- Synthetic CV: `Led a team of four engineers delivering a billing service.`
- Label: `STRENGTH`
- Evidence: `Led a team of four engineers`
- Why: the CV shows the same leadership duty at a similar scale.

### Example 3 — PARTIAL, neighbouring tool

- Requirement: `Kubernetes`
- Synthetic CV: `Deployed services with Docker Compose on a single host.`
- Label: `PARTIAL`
- Evidence: `Docker Compose`
- Why: container experience is related, but the CV does not show Kubernetes.

### Example 4 — PARTIAL, limited depth

- Requirement: `five years of Java backend development`
- Synthetic CV: `Completed a six-month Java internship building REST endpoints.`
- Label: `PARTIAL`
- Evidence: `six-month Java internship`
- Why: the language matches, but the duration and level do not.

### Example 5 — GAP, no evidence

- Requirement: `Salesforce administration`
- Synthetic CV: `Frontend developer using React and TypeScript.`
- Label: `GAP`
- Evidence: ``
- Why: the CV never mentions Salesforce or an equivalent admin role.

### Example 6 — GAP, only a learning goal

- Requirement: `production incident response`
- Synthetic CV: `Want to learn on-call practices. Coursework in operating systems.`
- Label: `GAP`
- Evidence: `Want to learn on-call practices`
- Why: a wish to learn is not evidence that the candidate can already do the work.

## After labelling

Return the completed packet with every original `requirement_id` labelled. Do not change `pair_id`, `requirement_id`, `requirement_text`, or `cv_text` on original rows.

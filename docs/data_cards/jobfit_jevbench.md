# Data card: JobFit-JevBench

Serves: RO1, RO3 | Phase 0.2. Counts below were measured from `data/raw/jobfit_jevbench/` after download.

## Source and license
- Hugging Face: `gw0/jobfit-jevbench`
- Local copy: `data/raw/jobfit_jevbench/` (read-only)
- License: AGPL-3.0-or-later (dataset card). Job posts keep their source URLs and remain under the publishers' rights. The card says the corpus is for non-commercial ML research and demo use.
- CVs are synthetic. Job posts were collected from public Greenhouse, Lever, Ashby, and Workday pages.

## Layout and schema
```
questions.json
cvs/*.md
jobs/<company>/*.md
labels/{pairs,cvs,jobs,pairs_double,cvs_double,jobs_double}.jsonl
splits/{train,val,test,calib}.jsonl
```

- CV files are markdown. The inspected example includes a synthetic name, location, `example.com` email, phone, and LinkedIn path.
- Job files are markdown with YAML frontmatter keys `company`, `title`, `location`, `url`, `posted_at`.
- `questions.json` has 17 score questions. Pairwise (13): `skills_match`, `experience_level_match`, `domain_industry_relevance`, `education_qualifications_match`, `seniority_role_level_fit`, `career_trajectory_fit`, `responsibilities_overlap`, `location_work_arrangement_fit`, `soft_skills_match`, `recency_of_relevant_experience`, `overall_fit`, `interview_readiness`, `culture_company_alignment`. CV-only (2) and job-only (2) questions cover clarity and “likely LLM generated”.
- Pair labels store `<question>_score` and `<question>_confidence` on a 0–1 scale, plus `labeling_method`.
- Split files contain only `{cv, job}` paths; labels are joined on that pair.

Anonymised example rows:

1. CV path `cvs/[synthetic-id].md`: markdown with a Summary and Skills section; contact line uses an `example.com` address.
2. Job path `jobs/[company]/[date]-senior-full-stack-engineer-….md`: frontmatter title `Senior Full Stack Engineer, Integrations Cerner`, then an About / role description.

## Row counts
| artefact | count |
|---|---|
| CVs | 250 |
| job posts on disk | 404 |
| jobs that appear in `labels/pairs.jsonl` | 403 |
| companies | 59 |
| `labels/pairs.jsonl` | 5,000 |
| jobs per CV | 20 for every CV |
| `labels/cvs.jsonl` | 250 |
| `labels/jobs.jsonl` | 404 |
| `labels/pairs_double.jsonl` | 300 |
| `labels/cvs_double.jsonl` | 25 |
| `labels/jobs_double.jsonl` | 87 |
| split train / val / test / calib | 3,500 / 500 / 500 / 500 |

## Label provenance
Primary labels: LLM judge `claude-sonnet-5` (`labeling_method=llm-judge:claude-sonnet-5` on all 5,000 pairs).  
Double labels: second judge `claude-opus-5-5`.  
These are **not** human recruiter labels. `*_likely_llm_generated` is a model estimate, not ground truth.

## Null rates
On `labels/pairs.jsonl`, every inspected score, confidence, path, and `labeling_method` field had 0 nulls.

## Length distributions
CV markdown characters: min 1,067, median 2,755, max 3,831.  
Job markdown characters: min 854, median 5,552, max 16,537.  
`overall_fit_score` on the 5,000 pairs: min 0, p25 0, median 0.25, p75 0.375, max 1, mean 0.237.

## Quirks
- Pair construction (per the dataset README): 20 jobs per CV, half nearest by TF-IDF and half random, so labels are not all “no fit”. The release stores no per-pair nearest/random flag. Measured median overall fit is still low (0.25).
- Measured split sizes: train 175 CVs, val 25, test 25, calib 25. The four CV sets are pairwise disjoint. Jobs are shared among train, val, and calib. Test jobs do not appear in the other splits.
- One of the 404 job files is unused in the 5,000 labelled pairs: `jobs/xaira-therapeutics/20260915-biomedical-ai-research-engineer.md`.
- `cvs_double.jsonl` and `jobs_double.jsonl` omit the `*_likely_llm_generated` fields present in the primary CV/job label files.
- `questions.json` lists five ordinal criteria per question and maps those levels to 0, 0.25, 0.5, 0.75, 1. Measured pair scores already lie on [0, 1] but use a finer grid, including values such as 0.125 and 0.375. No pair score or confidence field is missing or null.
- The 300 double-rated pairs are a subset of the test split (9–18 pairs on each of the 25 test CVs). The second rater is `claude-opus-5-5`.
- Synthetic CVs still contain names, `example.com` emails, phones, and profile URLs. One CV uses the placeholder `[email protected]`. Job posts contain source URLs and some emails or phones. Later processing must not treat the text as already safe for LLM prompts.
- AGPL and third-party job-post rights are stricter than the MIT Djinni/SkillSpan licenses. Use here is research-only. This project reads the released files and does not copy dataset-repository code.

## Intended use in this thesis
Phase 2.1 aggregate fit check: compare a gap-derived score with JobFit pair labels, bootstrapping over CVs. Not a substitute for the Djinni generation experiment, and not a human gold set.

## Preprocessing summary (2026-12-22)
Measured by `scripts/prep_jobfit.py`. No LLM calls. Official splits were kept. No pairs were dropped. Inspect dump: `data/interim/jobfit_inspect.json`.

Join keys are the relative paths `cv` and `job`. Every one of the 5,000 labels maps to exactly one split pair and one document file. Test still has 25 distinct CVs.

Text rule: NFKC and mojibake repair, LF newlines, strip trailing spaces on each line, then strip the document. Markdown and job frontmatter are kept. PII was scanned and not rewritten. Regex hits with spaCy off: CVs 249 emails, 301 URLs, 89 phones, 1 messenger, plus 250 Markdown heading names and 1 `[email protected]` placeholder; jobs 109 emails, 1,309 URLs, 136 phones, 37 handles, 7 messengers. All 250 CVs and 404 jobs had at least one regex hit.

Processed table: `data/processed/jobfit_pairs.parquet` (5,000 rows). Stored dimensions are `skills_match`, `experience_level_match`, `responsibilities_overlap`, `soft_skills_match`, and `overall_fit`, each with a 0–1 copy. Because the original scores already lie on [0, 1], the copy equals the original. Second-rater columns are filled on 300 rows. `is_tfidf_nearest_pair` is null for every row. Bootstrap grouping key: `cv_id`.

Inter-rater agreement on the 300 double-rated pairs, from `data/processed/jobfit_agreement.json`. Quadratic weighted kappa uses the ordered unique scores observed for that dimension.

| dimension | Spearman | quadratic weighted kappa | exact agreement | MAE |
|---|---|---|---|---|
| skills_match | 0.894 | 0.854 | 0.403 | 0.088 |
| experience_level_match | 0.848 | 0.875 | 0.450 | 0.105 |
| responsibilities_overlap | 0.851 | 0.769 | 0.307 | 0.103 |
| soft_skills_match | 0.548 | 0.358 | 0.267 | 0.176 |
| overall_fit | 0.858 | 0.816 | 0.360 | 0.085 |

These agreement figures are the ceiling for any later method scored against the primary JobFit labels. Soft-skills agreement is clearly lower than the other stored dimensions. The labels remain LLM-judge scores, not human recruiter ratings.

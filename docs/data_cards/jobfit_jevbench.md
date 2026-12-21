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
- Pair construction (per the dataset card): 20 jobs per CV, half nearest by TF-IDF and half random, so labels are not all “no fit”. Measured median overall fit is still low (0.25).
- Measured split sizes: train 175 CVs, val 25, test 25, calib 25. Test CVs do not appear in train, val, or calib. Train and val CV sets are disjoint. Jobs are shared across splits.
- One of the 404 job files is unused in the 5,000 labelled pairs.
- `cvs_double.jsonl` does not repeat every column present in `cvs.jsonl`.
- Synthetic CVs still contain name-like and contact-like strings; later processing must not treat them as already safe for LLM prompts without checking the project anonymisation rule.
- AGPL and third-party job-post rights are stricter than the MIT Djinni/SkillSpan licenses. Use here is research-only.

## Intended use in this thesis
Phase 2.1 aggregate fit check: compare a gap-derived score with JobFit pair labels, bootstrapping over CVs. Not a substitute for the Djinni generation experiment, and not a human gold set.

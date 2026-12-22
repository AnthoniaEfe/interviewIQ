# Data card: Djinni English candidate profiles

Serves: RO1, RO3 | Phase 0.2. Counts below were measured from `data/raw/djinni_cv/` after download. No filtering or anonymisation was applied in this step.

## Source and license
- Hugging Face: `lang-uk/recruitment-dataset-candidate-profiles-english`
- Local copy: `data/raw/djinni_cv/` (read-only)
- License: MIT (dataset card)
- Citation: Drushchak and Romanyshyn, UNLP @ LREC-COLING 2024
- The publishers describe the CVs as anonymised. This project still treats `data/raw/` as sensitive and does not send raw text to an LLM until a later anonymisation step.

## Schema
| field | type | meaning |
|---|---|---|
| `Position` | string | Candidate headline / desired position |
| `Moreinfo` | string | Free-text candidate summary |
| `Looking For` | string | Job-search preferences; often missing |
| `Highlights` | string | Highlight bullets; often missing |
| `Primary Keyword` | string | Djinni role category (for example `Python`, `QA`) |
| `English Level` | string | Self-reported English level |
| `Experience Years` | float | Years of experience, capped at 11 in this dump |
| `CV` | string | Concatenated CV text |
| `CV_lang` | string | Language tag; all rows are `en` |
| `id` | string | UUID-like profile identifier |
| `__index_level_0__` | int | Original dataframe index from the publishers |

Anonymised example rows (identifiers shortened; free text truncated):

1. `id=50534b61…`, Position=`13 years of exp || Solidity, C#, JavaScript || CTO / VP / Tech Lead Full stack`, Primary Keyword=`Lead`, English Level=`fluent`, Experience Years=`11.0`, CV starts: `Landed a role of Director of Blockchain Development in a metaverse project…`
2. `id=f91fd6fb…`, Position=`2D animator`, Primary Keyword=`Other`, English Level=`pre`, Experience Years=`11.0`, Looking For=`null`, CV starts: `For this time I did more than 100 animation works…`

## Row counts
- 210,250 rows, 210,250 unique `id` values, 0 duplicate ids
- One Hugging Face split only: `train`

## Label provenance
There are no human skill-span or gap labels. `Primary Keyword`, `English Level`, and `Experience Years` are Djinni platform fields supplied with the profile.

## Null rates
| field | null or empty | rate |
|---|---|---|
| Looking For | 108,195 | 51.46% |
| Highlights | 104,721 | 49.81% |
| English Level | 485 | 0.23% |
| Primary Keyword | 43 | 0.02% |
| all other listed fields | 0 | 0% |

## Length distributions
Character length of `CV`: min 6, p25 454, median 751, p75 1,235, max 7,372, mean 944.4.  
Character length of `Position`: min 1, median 19, max 254.  
`Experience Years`: min 0, median 3, max 11, mean 3.84.

## Primary Keyword distribution
41 observed categories plus 43 missing values:

| Primary Keyword | count |
|---|---|
| JavaScript | 33,980 |
| QA | 25,089 |
| Design | 15,068 |
| Project Manager | 12,499 |
| Java | 11,463 |
| .NET | 9,388 |
| Marketing | 8,984 |
| Python | 7,588 |
| PHP | 6,947 |
| QA Automation | 5,756 |
| Other | 5,395 |
| Node.js | 4,896 |
| Recruiter | 4,865 |
| HR | 4,776 |
| Support | 4,597 |
| Business Analyst | 4,431 |
| DevOps | 4,120 |
| Product Manager | 4,048 |
| Sales | 3,784 |
| iOS | 3,200 |
| Android | 3,087 |
| C++ | 2,981 |
| Data Science | 2,571 |
| Artist | 2,542 |
| Lead | 2,373 |
| Data Analyst | 2,271 |
| Unity | 1,815 |
| Sysadmin | 1,528 |
| Ruby | 1,380 |
| Golang | 1,343 |
| SQL | 1,119 |
| Flutter | 1,118 |
| SEO | 875 |
| Data Engineer | 803 |
| Lead Generation | 799 |
| Security | 781 |
| Technical Writing | 687 |
| Salesforce | 380 |
| Scala | 364 |
| Scrum Master | 356 |
| Rust | 160 |
| *(missing)* | 43 |

English Level: upper 78,146; intermediate 64,915; fluent 43,102; pre 18,197; basic 5,269; missing 485; `no_english` 136.

## Quirks
- 21,195 CVs are shorter than the planned `min_cv_chars=300` filter; 180 are shorter than 50 characters. Filtering is deferred.
- `Experience Years` is capped at 11, so senior candidates pile up at the ceiling.
- A naive phone-like regular expression matched 12,368 CV texts. That pattern also matches years and version numbers, so it is **not** a verified phone count. An email pattern matched 0 CV texts. Residual identifiers may still be present.
- `CV` often repeats `Highlights` / `Moreinfo`.
- `__index_level_0__` is a publisher artefact, not a join key.

## Link to job descriptions
- CV `id` values do **not** overlap JD `id` values (intersection size 0).
- There is **no** application, match, or foreign-key table linking a candidate to a vacancy.
- Pairing later must be constructed (for example by `Primary Keyword` plus text similarity), not read from the release.

## Intended use in this thesis
Source of candidate profiles for constructed CV–JD pairs (RO1) and the controlled generation experiment (RO3). Not used as a skill-span gold set.

## Cleaning and anonymisation (Phase 0.3)
Measured from `data/processed/cleaning_report.json` after `scripts/clean_djinni.py`. Raw files were not modified. No LLM calls.

Approved IT `Primary Keyword` values (35): `.NET`, `Android`, `Block-chain`, `Business Analyst`, `C++`, `Data Analyst`, `Data Engineer`, `Data Science`, `DevOps`, `Flutter`, `Golang`, `iOS`, `Java`, `JavaScript`, `Lead`, `Node.js`, `PHP`, `Product Manager`, `Product Owner`, `Project Manager`, `Python`, `QA`, `QA Automation`, `React`, `Ruby`, `Rust`, `Salesforce`, `SAP`, `Scala`, `Scrum Master`, `Security`, `SQL`, `Sysadmin`, `Technical Writing`, `Unity`.

Non-IT values dropped: `Artist`, `Design`, `HR`, `Lead Generation`, `Marketing`, `Other`, `Recruiter`, `Sales`, `SEO`, `Support`.

| filter | rows dropped |
|---|---|
| `not_it_keyword` | 51,685 |
| `below_min_cv_chars` (`min_cv_chars=300`, measured on raw `CV`) | 16,798 |
| `missing_primary_keyword` | 43 |
| **kept** | **141,724** of 210,250 |

Processed columns: `id`, `cv_text`, `primary_keyword`, `experience_years`, `english_level`, `n_chars`, `source_id`. `source_id` is the original Djinni id and stays local. `n_chars` is the length of anonymised `cv_text`; some kept rows fall below 300 characters after URL/phone placeholders replace longer strings (minimum observed 161).

Anonymisation is deterministic regex replacement (`[EMAIL]`, `[PHONE]`, `[URL]`, `[HANDLE]`, `[NAME]`). After processing, the email/URL/`@handle` patterns used here matched 0 remaining CV texts. `[NAME]` appears in 797 kept CVs. spaCy is not installed, so unlabelled names in the body of a CV may remain. A 50-record seeded audit sample (25 CVs + 25 JDs, seed 42) is at `data/processed/pii_audit_sample.jsonl` for manual review.

## Step A inspection (raw table, 2026-12-22)
Measured from `data/raw/djinni_cv/` by `scripts/prep_djinni_cv.py --inspect`. No rows were dropped. No LLM calls. Full tables: `data/interim/djinni_cv_inspect.json`. Anonymised examples: `data/interim/djinni_cv_inspect_examples.json`.

- 210,250 rows, 210,250 unique `id` values, 0 exact duplicate `CV` texts (rate 0.0). Lexical-form hashes were also unique.
- Token counts use `cl100k_base` because `gpt-6-luna` has no registered tiktoken mapping. CV tokens: min 3, median 155, p95 472, p99 644, max 1,792.
- `CV_lang` is `en` on every row. A seeded detector sample of 2,000 CVs returned `en` 1,997, `fr` 2, `de` 1.
- A random 400-CV TF-IDF sample had maximum off-diagonal cosine 0.439. A one-token synthetic rewrite scored 0.876, so a 0.90 near-dup cutoff would miss light edits.

Proposed filters (not applied; waiting for approval): keep the previously approved 35 IT keywords; `min_cv_chars=300`; `cv_max_tokens=1024`; near-dup threshold `0.85`.

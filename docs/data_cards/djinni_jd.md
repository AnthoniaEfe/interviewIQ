# Data card: Djinni English job descriptions

Serves: RO1, RO3 | Phase 0.2. Counts below were measured from `data/raw/djinni_jd/` after download. No filtering was applied in this step.

## Source and license
- Hugging Face: `lang-uk/recruitment-dataset-job-descriptions-english`
- Local copy: `data/raw/djinni_jd/` (read-only)
- License: MIT (dataset card)
- Citation: Drushchak and Romanyshyn, UNLP @ LREC-COLING 2024

## Schema
| field | type | meaning |
|---|---|---|
| `Position` | string | Vacancy title |
| `Long Description` | string | Full job text |
| `Company Name` | string | Employer or agency name as published |
| `Exp Years` | string | Required experience bucket (`no_exp`, `1y`, `2y`, `3y`, `5y`) |
| `Primary Keyword` | string | Djinni role category |
| `English Level` | string | Required English level; sometimes missing |
| `Published` | string | Publication timestamp |
| `Long Description_lang` | string | Language tag; all rows are `en` |
| `id` | string | UUID-like vacancy identifier |
| `__index_level_0__` | int | Original dataframe index from the publishers |

Anonymised example rows (company replaced; text truncated):

1. `id=c0ca96e7…`, Position=`10 + Blockchain Nodes / Masternodes to set up`, Company Name=`[COMPANY]`, Primary Keyword=`Sysadmin`, Exp Years=`2y`, English Level=`intermediate`, Long Description starts: `*Requirements* We're looking for a long term collaboration…`
2. `id=ca98c09c…`, Position=`2014/02 Zoho CRM Developer`, Company Name=`[COMPANY]`, Primary Keyword=`Other`, Exp Years=`2y`, English Level=`null`, Long Description starts: `About project A USA client, publisher of news and information…`

## Row counts
- 141,897 rows, 141,897 unique `id` values, 0 duplicate ids
- One Hugging Face split only: `train`

## Label provenance
No skill-span or fit labels. `Primary Keyword`, `Exp Years`, and `English Level` are Djinni platform fields.

## Null rates
| field | null or empty | rate |
|---|---|---|
| English Level | 7,539 | 5.31% |
| all other listed fields | 0 | 0% |

## Length distributions
Character length of `Long Description`: min 51, p25 1,109, median 1,629, p75 2,284, max 12,578, mean 1,800.6.  
Character length of `Position`: min 2, median 24, max 215.

## Primary Keyword distribution
45 observed categories, no missing values:

| Primary Keyword | count |
|---|---|
| JavaScript | 17,903 |
| Java | 8,712 |
| DevOps | 7,979 |
| .NET | 7,826 |
| Other | 7,536 |
| QA Automation | 7,047 |
| Marketing | 6,933 |
| QA | 6,774 |
| Node.js | 6,416 |
| PHP | 5,740 |
| Python | 5,735 |
| Project Manager | 4,618 |
| HR | 4,063 |
| Design | 4,020 |
| Sales | 4,014 |
| C++ | 3,743 |
| Business Analyst | 3,679 |
| Support | 2,819 |
| Android | 2,651 |
| iOS | 2,398 |
| Data Science | 2,262 |
| Product Manager | 1,939 |
| Lead | 1,861 |
| Ruby | 1,834 |
| Golang | 1,747 |
| Sysadmin | 1,694 |
| SQL | 1,459 |
| Data Engineer | 1,451 |
| Unity | 1,165 |
| Lead Generation | 840 |
| Security | 830 |
| Data Analyst | 767 |
| Recruiter | 604 |
| Artist | 554 |
| Scala | 492 |
| Technical Writing | 426 |
| SEO | 423 |
| Flutter | 392 |
| Scrum Master | 231 |
| Salesforce | 165 |
| Rust | 151 |
| Block-chain | 1 |
| SAP | 1 |
| React | 1 |
| Product Owner | 1 |

`Exp Years`: 3y 49,996; 2y 36,150; 5y 27,772; 1y 22,007; no_exp 5,972.  
English Level: upper 66,948; intermediate 54,965; fluent 10,583; missing 7,539; pre 1,689; basic 173.

## Does the JD table have Primary Keyword / category?
**Yes.** The JD table has a `Primary Keyword` field with 45 category values and 0% missing. The CV table has the same field name with 41 categories plus 43 missing values.

All 41 CV categories also appear on JDs. Four JD-only categories exist, each with a single row: `Block-chain`, `SAP`, `React`, `Product Owner`. Category matching is therefore possible for almost every CV keyword, but it is a coarse bucket, not a unique vacancy key. Some titles disagree with the keyword (example from the public viewer: a Ruby vacancy tagged `Product Manager`).

## Is there any CV–JD link?
**No.** CV ids and JD ids are disjoint. The release contains two independent tables, not applications or recruiter matches.

## Quirks
- `Company Name` is identifying and must not be copied into processed files or prompts without a later anonymisation step.
- Some descriptions mix Ukrainian and English even though `Long Description_lang` is `en`.
- Rare keywords with count 1 should not drive stratified sampling.
- An email pattern matched 0 JD texts; this does not prove the texts are free of other identifiers.

## Intended use in this thesis
Source of job descriptions for constructed CV–JD pairs (RO1) and baseline/treatment generation (RO3).

## Cleaning and anonymisation (Phase 0.3)
Measured from `data/processed/cleaning_report.json`. The same approved IT keyword list as the CV card was used. Raw files were not modified. No LLM calls.

| filter | rows dropped |
|---|---|
| `not_it_keyword` | 31,806 |
| **kept** | **110,091** of 141,897 |

Processed columns: `id`, `jd_text`, `primary_keyword`, `experience_years`, `n_chars`, `source_id`. `jd_text` is `Position` plus `Long Description`. `Company Name` is not copied as a column; occurrences of that string in the text are replaced with `[COMPANY]` (24,529 kept JDs contain that placeholder). Email/URL/`@handle` patterns matched 0 remaining JD texts. `[NAME]` appears in 461 kept JDs. Residual unlabelled names remain a manual-audit item; see `data/processed/pii_audit_sample.jsonl`.

## Step A inspection (raw table, 2026-12-22)
Measured from `data/raw/djinni_jd/` by `scripts/prep_djinni_jd.py --inspect`. No rows were dropped. No LLM calls. Full tables: `data/interim/djinni_jd_inspect.json`. Anonymised examples: `data/interim/djinni_jd_inspect_examples.json`.

- 141,897 rows, 141,897 unique `id` values. Exact duplicate `Long Description` texts: 0. Same `Company Name` + `Position`: 14,035 extra rows (possible reposts with changed text).
- Description characters: min 51, median 1,629, p95 3,636, max 12,578. Combined `Position` + description tokens (`cl100k_base`): median 321, p95 701, p99 956, max 4,016.
- Markup: 40 HTML-tag JDs, 63,214 Markdown-bold JDs, 79,771 JDs with bullet lines, 261 HTML-entity JDs.
- Common headings include `Responsibilities:`, `Requirements:`, `**We offer:**`, `Will be a plus:`, and `Nice to have:`. 12,401 JDs had no inspect-lexicon heading.
- `Long Description_lang` is `en` on every row. 11,238 descriptions contain Cyrillic. A seeded detector sample of 2,000 returned `en` 1,999 and `uk` 1. Non-IT keywords: 31,806.
- A random 400-JD TF-IDF sample had maximum cosine 0.897 between two different SQL vacancies that share boilerplate, not identical text.

Proposed rules (not applied; waiting for approval) are listed in the Step A reply: heading lexicon after markup strip, boilerplate exclusion from `jd_text_llm`, `jd_max_tokens=1536`, near-dup threshold `0.92`, plus company+title repost collapsing.

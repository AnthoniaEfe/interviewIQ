# Data card: SkillSpan

Serves: RO1 | Phase 0.2. Counts below were measured from `data/raw/skillspan/` after download.

## Source and license
- The task asked for a user-supplied GitHub URL. None was included, so the official release was used: `https://github.com/kris927b/SkillSpan` (NAACL 2022).
- Local copy: `data/raw/skillspan/` (read-only), including `LICENSE`, `README.md`, `conll/`, and `json/`.
- Repository license: MIT (`LICENSE` file, copyright 2023 Mike Zhang).
- Paper note: only HOUSE and TECH subsets are released. TECH comes from StackOverflow job posts, which the paper describes as CC BY-SA. HOUSE is a de-identified in-house / public-agency subset. BIG was not released.
- Citation: Zhang, Jensen, Sonniks, and Plank, NAACL 2022.

## Format
Two parallel releases of the same annotations:

1. **JSON Lines** in `json/{train,dev,test}.json`. Each line is one sentence:
   - `idx`: job-posting id; **restarts at 1 in every split**
   - `tokens`: token list
   - `tags_skill`: BIO tags using `B`, `I`, `O` (no `-Skill` suffix)
   - `tags_knowledge`: BIO tags using `B`, `I`, `O`
   - `source`: `house` or `tech`
2. **CoNLL** in `conll/skillspan_{house,tech}_{train,dev,test}.conll`. Columns: token, skill tag, knowledge tag. Tags are `B-Skill` / `I-Skill` / `O` and `B-Knowledge` / `I-Knowledge` / `O`. Sentences are separated by blank lines.

Anonymised example JSON rows (already de-identified by the publishers):

1. `{"idx": 1, "tokens": ["Business", "to", "Business", "Information", "Technology", "Web", "Technology"], "tags_skill": ["O","O","O","O","O","O","O"], "tags_knowledge": ["B","I","I","B","I","B","I"], "source": "tech"}`
2. `{"idx": 1, "tokens": ["docker", "agile", "selenium", "circleci", "jenkins"], "tags_skill": ["O","O","O","O","O"], "tags_knowledge": ["B","B","B","B","B"], "source": "tech"}`

Placeholder tokens such as `<ORGANIZATION>`, `<LOCATION>`, and `<ADDRESS>` appear in the released text.

## Which label schemes and splits exist?
**Label schemes**
- Skill spans (soft / hard skills as competences) in BIO.
- Knowledge spans (tools, languages, technologies) in BIO.
- Two surface encodings of the same scheme: compact `B`/`I`/`O` in JSON, and typed `B-Skill` / `B-Knowledge` in CoNLL.

**Splits**
- Combined JSON: `train`, `dev`, `test`.
- Source-specific CoNLL: HOUSE × {train, dev, test} and TECH × {train, dev, test}.

## Row counts
JSON sentences:

| split | sentences | unique `idx` | house | tech | skill spans (`B`) | knowledge spans (`B`) |
|---|---|---|---|---|---|---|
| train | 4,800 | 140 | 1,667 | 3,133 | 2,221 | 2,969 |
| dev | 3,174 | 58 | 1,018 | 2,156 | 1,070 | 1,093 |
| test | 3,569 | 65 | 1,283 | 2,286 | 1,090 | 1,174 |
| total | 11,543 | — | 3,968 | 7,575 | 4,381 | 5,236 |

CoNLL sentences / tokens:

| file | sentences | tokens |
|---|---|---|
| house_train | 1,668 | 36,986 |
| house_dev | 1,019 | 19,172 |
| house_test | 1,221 | 21,923 |
| tech_train | 3,133 | 56,485 |
| tech_dev | 2,156 | 20,901 |
| tech_test | 2,349 | 20,885 |

JSON total 11,543 vs CoNLL total 11,546. The public paper headline of 14.5K sentences includes the unreleased BIG subset.

## Label provenance
Domain-expert span annotations following guidelines derived from ESCO examples. Labels mark span type (skill vs knowledge), not ESCO codes and not CV–JD gap labels.

## Null rates
JSON rows have no null fields in the inspected files. Every sentence has equally long `tokens`, `tags_skill`, and `tags_knowledge` lists.

## Length distributions
JSON tokens per sentence: train min 1 / median 14 / max 748; dev min 1 / median 10 / max 80; test min 1 / median 9 / max 149. The train maximum of 748 tokens is an outlier sentence, not a whole job post.

## Quirks
- `idx` is not unique across splits.
- The authors reported that `dev` contains 58 job postings rather than the expected 60.
- JSON vs CoNLL sentence counts differ slightly: HOUSE dev 1,018 vs 1,019; TECH test 2,286 vs 2,349. Later evaluation must pick one format and stick to it. This project will prefer JSON for loading and treat CoNLL as the archival source.
- Tags in JSON omit the `-Skill` / `-Knowledge` suffix, so a naive string match against CoNLL tags will fail.
- Skill tags are denser in `I` than knowledge tags, because skill spans are often multi-token.

## Intended use in this thesis
Phase 0.3 skill-extraction validation (span/token F1). Not a source of CVs, and not a CV–JD gap gold set.

## Preprocessing summary (2026-12-22)
Measured by `scripts/prep_skillspan.py` from the official JSON splits. No sentences were dropped, deduplicated, or filtered. No LLM calls. Inspect dump: `data/interim/skillspan_inspect.json`.

JSON remains the conversion source. CoNLL sentence counts are still one higher for HOUSE train/dev and TECH test.

| split | sentences | house | tech | tokens | SKILL spans | KNOWLEDGE spans | avg SKILL len | avg KNOWLEDGE len | duplicate extras |
|---|---|---|---|---|---|---|---|---|---|
| train | 4,800 | 1,667 | 3,133 | 93,453 | 2,221 | 2,969 | 4.53 | 1.87 | 848 |
| dev | 3,174 | 1,018 | 2,156 | 40,057 | 1,070 | 1,093 | 4.55 | 1.84 | 563 |
| test | 3,569 | 1,283 | 2,286 | 42,786 | 1,091 | 1,174 | 3.87 | 1.78 | 899 |

Same-type spans do not nest, because BIO is flat. Cross-type nesting exists: a KNOWLEDGE span can sit inside a SKILL span (train 162, dev 49, test 17). Partial cross-type overlaps: train 2, dev 1, test 0. Tokens labelled in both layers: train 347, dev 106, test 34.

The test split contains one orphan skill `I` tag (`testing` in “software testing and development”). Conversion treats that `I` as a span start, which is why test SKILL spans are 1,091 rather than the 1,090 `B` count on the data card above.

Odd tokens include bullets (`•`, `\x95`), arrows (`☞`), control characters (`\x1a`), zero-width joiners, and mojibake apostrophes (`world\x92s`). They were kept.

Detokenisation rule: join tokens with a single ASCII space. Example: `Senior QA Engineer ( m/f/d ) <ORGANIZATION>`. All 9,618 converted spans passed `text[start:end] == span text`.

Outputs: `data/processed/skillspan_{train,dev,test}.jsonl`, train-only `skillspan_lexicon.json` (3,709 normalised entries), `skillspan_dev_slice50.jsonl` (seed 42), and `skillspan.manifest.json`.

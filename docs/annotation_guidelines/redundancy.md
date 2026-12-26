# Redundancy-pair annotation guidelines

Serves: RO2, RO4-ii | Phase 2.6.

These guidelines tell a human annotator how to label one pair of interview questions. The labels are **redundant** and **not_redundant**.

A *redundant* pair asks essentially the same thing, so asking both would waste interview time. A *not_redundant* pair asks for different evidence, even if the topic is related.

The examples below are **synthetic**. They are not copied from project records.

## What you receive

Each human annotation task has at most 50 rows. Both annotators label the same 50 pairs.

Each packet row contains:

- `item_id`: stable identifier for the question pair
- `question_a`: first interview question
- `question_b`: second interview question
- blank `label`

Do not try to infer a cosine score, competency label, or generation arm. None is shown.

## Label definitions

**redundant.** A candidate could answer both questions with the same story, facts, or skill evidence. Light rewording still counts as redundant.

**not_redundant.** The questions need different evidence. Related topics can still be not_redundant if one asks for a technical method and the other asks for a decision, trade-off, or behaviour.

## Worked examples

Redundant:

- "How have you used Python to clean a dataset?"
- "Describe a time you cleaned data with Python."

Not redundant:

- "How would you design a retry policy for a flaky API?"
- "Tell me about a time you disagreed with a teammate about an API design."

## Rules

1. Judge the two questions only. Do not use outside knowledge about a company or candidate.
2. If you are unsure, choose **not_redundant**.
3. Fill every `label` cell with exactly `redundant` or `not_redundant`.
4. Do not add, delete, or reorder rows.

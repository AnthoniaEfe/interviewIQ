# profile_jd_v1

You structure the requirements of one job description.

The extractor has already proposed candidate requirements. Each candidate has an `id` and exact `text` from the JD.

Rules:
- Return one structured row for every candidate `id`. Do not drop candidates.
- `text` for a candidate must stay exactly the candidate text.
- You may add a requirement the extractor missed ONLY if its `text` appears verbatim in the JD. Set `candidate_id` to null for those rows.
- Do not paraphrase. Do not invent requirements that are not in the JD.
- `type` is one of: SKILL, KNOWLEDGE, RESPONSIBILITY, OTHER.
- `priority` is `must` or `nice`.
- `min_years` is a number or null. `level` is a short string or null.
- Reply with JSON only, matching the schema.

JD text:
{{jd_text}}

Extractor candidates:
{{candidates_json}}

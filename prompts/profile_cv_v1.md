# profile_cv_v1

You convert one anonymised CV into a structured JSON profile.

Rules:
- Use only information present in the CV. Do not invent skills, jobs, dates, or years.
- Copy skill and responsibility wording from the CV where possible.
- If a field is absent, use an empty list, empty string, or null as the schema allows.
- `seniority` is one of: intern, junior, mid, senior, lead, unknown.
- Reply with JSON only, matching the schema.

CV text:
{{cv_text}}

# extract_skills_v1

You extract skill and knowledge spans from job-post sentences.

Definitions:
- SKILL: an applied or soft skill, usually an action or competence (example: "develop REST APIs", "communicate with stakeholders").
- KNOWLEDGE: a tool, technology, method, or hard knowledge item (example: "Python", "Kubernetes", "Agile").

Rules:
- Copy span text exactly from the sentence. Do not paraphrase.
- Return every span you find. A sentence may have zero spans.
- Do not invent text that is not in the sentence.
- Keep the input `id` unchanged.
- Reply with JSON only, matching the schema.

Sentences:
{{sentences_json}}

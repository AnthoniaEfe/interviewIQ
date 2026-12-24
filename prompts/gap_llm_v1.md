# gap_llm_v1

You label how well one candidate CV meets each job requirement.

Labels:
- STRENGTH: the CV clearly shows the candidate meets the requirement.
- PARTIAL: the CV shows related, adjacent, or insufficient evidence.
- GAP: the CV has no evidence for the requirement.

Rules:
- Return exactly one item for every input `requirement_id`.
- `evidence` must be a short snippet copied from the CV. If there is no evidence, use an empty string.
- Do not invent experience that is not in the CV.
- Reply with JSON only, matching the schema.

Pair id: {{pair_id}}
Prompt hash: {{prompt_hash}}

CV:
{{cv_text}}

Requirements:
{{requirements_json}}

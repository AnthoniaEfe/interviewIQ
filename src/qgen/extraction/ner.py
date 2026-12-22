"""Public SkillSpan NER extractor. Inference only; nothing is trained here.

Serves: RO1 | Phase 0.5.

The official SkillSpan release publishes two JobBERT token-classification
models: ``jjzha/jobbert_skill_extraction`` (SKILL) and
``jjzha/jobbert_knowledge_extraction`` (KNOWLEDGE). Each model tags B/I/O.
If the current interpreter cannot import transformers, a helper interpreter
may run the same checkpoints.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from qgen.extraction.normalise import clean_spans
from qgen.extraction.schema import Span

DEFAULT_SKILL_MODEL = "jjzha/jobbert_skill_extraction"
DEFAULT_KNOWLEDGE_MODEL = "jjzha/jobbert_knowledge_extraction"


def bio_tags_to_spans(text: str, offsets: Sequence[tuple[int, int]], tags: Sequence[str], span_type: str) -> list[Span]:
    """Convert B/I/O tags aligned to character offsets into spans."""
    spans: list[Span] = []
    start: int | None = None
    end: int | None = None
    for (tok_start, tok_end), tag in zip(offsets, tags):
        if tok_start == tok_end:
            continue
        label = str(tag).upper()
        if label.startswith("B"):
            if start is not None and end is not None:
                spans.append(Span(text=text[start:end], start=start, end=end, type=span_type))
            start, end = tok_start, tok_end
        elif label.startswith("I") and start is not None:
            end = tok_end
        else:
            if start is not None and end is not None:
                spans.append(Span(text=text[start:end], start=start, end=end, type=span_type))
            start, end = None, None
    if start is not None and end is not None:
        spans.append(Span(text=text[start:end], start=start, end=end, type=span_type))
    return spans


class NerExtractor:
    """Run one or both official SkillSpan JobBERT taggers and merge their spans."""

    name = "ner"

    def __init__(
        self,
        *,
        skill_model: str = DEFAULT_SKILL_MODEL,
        knowledge_model: str = DEFAULT_KNOWLEDGE_MODEL,
        helper_python: str | None = None,
        helper_script: Path | None = None,
        tasks: tuple[str, ...] = ("skill", "knowledge"),
        name: str | None = None,
    ) -> None:
        allowed = {"skill", "knowledge"}
        cleaned = tuple(task for task in tasks if task in allowed)
        if not cleaned:
            raise ValueError("NerExtractor needs task 'skill' and/or 'knowledge'.")
        self.skill_model = skill_model
        self.knowledge_model = knowledge_model
        self.helper_python = helper_python
        self.helper_script = helper_script
        self.tasks = cleaned
        self.name = name or ("ner" if cleaned == ("skill", "knowledge") else f"ner_{cleaned[0]}")
        self._pipelines: dict[str, Any] | None = None

    def extract(self, sentences: Sequence[Mapping[str, Any]]) -> list[list[Span]]:
        texts = ["" if row.get("text") is None else str(row["text"]) for row in sentences]
        if self.helper_python and self.helper_script:
            raw = self._extract_subprocess(texts)
        else:
            raw = self._extract_inprocess(texts)
        results: list[list[Span]] = []
        for sentence, spans in zip(sentences, raw):
            text = "" if sentence.get("text") is None else str(sentence["text"])
            parsed = [Span(**item) if isinstance(item, dict) else item for item in spans]
            results.append(clean_spans(text, parsed, sentence.get("tokens")))
        return results

    def _load_pipelines(self) -> dict[str, Any]:
        if self._pipelines is not None:
            return self._pipelines
        from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline

        loaded = {}
        model_for = {"skill": self.skill_model, "knowledge": self.knowledge_model}
        for key in self.tasks:
            model_name = model_for[key]
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForTokenClassification.from_pretrained(model_name)
            loaded[key] = pipeline(
                "token-classification",
                model=model,
                tokenizer=tokenizer,
                aggregation_strategy="none",
            )
        self._pipelines = loaded
        return loaded

    def _extract_inprocess(self, texts: Sequence[str]) -> list[list[dict[str, Any]]]:
        pipes = self._load_pipelines()
        output: list[list[dict[str, Any]]] = []
        for text in texts:
            spans: list[Span] = []
            for key in self.tasks:
                span_type = "SKILL" if key == "skill" else "KNOWLEDGE"
                tagged = pipes[key](text)
                offsets = [(int(item["start"]), int(item["end"])) for item in tagged]
                tags = [str(item["entity"]) for item in tagged]
                spans.extend(bio_tags_to_spans(text, offsets, tags, span_type))
            output.append([span.as_dict() for span in spans])
        return output

    def _extract_subprocess(self, texts: Sequence[str]) -> list[list[dict[str, Any]]]:
        assert self.helper_python and self.helper_script
        with tempfile.TemporaryDirectory() as tmp:
            input_path = Path(tmp) / "texts.json"
            output_path = Path(tmp) / "spans.json"
            input_path.write_text(json.dumps(list(texts), ensure_ascii=False), encoding="utf-8")
            result = subprocess.run(
                [
                    self.helper_python,
                    str(self.helper_script),
                    "--skill-model",
                    self.skill_model,
                    "--knowledge-model",
                    self.knowledge_model,
                    "--tasks",
                    ",".join(self.tasks),
                    "--input",
                    str(input_path),
                    "--output",
                    str(output_path),
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            if result.returncode != 0:
                raise RuntimeError(
                    "NER helper failed:\n" + (result.stderr or result.stdout or f"exit {result.returncode}")
                )
            payload = json.loads(output_path.read_text(encoding="utf-8"))
            if not isinstance(payload, list):
                raise RuntimeError("NER helper did not return a list of span lists.")
            return payload


def make_ner_extractor(
    *,
    project_root: Path,
    skill_model: str = DEFAULT_SKILL_MODEL,
    knowledge_model: str = DEFAULT_KNOWLEDGE_MODEL,
    tasks: tuple[str, ...] = ("skill", "knowledge"),
    name: str | None = None,
) -> NerExtractor:
    """Prefer in-process transformers; otherwise use QGEN_NER_PYTHON."""
    try:
        import transformers  # noqa: F401
        import torch  # noqa: F401

        return NerExtractor(
            skill_model=skill_model,
            knowledge_model=knowledge_model,
            tasks=tasks,
            name=name,
        )
    except ImportError:
        python_executable = os.environ.get("QGEN_NER_PYTHON") or os.environ.get("QGEN_EMBED_PYTHON")
        if not python_executable:
            raise RuntimeError(
                "transformers/torch are not installed in this interpreter. "
                "Install them in the project venv, or set QGEN_NER_PYTHON to a "
                "local interpreter that already has those packages."
            ) from None
        helper = project_root / "scripts" / "ner_skillspan.py"
        if not helper.is_file():
            raise RuntimeError(f"NER helper not found: {helper}")
        return NerExtractor(
            skill_model=skill_model,
            knowledge_model=knowledge_model,
            helper_python=python_executable,
            helper_script=helper,
            tasks=tasks,
            name=name,
        )

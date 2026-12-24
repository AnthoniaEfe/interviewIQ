"""Evaluation metrics. Serves: RO1, RO3."""

from typing import Any

__all__ = ["bootstrap_ci", "score_sentences"]


def __getattr__(name: str) -> Any:
    """Load SkillSpan helpers only when they are requested.

    Hash-only freeze verification imports this package. It must not require
    NumPy or the rest of the scientific stack.
    """
    if name in __all__:
        from qgen.evaluation.skillspan_eval import bootstrap_ci, score_sentences

        mapping = {"bootstrap_ci": bootstrap_ci, "score_sentences": score_sentences}
        return mapping[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

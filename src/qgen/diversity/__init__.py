"""Diversity and anti-redundancy layer. Serves: RO2, RO4."""

from qgen.diversity.budget import (
    BudgetError,
    CompetencyBudget,
    allocate,
    apply_budget,
    compliance_report,
)
from qgen.diversity.mmr import mmr_score
from qgen.diversity.redundancy import EmbeddingCache, RedundancyFilter
from qgen.diversity.select import MMR, CompetencyWeightedMMR, GreedyBudget, SelectionError

__all__ = [
    "MMR",
    "BudgetError",
    "CompetencyBudget",
    "CompetencyWeightedMMR",
    "EmbeddingCache",
    "GreedyBudget",
    "RedundancyFilter",
    "SelectionError",
    "allocate",
    "apply_budget",
    "compliance_report",
    "mmr_score",
]

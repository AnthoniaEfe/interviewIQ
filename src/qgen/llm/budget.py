"""Abort LLM calls that would exceed the configured USD caps.

Serves: RO3 | Phase 0.1.

A *budget cap* is a hard USD ceiling. Before every paid call the wrapper adds
an upper-bound estimate of that call to spend already recorded for this run and
this phase. If either the per-run cap or the phase cap would be exceeded, the
call is refused. Caps themselves come from configs/budget.yaml and may not be TBD.
"""

from __future__ import annotations

import threading

from qgen.config import BudgetSettings, ConfigError


class BudgetExceededError(RuntimeError):
    """Raised when a pending call would exceed a run or phase USD cap."""


class BudgetGuard:
    """Tracks run spend and refuses calls that would cross a cap."""

    def __init__(
        self,
        settings: BudgetSettings,
        *,
        phase: str,
        phase_already_spent_usd: float,
    ) -> None:
        if phase not in settings.phase_caps:
            raise ConfigError(
                f"Phase {phase!r} has no cap in configs/budget.yaml phase_caps "
                f"(known: {sorted(settings.phase_caps)})."
            )
        self.settings = settings
        self.phase = phase
        self.phase_already_spent_usd = float(phase_already_spent_usd)
        self.run_spent_usd = 0.0
        self.reserved_usd = 0.0
        self._lock = threading.Lock()

    @property
    def phase_cap(self) -> float:
        return self.settings.phase_caps[self.phase]

    @property
    def per_run_cap(self) -> float:
        return self.settings.per_run_cap

    def remaining_run_usd(self) -> float:
        return self.per_run_cap - self.run_spent_usd

    def remaining_phase_usd(self) -> float:
        return self.phase_cap - (self.phase_already_spent_usd + self.run_spent_usd)

    def check_before_call(self, estimated_cost_usd: float, *, reserve: bool = False) -> None:
        """Raise BudgetExceededError if this estimate would cross either cap."""
        with self._lock:
            projected_run = self.run_spent_usd + self.reserved_usd + estimated_cost_usd
            projected_phase = self.phase_already_spent_usd + projected_run
            if projected_run > self.per_run_cap:
                raise BudgetExceededError(
                    f"Aborting: this call would raise run spend to ${projected_run:.6f}, "
                    f"above per_run_cap ${self.per_run_cap:.6f}."
                )
            if projected_phase > self.phase_cap:
                raise BudgetExceededError(
                    f"Aborting: this call would raise phase {self.phase} spend to "
                    f"${projected_phase:.6f}, above phase cap ${self.phase_cap:.6f}."
                )
            if reserve:
                self.reserved_usd += float(estimated_cost_usd)

    def release_reservation(self, estimated_cost_usd: float) -> None:
        with self._lock:
            self.reserved_usd = max(0.0, self.reserved_usd - float(estimated_cost_usd))

    def record_spend(self, cost_usd: float) -> None:
        with self._lock:
            self.run_spent_usd += float(cost_usd)

    def dry_run_report(self, estimated_cost_usd: float) -> str:
        """Human-readable comparison of a dry-run estimate against both caps."""
        return (
            f"Dry-run estimate: ${estimated_cost_usd:.6f} {self.settings.currency}\n"
            f"Per-run cap: ${self.per_run_cap:.6f} "
            f"(remaining ${self.remaining_run_usd():.6f})\n"
            f"Phase {self.phase} cap: ${self.phase_cap:.6f} "
            f"(already spent ${self.phase_already_spent_usd:.6f}, "
            f"remaining ${self.remaining_phase_usd():.6f})"
        )

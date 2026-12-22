"""Paired tests, effect sizes, bootstrap intervals, and Holm correction.

Serves: RO3, RO4 | Phase 0.7.

A *paired test* compares two arms on the same CV-JD pairs. Use a paired t-test
when the pair differences are roughly symmetric; otherwise use Wilcoxon
signed-rank, which compares ranks of those differences.

*Cohen's d* is the mean paired difference divided by its standard deviation.
*Rank-biserial r* is a Wilcoxon effect size: +1 means every pair favours the
first arm.

A *bootstrap 95% CI* resamples pairs with replacement. The seed is fixed and
the default draw count is 10,000.

*Holm-Bonferroni* adjusts a family of p-values so that testing several metrics
does not inflate false positives.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

DEFAULT_BOOTSTRAP_DRAWS = 10_000
DEFAULT_BOOTSTRAP_SEED = 42


class StatsError(ValueError):
    """Raised when a statistical input is too small or malformed."""


def _as_array(values: Sequence[float], name: str) -> np.ndarray:
    array = np.asarray(list(values), dtype=float)
    if array.ndim != 1 or array.size == 0:
        raise StatsError(f"{name} must be a non-empty 1-D sequence.")
    return array


def _paired_diffs(left: Sequence[float], right: Sequence[float]) -> np.ndarray:
    a = _as_array(left, "left")
    b = _as_array(right, "right")
    if a.size != b.size:
        raise StatsError("Paired tests need equally long sequences.")
    if a.size < 2:
        raise StatsError("Paired tests need at least two pairs.")
    return a - b


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function (modified Lentz)."""
    max_iter = 200
    eps = 3.0e-14
    fpmin = 1.0e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for step in range(1, max_iter + 1):
        even = 2 * step
        aa = step * (b - step) * x / ((qam + even) * (a + even))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + step) * (qab + step) * x / ((a + even) * (qap + even))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            return h
    raise StatsError("Incomplete-beta continued fraction did not converge.")


def _betai(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_two_tailed_p(t_stat: float, df: float) -> float:
    """Two-tailed Student-t p-value without SciPy."""
    if df <= 0:
        raise StatsError("Student-t degrees of freedom must be positive.")
    x = df / (df + t_stat * t_stat)
    return float(_betai(0.5 * df, 0.5, x))


def paired_t_test(left: Sequence[float], right: Sequence[float]) -> dict[str, float]:
    """Paired t-test of ``left - right``. Serves: RO3."""
    diffs = _paired_diffs(left, right)
    mean = float(np.mean(diffs))
    sd = float(np.std(diffs, ddof=1))
    n = int(diffs.size)
    if sd == 0.0:
        t_stat = 0.0 if mean == 0.0 else math.copysign(math.inf, mean)
        p_value = 1.0 if mean == 0.0 else 0.0
    else:
        t_stat = mean / (sd / math.sqrt(n))
        p_value = student_t_two_tailed_p(t_stat, n - 1)
    return {"n": float(n), "mean_diff": mean, "t": float(t_stat), "df": float(n - 1), "p_value": float(p_value)}


def _average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=float)
    index = 0
    while index < values.size:
        end = index
        while end + 1 < values.size and values[order[end + 1]] == values[order[index]]:
            end += 1
        average = 0.5 * (index + end) + 1.0
        ranks[order[index : end + 1]] = average
        index = end + 1
    return ranks


def wilcoxon_signed_rank(left: Sequence[float], right: Sequence[float]) -> dict[str, float]:
    """Wilcoxon signed-rank test of ``left - right``. Serves: RO3."""
    diffs = _paired_diffs(left, right)
    nonzero = diffs[diffs != 0.0]
    n = int(nonzero.size)
    if n == 0:
        return {"n": 0.0, "w_plus": 0.0, "w_minus": 0.0, "z": 0.0, "p_value": 1.0}
    ranks = _average_ranks(np.abs(nonzero))
    w_plus = float(np.sum(ranks[nonzero > 0.0]))
    w_minus = float(np.sum(ranks[nonzero < 0.0]))
    expected = n * (n + 1) / 4.0
    variance = n * (n + 1) * (2 * n + 1) / 24.0
    if variance == 0.0:
        z = 0.0
        p_value = 1.0
    else:
        z = (w_plus - expected) / math.sqrt(variance)
        # Two-tailed normal approximation; conservative enough for Phase 0 fixtures.
        p_value = float(math.erfc(abs(z) / math.sqrt(2.0)))
    return {
        "n": float(n),
        "w_plus": w_plus,
        "w_minus": w_minus,
        "z": float(z),
        "p_value": float(min(1.0, p_value)),
    }


def cohens_d_paired(left: Sequence[float], right: Sequence[float]) -> float:
    """Paired Cohen's d = mean(diff) / sd(diff). Serves: RO3."""
    diffs = _paired_diffs(left, right)
    sd = float(np.std(diffs, ddof=1))
    if sd == 0.0:
        return 0.0 if float(np.mean(diffs)) == 0.0 else math.copysign(math.inf, float(np.mean(diffs)))
    return float(np.mean(diffs) / sd)


def rank_biserial(left: Sequence[float], right: Sequence[float]) -> float:
    """Wilcoxon rank-biserial correlation. Serves: RO3."""
    result = wilcoxon_signed_rank(left, right)
    n = result["n"]
    if n == 0:
        return 0.0
    total = n * (n + 1) / 2.0
    return float((result["w_plus"] - result["w_minus"]) / total)


def bootstrap_ci(
    values: Sequence[float],
    *,
    statistic: Callable[[np.ndarray], float] | None = None,
    n_draws: int = DEFAULT_BOOTSTRAP_DRAWS,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Seeded percentile bootstrap CI. Serves: RO3. Default draws are 10,000."""
    array = _as_array(values, "values")
    if n_draws < 10_000:
        raise StatsError("Bootstrap CIs must use at least 10,000 draws.")
    stat = statistic or (lambda sample: float(np.mean(sample)))
    rng = np.random.default_rng(seed)
    draws = np.empty(n_draws, dtype=float)
    n = array.size
    for index in range(n_draws):
        sample = array[rng.integers(0, n, size=n)]
        draws[index] = float(stat(sample))
    low = float(np.quantile(draws, alpha / 2.0))
    high = float(np.quantile(draws, 1.0 - alpha / 2.0))
    return {
        "estimate": float(stat(array)),
        "ci_low": low,
        "ci_high": high,
        "n_draws": float(n_draws),
        "seed": float(seed),
    }


def holm_bonferroni(p_values: Sequence[float], alpha: float = 0.05) -> list[dict[str, Any]]:
    """Holm-Bonferroni adjustment. Serves: RO3."""
    values = [float(p) for p in p_values]
    if not values:
        raise StatsError("Holm correction needs at least one p-value.")
    if any(p < 0.0 or p > 1.0 for p in values):
        raise StatsError("p-values must lie in [0, 1].")
    m = len(values)
    order = sorted(range(m), key=lambda index: (values[index], index))
    adjusted = [0.0] * m
    running = 0.0
    for rank, index in enumerate(order):
        candidate = min(1.0, (m - rank) * values[index])
        running = max(running, candidate)
        adjusted[index] = running
    reject_so_far = True
    rejected = [False] * m
    for rank, index in enumerate(order):
        threshold = alpha / (m - rank)
        if reject_so_far and values[index] <= threshold:
            rejected[index] = True
        else:
            reject_so_far = False
    return [
        {
            "p_value": values[index],
            "p_adjusted": adjusted[index],
            "reject": rejected[index],
        }
        for index in range(m)
    ]


def cohens_kappa(labels_a: Sequence[str], labels_b: Sequence[str]) -> float:
    """Cohen's kappa for two aligned categorical sequences. Serves: RO3."""
    if len(labels_a) != len(labels_b):
        raise StatsError("Kappa requires equally long label lists.")
    n = len(labels_a)
    if n == 0:
        raise StatsError("Kappa requires at least one item.")
    agree = sum(left == right for left, right in zip(labels_a, labels_b))
    observed = agree / n
    labels = sorted(set(labels_a) | set(labels_b))
    expected = 0.0
    for label in labels:
        expected += (sum(item == label for item in labels_a) / n) * (
            sum(item == label for item in labels_b) / n
        )
    if expected == 1.0:
        return 1.0 if observed == 1.0 else 0.0
    return float((observed - expected) / (1.0 - expected))

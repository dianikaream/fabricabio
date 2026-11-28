"""Agreement metrics for validation, in plain numpy.

Spearman rank correlation is the headline metric: simulated per-residue
flexibility and experimental flexibility live on different scales, but a good
force field should at least get the *ordering* of residues right.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def rankdata(values) -> np.ndarray:
    """1-based ranks, with tied values given the average of their ranks."""
    a = np.asarray(values, dtype=float)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a))
    ranks[order] = np.arange(1, len(a) + 1)
    sorted_a = a[order]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sorted_a[j + 1] == sorted_a[i]:
            j += 1
        if j > i:
            ranks[order[i : j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    return ranks


def _check(x, y) -> tuple[np.ndarray, np.ndarray]:
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError(f"need two 1-D arrays of equal length, got {x.shape} and {y.shape}")
    if len(x) < 3:
        raise ValueError("need at least 3 points")
    return x, y


def pearson(x, y) -> float:
    x, y = _check(x, y)
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        raise ValueError("correlation is undefined when one input is constant")
    return float(np.corrcoef(x, y)[0, 1])


def spearman(x, y) -> float:
    x, y = _check(x, y)
    return pearson(rankdata(x), rankdata(y))


def bootstrap_ci(
    x,
    y,
    statistic: Callable = spearman,
    n_boot: int = 2000,
    level: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap interval, resampling residues with replacement.

    This captures uncertainty from having only n residues. It does NOT capture
    simulation sampling error; that is what the replicate seeds are for.
    """
    x, y = _check(x, y)
    rng = np.random.default_rng(seed)
    n = len(x)
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        try:
            stats.append(statistic(x[idx], y[idx]))
        except ValueError:  # a resample with constant values; skip it
            continue
    if len(stats) < n_boot // 2:
        raise ValueError("too many degenerate bootstrap resamples")
    tail = (1.0 - level) / 2.0 * 100.0
    low, high = np.percentile(stats, [tail, 100.0 - tail])
    return float(low), float(high)

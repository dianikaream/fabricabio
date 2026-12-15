"""Calibration checks (Milestone 2): do reported uncertainties match observed errors?

Everything here is pure numpy and works on plain arrays of
(predicted, std, observed), so it can check any node that reports a one-sigma
uncertainty: the surrogate's per-residue RMSF std today, an error bar tomorrow.

    calibration_metrics(predicted, std, observed)
        accuracy (RMSE, MAE, bias, Pearson, Spearman) and calibration:
        fraction of errors within 1 and 2 sigma (a well-calibrated Gaussian gives
        0.683 and 0.954), z = error / std statistics (mean ~0, std ~1 when
        calibrated), the RMS ratio |error| / std, the rank correlation between std
        and |error| (does a larger std actually flag a larger error?) and a
        reliability table (std bins against the observed RMSE in each bin).

    std_scale_factor(...)    the factor k so that k * std covers 68.3% of the errors
                              (k > 1: std too small, overconfident; k < 1: too large).

    suggest_std_threshold(std, abs_error, tolerance)
        the largest std level t such that the residues the model reports with
        std <= t have an observed RMSE within tolerance: a data-driven "trust the
        surrogate below this" level. None if no level qualifies.

    suggest_accept_threshold(scores, errors, tolerance)
        the same idea on per-node normalized scores (the policy's signal values):
        the largest score s such that every node scored <= s had an error within
        tolerance. None if not even the most confident node qualifies.

Sample sizes travel with every result: a threshold fitted on a dozen structures
is evidence, not a law, and the reports say so.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

# Two-sided Gaussian coverage at 1 and 2 sigma.
GAUSSIAN_1SIGMA = 0.6826894921370859
GAUSSIAN_2SIGMA = 0.9544997361036416


def _arrays(*values: Sequence[float]) -> list[np.ndarray]:
    arrays = [np.asarray(v, dtype=float).ravel() for v in values]
    n = len(arrays[0])
    if any(len(a) != n for a in arrays):
        raise ValueError("inputs must have the same length")
    if n < 2:
        raise ValueError("need at least 2 points")
    if not all(np.isfinite(a).all() for a in arrays):
        raise ValueError("inputs must be finite")
    return arrays


def _rank(x: np.ndarray) -> np.ndarray:
    """Average ranks (ties share their mean rank), 0-based."""
    order = np.argsort(x, kind="stable")
    ranks = np.empty(len(x))
    ranks[order] = np.arange(len(x), dtype=float)
    for value in np.unique(x):
        tied = x == value
        if tied.sum() > 1:
            ranks[tied] = ranks[tied].mean()
    return ranks


def pearson(a: Sequence[float], b: Sequence[float]) -> float | None:
    """Pearson correlation, or None when either side is constant."""
    x, y = _arrays(a, b)
    sx, sy = x.std(), y.std()
    if sx == 0 or sy == 0:
        return None
    return float(np.mean((x - x.mean()) * (y - y.mean())) / (sx * sy))


def spearman(a: Sequence[float], b: Sequence[float]) -> float | None:
    x, y = _arrays(a, b)
    return pearson(_rank(x), _rank(y))


@dataclass(frozen=True)
class ReliabilityBin:
    """One std bin: is the observed error as large as the std said it would be?"""

    std_low: float
    std_high: float
    count: int
    mean_std: float
    rms_std: float
    observed_rmse: float  # compare with rms_std: equal when calibrated
    mean_abs_error: float


def reliability_bins(
    std: Sequence[float], error: Sequence[float], n_bins: int = 5
) -> list[ReliabilityBin]:
    """Equal-count bins of std (quantiles), each with its observed RMSE.

    error: signed or absolute errors (only their size is used).
    """
    if n_bins < 1:
        raise ValueError("n_bins must be at least 1")
    s, e = _arrays(std, error)
    order = np.argsort(s, kind="stable")
    bins = []
    for chunk in np.array_split(order, min(n_bins, len(s))):
        if len(chunk) == 0:
            continue
        cs, ce = s[chunk], np.abs(e[chunk])
        bins.append(ReliabilityBin(
            std_low=float(cs.min()), std_high=float(cs.max()), count=int(len(chunk)),
            mean_std=float(cs.mean()), rms_std=float(np.sqrt(np.mean(cs**2))),
            observed_rmse=float(np.sqrt(np.mean(ce**2))), mean_abs_error=float(ce.mean()),
        ))
    return bins


def std_scale_factor(predicted: Sequence[float], std: Sequence[float],
                     observed: Sequence[float], coverage: float = GAUSSIAN_1SIGMA) -> float:
    """k such that |observed - predicted| <= k * std for a fraction `coverage` of points."""
    if not 0 < coverage < 1:
        raise ValueError("coverage must be in (0, 1)")
    p, s, o = _arrays(predicted, std, observed)
    if (s <= 0).any():
        raise ValueError("std must be positive")
    return float(np.quantile(np.abs(o - p) / s, coverage))


@dataclass(frozen=True)
class CalibrationMetrics:
    n: int
    rmse: float
    mae: float
    bias: float  # mean(predicted - observed)
    pearson: float | None
    spearman: float | None
    mean_std: float
    rms_std: float
    frac_within_1sigma: float  # calibrated Gaussian: 0.683
    frac_within_2sigma: float  # calibrated Gaussian: 0.954
    z_mean: float  # z = (observed - predicted) / std
    z_std: float  # 1 when calibrated; > 1 overconfident, < 1 underconfident
    z_quantiles: dict[str, float]  # 5th, 25th, 50th, 75th, 95th percentiles
    rms_error_over_std: float  # sqrt(mean(z^2)); 1 when calibrated
    scale_factor_68: float  # std_scale_factor at 68.3% coverage
    std_error_spearman: float | None  # rank correlation of std with |error|
    reliability: list[ReliabilityBin] = field(default_factory=list)

    @property
    def verdict(self) -> str:
        """A plain-words reading of the 1-sigma coverage (not a statistical test)."""
        f = self.frac_within_1sigma
        if f < GAUSSIAN_1SIGMA - 0.15:
            return "overconfident (std too small)"
        if f > GAUSSIAN_1SIGMA + 0.15:
            return "underconfident (std too large)"
        return "roughly calibrated at 1 sigma"

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["verdict"] = self.verdict
        out["gaussian_reference"] = {"within_1sigma": GAUSSIAN_1SIGMA,
                                     "within_2sigma": GAUSSIAN_2SIGMA}
        return out


def calibration_metrics(
    predicted: Sequence[float], std: Sequence[float], observed: Sequence[float],
    n_bins: int = 5,
) -> CalibrationMetrics:
    """Accuracy and calibration of predictions that come with a one-sigma std."""
    p, s, o = _arrays(predicted, std, observed)
    if (s <= 0).any():
        raise ValueError("std must be positive")
    err = o - p
    z = err / s
    q = np.quantile(z, [0.05, 0.25, 0.5, 0.75, 0.95])
    return CalibrationMetrics(
        n=len(p),
        rmse=float(np.sqrt(np.mean(err**2))),
        mae=float(np.mean(np.abs(err))),
        bias=float(np.mean(p - o)),
        pearson=pearson(p, o),
        spearman=spearman(p, o),
        mean_std=float(s.mean()),
        rms_std=float(np.sqrt(np.mean(s**2))),
        frac_within_1sigma=float(np.mean(np.abs(z) <= 1.0)),
        frac_within_2sigma=float(np.mean(np.abs(z) <= 2.0)),
        z_mean=float(z.mean()),
        z_std=float(z.std(ddof=1)),
        z_quantiles={k: float(v) for k, v in zip(("p05", "p25", "p50", "p75", "p95"), q,
                                                 strict=True)},
        rms_error_over_std=float(np.sqrt(np.mean(z**2))),
        scale_factor_68=float(np.quantile(np.abs(z), GAUSSIAN_1SIGMA)),
        std_error_spearman=spearman(s, np.abs(err)),
        reliability=reliability_bins(s, err, n_bins),
    )


@dataclass(frozen=True)
class ThresholdSuggestion:
    """A data-driven threshold, with the evidence behind it."""

    threshold: float | None  # None: no level met the tolerance
    tolerance: float
    covered: int  # points at or below the threshold
    n: int
    observed_error_below: float | None  # RMSE (or max error) of the covered points
    rule: str

    @property
    def coverage(self) -> float:
        return self.covered / self.n if self.n else 0.0

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["coverage"] = self.coverage
        return out


def suggest_std_threshold(
    std: Sequence[float], error: Sequence[float], tolerance: float, min_count: int = 10
) -> ThresholdSuggestion:
    """Largest std t such that points with std <= t have observed RMSE <= tolerance.

    Scans the sorted std values; needs at least min_count points below t so a
    handful of lucky residues cannot set the level.
    """
    if tolerance <= 0:
        raise ValueError("tolerance must be positive")
    if min_count < 1:
        raise ValueError("min_count must be at least 1")
    s, e = _arrays(std, error)
    order = np.argsort(s, kind="stable")
    s_sorted, e2 = s[order], np.abs(e[order]) ** 2
    running = np.sqrt(np.cumsum(e2) / np.arange(1, len(s) + 1))
    best: int | None = None
    for i in range(len(s)):
        # only cut between distinct std values, so "std <= t" selects exactly i+1 points
        if i + 1 < len(s) and s_sorted[i + 1] == s_sorted[i]:
            continue
        if i + 1 >= min_count and running[i] <= tolerance:
            best = i
    rule = (f"largest std t with RMSE(|error| for std <= t) <= {tolerance:g}, "
            f"at least {min_count} points")
    if best is None:
        return ThresholdSuggestion(None, tolerance, 0, len(s), None, rule)
    return ThresholdSuggestion(float(s_sorted[best]), tolerance, best + 1, len(s),
                               float(running[best]), rule)


def suggest_accept_threshold(
    scores: Sequence[float], errors: Sequence[float], tolerance: float
) -> ThresholdSuggestion:
    """Largest normalized score s such that EVERY node scored <= s had error <= tolerance.

    scores: per node, the policy signal value (0..1) the controller compares with
    ThresholdPolicy.accept; errors: per node, the observed error (e.g. per-structure
    RMSE against held-out MD). Strict on purpose: one bad node below s rules s out.
    """
    if tolerance <= 0:
        raise ValueError("tolerance must be positive")
    sc, er = _arrays(scores, errors)
    order = np.argsort(sc, kind="stable")
    sc, er = sc[order], np.abs(er[order])
    best: int | None = None
    for i in range(len(sc)):
        if er[: i + 1].max() > tolerance:
            break
        if i + 1 < len(sc) and sc[i + 1] == sc[i]:
            continue
        best = i
    rule = f"largest score s with every node scored <= s having error <= {tolerance:g}"
    if best is None:
        return ThresholdSuggestion(None, tolerance, 0, len(sc), None, rule)
    return ThresholdSuggestion(float(sc[best]), tolerance, best + 1, len(sc),
                               float(er[: best + 1].max()), rule)

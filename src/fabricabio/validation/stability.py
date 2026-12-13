"""Stability validation: predicted ddG vs experiment (GB1, Nisthal et al. 2019).

Metrics on the non-censored benchmark mutants that were predicted:
  * Spearman and Pearson with 95% bootstrap intervals (over mutants). Rank
    agreement is scale-free, so it is meaningful even for raw, uncalibrated
    scores.
  * Leave-one-out linear calibration ddG = a * raw + b: each mutant is
    predicted by a fit to all the others; the LOO RMSE / MAE are honest
    out-of-sample errors and become the model error bar
    (Calibration.model_rmse_kcal).
  * Error-bar coverage: fraction of experiments inside the predicted 1-sigma
    and 2-sigma intervals (about 68% / 95% if the error bars are calibrated).
  * Sign accuracy on clearly stabilizing / destabilizing mutants (|ddG| > 0.5).

Criteria are fixed in validation/stability_criteria.json BEFORE running.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .metrics import bootstrap_ci, pearson, spearman


@dataclass(frozen=True)
class BenchmarkEntry:
    mutation: str
    position: int
    ddg_kcal: float  # positive = destabilizing
    sd_kcal: float | None
    censored: bool
    rosetta: float | None


def load_benchmark(path: str | Path) -> list[BenchmarkEntry]:
    with Path(path).open(newline="") as f:
        rows = csv.DictReader(line for line in f if line.strip() and not line.startswith("#"))
        return [
            BenchmarkEntry(
                mutation=r["mutation"],
                position=int(r["position"]),
                ddg_kcal=float(r["ddg_kcal"]),
                sd_kcal=float(r["sd_kcal"]) if r["sd_kcal"] else None,
                censored=r["censored"] == "1",
                rosetta=float(r["rosetta_somemin_ddg"]) if r["rosetta_somemin_ddg"] else None,
            )
            for r in rows
        ]


def select_subset(
    entries: list[BenchmarkEntry], n: int, seed: int = 0, exclude_proline: bool = True
) -> list[BenchmarkEntry]:
    """Deterministic, stratified subset: sort usable mutants by experimental
    ddG, cut into n equal bins, pick one per bin at random (fixed seed), so
    the subset spans the measured range. Censored values are excluded, and by
    default so are mutations to or from proline (a template side-chain rebuild
    cannot model the backbone change)."""
    usable = [e for e in entries if not e.censored]
    if exclude_proline:
        usable = [e for e in usable if "P" not in (e.mutation[0], e.mutation[-1])]
    usable.sort(key=lambda e: (e.ddg_kcal, e.mutation))
    if n > len(usable):
        raise ValueError(f"asked for {n} mutants, only {len(usable)} usable")
    rng = np.random.default_rng(seed)
    bins = np.array_split(np.arange(len(usable)), n)
    return [usable[int(rng.choice(b))] for b in bins]


def loo_calibration(raw, experiment) -> tuple[np.ndarray, float, float]:
    """Leave-one-out predictions of a linear fit, plus the full-data (slope, intercept)."""
    x, y = np.asarray(raw, float), np.asarray(experiment, float)
    if len(x) < 4:
        raise ValueError("need at least 4 points to calibrate")
    loo = np.empty_like(y)
    for i in range(len(x)):
        keep = np.arange(len(x)) != i
        slope, intercept = np.polyfit(x[keep], y[keep], 1)
        loo[i] = slope * x[i] + intercept
    slope, intercept = np.polyfit(x, y, 1)
    return loo, float(slope), float(intercept)


@dataclass(frozen=True)
class StabilityScore:
    label: str
    n: int
    spearman: float
    spearman_ci: tuple[float, float]
    pearson: float
    pearson_ci: tuple[float, float]
    loo_rmse_kcal: float | None = None
    loo_mae_kcal: float | None = None
    slope: float | None = None
    intercept: float | None = None
    coverage_1sigma: float | None = None
    coverage_2sigma: float | None = None
    sign_accuracy: float | None = None


def score(label: str, predicted, experiment, sigma=None, calibrate: bool = True) -> StabilityScore:
    """Score predictions (raw or kcal/mol) against experimental ddG."""
    x, y = np.asarray(predicted, float), np.asarray(experiment, float)
    rho, r = spearman(x, y), pearson(x, y)
    rho_ci = bootstrap_ci(x, y, spearman)
    r_ci = bootstrap_ci(x, y, pearson)
    out = dict(label=label, n=len(x), spearman=rho, spearman_ci=rho_ci, pearson=r, pearson_ci=r_ci)
    if calibrate and len(x) >= 4:
        loo, slope, intercept = loo_calibration(x, y)
        err = loo - y
        out.update(
            loo_rmse_kcal=float(np.sqrt(np.mean(err**2))),
            loo_mae_kcal=float(np.mean(np.abs(err))),
            slope=slope,
            intercept=intercept,
        )
        clear = np.abs(y) > 0.5
        if clear.any():
            out["sign_accuracy"] = float(np.mean(np.sign(loo[clear]) == np.sign(y[clear])))
        if sigma is not None:
            # Calibrated error bar per mutant: slope-scaled sampling sigma (+) LOO RMSE.
            s = np.hypot(abs(slope) * np.asarray(sigma, float), out["loo_rmse_kcal"])
            out["coverage_1sigma"] = float(np.mean(np.abs(err) <= s))
            out["coverage_2sigma"] = float(np.mean(np.abs(err) <= 2 * s))
    return StabilityScore(**out)


@dataclass(frozen=True)
class StabilityCriteria:
    min_spearman: float
    min_n: int

    @classmethod
    def from_json(cls, path: str | Path) -> StabilityCriteria:
        data = json.loads(Path(path).read_text())
        return cls(float(data["min_spearman"]), int(data["min_n"]))


def judge(result: StabilityScore, criteria: StabilityCriteria) -> tuple[bool, list[str]]:
    reasons = []
    if result.n < criteria.min_n:
        reasons.append(f"only {result.n} mutants scored, need {criteria.min_n}")
    if not math.isfinite(result.spearman) or result.spearman < criteria.min_spearman:
        reasons.append(f"Spearman {result.spearman:.2f} below the minimum {criteria.min_spearman:.2f}")
    return (not reasons, reasons)


def write_report(path: str | Path, scores: list[StabilityScore], extra: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"scores": [asdict(s) for s in scores], **(extra or {})}, indent=1))

"""Stability node: wild-type MD + mutant MD -> folding ddG with an error bar.

    ddG = dG_fold(mutant) - dG_fold(wild type), kcal/mol, POSITIVE = DESTABILIZING

Error bar, reported in kcal/mol (value.sigma_kcal) and folded into the graph's
0-1 uncertainty:

* sampling: bootstrap over the estimator's per-snapshot energy differences
  (resampling each group independently), scaled by the calibration slope;
* model: the cross-validated RMSE of the calibration against experiment, when a
  calibration is supplied (validation/gb1_stability_calibration.json, written by
  scripts/validate_gb1_stability.py). Without a calibration the value is the
  estimator's RAW score (arbitrary scale) and the node says so.

Graph uncertainty = max(upstream uncertainties, sigma / (sigma + 1 kcal/mol)),
i.e. 0.5 at a 1 kcal/mol error bar. A display convention, not a probability.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..backends.stability_base import StabilityEstimator
from ..engine import Feature, Result
from ..fidelity.signals import SIGNALS_META_KEY, error_bar_signal, signals_to_meta
from .md import MDData
from .sequence import parse_mutation

SIGMA_SCALE_KCAL = 1.0


@dataclass(frozen=True)
class Calibration:
    """ddG = slope * raw + intercept; model_rmse_kcal from cross-validation."""

    slope: float
    intercept: float
    model_rmse_kcal: float
    source: str = ""

    def to_params(self) -> dict[str, Any]:
        return {
            "slope": round(self.slope, 6),
            "intercept": round(self.intercept, 6),
            "model_rmse_kcal": round(self.model_rmse_kcal, 6),
            "source": self.source,
        }


@dataclass(frozen=True)
class StabilityData:
    mutations: tuple[str, ...]
    ddg_kcal: float  # calibrated if calibrated, else equal to raw_ddg
    sigma_kcal: float  # 1-sigma total error bar (sampling + model when known)
    sampling_sigma_kcal: float
    model_sigma_kcal: float | None  # None = unknown (no calibration)
    raw_ddg: float  # estimator's own scale
    calibrated: bool
    estimator: str

    @property
    def interval_95(self) -> tuple[float, float]:
        return (self.ddg_kcal - 1.96 * self.sigma_kcal, self.ddg_kcal + 1.96 * self.sigma_kcal)


def bootstrap_sigma(
    estimator: StabilityEstimator, samples: dict[str, Any], n_boot: int = 500, seed: int = 0
) -> float:
    rng = np.random.default_rng(seed)
    arrays = {k: np.asarray(v, dtype=float) for k, v in samples.items()}
    if any(len(a) < 2 for a in arrays.values()):
        return float("nan")
    stats = []
    for _ in range(n_boot):
        resampled = {k: a[rng.integers(0, len(a), len(a))] for k, a in arrays.items()}
        stats.append(estimator.combine(resampled))
    return float(np.std(stats, ddof=1))


def _identity(estimator: StabilityEstimator) -> dict[str, Any]:
    return {"name": estimator.name, "version": estimator.version, "config": estimator.config()}


def stability_feature(
    name: str,
    wild_type_md: Feature,
    mutant_md: Feature,
    mutations: list[str],
    estimator: StabilityEstimator,
    calibration: Calibration | None = None,
) -> Feature:
    parsed = sorted((parse_mutation(m) for m in mutations), key=lambda t: t[1])
    if not parsed:
        raise ValueError("at least one mutation is required")
    canonical = [f"{w}{p}{n}" for w, p, n in parsed]

    def compute(params: dict[str, Any], upstream: list[Result]) -> Result:
        wt, mut = upstream
        for label, r in (("wild-type", wt), ("mutant", mut)):
            if not isinstance(r.value, MDData):
                raise TypeError(f"{label} input must be an md node")
            if not r.value.snapshots:
                raise ValueError(
                    f"{label} MD saved no all-atom snapshots; give the MD backend n_snapshots > 0"
                )
        estimate = estimator.estimate(wt.value.snapshots, mut.value.snapshots, canonical)
        raw_sigma = bootstrap_sigma(estimator, estimate.samples)
        if not math.isfinite(raw_sigma):
            raw_sigma = abs(estimate.raw_ddg_kcal)  # too few samples: be pessimistic

        if calibration is not None:
            ddg = calibration.slope * estimate.raw_ddg_kcal + calibration.intercept
            sampling = abs(calibration.slope) * raw_sigma
            model = calibration.model_rmse_kcal
            sigma = math.hypot(sampling, model)
        else:
            ddg, sampling, model, sigma = estimate.raw_ddg_kcal, raw_sigma, None, raw_sigma

        value = StabilityData(
            mutations=tuple(canonical),
            ddg_kcal=float(ddg),
            sigma_kcal=float(sigma),
            sampling_sigma_kcal=float(sampling),
            model_sigma_kcal=model,
            raw_ddg=float(estimate.raw_ddg_kcal),
            calibrated=calibration is not None,
            estimator=estimator.name,
        )
        mapped = sigma / (sigma + SIGMA_SCALE_KCAL)
        meta = {
            "estimator": _identity(estimator),
            "estimate": dict(estimate.meta),
            "n_samples": {k: len(v) for k, v in estimate.samples.items()},
            "convention": "ddG = dG_fold(mut) - dG_fold(wt); positive = destabilizing",
        }
        meta[SIGNALS_META_KEY] = signals_to_meta(
            [
                error_bar_signal(
                    value.sigma_kcal,
                    SIGMA_SCALE_KCAL,
                    "kcal/mol",
                    estimator.name,
                    calibrated=value.calibrated,
                    details={
                        "sampling_sigma_kcal": value.sampling_sigma_kcal,
                        "model_sigma_kcal": value.model_sigma_kcal,
                    },
                )
            ]
        )
        if calibration is None:
            meta["warning"] = (
                "uncalibrated: value is the estimator's raw score, not kcal/mol; "
                "the error bar covers sampling only"
            )
        else:
            meta["calibration"] = calibration.to_params()
        return Result(
            value=value,
            uncertainty=min(1.0, max(wt.uncertainty, mut.uncertainty, mapped)),
            fidelity=estimator.name if calibration else f"{estimator.name}-raw",
            meta=meta,
        )

    params: dict[str, Any] = {"mutations": canonical, "estimator": _identity(estimator)}
    if calibration is not None:
        params["calibration"] = calibration.to_params()
    return Feature(name, "stability", compute, params=params, inputs=[wild_type_md, mutant_md])

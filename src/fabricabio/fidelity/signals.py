"""Uncertainty signals: the inputs of the adaptive fidelity controller.

A node's Result.uncertainty is one number. The controller needs to know WHY a
result is uncertain, because the right response differs: a low-confidence
structure is not fixed by more MD, while an unconverged MD run is. So each node
can carry a list of UncertaintySignal objects, one per source of doubt.

Every signal has:
    kind        which source of doubt (SignalKind)
    value       normalized to [0, 1] on the same scale as Result.uncertainty
                (0 = no doubt, 1 = no information)
    raw         the signal in its native units (pLDDT, angstrom, kcal/mol, ...)
    units       what raw is measured in
    source      the node or backend that produced it
    calibrated  False unless the normalization was checked against observed
                errors. Every builder below returns False except error bars that
                include a fitted calibration RMSE. Treat the rest as heuristics.
    per_residue optional per-residue values in [0, 1] (for colouring and, later,
                click-to-refine)
    details     plain-JSON extras (thresholds, counts, the inputs used)

Builders take primitives so that feature modules can call them without import
cycles. They only repackage numbers the pipeline already computes; none of
them invents a metric.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

# Result.meta key under which nodes store their signals (as plain dicts, so the
# disk cache can hold them).
SIGNALS_META_KEY = "uncertainty_signals"

# AlphaFold/Boltz convention: below 70 is "low confidence", below 50 "very low".
LOW_PLDDT = 70.0


class SignalKind(StrEnum):
    STRUCTURE_CONFIDENCE = "structure_confidence"  # pLDDT from the folding model
    ENSEMBLE_DISAGREEMENT = "ensemble_disagreement"  # spread across replicas, seeds or models
    MD_CONVERGENCE = "md_convergence"  # split-half drift + sampling-length floor
    PREDICTIVE_SPREAD = "predictive_spread"  # a surrogate's own predictive std
    ERROR_BAR = "error_bar"  # an estimator's reported sigma (bootstrap, +model RMSE)
    ENVIRONMENTAL_VARIANCE = "environmental_variance"  # irreducible biological/environmental spread
    GENETIC_EFFECT_UNCERTAINTY = "genetic_effect_uncertainty"  # published locus effect-size SE
    MODEL_SCOPE_CAVEAT = "model_scope_caveat"  # parametric template approximation caveat


@dataclass(frozen=True)
class UncertaintySignal:
    kind: SignalKind
    value: float
    raw: float
    units: str
    source: str
    calibrated: bool = False
    per_residue: tuple[float, ...] | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.kind, SignalKind):
            object.__setattr__(self, "kind", SignalKind(self.kind))
        # Negated chain so NaN is rejected too.
        if not 0.0 <= self.value <= 1.0:
            raise ValueError(f"signal value must be in [0, 1], got {self.value!r}")
        if not math.isfinite(self.raw):
            raise ValueError(f"signal raw value must be finite, got {self.raw!r}")
        if self.per_residue is not None and not all(0.0 <= v <= 1.0 for v in self.per_residue):
            raise ValueError("per-residue signal values must be in [0, 1]")

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "value": float(self.value),
            "raw": float(self.raw),
            "units": self.units,
            "source": self.source,
            "calibrated": bool(self.calibrated),
            "per_residue": None if self.per_residue is None else list(self.per_residue),
            "details": dict(self.details),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> UncertaintySignal:
        per_residue = data.get("per_residue")
        return cls(
            kind=SignalKind(data["kind"]),
            value=float(data["value"]),
            raw=float(data["raw"]),
            units=str(data["units"]),
            source=str(data["source"]),
            calibrated=bool(data.get("calibrated", False)),
            per_residue=None if per_residue is None else tuple(float(v) for v in per_residue),
            details=dict(data.get("details", {})),
        )


def signals_to_meta(signals: Iterable[UncertaintySignal]) -> list[dict[str, Any]]:
    """Plain-JSON form for Result.meta[SIGNALS_META_KEY]."""
    return [s.to_dict() for s in signals]


def _clip(x: float) -> float:
    return min(1.0, max(0.0, float(x)))


# -- builders -----------------------------------------------------------------------------


def plddt_signal(
    plddt: Sequence[float], source: str, capped_positions: Sequence[int] = ()
) -> UncertaintySignal:
    """Structure confidence from per-residue pLDDT (0-100).

    value = 1 - mean(pLDDT)/100, the same mapping the structure node already uses
    for its uncertainty. capped_positions: 0-based residues whose pLDDT was
    capped rather than predicted (mutant side-chain rebuilds); recorded so the
    controller can tell real confidence from a placeholder.
    """
    if not plddt:
        raise ValueError("pLDDT must not be empty")
    values = [float(p) for p in plddt]
    if not all(0.0 <= p <= 100.0 for p in values):
        raise ValueError("pLDDT must be in 0-100")
    mean = sum(values) / len(values)
    details: dict[str, Any] = {
        "n_residues": len(values),
        "min_plddt": min(values),
        "fraction_below_70": sum(p < LOW_PLDDT for p in values) / len(values),
    }
    if capped_positions:
        details["capped_positions"] = sorted(int(i) for i in capped_positions)
    return UncertaintySignal(
        kind=SignalKind.STRUCTURE_CONFIDENCE,
        value=_clip(1.0 - mean / 100.0),
        raw=mean,
        units="pLDDT",
        source=source,
        per_residue=tuple(_clip(1.0 - p / 100.0) for p in values),
        details=details,
    )


def md_convergence_signal(
    convergence: dict[str, Any], production_ps: float, source: str
) -> UncertaintySignal:
    """MD convergence from the md node's split-half metrics.

    convergence: the md node's meta["convergence"] (split_half_rmsf_change,
    split_half_rmsd_change, optional split_half_s2_change, md_uncertainty).
    value = md_uncertainty, i.e. the existing heuristic: the largest relative
    split-half change, floored by how short the run is. raw = that largest change.
    """
    changes = {
        k: float(v) for k, v in convergence.items() if k.startswith("split_half_") and v is not None
    }
    if "md_uncertainty" not in convergence or not changes:
        raise ValueError("convergence must hold md_uncertainty and split_half_* changes")
    from ..features.md_analysis import TARGET_PRODUCTION_PS

    return UncertaintySignal(
        kind=SignalKind.MD_CONVERGENCE,
        value=_clip(convergence["md_uncertainty"]),
        raw=max(changes.values()),
        units="relative change between run halves",
        source=source,
        details={
            **changes,
            "production_ps": float(production_ps),
            "target_production_ps": TARGET_PRODUCTION_PS,
        },
    )


def ensemble_disagreement_signal(
    values: Sequence[float], scale: float, units: str, source: str
) -> UncertaintySignal:
    """Disagreement between independent estimates of the same quantity.

    values: one estimate per member (MD replicas, folding seeds, different
    backends). raw = sample standard deviation; value = raw / (raw + scale), so
    a spread equal to scale maps to 0.5 (the stability node's convention with
    scale = 1 kcal/mol). No node produces ensembles yet: this is the API they
    will report through.
    """
    members = [float(v) for v in values]
    if len(members) < 2:
        raise ValueError("an ensemble needs at least 2 members")
    if not all(math.isfinite(v) for v in members):
        raise ValueError("ensemble members must be finite")
    if scale <= 0:
        raise ValueError("scale must be positive")
    mean = sum(members) / len(members)
    std = math.sqrt(sum((v - mean) ** 2 for v in members) / (len(members) - 1))
    return UncertaintySignal(
        kind=SignalKind.ENSEMBLE_DISAGREEMENT,
        value=_clip(std / (std + scale)),
        raw=std,
        units=units,
        source=source,
        details={"n_members": len(members), "mean": mean, "scale": float(scale)},
    )


def predictive_spread_signal(
    std: Sequence[float], reference_spread: float, threshold: float, source: str
) -> UncertaintySignal:
    """A surrogate's predictive standard deviation (multifidelity or surrogate node).

    value = mean(std) / reference_spread (clipped), the same quantity the
    multifidelity node folds into its uncertainty; reference_spread is the
    spread of the training high-fidelity profile.
    """
    if not std:
        raise ValueError("std must not be empty")
    stds = [float(s) for s in std]
    ref = float(reference_spread)
    mean = sum(stds) / len(stds)
    value = _clip(mean / ref) if ref > 0 else 1.0
    per_residue = tuple(_clip(s / ref) if ref > 0 else 1.0 for s in stds)
    return UncertaintySignal(
        kind=SignalKind.PREDICTIVE_SPREAD,
        value=value,
        raw=mean,
        units="angstrom (RMSF std)",
        source=source,
        per_residue=per_residue,
        details={
            "max_std": max(stds),
            "reference_spread": ref,
            "threshold": float(threshold),
            "n_flagged": sum(s > threshold for s in stds),
        },
    )


def error_bar_signal(
    sigma: float,
    scale: float,
    units: str,
    source: str,
    calibrated: bool,
    details: dict[str, Any] | None = None,
) -> UncertaintySignal:
    """An estimator's own error bar, value = sigma / (sigma + scale).

    calibrated: True only when sigma includes an error term fitted against
    experiment (e.g. the stability calibration's cross-validated RMSE).
    """
    if not math.isfinite(sigma) or sigma < 0:
        raise ValueError("sigma must be finite and non-negative")
    if scale <= 0:
        raise ValueError("scale must be positive")
    return UncertaintySignal(
        kind=SignalKind.ERROR_BAR,
        value=_clip(sigma / (sigma + scale)),
        raw=float(sigma),
        units=units,
        source=source,
        calibrated=calibrated,
        details=dict(details or {}),
    )

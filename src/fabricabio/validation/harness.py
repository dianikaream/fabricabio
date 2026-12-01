"""Validation harness: does a simulation setup reproduce experiment?

A Condition is a named (MD backend, settings) pair, for example the Amber
baseline or a polarizable force field. For each condition the harness runs
several seeds through the normal MD node, averages a per-residue flexibility
profile across seeds, and compares it to an experimental Reference with a rank
correlation and a bootstrap interval.

Two simulated observables can be compared:
  "rmsf": C-alpha fluctuation (a rough proxy; fine against B-factors)
  "s2":   backbone N-H order parameters, shown as flexibility = 1 - S2. This is
          the like-for-like comparison against NMR order parameters, and needs a
          backend that saves amide N and H positions (the OpenMM backend does).

Criteria are written down BEFORE running (validation/criteria.json) so the
verdict cannot be tuned to fit whatever the results turn out to be.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from ..backends.md_base import MDBackend, MDSettings
from ..engine import DiskCache, Feature
from ..features.md import md_feature
from .metrics import bootstrap_ci, spearman
from .reference import Reference


@dataclass(frozen=True)
class Condition:
    label: str  # e.g. "amber14-baseline"
    backend: MDBackend
    settings: MDSettings  # the seed is overridden per replicate


@dataclass
class ConditionResult:
    label: str
    observable: str  # "rmsf" or "s2"
    seeds: list[int]
    n_compared: int  # residues present in simulation and reference
    profile_per_seed: np.ndarray  # (seeds, residues) flexibility; NaN where undefined
    spearman_per_seed: list[float]
    spearman_of_mean: float  # correlation of the seed-averaged profile
    ci_low: float  # bootstrap interval over residues (not over sampling)
    ci_high: float
    mean_uncertainty: float
    run_meta: list[dict] = field(default_factory=list)

    @property
    def mean_profile(self) -> np.ndarray:
        return self.profile_per_seed.mean(axis=0)


OBSERVABLES = ("rmsf", "s2")


def _flexibility_profile(value, observable: str) -> np.ndarray:
    """Per-residue flexibility (higher = more flexible) from an MDData value."""
    if observable == "rmsf":
        return np.asarray(value.rmsf_angstrom, dtype=float)
    if value.s2_nh is None:
        raise ValueError(
            "observable 's2' needs N-H data, but this backend saved no amide N/H positions"
        )
    return np.array([np.nan if v is None else 1.0 - v for v in value.s2_nh])


def evaluate_condition(
    structure: Feature,
    condition: Condition,
    reference: Reference,
    seeds: list[int],
    cache: DiskCache | None = None,
    reference_offset: int = 0,
    observable: str = "rmsf",
    progress: Callable[[str], None] | None = print,
) -> ConditionResult:
    """Run every seed for one condition and score it against the reference."""
    if not seeds:
        raise ValueError("at least one seed is required")
    if observable not in OBSERVABLES:
        raise ValueError(f"observable must be one of {OBSERVABLES}, got {observable!r}")
    results = []
    for seed in seeds:
        node = md_feature(
            f"md_{condition.label}_{seed}",
            structure,
            condition.backend,
            replace(condition.settings, seed=seed),
        )
        if progress:
            progress(f"[{condition.label}] seed {seed}: running (cached results are instant)")
        results.append(node.evaluate(cache))

    profiles = np.array([_flexibility_profile(r.value, observable) for r in results])
    indices, reference_scores = reference.align(profiles.shape[1], reference_offset)

    # Keep only residues defined in the reference AND in every seed's profile.
    usable = np.all(np.isfinite(profiles[:, indices]), axis=0)
    if usable.sum() < 10:
        raise ValueError(f"only {int(usable.sum())} residues have both simulated and reference data")
    indices, reference_scores = indices[usable], reference_scores[usable]

    per_seed = [spearman(row[indices], reference_scores) for row in profiles]
    mean_profile = profiles.mean(axis=0)[indices]
    low, high = bootstrap_ci(mean_profile, reference_scores)
    return ConditionResult(
        label=condition.label,
        observable=observable,
        seeds=list(seeds),
        n_compared=len(indices),
        profile_per_seed=profiles,
        spearman_per_seed=per_seed,
        spearman_of_mean=spearman(mean_profile, reference_scores),
        ci_low=low,
        ci_high=high,
        mean_uncertainty=float(np.mean([r.uncertainty for r in results])),
        run_meta=[dict(r.meta.get("run", {})) for r in results],
    )


@dataclass(frozen=True)
class ProfileScore:
    """Agreement of one precomputed profile (no simulation, so no seeds)."""

    label: str
    n_compared: int
    spearman: float
    ci_low: float  # bootstrap interval over residues
    ci_high: float


def score_profile(
    label: str, profile, reference: Reference, reference_offset: int = 0
) -> ProfileScore:
    """Score a per-residue flexibility profile (higher = more flexible) against a
    reference. Residues with NaN in the profile are dropped."""
    values = np.asarray(profile, dtype=float)
    indices, reference_scores = reference.align(len(values), reference_offset)
    usable = np.isfinite(values[indices])
    x, y = values[indices][usable], reference_scores[usable]
    if len(x) < 10:
        raise ValueError(f"only {len(x)} residues have both profile and reference data")
    low, high = bootstrap_ci(x, y)
    return ProfileScore(label, len(x), spearman(x, y), low, high)


# -- pre-registered criteria -----------------------------------------------------


@dataclass(frozen=True)
class Criteria:
    min_spearman: float  # candidate must reach at least this correlation
    min_improvement_over_baseline: float  # ...and beat the baseline by this much
    min_seeds: int = 3

    @classmethod
    def from_json(cls, path: str | Path) -> Criteria:
        data = json.loads(Path(path).read_text())
        return cls(
            min_spearman=float(data["min_spearman"]),
            min_improvement_over_baseline=float(data["min_improvement_over_baseline"]),
            min_seeds=int(data.get("min_seeds", 3)),
        )


@dataclass(frozen=True)
class Verdict:
    passed: bool
    reasons: tuple[str, ...]


def judge(
    candidate: ConditionResult, baseline: ConditionResult | None, criteria: Criteria
) -> Verdict:
    """Apply the criteria. Every failed requirement is listed, not just the first."""
    reasons = []
    if len(candidate.seeds) < criteria.min_seeds:
        reasons.append(f"only {len(candidate.seeds)} seeds, need {criteria.min_seeds}")
    if candidate.spearman_of_mean < criteria.min_spearman:
        reasons.append(
            f"Spearman {candidate.spearman_of_mean:.2f} is below the minimum {criteria.min_spearman:.2f}"
        )
    if baseline is not None:
        gain = candidate.spearman_of_mean - baseline.spearman_of_mean
        if gain < criteria.min_improvement_over_baseline:
            reasons.append(
                f"improvement over baseline is {gain:+.2f}, need at least "
                f"{criteria.min_improvement_over_baseline:+.2f}"
            )
    return Verdict(passed=not reasons, reasons=tuple(reasons))


# -- output --------------------------------------------------------------------------


def write_summary_csv(results: list[ConditionResult], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["label", "observable", "seeds", "residues_compared", "spearman_of_mean", "ci_low", "ci_high",
             "spearman_min_seed", "spearman_max_seed", "mean_uncertainty"]
        )
        for r in results:
            writer.writerow(
                [r.label, r.observable, len(r.seeds), r.n_compared, f"{r.spearman_of_mean:.3f}",
                 f"{r.ci_low:.3f}", f"{r.ci_high:.3f}", f"{min(r.spearman_per_seed):.3f}",
                 f"{max(r.spearman_per_seed):.3f}", f"{r.mean_uncertainty:.3f}"]
            )


def write_residue_csv(
    results: list[ConditionResult], reference: Reference, path: str | Path, offset: int = 0
) -> None:
    """Per-residue table: reference flexibility next to each condition's mean profile."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = results[0].profile_per_seed.shape[1]
    indices, scores = reference.align(n, offset)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["residue", "reference_flexibility"] + [r.label for r in results])
        for i, score in zip(indices, scores):
            writer.writerow(
                [i + 1, f"{score:.4f}"]
                + [("" if not np.isfinite(r.mean_profile[i]) else f"{r.mean_profile[i]:.4f}") for r in results]
            )

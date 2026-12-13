"""Interface for stability (ddG) estimators.

An estimator takes all-atom snapshots of the wild type and of the mutant (from
the two MD nodes) plus the mutation list and returns a RAW folding-stability
change with per-sample energies, so the stability node can attach a sampling
error bar and, optionally, an empirical calibration.

Sign convention everywhere in fabricabio:
    ddG = dG_fold(mutant) - dG_fold(wild type), POSITIVE = DESTABILIZING, kcal/mol.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class StabilityEstimate:
    raw_ddg_kcal: float
    # Named groups of per-snapshot energy differences (kcal/mol) that make up
    # the estimate; the node bootstraps over them for a sampling error bar.
    samples: dict[str, tuple[float, ...]]
    meta: dict[str, Any] = field(default_factory=dict)


class StabilityEstimator(Protocol):
    name: str
    version: str

    def config(self) -> dict[str, Any]: ...

    def estimate(
        self, wt_snapshots: tuple[str, ...], mut_snapshots: tuple[str, ...], mutations: list[str]
    ) -> StabilityEstimate: ...

    def combine(self, samples: dict[str, Any]) -> float:
        """Recompute raw ddG from (resampled) sample groups. Used for bootstrapping."""
        ...

"""Metabolic network backend interface (flux balance analysis and friends).

Backends are interchangeable behind MetabolicBackend: CobraMetabolicBackend
wraps COBRApy for real SBML/JSON/built-in models (e.g. e_coli_core), while
FakeMetabolicBackend provides a fast deterministic toy pathway for unit tests
and environments without COBRApy installed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class FBASolution:
    """Result of a single FBA or pFBA optimization."""

    objective_value: float
    status: str  # "optimal", "infeasible", "unbounded", ...
    fluxes: dict[str, float]
    objective_reaction: str
    method: str = "fba"
    fva: dict[str, tuple[float, float]] | None = None

    @property
    def feasible(self) -> bool:
        return self.status == "optimal"


@dataclass(frozen=True)
class MetabolicModelInfo:
    """Structural summary of a metabolic network model."""

    model_id: str
    n_reactions: int
    n_metabolites: int
    n_genes: int
    objective_reaction: str
    reaction_bounds: dict[str, tuple[float, float]] = field(default_factory=dict)
    gene_reaction_map: dict[str, tuple[str, ...]] = field(default_factory=dict)


class MetabolicBackend(Protocol):
    name: str
    fidelity: str

    def inspect_model(self, model_source: str) -> MetabolicModelInfo:
        """Return model metadata, reaction bounds, and gene-to-reaction mapping."""
        ...

    def solve(
        self,
        model_source: str,
        *,
        method: str = "fba",
        bound_overrides: dict[str, tuple[float | None, float | None]] | None = None,
        reaction_scales: dict[str, float] | None = None,
        gene_knockouts: tuple[str, ...] = (),
        capacity_mode: str = "wt_reference",
        reference_fluxes: dict[str, float] | None = None,
        headroom: float = 1.0,
        vmax_overrides: dict[str, float] | None = None,
        tracked_reactions: tuple[str, ...] = (),
        fva_reactions: tuple[str, ...] = (),
        fva_fraction: float = 0.99,
    ) -> FBASolution:
        """Run a single FBA/pFBA optimization with optional perturbations."""
        ...

    def solve_batch(
        self,
        model_source: str,
        scale_samples: Sequence[dict[str, float]],
        *,
        method: str = "fba",
        bound_overrides: dict[str, tuple[float | None, float | None]] | None = None,
        gene_knockouts: tuple[str, ...] = (),
        capacity_mode: str = "wt_reference",
        reference_fluxes: dict[str, float] | None = None,
        headroom: float = 1.0,
        vmax_overrides: dict[str, float] | None = None,
        tracked_reactions: tuple[str, ...] = (),
    ) -> list[FBASolution]:
        """Solve a batch of enzyme-capacity scale samples on the same base model."""
        ...

    def single_gene_deletions(
        self,
        model_source: str,
        *,
        gene_ids: tuple[str, ...] | None = None,
        bound_overrides: dict[str, tuple[float | None, float | None]] | None = None,
    ) -> dict[str, float]:
        """Optimal objective value for each single-gene knockout (0.0 if infeasible)."""
        ...

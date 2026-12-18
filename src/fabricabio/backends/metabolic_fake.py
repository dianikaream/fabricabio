"""Deterministic toy metabolic backend for fast unit tests without COBRApy.

Models a minimal 4-reaction linear-plus-branch pathway:
    EX_glc (uptake, capacity 10.0)
      -> R_gly (glycolysis, gene g_gly, capacity 10.0)
      -> split into R_tca (gene g_tca, capacity 10.0, yield 0.10 biomass/flux)
               and R_ferm (gene g_ferm, capacity 10.0, yield 0.03 biomass/flux)
      -> BIOMASS (objective = 0.10 * v_tca + 0.03 * v_ferm)

Wild-type optimal flux: EX_glc = 10.0, R_gly = 10.0, R_tca = 10.0, R_ferm = 0.0,
BIOMASS = 1.0. Scaling R_tca shifts flux smoothly to R_ferm (lower yield);
scaling R_gly bottlenecks the entire pathway.
"""

from __future__ import annotations

from collections.abc import Sequence

from .metabolic_base import FBASolution, MetabolicModelInfo

_DEFAULT_BOUNDS: dict[str, tuple[float, float]] = {
    "EX_glc": (0.0, 10.0),
    "R_gly": (0.0, 10.0),
    "R_tca": (0.0, 10.0),
    "R_ferm": (0.0, 10.0),
    "BIOMASS": (0.0, 1000.0),
}
_GENE_MAP: dict[str, tuple[str, ...]] = {
    "g_gly": ("R_gly",),
    "g_tca": ("R_tca",),
    "g_ferm": ("R_ferm",),
}


class FakeMetabolicBackend:
    """Fast analytical toy FBA backend (no COBRApy dependency)."""

    name = "fake-metabolic"
    fidelity = "fba_fake"

    def inspect_model(self, model_source: str) -> MetabolicModelInfo:
        return MetabolicModelInfo(
            model_id=model_source or "toy_pathway",
            n_reactions=len(_DEFAULT_BOUNDS),
            n_metabolites=3,
            n_genes=len(_GENE_MAP),
            objective_reaction="BIOMASS",
            reaction_bounds=dict(_DEFAULT_BOUNDS),
            gene_reaction_map=dict(_GENE_MAP),
        )

    def _effective_caps(
        self,
        bound_overrides: dict[str, tuple[float | None, float | None]] | None,
        gene_knockouts: tuple[str, ...],
        reaction_scales: dict[str, float] | None,
        headroom: float,
        vmax_overrides: dict[str, float] | None,
    ) -> dict[str, float]:
        caps = {rxn: ub for rxn, (_, ub) in _DEFAULT_BOUNDS.items()}
        if bound_overrides:
            for rxn, (_, ub) in bound_overrides.items():
                if rxn in caps and ub is not None:
                    caps[rxn] = max(0.0, float(ub))
        for g in gene_knockouts:
            for rxn in _GENE_MAP.get(g, ()):
                caps[rxn] = 0.0
        if reaction_scales:
            for rxn, scale in reaction_scales.items():
                if rxn in caps:
                    base = (
                        float(vmax_overrides[rxn])
                        if vmax_overrides and rxn in vmax_overrides
                        else caps[rxn] * headroom
                    )
                    caps[rxn] = max(0.0, min(caps[rxn], base * max(0.0, float(scale))))
        return caps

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
        caps = self._effective_caps(
            bound_overrides, gene_knockouts, reaction_scales, headroom, vmax_overrides
        )
        v_in = min(caps["EX_glc"], caps["R_gly"], caps["R_tca"] + caps["R_ferm"])
        v_tca = min(v_in, caps["R_tca"])
        v_ferm = min(v_in - v_tca, caps["R_ferm"])
        biomass = min(caps["BIOMASS"], 0.10 * v_tca + 0.03 * v_ferm)
        all_fluxes = {
            "EX_glc": v_in,
            "R_gly": v_in,
            "R_tca": v_tca,
            "R_ferm": v_ferm,
            "BIOMASS": biomass,
        }
        fluxes = (
            {r: all_fluxes[r] for r in tracked_reactions if r in all_fluxes}
            if tracked_reactions
            else all_fluxes
        )
        fva = (
            {
                r: (all_fluxes[r] * fva_fraction, all_fluxes[r])
                for r in fva_reactions
                if r in all_fluxes
            }
            if fva_reactions
            else None
        )
        return FBASolution(
            objective_value=biomass,
            status="optimal",
            fluxes=fluxes,
            objective_reaction="BIOMASS",
            method=method,
            fva=fva,
        )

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
        return [
            self.solve(
                model_source,
                method=method,
                bound_overrides=bound_overrides,
                reaction_scales=sample,
                gene_knockouts=gene_knockouts,
                capacity_mode=capacity_mode,
                reference_fluxes=reference_fluxes,
                headroom=headroom,
                vmax_overrides=vmax_overrides,
                tracked_reactions=tracked_reactions,
            )
            for sample in scale_samples
        ]

    def single_gene_deletions(
        self,
        model_source: str,
        *,
        gene_ids: tuple[str, ...] | None = None,
        bound_overrides: dict[str, tuple[float | None, float | None]] | None = None,
    ) -> dict[str, float]:
        targets = gene_ids if gene_ids is not None else tuple(_GENE_MAP)
        return {
            g: self.solve(
                model_source, bound_overrides=bound_overrides, gene_knockouts=(g,)
            ).objective_value
            for g in targets
        }

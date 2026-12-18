"""COBRApy metabolic-network backend (FBA, pFBA, FVA, gene knockouts).

Loads COBRApy bundled small models completely offline (mapping "e_coli_core" to
COBRApy's bundled "textbook" model, Orth et al. 2010) as well as local SBML
(.xml / .xml.gz / .sbml), JSON (.json), and YAML (.yml / .yaml) files.

COBRApy is an optional dependency: install with `pip install "fabricabio[metabolic]"`
or `pip install cobra`. Calling `cobra_available()` checks availability without
raising.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .metabolic_base import FBASolution, MetabolicModelInfo

_BUILTIN_ALIASES: dict[str, str] = {
    "e_coli_core": "textbook",
    "textbook": "textbook",
    "mini": "mini",
    "iJO1366": "iJO1366",
    "salmonella": "salmonella",
}

_MODEL_CACHE: dict[tuple[str, int], Any] = {}
_ZERO_TOL = 1e-11


def cobra_available() -> bool:
    """Return True if COBRApy can be imported in this environment."""
    try:
        import cobra  # noqa: F401

        return True
    except ImportError:
        return False


def _require_cobra() -> Any:
    try:
        import cobra

        return cobra
    except ImportError as exc:
        raise ImportError(
            "COBRApy is required for CobraMetabolicBackend. "
            'Install it with: pip install "fabricabio[metabolic]" (or pip install cobra).'
        ) from exc


def _load_template(model_source: str) -> Any:
    """Load and cache a template cobra.Model (callers must never mutate it directly)."""
    cobra = _require_cobra()
    if model_source in _BUILTIN_ALIASES:
        builtin_name = _BUILTIN_ALIASES[model_source]
        key = (f"builtin:{builtin_name}", 0)
        if key not in _MODEL_CACHE:
            _MODEL_CACHE[key] = cobra.io.load_model(builtin_name)
        return _MODEL_CACHE[key]

    path = Path(model_source).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f"Metabolic model {model_source!r} is neither a known built-in "
            f"({sorted(_BUILTIN_ALIASES)}) nor an existing file."
        )
    mtime = path.stat().st_mtime_ns
    key = (str(path), mtime)
    if key not in _MODEL_CACHE:
        suffixes = "".join(path.suffixes).lower()
        if suffixes.endswith(".json"):
            model = cobra.io.load_json_model(str(path))
        elif suffixes.endswith((".yml", ".yaml")):
            model = cobra.io.load_yaml_model(str(path))
        else:
            model = cobra.io.read_sbml_model(str(path))
        _MODEL_CACHE[key] = model
    return _MODEL_CACHE[key]


def _objective_reaction_id(model: Any) -> str:
    """Best-effort reaction ID of the model's linear objective."""
    from cobra.util.solver import linear_reaction_coefficients

    coeffs = linear_reaction_coefficients(model)
    if coeffs:
        rxn = max(coeffs.items(), key=lambda kv: abs(float(kv[1])))[0]
        return str(rxn.id)
    return "objective"


def _clean_float(value: float | None) -> float:
    if value is None or not math.isfinite(float(value)):
        return 0.0
    v = float(value)
    return 0.0 if abs(v) < _ZERO_TOL else v


def _apply_bound_overrides(
    model: Any, bound_overrides: dict[str, tuple[float | None, float | None]] | None
) -> None:
    if not bound_overrides:
        return
    for rxn_id, (lb, ub) in bound_overrides.items():
        rxn = model.reactions.get_by_id(rxn_id)
        new_lb = rxn.lower_bound if lb is None else float(lb)
        new_ub = rxn.upper_bound if ub is None else float(ub)
        rxn.bounds = (new_lb, new_ub)


def _apply_knockouts(model: Any, gene_knockouts: tuple[str, ...]) -> None:
    for gene_id in gene_knockouts:
        model.genes.get_by_id(gene_id).knock_out()


def _compute_reference_fluxes(model: Any) -> dict[str, float]:
    """Compute reference WT fluxes via pFBA (fallback to FBA if pFBA fails)."""
    from cobra.flux_analysis import pfba

    try:
        sol = pfba(model)
        if sol.status == "optimal":
            return {r: _clean_float(v) for r, v in sol.fluxes.items()}
    except Exception:
        pass
    sol = model.optimize()
    if sol.status == "optimal":
        return {r: _clean_float(v) for r, v in sol.fluxes.items()}
    return {}


def _scaled_bounds(
    rxn: Any,
    scale: float,
    *,
    capacity_mode: str,
    reference_fluxes: dict[str, float],
    headroom: float,
    vmax_overrides: dict[str, float] | None,
) -> tuple[float, float]:
    """Compute perturbed (lb, ub) for a reaction given relative enzyme capacity `scale`."""
    s = max(0.0, float(scale))
    lb, ub = float(rxn.lower_bound), float(rxn.upper_bound)
    if s == 0.0:
        return (0.0, 0.0)

    if vmax_overrides and rxn.id in vmax_overrides:
        cap = max(0.0, float(vmax_overrides[rxn.id])) * s
        new_lb = max(lb, -cap) if lb < 0.0 else min(lb, cap)
        new_ub = min(ub, cap) if ub > 0.0 else max(ub, -cap)
        if new_lb > new_ub:
            new_lb = new_ub = 0.0
        return (new_lb, new_ub)

    if capacity_mode == "bounds":
        new_lb = lb * s if lb < 0.0 else lb
        new_ub = ub * s if ub > 0.0 else ub
        return (min(new_lb, new_ub), max(new_lb, new_ub))

    if capacity_mode != "wt_reference":
        raise ValueError(
            f"capacity_mode must be 'wt_reference' or 'bounds', got {capacity_mode!r}"
        )

    v_ref = abs(reference_fluxes.get(rxn.id, 0.0))
    if v_ref <= 1e-9:
        # Reaction carries zero flux in the WT reference solution; scaling its
        # capacity only matters if s == 0 (handled above), otherwise keep bounds.
        return (lb, ub)
    cap = v_ref * max(1.0, float(headroom)) * s
    new_lb = max(lb, -cap) if lb < 0.0 else min(lb, cap)
    new_ub = min(ub, cap) if ub > 0.0 else max(ub, -cap)
    if new_lb > new_ub:
        new_lb = new_ub = 0.0
    return (new_lb, new_ub)


def _solve_current(
    model: Any,
    obj_rxn: str,
    method: str,
    tracked_reactions: tuple[str, ...],
    fva_reactions: tuple[str, ...] = (),
    fva_fraction: float = 0.99,
) -> FBASolution:
    from cobra.flux_analysis import flux_variability_analysis, pfba

    if method == "pfba":
        try:
            sol = pfba(model)
        except Exception:
            sol = model.optimize()
    elif method == "fba":
        sol = model.optimize()
    else:
        raise ValueError(f"method must be 'fba' or 'pfba', got {method!r}")

    status = str(sol.status)
    if status != "optimal":
        return FBASolution(
            objective_value=0.0,
            status=status,
            fluxes={},
            objective_reaction=obj_rxn,
            method=method,
            fva=None,
        )

    if method == "pfba" and obj_rxn in sol.fluxes:
        obj_val = _clean_float(sol.fluxes[obj_rxn])
    else:
        obj_val = _clean_float(sol.objective_value)

    if tracked_reactions:
        fluxes = {
            r: _clean_float(sol.fluxes[r]) for r in tracked_reactions if r in sol.fluxes
        }
    else:
        fluxes = {str(r): _clean_float(v) for r, v in sol.fluxes.items()}

    fva_out: dict[str, tuple[float, float]] | None = None
    if fva_reactions:
        rxns = [model.reactions.get_by_id(r) for r in fva_reactions]
        df = flux_variability_analysis(
            model, reaction_list=rxns, fraction_of_optimum=fva_fraction, processes=1
        )
        fva_out = {
            str(r): (_clean_float(row["minimum"]), _clean_float(row["maximum"]))
            for r, row in df.iterrows()
        }

    return FBASolution(
        objective_value=obj_val,
        status=status,
        fluxes=fluxes,
        objective_reaction=obj_rxn,
        method=method,
        fva=fva_out,
    )


class CobraMetabolicBackend:
    """COBRApy-backed FBA/pFBA/FVA solver."""

    name = "cobra"
    fidelity = "fba"

    def inspect_model(self, model_source: str) -> MetabolicModelInfo:
        model = _load_template(model_source)
        obj_rxn = _objective_reaction_id(model)
        bounds = {
            str(r.id): (float(r.lower_bound), float(r.upper_bound))
            for r in model.reactions
        }
        gene_map = {
            str(g.id): tuple(sorted(str(r.id) for r in g.reactions))
            for g in model.genes
        }
        return MetabolicModelInfo(
            model_id=str(model.id or model_source),
            n_reactions=len(model.reactions),
            n_metabolites=len(model.metabolites),
            n_genes=len(model.genes),
            objective_reaction=obj_rxn,
            reaction_bounds=bounds,
            gene_reaction_map=gene_map,
        )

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
        template = _load_template(model_source)
        obj_rxn = _objective_reaction_id(template)
        with template as model:
            _apply_bound_overrides(model, bound_overrides)
            ref = reference_fluxes
            if reaction_scales and capacity_mode == "wt_reference" and ref is None:
                ref = _compute_reference_fluxes(model)
            _apply_knockouts(model, gene_knockouts)
            if reaction_scales:
                ref_map = ref or {}
                for rxn_id, scale in reaction_scales.items():
                    rxn = model.reactions.get_by_id(rxn_id)
                    rxn.bounds = _scaled_bounds(
                        rxn,
                        scale,
                        capacity_mode=capacity_mode,
                        reference_fluxes=ref_map,
                        headroom=headroom,
                        vmax_overrides=vmax_overrides,
                    )
            return _solve_current(
                model,
                obj_rxn,
                method,
                tracked_reactions,
                fva_reactions=fva_reactions,
                fva_fraction=fva_fraction,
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
        template = _load_template(model_source)
        obj_rxn = _objective_reaction_id(template)
        results: list[FBASolution] = []
        with template as model:
            _apply_bound_overrides(model, bound_overrides)
            ref = reference_fluxes
            if capacity_mode == "wt_reference" and ref is None:
                ref = _compute_reference_fluxes(model)
            ref_map = ref or {}
            _apply_knockouts(model, gene_knockouts)

            # Collect all reaction IDs touched across the batch so we can
            # save and restore their exact bounds between solves without
            # copying the model.
            touched_ids = sorted({r for s in scale_samples for r in s})
            base_bounds = {
                r: (
                    float(model.reactions.get_by_id(r).lower_bound),
                    float(model.reactions.get_by_id(r).upper_bound),
                )
                for r in touched_ids
            }

            for sample in scale_samples:
                for r_id, scale in sample.items():
                    rxn = model.reactions.get_by_id(r_id)
                    rxn.bounds = _scaled_bounds(
                        rxn,
                        scale,
                        capacity_mode=capacity_mode,
                        reference_fluxes=ref_map,
                        headroom=headroom,
                        vmax_overrides=vmax_overrides,
                    )
                results.append(_solve_current(model, obj_rxn, method, tracked_reactions))
                for r_id in sample:
                    model.reactions.get_by_id(r_id).bounds = base_bounds[r_id]
        return results

    def single_gene_deletions(
        self,
        model_source: str,
        *,
        gene_ids: tuple[str, ...] | None = None,
        bound_overrides: dict[str, tuple[float | None, float | None]] | None = None,
    ) -> dict[str, float]:
        from cobra.flux_analysis import single_gene_deletion

        template = _load_template(model_source)
        with template as model:
            _apply_bound_overrides(model, bound_overrides)
            glist = list(gene_ids) if gene_ids is not None else None
            df = single_gene_deletion(model, gene_list=glist, processes=1)
            out: dict[str, float] = {}
            for _, row in df.iterrows():
                gid = next(iter(row["ids"]))
                val = _clean_float(row["growth"]) if row["status"] == "optimal" else 0.0
                out[str(gid)] = val
            return out

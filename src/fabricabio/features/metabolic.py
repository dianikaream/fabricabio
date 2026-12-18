"""Metabolic-network feature node: enzyme perturbations -> pathway flux with uncertainty.

Propagates molecular-level enzyme uncertainty (e.g. folding ddG +/- sigma from
the stability node, or direct enzyme activity/capacity +/- sigma) into steady-state
metabolic flux predictions via seeded Monte Carlo sampling over a Flux Balance
Analysis (FBA / pFBA) backend such as COBRApy.

Enzyme-to-capacity mapping (two-state Boltzmann folding model):
    f_folded(ddG) = 1 / (1 + exp((dG_wt + ddG) / (R * T)))
    alpha(ddG)    = f_folded(ddG) / f_folded(0)

where dG_wt (default -5.0 kcal/mol) is the wild-type folding free energy,
R = 1.987204259e-3 kcal/(mol*K), and T = 310.15 K (37 C, E. coli growth).
Positive ddG is destabilizing and reduces the active folded fraction alpha.

Honest modeling note on FBA reaction bounds:
Standard FBA models (including e_coli_core) set internal reaction bounds to
+/-1000 mmol/gDW/h rather than physiological V_max values. Scaling +/-1000 by
0.5 leaves bounds at +/-500, far above typical fluxes (~5-20), so a 50% enzyme
loss would appear to do nothing. By default (capacity_mode="wt_reference"), an
enzyme's wild-type capacity is anchored to |v_wt| * headroom (default headroom=1.0)
from the WT pFBA solution, or to an explicit vmax when supplied. Passing
capacity_mode="bounds" scales the model's existing (lb, ub) directly instead.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import rankdata, spearmanr

from ..backends.metabolic_base import FBASolution, MetabolicBackend
from ..engine import Feature, Result
from ..fidelity.signals import (
    SIGNALS_META_KEY,
    ensemble_disagreement_signal,
    error_bar_signal,
    signals_to_meta,
)
from .stability import StabilityData

GAS_CONSTANT_KCAL = 1.987204259e-3  # kcal / (mol * K)
DEFAULT_TEMPERATURE_K = 310.15  # 37 C
DEFAULT_DG_WT_KCAL = -5.0
CV_UNCERTAINTY_SCALE = 0.25  # CV = 0.25 -> 0.5 normalized uncertainty


def boltzmann_folded_fraction(
    ddg_kcal: float | np.ndarray,
    dg_wt_kcal: float = DEFAULT_DG_WT_KCAL,
    temperature_k: float = DEFAULT_TEMPERATURE_K,
) -> float | np.ndarray:
    """Two-state Boltzmann folded fraction f = 1 / (1 + exp((dG_wt + ddG) / RT))."""
    if temperature_k <= 0.0:
        raise ValueError(f"temperature_k must be positive, got {temperature_k!r}")
    rt = GAS_CONSTANT_KCAL * temperature_k
    x = (dg_wt_kcal + np.asarray(ddg_kcal, dtype=float)) / rt
    # Overflow-safe logistic: 1 / (1 + exp(x))
    clipped = np.clip(x, -500.0, 500.0)
    frac = 1.0 / (1.0 + np.exp(clipped))
    if np.ndim(ddg_kcal) == 0:
        return float(frac)
    return frac


def relative_folded_fraction(
    ddg_kcal: float | np.ndarray,
    dg_wt_kcal: float = DEFAULT_DG_WT_KCAL,
    temperature_k: float = DEFAULT_TEMPERATURE_K,
) -> float | np.ndarray:
    """Active enzyme fraction relative to wild type: f_folded(ddG) / f_folded(0)."""
    f_wt = float(boltzmann_folded_fraction(0.0, dg_wt_kcal=dg_wt_kcal, temperature_k=temperature_k))
    f_mut = boltzmann_folded_fraction(ddg_kcal, dg_wt_kcal=dg_wt_kcal, temperature_k=temperature_k)
    rel = np.asarray(f_mut, dtype=float) / f_wt
    if np.ndim(ddg_kcal) == 0:
        return float(rel)
    return rel


@dataclass(frozen=True)
class EnzymeActivityData:
    """Direct enzyme relative activity / capacity estimate with 1-sigma error bar."""

    activity: float  # relative to WT (1.0 = WT, 0.0 = knockout)
    sigma: float  # 1-sigma uncertainty in the same relative units
    gene_id: str | None = None
    reactions: tuple[str, ...] = ()
    source: str = "direct"

    def __post_init__(self) -> None:
        if self.activity < 0.0 or not math.isfinite(self.activity):
            raise ValueError(f"activity must be finite and >= 0, got {self.activity!r}")
        if self.sigma < 0.0 or not math.isfinite(self.sigma):
            raise ValueError(f"sigma must be finite and >= 0, got {self.sigma!r}")


def enzyme_activity_feature(
    name: str,
    *,
    activity: float,
    sigma: float = 0.0,
    gene_id: str | None = None,
    reactions: Sequence[str] = (),
    source: str = "direct",
) -> Feature:
    """Feature node representing a direct enzyme relative activity with uncertainty."""
    rxn_tuple = tuple(reactions)

    def compute(params: dict[str, Any], upstream: list[Result]) -> Result:
        act = float(params["activity"])
        sig = float(params["sigma"])
        data = EnzymeActivityData(
            activity=act,
            sigma=sig,
            gene_id=params["gene_id"],
            reactions=tuple(params["reactions"]),
            source=params["source"],
        )
        unc = 0.0 if sig == 0.0 else sig / (sig + max(act, 0.25))
        sig_meta = signals_to_meta(
            [
                error_bar_signal(
                    sig,
                    scale=max(act, 0.25),
                    units="relative_activity",
                    source=params["source"],
                    calibrated=False,
                )
            ]
        )
        return Result(
            value=data,
            uncertainty=min(1.0, max(0.0, unc)),
            fidelity="enzyme_activity",
            meta={SIGNALS_META_KEY: sig_meta},
        )

    return Feature(
        name=name,
        kind="enzyme_activity",
        compute=compute,
        params={
            "activity": float(activity),
            "sigma": float(sigma),
            "gene_id": gene_id,
            "reactions": list(rxn_tuple),
            "source": source,
        },
        version="1",
    )


@dataclass(frozen=True)
class EnzymePerturbation:
    """Maps a molecular parameter (ddG or relative activity) to metabolic reactions.

    When paired with an upstream Feature (in `upstream_perturbations`), mean and
    sigma are read from the upstream Result (StabilityData or EnzymeActivityData).
    When passed inline (in `perturbations`), mean and sigma come from this spec.
    """

    name: str
    reactions: tuple[str, ...] = ()
    gene_id: str | None = None
    mode: str = "stability_ddg"  # "stability_ddg" or "activity_scale"
    dg_wt_kcal: float = DEFAULT_DG_WT_KCAL
    temperature_k: float = DEFAULT_TEMPERATURE_K
    headroom: float = 1.0
    vmax: float | None = None
    mean: float | None = None
    sigma: float = 0.0

    def __post_init__(self) -> None:
        if self.mode not in ("stability_ddg", "activity_scale"):
            raise ValueError(
                f"mode must be 'stability_ddg' or 'activity_scale', got {self.mode!r}"
            )
        if not self.reactions and not self.gene_id:
            raise ValueError(
                f"EnzymePerturbation {self.name!r} needs at least one reaction or a gene_id"
            )
        if self.headroom < 1.0:
            raise ValueError(f"headroom must be >= 1.0, got {self.headroom!r}")
        if self.sigma < 0.0:
            raise ValueError(f"sigma must be >= 0, got {self.sigma!r}")

    def to_params(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "reactions": list(self.reactions),
            "gene_id": self.gene_id,
            "mode": self.mode,
            "dg_wt_kcal": round(float(self.dg_wt_kcal), 6),
            "temperature_k": round(float(self.temperature_k), 4),
            "headroom": round(float(self.headroom), 6),
            "vmax": None if self.vmax is None else round(float(self.vmax), 6),
            "mean": None if self.mean is None else round(float(self.mean), 6),
            "sigma": round(float(self.sigma), 6),
        }


@dataclass(frozen=True)
class FluxStats:
    """Summary distribution of a single reaction's flux across Monte Carlo draws."""

    mean: float
    std: float
    q025: float
    q500: float
    q975: float
    wt_flux: float


@dataclass(frozen=True)
class SensitivityEntry:
    """Sensitivity of the pathway objective to one molecular/enzyme parameter."""

    parameter: str
    reactions: tuple[str, ...]
    spearman_rho: float
    spearman_ci95: tuple[float, float]
    prcc: float
    squared_prcc: float
    variance_fraction: float
    local_elasticity: float


@dataclass(frozen=True)
class MetabolicData:
    """Output of a metabolic-network FBA node with propagated enzyme uncertainty."""

    model_id: str
    objective_reaction: str
    wt_objective: float
    nominal_objective: float
    objective_mean: float
    objective_std: float
    objective_ci95: tuple[float, float]
    relative_objective_mean: float
    relative_objective_std: float
    feasibility_rate: float
    n_samples: int
    seed: int
    method: str
    tracked_fluxes: dict[str, FluxStats]
    enzyme_activities: dict[str, tuple[float, float]]
    sensitivity: tuple[SensitivityEntry, ...]
    fva: dict[str, tuple[float, float]] | None = None


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
        return 0.0
    rho = spearmanr(x, y).statistic
    return 0.0 if not math.isfinite(float(rho)) else float(rho)


def _bootstrap_spearman_ci(
    x: np.ndarray, y: np.ndarray, n_boot: int = 200, seed: int = 0
) -> tuple[float, float]:
    n = len(x)
    if n < 4 or np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
        r = _safe_spearman(x, y)
        return (r, r)
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals[b] = _safe_spearman(x[idx], y[idx])
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return (float(lo), float(hi))


def _prcc_vector(x_mat: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Partial Rank Correlation Coefficient for each column of x_mat against y."""
    n, p = x_mat.shape
    out = np.zeros(p, dtype=float)
    if n < max(4, p + 2) or np.std(y) <= 1e-12:
        return out
    ry = rankdata(y)
    rx = np.column_stack([rankdata(x_mat[:, j]) for j in range(p)])
    active = [j for j in range(p) if np.std(x_mat[:, j]) > 1e-12]
    if len(active) == 1:
        j = active[0]
        out[j] = _safe_spearman(x_mat[:, j], y)
        return out
    for j in active:
        others = [k for k in active if k != j]
        design = np.column_stack([np.ones(n), rx[:, others]])
        beta_x, _, _, _ = np.linalg.lstsq(design, rx[:, j], rcond=None)
        beta_y, _, _, _ = np.linalg.lstsq(design, ry, rcond=None)
        res_x = rx[:, j] - design @ beta_x
        res_y = ry - design @ beta_y
        denom = float(np.linalg.norm(res_x) * np.linalg.norm(res_y))
        if denom > 1e-12:
            val = float(np.dot(res_x, res_y) / denom)
            out[j] = max(-1.0, min(1.0, val))
    return out


def compute_sensitivity_analysis(
    param_names: Sequence[str],
    param_reactions: Sequence[tuple[str, ...]],
    activity_samples: np.ndarray,
    objective_samples: np.ndarray,
    local_elasticities: Sequence[float] | None = None,
    seed: int = 0,
) -> tuple[SensitivityEntry, ...]:
    """Compute Spearman rho (+ 95% bootstrap CI), PRCC, variance share, and elasticity.

    activity_samples: shape (n_samples, n_params), drawn relative enzyme activities.
    objective_samples: shape (n_samples,), pathway objective values.
    """
    p = len(param_names)
    if p == 0 or len(objective_samples) == 0:
        return ()
    x_mat = np.asarray(activity_samples, dtype=float)
    y = np.asarray(objective_samples, dtype=float)
    prccs = _prcc_vector(x_mat, y)
    sq_prccs = prccs ** 2
    sq_total = float(np.sum(sq_prccs))

    entries: list[SensitivityEntry] = []
    for j in range(p):
        rho = _safe_spearman(x_mat[:, j], y)
        ci = _bootstrap_spearman_ci(x_mat[:, j], y, n_boot=200, seed=seed + j + 1)
        prcc_j = float(prccs[j])
        sq_j = float(sq_prccs[j])
        vfrac = sq_j / sq_total if sq_total > 1e-12 else 0.0
        elast = float(local_elasticities[j]) if local_elasticities is not None else 0.0
        entries.append(
            SensitivityEntry(
                parameter=str(param_names[j]),
                reactions=tuple(param_reactions[j]),
                spearman_rho=rho,
                spearman_ci95=ci,
                prcc=prcc_j,
                squared_prcc=sq_j,
                variance_fraction=vfrac,
                local_elasticity=elast,
            )
        )
    entries.sort(key=lambda e: abs(e.prcc), reverse=True)
    return tuple(entries)


def _extract_upstream_distribution(
    spec: EnzymePerturbation, upstream_result: Result
) -> tuple[float, float, str]:
    """Read (mean, sigma, effective_mode) from an upstream StabilityData or EnzymeActivityData."""
    val = upstream_result.value
    if isinstance(val, StabilityData):
        return (float(val.ddg_kcal), float(val.sigma_kcal), "stability_ddg")
    if isinstance(val, EnzymeActivityData):
        return (float(val.activity), float(val.sigma), "activity_scale")
    raise TypeError(
        f"Unsupported upstream result type {type(val).__name__} for metabolic perturbation "
        f"{spec.name!r}; expected StabilityData or EnzymeActivityData."
    )


def _draw_activity_samples(
    mean: float,
    sigma: float,
    mode: str,
    dg_wt_kcal: float,
    temperature_k: float,
    n_samples: int,
    rng: np.random.Generator,
) -> tuple[float, np.ndarray]:
    """Return (nominal_activity, array of n_samples activity draws)."""
    if mode == "stability_ddg":
        nominal = float(
            relative_folded_fraction(mean, dg_wt_kcal=dg_wt_kcal, temperature_k=temperature_k)
        )
        if sigma <= 0.0:
            return nominal, np.full(n_samples, nominal, dtype=float)
        ddg_draws = rng.normal(mean, sigma, size=n_samples)
        draws = np.asarray(
            relative_folded_fraction(
                ddg_draws, dg_wt_kcal=dg_wt_kcal, temperature_k=temperature_k
            ),
            dtype=float,
        )
        return nominal, np.maximum(0.0, draws)

    # mode == "activity_scale"
    nominal = max(0.0, float(mean))
    if sigma <= 0.0:
        return nominal, np.full(n_samples, nominal, dtype=float)
    draws = rng.normal(nominal, sigma, size=n_samples)
    return nominal, np.maximum(0.0, draws)


def _combine_reaction_scales(
    rxn_lists: Sequence[tuple[str, ...]], activities: Sequence[float]
) -> dict[str, float]:
    """Combine multiple enzyme perturbations targeting reactions (min capacity if shared)."""
    scales: dict[str, float] = {}
    for rxns, act in zip(rxn_lists, activities, strict=True):
        a = max(0.0, float(act))
        for r in rxns:
            scales[r] = min(scales[r], a) if r in scales else a
    return scales


def metabolic_feature(
    name: str,
    model_source: str,
    backend: MetabolicBackend,
    *,
    perturbations: Sequence[EnzymePerturbation] = (),
    upstream_perturbations: Sequence[tuple[Feature, EnzymePerturbation]] = (),
    bound_overrides: dict[str, tuple[float | None, float | None]] | None = None,
    gene_knockouts: Sequence[str] = (),
    tracked_reactions: Sequence[str] = (),
    method: str = "fba",
    capacity_mode: str = "wt_reference",
    n_samples: int = 200,
    seed: int = 0,
    compute_sensitivity: bool = True,
    fva_reactions: Sequence[str] = (),
    fva_fraction: float = 0.99,
) -> Feature:
    """Create a metabolic-network FBA Feature node with uncertainty propagation.

    upstream_perturbations: sequence of (Feature, EnzymePerturbation) pairs.
        Each Feature is wired as a DAG input, so editing any upstream sequence,
        mutation, MD, stability, or enzyme-activity node invalidates this node.
    perturbations: inline EnzymePerturbation specs with fixed (mean, sigma).
    """
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples!r}")
    if method not in ("fba", "pfba"):
        raise ValueError(f"method must be 'fba' or 'pfba', got {method!r}")
    if capacity_mode not in ("wt_reference", "bounds"):
        raise ValueError(
            f"capacity_mode must be 'wt_reference' or 'bounds', got {capacity_mode!r}"
        )

    upstream_features = tuple(feat for feat, _ in upstream_perturbations)
    upstream_specs = tuple(spec for _, spec in upstream_perturbations)
    inline_specs = tuple(perturbations)
    ko_tuple = tuple(sorted(set(gene_knockouts)))
    tracked_tuple = tuple(dict.fromkeys(tracked_reactions))
    fva_tuple = tuple(dict.fromkeys(fva_reactions))
    overrides_clean = (
        {
            str(k): (None if lb is None else float(lb), None if ub is None else float(ub))
            for k, (lb, ub) in sorted(bound_overrides.items())
        }
        if bound_overrides
        else {}
    )

    def compute(params: dict[str, Any], upstream: list[Result]) -> Result:
        info = backend.inspect_model(model_source)
        obj_rxn = info.objective_reaction

        # 1. Wild-type reference solution (with medium bound_overrides, no mutations/KOs)
        wt_sol = backend.solve(
            model_source,
            method="pfba" if capacity_mode == "wt_reference" else method,
            bound_overrides=overrides_clean or None,
        )
        wt_obj = float(wt_sol.objective_value)
        ref_fluxes = dict(wt_sol.fluxes)

        # 2. Resolve perturbations (upstream + inline) -> (name, reactions, mean, sigma, mode, ...)
        resolved_specs: list[tuple[EnzymePerturbation, tuple[str, ...], float, float, str]] = []
        for spec, up_res in zip(upstream_specs, upstream, strict=True):
            mean, sigma, eff_mode = _extract_upstream_distribution(spec, up_res)
            rxns = spec.reactions or info.gene_reaction_map.get(spec.gene_id or "", ())
            if not rxns:
                raise ValueError(
                    f"Perturbation {spec.name!r}: gene_id {spec.gene_id!r} maps to no reactions "
                    f"in model {info.model_id!r}"
                )
            resolved_specs.append((spec, tuple(rxns), mean, sigma, eff_mode))

        for spec in inline_specs:
            if spec.mean is None:
                raise ValueError(f"Inline perturbation {spec.name!r} requires a numeric mean")
            rxns = spec.reactions or info.gene_reaction_map.get(spec.gene_id or "", ())
            if not rxns:
                raise ValueError(
                    f"Perturbation {spec.name!r}: gene_id {spec.gene_id!r} maps to no reactions "
                    f"in model {info.model_id!r}"
                )
            resolved_specs.append(
                (spec, tuple(rxns), float(spec.mean), float(spec.sigma), spec.mode)
            )

        # Per-reaction headroom & vmax overrides
        headroom = max((s.headroom for s, *_ in resolved_specs), default=1.0)
        vmax_overrides: dict[str, float] = {}
        for spec, rxns, *_ in resolved_specs:
            if spec.vmax is not None:
                for r in rxns:
                    vmax_overrides[r] = float(spec.vmax)

        # Track objective + requested reactions + perturbed reactions
        all_tracked = tuple(
            dict.fromkeys(
                [obj_rxn, *tracked_tuple, *(r for _, rxns, *_ in resolved_specs for r in rxns)]
            )
        )

        # 3. Draw seeded Monte Carlo enzyme activities
        rng = np.random.default_rng(int(params["seed"]))
        n_mc = int(params["n_samples"])
        p = len(resolved_specs)
        nominal_acts: list[float] = []
        act_matrix = np.zeros((n_mc, p), dtype=float)
        rxn_lists = [rxns for _, rxns, *_ in resolved_specs]
        param_names = [spec.name for spec, *_ in resolved_specs]
        enzyme_activities: dict[str, tuple[float, float]] = {}

        for j, (spec, _, mean, sigma, eff_mode) in enumerate(resolved_specs):
            nom, draws = _draw_activity_samples(
                mean,
                sigma,
                eff_mode,
                spec.dg_wt_kcal,
                spec.temperature_k,
                n_mc,
                rng,
            )
            nominal_acts.append(nom)
            act_matrix[:, j] = draws
            enzyme_activities[spec.name] = (float(np.mean(draws)), float(np.std(draws)))

        # 4. Nominal solution (with optional FVA)
        nominal_scales = _combine_reaction_scales(rxn_lists, nominal_acts) if p > 0 else None
        nominal_sol = backend.solve(
            model_source,
            method=method,
            bound_overrides=overrides_clean or None,
            reaction_scales=nominal_scales,
            gene_knockouts=ko_tuple,
            capacity_mode=capacity_mode,
            reference_fluxes=ref_fluxes,
            headroom=headroom,
            vmax_overrides=vmax_overrides or None,
            tracked_reactions=all_tracked,
            fva_reactions=fva_tuple,
            fva_fraction=float(params["fva_fraction"]),
        )

        # 5. Monte Carlo batch solve
        has_any_sigma = any(sigma > 0.0 for _, _, _, sigma, _ in resolved_specs)
        if p == 0 or not has_any_sigma:
            mc_solutions: list[FBASolution] = [nominal_sol] * n_mc
        else:
            scale_samples = [
                _combine_reaction_scales(rxn_lists, act_matrix[i]) for i in range(n_mc)
            ]
            mc_solutions = backend.solve_batch(
                model_source,
                scale_samples,
                method=method,
                bound_overrides=overrides_clean or None,
                gene_knockouts=ko_tuple,
                capacity_mode=capacity_mode,
                reference_fluxes=ref_fluxes,
                headroom=headroom,
                vmax_overrides=vmax_overrides or None,
                tracked_reactions=all_tracked,
            )

        obj_vals = np.array(
            [s.objective_value if s.feasible else 0.0 for s in mc_solutions], dtype=float
        )
        feasible_mask = np.array([s.feasible for s in mc_solutions], dtype=bool)
        feasibility_rate = float(np.mean(feasible_mask))
        obj_mean = float(np.mean(obj_vals))
        obj_std = float(np.std(obj_vals))
        q025, q975 = np.quantile(obj_vals, [0.025, 0.975])
        rel_mean = obj_mean / wt_obj if wt_obj > 1e-12 else 0.0
        rel_std = obj_std / wt_obj if wt_obj > 1e-12 else 0.0

        tracked_stats: dict[str, FluxStats] = {}
        for rxn in all_tracked:
            vals = np.array(
                [s.fluxes.get(rxn, 0.0) if s.feasible else 0.0 for s in mc_solutions],
                dtype=float,
            )
            r_q025, r_q500, r_q975 = np.quantile(vals, [0.025, 0.5, 0.975])
            tracked_stats[rxn] = FluxStats(
                mean=float(np.mean(vals)),
                std=float(np.std(vals)),
                q025=float(r_q025),
                q500=float(r_q500),
                q975=float(r_q975),
                wt_flux=float(ref_fluxes.get(rxn, 0.0)),
            )

        # 6. Sensitivity analysis (Spearman + PRCC + local flux elasticity)
        sensitivity: tuple[SensitivityEntry, ...] = ()
        if compute_sensitivity and p > 0:
            local_elasts: list[float] = []
            nom_obj = float(nominal_sol.objective_value)
            eps = 0.05
            for j in range(p):
                a0 = nominal_acts[j]
                if a0 <= 1e-9 or nom_obj <= 1e-9:
                    local_elasts.append(0.0)
                    continue
                acts_hi = list(nominal_acts)
                acts_lo = list(nominal_acts)
                acts_hi[j] = a0 * (1.0 + eps)
                acts_lo[j] = max(0.0, a0 * (1.0 - eps))
                sols_fd = backend.solve_batch(
                    model_source,
                    [
                        _combine_reaction_scales(rxn_lists, acts_lo),
                        _combine_reaction_scales(rxn_lists, acts_hi),
                    ],
                    method=method,
                    bound_overrides=overrides_clean or None,
                    gene_knockouts=ko_tuple,
                    capacity_mode=capacity_mode,
                    reference_fluxes=ref_fluxes,
                    headroom=headroom,
                    vmax_overrides=vmax_overrides or None,
                    tracked_reactions=(obj_rxn,),
                )
                j_lo = sols_fd[0].objective_value if sols_fd[0].feasible else 0.0
                j_hi = sols_fd[1].objective_value if sols_fd[1].feasible else 0.0
                d_alpha = acts_hi[j] - acts_lo[j]
                if d_alpha > 1e-12:
                    elast = ((j_hi - j_lo) / d_alpha) * (a0 / nom_obj)
                else:
                    elast = 0.0
                local_elasts.append(float(elast))

            sensitivity = compute_sensitivity_analysis(
                param_names,
                rxn_lists,
                act_matrix,
                obj_vals,
                local_elasticities=local_elasts,
                seed=int(params["seed"]),
            )

        # 7. Uncertainty & UncertaintySignal metadata
        scale_ref = max(wt_obj * CV_UNCERTAINTY_SCALE, 1e-6)
        cv = obj_std / max(abs(obj_mean), wt_obj, 1e-6)
        mc_unc = cv / (cv + CV_UNCERTAINTY_SCALE)
        infeas_unc = 1.0 - feasibility_rate
        upstream_unc = max((r.uncertainty for r in upstream), default=0.0)
        total_unc = min(1.0, max(upstream_unc, mc_unc, infeas_unc))

        signals = [
            error_bar_signal(
                obj_std,
                scale=scale_ref,
                units="1/h",
                source=backend.name,
                calibrated=False,
                details={
                    "objective_reaction": obj_rxn,
                    "wt_objective": round(wt_obj, 6),
                    "feasibility_rate": round(feasibility_rate, 4),
                    "n_samples": n_mc,
                },
            ),
            ensemble_disagreement_signal(
                obj_vals.tolist(),
                scale=scale_ref,
                units="1/h",
                source=f"{backend.name}:monte_carlo",
            ),
        ]

        data = MetabolicData(
            model_id=info.model_id,
            objective_reaction=obj_rxn,
            wt_objective=wt_obj,
            nominal_objective=float(nominal_sol.objective_value),
            objective_mean=obj_mean,
            objective_std=obj_std,
            objective_ci95=(float(q025), float(q975)),
            relative_objective_mean=rel_mean,
            relative_objective_std=rel_std,
            feasibility_rate=feasibility_rate,
            n_samples=n_mc,
            seed=int(params["seed"]),
            method=method,
            tracked_fluxes=tracked_stats,
            enzyme_activities=enzyme_activities,
            sensitivity=sensitivity,
            fva=nominal_sol.fva,
        )
        return Result(
            value=data,
            uncertainty=total_unc,
            fidelity=backend.fidelity,
            meta={
                "backend": backend.name,
                "model_source": model_source,
                "n_reactions": info.n_reactions,
                "n_metabolites": info.n_metabolites,
                "n_genes": info.n_genes,
                "capacity_mode": capacity_mode,
                SIGNALS_META_KEY: signals_to_meta(signals),
            },
        )

    return Feature(
        name=name,
        kind="metabolic",
        compute=compute,
        params={
            "model_source": model_source,
            "backend": backend.name,
            "method": method,
            "capacity_mode": capacity_mode,
            "n_samples": int(n_samples),
            "seed": int(seed),
            "gene_knockouts": list(ko_tuple),
            "bound_overrides": {k: list(v) for k, v in overrides_clean.items()},
            "tracked_reactions": list(tracked_tuple),
            "fva_reactions": list(fva_tuple),
            "fva_fraction": round(float(fva_fraction), 6),
            "compute_sensitivity": bool(compute_sensitivity),
            "perturbations": [s.to_params() for s in inline_specs],
            "upstream_perturbations": [s.to_params() for s in upstream_specs],
        },
        inputs=upstream_features,
        version="1",
    )

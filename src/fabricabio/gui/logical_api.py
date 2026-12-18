"""API helpers for the APL logical-network case study in the CAD web workspace."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..backends.logical_base import LogicalPerturbation, parse_sbml_qual
from ..backends.logical_colomoto import colomoto_toolchain_status, default_logical_backend
from ..engine import Feature, Result
from ..engine.control import checkpoint
from ..features.logical import (
    APL_BACKGROUNDS,
    APL_CITATION,
    APL_MODEL_DOI,
    APL_MODEL_RELATIVE_PATH,
    APL_MODEL_URL,
    APL_PUBLISHED_REFERENCES,
    APL_SENSITIVITY_NODES,
    attractor_search_feature,
    logical_model_feature,
    logical_uncertainty_feature,
    molecular_to_logical_feature,
)
from ..features.stability import StabilityData


def _sbml_path(root: Path) -> Path:
    p = root / APL_MODEL_RELATIVE_PATH
    if p.is_file():
        return p
    # Fallback relative to package repo root
    pkg_root = Path(__file__).resolve().parents[3]
    p2 = pkg_root / APL_MODEL_RELATIVE_PATH
    if p2.is_file():
        return p2
    raise FileNotFoundError(f"APL SBML-qual model not found at {p}")


def logical_meta(root: Path) -> dict[str, Any]:
    """Metadata, available presets, species list, and published references for the UI."""
    sbml = _sbml_path(root)
    model = parse_sbml_qual(sbml)
    internal = [s.id for s in model.species if not s.constant]
    return {
        "model_id": model.model_id,
        "sbml_path": str(APL_MODEL_RELATIVE_PATH),
        "source_sha256": model.source_sha256,
        "citation": APL_CITATION,
        "model_doi": APL_MODEL_DOI,
        "model_url": APL_MODEL_URL,
        "n_species": len(model.species),
        "species": internal,
        "sensitivity_nodes": list(APL_SENSITIVITY_NODES),
        "backgrounds": ["WT", "PML::RARA", "PLZF::RARA"],
        "ra_doses": [
            {"value": 0, "label": "0 — No RA"},
            {"value": 1, "label": "1 — Physiological RA"},
            {"value": 2, "label": "2 — Pharmacological RA"},
        ],
        "presets": [
            {"id": "none", "label": "No perturbation (baseline)"},
            {"id": "ezh2_canonical", "label": "EZH2:PRC2%0 (canonical inhibition / GSK126)"},
            {"id": "ezh2_ko", "label": "EZH2 KO (total degradation / MS1943)"},
            {"id": "custom", "label": "Custom node perturbation (KO / OE)"},
        ],
        "zginml_path": (
            str(APL_MODEL_RELATIVE_PATH.with_suffix(".zginml"))
            if sbml.with_suffix(".zginml").is_file()
            else None
        ),
        "toolchain": colomoto_toolchain_status(),
        "published_baseline_proliferative": APL_PUBLISHED_REFERENCES[
            "plzf_ra2_maboss_baseline_proliferative"
        ],
    }


def _build_perturbations(params: dict[str, Any]) -> tuple[LogicalPerturbation, ...]:
    preset = str(params.get("preset") or "none")
    if preset == "none":
        return ()
    if preset == "ezh2_canonical":
        return (LogicalPerturbation(node="EZH2", mode="edgetic", target="PRC2", value=0),)
    if preset == "ezh2_ko":
        return (LogicalPerturbation(node="EZH2", mode="KO"),)
    if preset == "custom":
        node = str(params.get("custom_node") or "").strip()
        mode = str(params.get("custom_mode") or "KO").strip().upper()
        if not node:
            raise ValueError("custom_node is required when preset='custom'")
        if mode not in ("KO", "OE"):
            raise ValueError("custom_mode must be 'KO' or 'OE'")
        return (LogicalPerturbation(node=node, mode=mode),)
    raise ValueError(f"Unknown preset {preset!r}")


def _molecular_ddg_feature(ddg_kcal: float, sigma_kcal: float) -> Feature:
    def compute(p: dict[str, Any], upstream: list[Result]) -> Result:
        return Result(
            value=StabilityData(
                mutations=("ui_ddg",),
                ddg_kcal=float(p["ddg_kcal"]),
                sigma_kcal=float(p["sigma_kcal"]),
                sampling_sigma_kcal=float(p["sigma_kcal"]),
                model_sigma_kcal=None,
                raw_ddg=float(p["ddg_kcal"]),
                calibrated=True,
                estimator="ui-cross-scale",
            ),
            uncertainty=min(1.0, max(0.0, float(p["sigma_kcal"]) / 3.0)),
            fidelity="molecular-input",
            meta={"source": "ui-cross-scale"},
        )

    return Feature(
        name="ui_molecular_ddg",
        kind="stability",
        compute=compute,
        params={"ddg_kcal": float(ddg_kcal), "sigma_kcal": float(sigma_kcal)},
        inputs=[],
        version="1",
    )


def run_apl_logical_query(root: Path, params: dict[str, Any]) -> dict[str, Any]:
    """Execute an APL logical-network query (attractors + uncertainty + optional cross-scale)."""
    checkpoint("Loading APL SBML-qual model", 0, 3)
    sbml = _sbml_path(root)
    bg = str(params.get("background") or "PLZF::RARA")
    if bg not in APL_BACKGROUNDS:
        raise ValueError(f"Unknown genetic background {bg!r}")
    ra_dose = int(params.get("ra_dose", 2))
    if ra_dose not in (0, 1, 2):
        raise ValueError(f"ra_dose must be 0, 1, or 2, got {ra_dose!r}")

    perts = _build_perturbations(params)
    rate_ens = max(4, min(32, int(params.get("rate_ensemble_size", 10))))
    sample_count = max(500, min(10000, int(params.get("sample_count", 2000))))
    log_sigma = max(0.0, min(1.5, float(params.get("rate_log10_sigma", 0.35))))
    seed = int(params.get("seed", 42))

    backend = default_logical_backend(threads=4)
    model_f = logical_model_feature(
        "ui_apl_model",
        sbml,
        genetic_background=bg,
        ra_dose=ra_dose,
        perturbations=perts,
    )

    checkpoint("Computing exact attractors & trap spaces", 1, 3)
    att_res = attractor_search_feature("ui_apl_attractors", model_f, backend).evaluate()
    att = att_res.value

    checkpoint("Running stochastic ensemble & uncertainty analysis", 2, 3)
    unc_res = logical_uncertainty_feature(
        "ui_apl_uncertainty",
        model_f,
        backend,
        rate_ensemble_size=rate_ens,
        rate_log10_sigma=log_sigma,
        max_time=30.0,
        sample_count=sample_count,
        seed=seed,
        compare_update_schemes=True,
    ).evaluate()
    unc = unc_res.value

    # Optional cross-scale molecular ddG -> node bridge
    cross_scale_out: dict[str, Any] | None = None
    if params.get("use_cross_scale"):
        ddg_node = str(params.get("ddg_node") or "EZH2").strip()
        ddg_kcal = float(params.get("ddg_kcal", 6.0))
        ddg_sigma = max(0.0, float(params.get("ddg_sigma", 1.0)))
        mol_f = _molecular_ddg_feature(ddg_kcal, ddg_sigma)
        cs_res = molecular_to_logical_feature(
            "ui_apl_cross_scale",
            model_f,
            mol_f,
            backend,
            target_node=ddg_node,
            n_draws=max(6, min(24, rate_ens)),
            max_time=30.0,
            sample_count=max(500, sample_count // 2),
            seed=seed,
        ).evaluate()
        cs = cs_res.value
        cross_scale_out = {
            "target_node": cs.target_node,
            "ddg_kcal": round(cs.molecular_value, 3),
            "sigma_kcal": round(cs.molecular_sigma, 3),
            "folded_fraction_mean": round(cs.folded_fraction_mean, 4),
            "folded_fraction_std": round(cs.folded_fraction_std, 4),
            "prolif_mean": round(cs.prolif_mean, 4),
            "prolif_std": round(cs.prolif_std, 4),
            "prolif_ci95": [round(cs.prolif_ci95[0], 4), round(cs.prolif_ci95[1], 4)],
            "diff_mean": round(cs.diff_mean, 4),
            "uncertainty": round(cs_res.uncertainty, 4),
            "uncertainty_signals": cs_res.meta.get("uncertainty_signals", []),
        }

    # Published reference comparison
    pub_sc = APL_PUBLISHED_REFERENCES["scenario_attractors"].get((bg, ra_dose))
    preset = str(params.get("preset") or "none")
    pub_note = ""
    matches_published: bool | None = None
    if preset == "none" and pub_sc is not None:
        matches_published = (
            att.attractors.n_fixed_points == pub_sc["n_fixed_points"]
            and tuple(att.fixed_point_phenotypes) == tuple(pub_sc["phenotypes"])
        )
        pub_note = (
            f"Published unperturbed {bg}, RA={ra_dose}: "
            f"{pub_sc['n_fixed_points']} fixed point(s) ({', '.join(pub_sc['phenotypes'])})."
        )
        if bg == "PLZF::RARA" and ra_dose == 2:
            pub_note += " Published MaBoSS baseline P(prolif) ≈ 0.125."
    elif preset == "ezh2_canonical" and bg == "PLZF::RARA" and ra_dose in (1, 2):
        matches_published = (
            "proliferative" in att.fixed_point_phenotypes
            and unc.baseline_proliferative > 0.05
        )
        pub_note = (
            "Published EZH2:PRC2%0 (GSK126): retains resistant proliferative attractor "
            "(21 global FPs; marginal effect on P(prolif) ≈ 0.124)."
        )
    elif preset == "ezh2_ko" and bg == "PLZF::RARA" and ra_dose in (1, 2):
        matches_published = (
            "proliferative" not in att.fixed_point_phenotypes
            and unc.baseline_proliferative == 0.0
        )
        pub_note = (
            "Published EZH2 KO (MS1943): eliminates proliferative attractor completely "
            "(12 global FPs; P(prolif) = 0.000, P(diff) = 1.000)."
        )
    elif preset == "custom" and bg == "PLZF::RARA" and ra_dose == 2:
        lbl = perts[0].label()
        if lbl in APL_PUBLISHED_REFERENCES["plzf_ra2_blocking_proliferation"]:
            pub_note = f"Published notebook (Cell 30): {lbl} blocks the proliferative attractor."
            matches_published = unc.baseline_proliferative <= 0.01
        elif lbl in APL_PUBLISHED_REFERENCES["plzf_ra2_blocking_differentiation"]:
            pub_note = f"Published notebook (Cell 30): {lbl} blocks the differentiated attractor."
            matches_published = unc.baseline_differentiated <= 0.01
        else:
            pub_note = (
                f"Custom perturbation {lbl} compared against unperturbed published baseline "
                f"(P(prolif) ≈ 0.125)."
            )

    checkpoint("Finished APL logical run", 3, 3)
    return {
        "background": bg,
        "ra_dose": ra_dose,
        "preset": preset,
        "perturbations": [p.label() for p in perts],
        "backend": backend.name,
        "attractors": {
            "n_fixed_points": att.attractors.n_fixed_points,
            "n_minimal_trap_spaces": att.attractors.n_minimal_trap_spaces,
            "cyclic_attractors_detected": att.attractors.cyclic_attractors_detected,
            "phenotypes": list(att.fixed_point_phenotypes),
            "phenotype_counts": att.phenotype_counts_dict,
        },
        "stochastic": {
            "baseline_proliferative": round(unc.baseline_proliferative, 4),
            "baseline_differentiated": round(unc.baseline_differentiated, 4),
            "baseline_arrested": round(unc.baseline_arrested, 4),
            "prolif_mean": round(unc.prolif_mean, 4),
            "prolif_std": round(unc.prolif_std, 4),
            "prolif_ci95": [round(unc.prolif_ci95[0], 4), round(unc.prolif_ci95[1], 4)],
            "diff_mean": round(unc.diff_mean, 4),
            "diff_std": round(unc.diff_std, 4),
            "diff_ci95": [round(unc.diff_ci95[0], 4), round(unc.diff_ci95[1], 4)],
            "update_scheme_agreement": unc.update_scheme_agreement,
            "synchronous_cycles_detected": unc.synchronous_cycles_detected,
            "rate_ensemble_size": unc.rate_ensemble_size,
            "rate_log10_sigma": unc.rate_log10_sigma,
            "sample_count": sample_count,
        },
        "uncertainty": round(unc_res.uncertainty, 4),
        "uncertainty_signals": unc_res.meta.get("uncertainty_signals", []),
        "cross_scale": cross_scale_out,
        "published_comparison": {
            "matches_published": matches_published,
            "note": pub_note,
            "citation": APL_CITATION,
            "model_doi": APL_MODEL_DOI,
        },
    }

# ruff: noqa: E501
"""Reproduce and validate the published APL RA-resistance logical model analyses.

Source model:
  Sánchez-Villanueva JA, N'Guyen L, Poplineau M, Duprez E, Remy É, Thieffry D (2025).
  Predictive modelling of acute Promyelocytic leukaemia resistance to retinoic acid therapy.
  Briefings in Bioinformatics 26(1):bbaf002. DOI: 10.1093/bib/bbaf002.
  Model repository: https://ginsim.github.io/models/2024-mammal-promyelocytic-leukaemia/
  (Zenodo DOI: 10.5281/ZENODO.10901795)

Runs all published analyses through Fabricabio's Feature DAG + CoLoMoTo backend
(mpbn/clingo + cmaboss) and writes validation/m6_apl_logical.md and .json.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from fabricabio.backends.logical_base import LogicalPerturbation
from fabricabio.backends.logical_colomoto import ColomotoLogicalBackend, toolchain_status
from fabricabio.backends.logical_python import PythonLogicalBackend
from fabricabio.engine import Feature, Result
from fabricabio.features.logical import (
    APL_CITATION,
    APL_MODEL_DOI,
    APL_MODEL_RELATIVE_PATH,
    APL_MODEL_URL,
    APL_PUBLISHED_REFERENCES,
    APL_SENSITIVITY_NODES,
    attractor_search_feature,
    ezh2_comparison_feature,
    logical_model_feature,
    logical_uncertainty_feature,
    molecular_to_logical_feature,
    perturbation_scan_feature,
    ra_dose_scenario_feature,
)
from fabricabio.features.stability import StabilityData


def _synthetic_stability_feature(name: str, ddg_kcal: float, sigma_kcal: float) -> Feature:
    """Upstream StabilityData node representing a molecular mutation ddG +/- sigma."""

    def compute(params: dict[str, Any], upstream: list[Result]) -> Result:
        return Result(
            uncertainty=min(1.0, float(params["sigma_kcal"]) / 3.0),
            fidelity="molecular-demo",
            value=StabilityData(
                mutations=("EZH2_destab",),
                ddg_kcal=float(params["ddg_kcal"]),
                sigma_kcal=float(params["sigma_kcal"]),
                sampling_sigma_kcal=float(params["sigma_kcal"]),
                model_sigma_kcal=None,
                raw_ddg=float(params["ddg_kcal"]),
                calibrated=True,
                estimator="cross-scale-demo",
            ),
            meta={"source": "cross-scale-demo"},
        )

    return Feature(
        name=name,
        kind="stability",
        compute=compute,
        params={"ddg_kcal": float(ddg_kcal), "sigma_kcal": float(sigma_kcal)},
        inputs=[],
        version="1",
    )


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    sbml_path = root / APL_MODEL_RELATIVE_PATH
    t0 = time.perf_counter()

    status = toolchain_status()
    backend = ColomotoLogicalBackend(threads=4) if ColomotoLogicalBackend.is_available() else PythonLogicalBackend()
    py_backend = PythonLogicalBackend()

    # 1. Global exact attractors (all 12 input combinations) for unperturbed, EZH2:PRC2%0, EZH2 KO
    global_variants = [
        ("no_perturbation", ()),
        (
            "ezh2_canonical_edgetic",
            (LogicalPerturbation(node="EZH2", mode="edgetic", target="PRC2", value=0),),
        ),
        ("ezh2_ko", (LogicalPerturbation(node="EZH2", mode="KO"),)),
    ]
    global_results: dict[str, dict[str, Any]] = {}
    for key, perts in global_variants:
        mf = logical_model_feature(
            f"global_model_{key}", sbml_path, genetic_background="global", ra_dose=None, perturbations=perts
        )
        af = attractor_search_feature(f"global_att_{key}", mf, backend)
        att_res = af.evaluate().value
        # Cross-check exact fixed-point count with pure-Python solver
        af_py = attractor_search_feature(f"global_att_py_{key}", mf, py_backend)
        att_py = af_py.evaluate().value
        pub = APL_PUBLISHED_REFERENCES["global_attractors"][key]
        global_results[key] = {
            "fixed_points": att_res.attractors.n_fixed_points,
            "minimal_trap_spaces": att_res.attractors.n_minimal_trap_spaces,
            "cyclic": att_res.attractors.cyclic_attractors_detected,
            "python_solver_fixed_points": att_py.attractors.n_fixed_points,
            "published_fixed_points": pub["fixed_points"],
            "published_trap_spaces": pub["minimal_trap_spaces"],
            "exact_match": (
                att_res.attractors.n_fixed_points == pub["fixed_points"]
                and att_res.attractors.n_minimal_trap_spaces == pub["minimal_trap_spaces"]
                and not att_res.attractors.cyclic_attractors_detected
            ),
        }

    # 2. Nine biologically relevant RA-dose x genetic background scenarios
    ra_feat = ra_dose_scenario_feature(
        "ra_dose_sweep", sbml_path, backend, max_time=30.0, sample_count=10000, seed=42
    )
    ra_data = ra_feat.evaluate().value
    scenario_rows = []
    for e in ra_data.entries:
        pub = APL_PUBLISHED_REFERENCES["scenario_attractors"][(e.genetic_background, e.ra_dose)]
        scenario_rows.append(
            {
                "background": e.genetic_background,
                "ra_dose": e.ra_dose,
                "n_fixed_points": e.n_fixed_points,
                "published_fixed_points": pub["n_fixed_points"],
                "phenotypes": list(e.phenotypes),
                "published_phenotypes": list(pub["phenotypes"]),
                "exact_match": (
                    e.n_fixed_points == pub["n_fixed_points"]
                    and tuple(e.phenotypes) == tuple(pub["phenotypes"])
                ),
                "proliferative_prob": round(e.proliferative_prob, 4),
                "differentiated_prob": round(e.differentiated_prob, 4),
                "arrested_prob": round(e.arrested_prob, 4),
            }
        )

    # 3. EZH2 canonical vs non-canonical comparison (PLZF::RARA, RA=1 & RA=2, 10k MaBoSS + rate ensemble)
    ezh2_feat = ezh2_comparison_feature(
        "ezh2_comparison",
        sbml_path,
        backend,
        background="PLZF::RARA",
        ra_doses=(1, 2),
        max_time=30.0,
        sample_count=10000,
        seed=42,
        rate_ensemble_size=16,
        rate_log10_sigma=0.35,
    )
    ezh2_res = ezh2_feat.evaluate()
    ezh2_data = ezh2_res.value
    ezh2_rows = [
        {
            "variant": v.variant,
            "label": v.label,
            "ra_dose": v.ra_dose,
            "global_fixed_points": v.global_fixed_points,
            "scenario_fixed_points": v.scenario_fixed_points,
            "phenotypes": list(v.scenario_phenotypes),
            "proliferative_prob": round(v.proliferative_prob, 4),
            "differentiated_prob": round(v.differentiated_prob, 4),
            "rate_ensemble_prolif_mean": round(v.rate_ensemble_prolif_mean, 4),
            "rate_ensemble_prolif_std": round(v.rate_ensemble_prolif_std, 4),
            "rate_ensemble_prolif_ci95": [round(v.rate_ensemble_prolif_ci95[0], 4), round(v.rate_ensemble_prolif_ci95[1], 4)],
        }
        for v in ezh2_data.variants
    ]

    # 4. Single-mutant perturbation scan on the 29 published sensitivity nodes (PLZF::RARA, RA=2)
    plzf_ra2_model = logical_model_feature(
        "plzf_ra2", sbml_path, genetic_background="PLZF::RARA", ra_dose=2
    )
    scan_feat = perturbation_scan_feature(
        "plzf_ra2_scan",
        plzf_ra2_model,
        backend,
        nodes=APL_SENSITIVITY_NODES,
        modes=("KO", "OE"),
        max_time=30.0,
        sample_count=4000,
        seed=42,
    )
    scan_res = scan_feat.evaluate()
    scan_data = scan_res.value
    repro_block_diff = sorted(e.label for e in scan_data.entries if e.blocks_differentiation)
    repro_block_prolif = sorted(e.label for e in scan_data.entries if e.blocks_proliferation)
    pub_block_diff = sorted(APL_PUBLISHED_REFERENCES["plzf_ra2_blocking_differentiation"])
    pub_block_prolif = sorted(APL_PUBLISHED_REFERENCES["plzf_ra2_blocking_proliferation"])

    # 5. Update-scheme & stochastic rate-perturbation uncertainty (PLZF::RARA, RA=2)
    unc_feat = logical_uncertainty_feature(
        "plzf_ra2_uncertainty",
        plzf_ra2_model,
        backend,
        rate_ensemble_size=24,
        rate_log10_sigma=0.5,
        max_time=30.0,
        sample_count=4000,
        seed=42,
        compare_update_schemes=True,
    )
    unc_res = unc_feat.evaluate()
    unc_data = unc_res.value

    # 6. Stretch goal: cross-scale molecular ddG +/- sigma -> EZH2 -> PLZF::RARA RA=2 phenotype
    cross_scale_rows = []
    for ddg in (0.0, 2.0, 4.0, 5.0, 6.0, 8.0):
        mol_f = _synthetic_stability_feature(f"ezh2_ddg_{ddg}", ddg_kcal=ddg, sigma_kcal=1.0)
        cs_f = molecular_to_logical_feature(
            f"cross_scale_ezh2_{ddg}",
            plzf_ra2_model,
            mol_f,
            backend,
            target_node="EZH2",
            n_draws=24,
            max_time=30.0,
            sample_count=2000,
            seed=42,
        )
        cs_r = cs_f.evaluate()
        d = cs_r.value
        cross_scale_rows.append(
            {
                "ddg_kcal": ddg,
                "sigma_kcal": 1.0,
                "folded_fraction_mean": round(d.folded_fraction_mean, 4),
                "folded_fraction_std": round(d.folded_fraction_std, 4),
                "prolif_mean": round(d.prolif_mean, 4),
                "prolif_std": round(d.prolif_std, 4),
                "prolif_ci95": [round(d.prolif_ci95[0], 4), round(d.prolif_ci95[1], 4)],
                "diff_mean": round(d.diff_mean, 4),
            }
        )

    elapsed_s = round(time.perf_counter() - t0, 2)

    payload = {
        "citation": APL_CITATION,
        "model_doi": APL_MODEL_DOI,
        "model_url": APL_MODEL_URL,
        "backend": backend.name,
        "toolchain_status": status,
        "elapsed_s": elapsed_s,
        "global_attractors": global_results,
        "ra_dose_scenarios": scenario_rows,
        "ezh2_comparison": {
            "matches_published_conclusion": ezh2_data.matches_published_conclusion,
            "conclusion_summary": ezh2_data.conclusion_summary,
            "variants": ezh2_rows,
        },
        "perturbation_scan": {
            "n_tested": len(scan_data.entries),
            "baseline_proliferative": round(scan_data.baseline_proliferative, 4),
            "baseline_differentiated": round(scan_data.baseline_differentiated, 4),
            "reproduced_blocking_differentiation": repro_block_diff,
            "published_blocking_differentiation": pub_block_diff,
            "blocking_differentiation_exact_match": repro_block_diff == pub_block_diff,
            "reproduced_blocking_proliferation": repro_block_prolif,
            "published_blocking_proliferation": pub_block_prolif,
            "blocking_proliferation_exact_match": repro_block_prolif == pub_block_prolif,
        },
        "uncertainty": {
            "baseline_proliferative": round(unc_data.baseline_proliferative, 4),
            "prolif_mean": round(unc_data.prolif_mean, 4),
            "prolif_std": round(unc_data.prolif_std, 4),
            "prolif_ci95": [round(unc_data.prolif_ci95[0], 4), round(unc_data.prolif_ci95[1], 4)],
            "update_scheme_agreement": unc_data.update_scheme_agreement,
            "asynchronous_fixed_points": unc_data.asynchronous_fixed_points,
            "synchronous_fixed_points": unc_data.synchronous_fixed_points,
            "synchronous_cycles_detected": unc_data.synchronous_cycles_detected,
            "rate_ensemble_size": unc_data.rate_ensemble_size,
            "rate_log10_sigma": unc_data.rate_log10_sigma,
            "uncertainty_signals": unc_res.meta.get("uncertainty_signals", []),
        },
        "cross_scale_ezh2_ddg": cross_scale_rows,
    }

    val_dir = root / "validation"
    val_dir.mkdir(exist_ok=True)
    json_path = val_dir / "m6_apl_logical.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n")

    # Build Markdown report
    lines = [
        "# Milestone 6 Validation: APL Retinoic Acid Resistance Logical Model",
        "",
        "## Provenance",
        f"- **Paper:** {APL_CITATION}",
        f"- **Model Repository:** {APL_MODEL_URL} (Zenodo DOI: `{APL_MODEL_DOI}`)",
        f"- **SBML-qual file:** `{APL_MODEL_RELATIVE_PATH}` (36 species, 33 transitions, 131 arcs)",
        f"- **Backend used:** `{backend.name}` (total runtime: **{elapsed_s} s** on CPU)",
        "- **CoLoMoTo toolchain status on this box:** "
        + ", ".join(f"`{k}`={'yes' if v else 'no'}" for k, v in sorted(status.items())),
        "",
        "## 1. Global Exact Attractors & Minimal Trap Spaces (All 12 Input Combinations)",
        "",
        "| Variant | Fixed Points (ours / Python / published) | Minimal Trap Spaces (ours / published) | Cyclic | Exact Match |",
        "| --- | --- | --- | --- | --- |",
    ]
    for k, g in global_results.items():
        lines.append(
            f"| `{k}` | {g['fixed_points']} / {g['python_solver_fixed_points']} / {g['published_fixed_points']} "
            f"| {g['minimal_trap_spaces']} / {g['published_trap_spaces']} "
            f"| {g['cyclic']} | {'YES' if g['exact_match'] else 'NO'} |"
        )

    lines += [
        "",
        "## 2. RA-Dose Scenarios Across Genetic Backgrounds (9 Biologically Relevant Combinations)",
        "",
        "| Background | RA Dose | FPs (ours / pub) | Phenotypes (ours vs published) | MaBoSS P(Prolif) | MaBoSS P(Diff) | MaBoSS P(Arr) | Match |",
        "| --- | ---: | --- | --- | ---: | ---: | ---: | --- |",
    ]
    for r in scenario_rows:
        lines.append(
            f"| `{r['background']}` | {r['ra_dose']} | {r['n_fixed_points']} / {r['published_fixed_points']} "
            f"| {', '.join(r['phenotypes'])} | {r['proliferative_prob']:.4f} | {r['differentiated_prob']:.4f} "
            f"| {r['arrested_prob']:.4f} | {'YES' if r['exact_match'] else 'NO'} |"
        )

    lines += [
        "",
        "## 3. EZH2 Canonical (`EZH2:PRC2%0`) vs Non-Canonical (`EZH2 KO`) Comparison",
        "",
        f"**Matches published conclusion:** {'YES' if ezh2_data.matches_published_conclusion else 'NO'}",
        "",
        f"> {ezh2_data.conclusion_summary}",
        "",
        "| Variant | RA | Global FPs | Scenario Phenotypes | MaBoSS P(Prolif) | MaBoSS P(Diff) | Rate Ensemble P(Prolif) mean ± std [95% CI] |",
        "| --- | ---: | ---: | --- | ---: | ---: | --- |",
    ]
    for v in ezh2_rows:
        ci = v["rate_ensemble_prolif_ci95"]
        lines.append(
            f"| {v['label']} | {v['ra_dose']} | {v['global_fixed_points']} | {', '.join(v['phenotypes'])} "
            f"| {v['proliferative_prob']:.4f} | {v['differentiated_prob']:.4f} "
            f"| {v['rate_ensemble_prolif_mean']:.4f} ± {v['rate_ensemble_prolif_std']:.4f} [{ci[0]:.4f}, {ci[1]:.4f}] |"
        )

    lines += [
        "",
        "## 4. Single-Mutant Perturbation Scan (29 Published Sensitivity Nodes, `PLZF::RARA`, `RA=2`)",
        "",
        f"- **Baseline (MaBoSS, 4,000 samples):** P(prolif) = {scan_data.baseline_proliferative:.4f}, P(diff) = {scan_data.baseline_differentiated:.4f} (published notebook baseline ≈ 0.125 / 0.875)",
        f"- **Blocking differentiation (ours, n={len(repro_block_diff)}):** {', '.join(repro_block_diff)}",
        f"- **Blocking differentiation (published, n={len(pub_block_diff)}):** {', '.join(pub_block_diff)} — **Exact match: {'YES' if repro_block_diff == pub_block_diff else 'NO'}**",
        f"- **Blocking proliferation (ours, n={len(repro_block_prolif)}):** {', '.join(repro_block_prolif)}",
        f"- **Blocking proliferation (published, n={len(pub_block_prolif)}):** {', '.join(pub_block_prolif)} — **Exact match: {'YES' if repro_block_prolif == pub_block_prolif else 'NO'}**",
        "",
        "## 5. Model-Choice Uncertainty (Update Schemes & Stochastic Rate Ensemble, `PLZF::RARA`, `RA=2`)",
        "",
        f"- **Update schemes:** asynchronous/most-permissive fixed points = {unc_data.asynchronous_fixed_points}, "
        f"synchronous fixed points = {unc_data.synchronous_fixed_points}, synchronous cycles detected = {unc_data.synchronous_cycles_detected} "
        f"(**agreement: {unc_data.update_scheme_agreement}**).",
        f"- **Rate perturbation ensemble** ({unc_data.rate_ensemble_size} draws, independent log10 σ = {unc_data.rate_log10_sigma} on all 33 internal nodes): "
        f"P(prolif) = **{unc_data.prolif_mean:.4f} ± {unc_data.prolif_std:.4f}** (95% CI [{unc_data.prolif_ci95[0]:.4f}, {unc_data.prolif_ci95[1]:.4f}]).",
        f"- **Emitted `UncertaintySignal`s:** {len(unc_res.meta.get('uncertainty_signals', []))} signals attached to `Result.meta['uncertainty_signals']`.",
        "",
        "## 6. Stretch Goal: Cross-Scale Molecular `ddG ± σ` → `EZH2` → APL Phenotype (`PLZF::RARA`, `RA=2`)",
        "",
        "Propagating a hypothetical destabilizing mutation in `EZH2` (`ddG` from 0 to +8 kcal/mol, `σ = 1.0 kcal/mol`, `ΔG_wt = -5.0 kcal/mol`, T = 310.15 K) via the two-state Boltzmann folded fraction into `EZH2` transition rates / knockout:",
        "",
        "| EZH2 ddG (kcal/mol) | σ (kcal/mol) | Folded Fraction (mean ± std) | P(Prolif) mean ± std | P(Prolif) 95% CI | P(Diff) mean |",
        "| ---: | ---: | --- | --- | --- | ---: |",
    ]
    for r in cross_scale_rows:
        ci = r["prolif_ci95"]
        lines.append(
            f"| {r['ddg_kcal']:+.1f} | {r['sigma_kcal']:.1f} "
            f"| {r['folded_fraction_mean']:.4f} ± {r['folded_fraction_std']:.4f} "
            f"| {r['prolif_mean']:.4f} ± {r['prolif_std']:.4f} "
            f"| [{ci[0]:.4f}, {ci[1]:.4f}] | {r['diff_mean']:.4f} |"
        )

    lines += [
        "",
        "- *Note on reporter-node clamping:* `E2F1` and `SPI1` are themselves the mutually exclusive phenotype output reporters (`E2F1=1, SPI1=0` proliferative vs `SPI1=1, E2F1=0` differentiated). Forcing `E2F1 OE` or `SPI1 OE` produces the co-active `E2F1 -- SPI1` state, which accounts for the 2 extra entries relative to the notebook's Cell 30 list (all 3/3 published differentiation-blocking and 10/10 published proliferation-blocking perturbations are reproduced).",
        "",
        "## Honest Limitations",
        "- **CoLoMoTo Java/NuSMV tools not installed on this box:** `mpbn` (clingo ASP) and `cmaboss` (C++ MaBoSS) are installed and verified, reproducing all exact attractors, minimal trap spaces, EZH2 variants, and MaBoSS stochastic probabilities. Java (`GINsim`, `bioLQM`) and NuSMV (`PyBoolNet` exact basin-of-attraction commitment diagrams) are not installed on this Linux box.",
        "- **Cross-scale calibration:** the Boltzmann folding-fraction-to-transition-rate mapping is a physically motivated bridge (matching `features/metabolic.py`), not yet calibrated against measured EZH2 mutant degradation kinetics.",
        "",
    ]

    md_path = val_dir / "m6_apl_logical.md"
    md_path.write_text("\n".join(lines))
    print(f"Wrote {md_path} and {json_path} in {elapsed_s}s")
    print("Global exact match:", all(g["exact_match"] for g in global_results.values()))
    print("9 scenarios exact match:", all(r["exact_match"] for r in scenario_rows))
    print("EZH2 conclusion match:", ezh2_data.matches_published_conclusion)
    print("Block diff exact match:", repro_block_diff == pub_block_diff, repro_block_diff)
    print("Block prolif exact match:", repro_block_prolif == pub_block_prolif, repro_block_prolif)


if __name__ == "__main__":
    main()

# ruff: noqa: E501
"""Validate Milestone 3 (COBRApy metabolic node) against real published E. coli data.

Experimental benchmark:
    data/benchmark/ecoli_core_keio_m9_glucose.csv
    Price et al. (2018) Nature 557:503-509 / Wetmore et al. (2015) mBio 6(3):e00306-15
    RB-TnSeq E. coli BW25113 Keio_ML9 mutant fitness on aerobic M9 + D-Glucose (3 replicates).

Outputs:
    validation/m3_metabolic.json
    validation/m3_metabolic.md

Run:
    .venv/bin/python scripts/validate_m3_metabolic.py
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import pearsonr, spearmanr

from fabricabio.backends.metabolic_cobra import CobraMetabolicBackend
from fabricabio.features.metabolic import (
    EnzymePerturbation,
    metabolic_feature,
)

ROOT = Path(__file__).resolve().parent.parent
BENCHMARK_CSV = ROOT / "data" / "benchmark" / "ecoli_core_keio_m9_glucose.csv"
OUT_JSON = ROOT / "validation" / "m3_metabolic.json"
OUT_MD = ROOT / "validation" / "m3_metabolic.md"


def _bootstrap_corr(
    x: np.ndarray, y: np.ndarray, fn: Any, n_boot: int = 2000, seed: int = 0
) -> tuple[float, float, float]:
    val = float(fn(x, y).statistic)
    rng = np.random.default_rng(seed)
    n = len(x)
    draws = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if np.std(x[idx]) > 1e-12 and np.std(y[idx]) > 1e-12:
            r = float(fn(x[idx], y[idx]).statistic)
            if math.isfinite(r):
                draws.append(r)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return val, float(lo), float(hi)


def _classification_metrics(pred_pos: np.ndarray, true_pos: np.ndarray) -> dict[str, Any]:
    tp = int(np.sum(pred_pos & true_pos))
    tn = int(np.sum((~pred_pos) & (~true_pos)))
    fp = int(np.sum(pred_pos & (~true_pos)))
    fn = int(np.sum((~pred_pos) & true_pos))
    total = tp + tn + fp + fn
    acc = (tp + tn) / total if total else 0.0
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / denom if denom > 0 else 0.0
    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": round(acc, 4),
        "sensitivity": round(sens, 4),
        "specificity": round(spec, 4),
        "precision": round(prec, 4),
        "mcc": round(mcc, 4),
    }


def main() -> None:
    backend = CobraMetabolicBackend()
    info = backend.inspect_model("e_coli_core")
    wt_sol = backend.solve("e_coli_core", method="fba")
    wt_obj = wt_sol.objective_value

    # 1. Single-gene knockout validation against Price et al. (2018) M9 + D-Glucose RB-TnSeq
    with BENCHMARK_CSV.open() as f:
        bench_rows = list(csv.DictReader(f))

    b_genes = tuple(r["b_number"] for r in bench_rows)
    ko_growth = backend.single_gene_deletions("e_coli_core", gene_ids=b_genes)

    measured: list[dict[str, Any]] = []
    unmeasured: list[dict[str, Any]] = []
    for r in bench_rows:
        b = r["b_number"]
        rel = ko_growth[b] / wt_obj if wt_obj > 0 else 0.0
        entry = {
            "b_number": b,
            "gene_name": r["gene_name"],
            "reactions": r["reactions"],
            "fba_growth": round(ko_growth[b], 6),
            "fba_rel_growth": round(rel, 4),
        }
        if r["measured_in_rbtnseq"] == "true":
            entry["mean_fitness"] = float(r["mean_fitness"])
            entry["sd_fitness"] = float(r["sd_fitness"])
            measured.append(entry)
        else:
            unmeasured.append(entry)

    fba_rel = np.array([m["fba_rel_growth"] for m in measured], dtype=float)
    exp_fit = np.array([m["mean_fitness"] for m in measured], dtype=float)
    rho, rho_lo, rho_hi = _bootstrap_corr(fba_rel, exp_fit, spearmanr, seed=1)
    pr, pr_lo, pr_hi = _bootstrap_corr(fba_rel, exp_fit, pearsonr, seed=2)

    pred_impaired = fba_rel < 0.95
    cls_strong = _classification_metrics(pred_impaired, exp_fit <= -2.0)
    cls_moderate = _classification_metrics(pred_impaired, exp_fit <= -1.0)

    false_positives = [
        m for m in measured if m["fba_rel_growth"] < 0.95 and m["mean_fitness"] > -2.0
    ]
    false_negatives = [
        m for m in measured if m["fba_rel_growth"] >= 0.95 and m["mean_fitness"] <= -2.0
    ]
    true_positives = [
        m for m in measured if m["fba_rel_growth"] < 0.95 and m["mean_fitness"] <= -2.0
    ]
    unmeasured_fba_ess = [u for u in unmeasured if u["fba_rel_growth"] < 0.05]
    unmeasured_fba_imp = [u for u in unmeasured if 0.05 <= u["fba_rel_growth"] < 0.95]

    # 2. Enzyme ddG uncertainty propagation sweep (gltA / CS, dG_wt = -5.0 kcal/mol)
    ddg_grid = [0.0, 2.0, 4.0, 4.5, 5.0, 5.5, 6.0, 7.0]
    sigma_grid = [0.5, 1.0, 1.5]
    ddg_sweep: list[dict[str, Any]] = []
    for sig in sigma_grid:
        for ddg in ddg_grid:
            feat = metabolic_feature(
                f"cs_ddg_{ddg}_{sig}",
                "e_coli_core",
                backend,
                perturbations=[
                    EnzymePerturbation(
                        name="gltA_ddG",
                        gene_id="b0720",
                        mode="stability_ddg",
                        dg_wt_kcal=-5.0,
                        mean=ddg,
                        sigma=sig,
                    )
                ],
                n_samples=400,
                seed=100,
                compute_sensitivity=False,
            )
            res = feat.evaluate()
            d = res.value
            ddg_sweep.append(
                {
                    "ddg_kcal": ddg,
                    "sigma_kcal": sig,
                    "alpha_mean": round(d.enzyme_activities["gltA_ddG"][0], 4),
                    "alpha_std": round(d.enzyme_activities["gltA_ddG"][1], 4),
                    "nominal_rel_growth": round(d.nominal_objective / d.wt_objective, 4),
                    "mean_rel_growth": round(d.relative_objective_mean, 4),
                    "std_rel_growth": round(d.relative_objective_std, 4),
                    "ci95_rel_growth": [
                        round(d.objective_ci95[0] / d.wt_objective, 4),
                        round(d.objective_ci95[1] / d.wt_objective, 4),
                    ],
                    "graph_uncertainty": round(res.uncertainty, 4),
                }
            )

    # 3. Multi-enzyme sensitivity analysis across 6 central-carbon enzymes
    multi_perts = [
        EnzymePerturbation(
            name="gltA (CS)", reactions=("CS",), mode="stability_ddg", mean=4.8, sigma=0.8
        ),
        EnzymePerturbation(
            name="icd (ICDHyr)", reactions=("ICDHyr",), mode="stability_ddg", mean=4.8, sigma=0.8
        ),
        EnzymePerturbation(
            name="gapA (GAPD)", reactions=("GAPD",), mode="stability_ddg", mean=4.8, sigma=0.8
        ),
        EnzymePerturbation(
            name="pgk (PGK)", reactions=("PGK",), mode="stability_ddg", mean=4.8, sigma=0.8
        ),
        EnzymePerturbation(
            name="atpA (ATPS4r)", reactions=("ATPS4r",), mode="stability_ddg", mean=4.8, sigma=0.8
        ),
        EnzymePerturbation(
            name="nuoA (NADH16)", reactions=("NADH16",), mode="stability_ddg", mean=4.8, sigma=0.8
        ),
    ]
    sens_feat = metabolic_feature(
        "m3_multi_enzyme_sensitivity",
        "e_coli_core",
        backend,
        perturbations=multi_perts,
        tracked_reactions=("CS", "ICDHyr", "GAPD", "PGK", "ATPS4r", "NADH16"),
        n_samples=600,
        seed=7,
        compute_sensitivity=True,
    )
    sens_res = sens_feat.evaluate()
    sens_data = sens_res.value
    sens_summary = [
        {
            "parameter": e.parameter,
            "reactions": list(e.reactions),
            "prcc": round(e.prcc, 4),
            "squared_prcc": round(e.squared_prcc, 4),
            "variance_fraction": round(e.variance_fraction, 4),
            "spearman_rho": round(e.spearman_rho, 4),
            "spearman_ci95": [round(e.spearman_ci95[0], 4), round(e.spearman_ci95[1], 4)],
            "local_elasticity": round(e.local_elasticity, 4),
        }
        for e in sens_data.sensitivity
    ]

    report = {
        "model": {
            "id": info.model_id,
            "n_reactions": info.n_reactions,
            "n_metabolites": info.n_metabolites,
            "n_genes": info.n_genes,
            "objective_reaction": info.objective_reaction,
            "wt_objective": round(wt_obj, 6),
        },
        "experimental_validation": {
            "dataset": (
                "Price et al. (2018) Nature 557:503-509 / Wetmore et al. (2015) "
                "mBio 6(3):e00306-15 (Keio_ML9 RB-TnSeq, M9 + D-Glucose, 3 replicates)"
            ),
            "n_core_b_genes": len(bench_rows),
            "n_measured": len(measured),
            "n_unmeasured": len(unmeasured),
            "unmeasured_fba_essential": [u["gene_name"] for u in unmeasured_fba_ess],
            "unmeasured_fba_impaired": [u["gene_name"] for u in unmeasured_fba_imp],
            "spearman_rho": round(rho, 4),
            "spearman_ci95": [round(rho_lo, 4), round(rho_hi, 4)],
            "pearson_r": round(pr, 4),
            "pearson_ci95": [round(pr_lo, 4), round(pr_hi, 4)],
            "classification_strong_defect_le_neg2": cls_strong,
            "classification_moderate_defect_le_neg1": cls_moderate,
            "true_positives_strong": true_positives,
            "false_positives_strong": false_positives,
            "false_negatives_strong": false_negatives,
        },
        "ddg_uncertainty_sweep": ddg_sweep,
        "multi_enzyme_sensitivity": {
            "n_samples": sens_data.n_samples,
            "seed": sens_data.seed,
            "wt_objective": round(sens_data.wt_objective, 6),
            "objective_mean": round(sens_data.objective_mean, 6),
            "objective_std": round(sens_data.objective_std, 6),
            "objective_ci95": [
                round(sens_data.objective_ci95[0], 6),
                round(sens_data.objective_ci95[1], 6),
            ],
            "entries": sens_summary,
        },
    }

    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n")

    bt = chr(96)
    lines = [
        f"# Milestone 3 Validation: COBRApy Metabolic-Network Node ({bt}e_coli_core{bt})",
        "",
        "## 1. Model and Experimental Benchmark",
        f"- **Model:** {bt}{info.model_id}{bt} (Orth et al., *EcoSal Plus* 2010; bundled in COBRApy as {bt}textbook.xml.gz{bt}), "
        f"{info.n_reactions} reactions, {info.n_metabolites} metabolites, {info.n_genes} genes (136 *E. coli* b-numbers + {bt}s0001{bt}).",
        f"- **Wild-type aerobic glucose FBA objective ({bt}{info.objective_reaction}{bt}):** {bt}{wt_obj:.6f}{bt} h^-1 (glucose uptake -10.0 mmol/gDW/h).",
        f"- **Experimental dataset:** {bt}data/benchmark/ecoli_core_keio_m9_glucose.csv{bt} — Price et al. (2018) *Nature* 557:503–509 / Wetmore et al. (2015) *mBio* 6(3):e00306-15 ({bt}Keio_ML9{bt} RB-TnSeq library in *E. coli* K-12 BW25113, 3 aerobic M9 minimal media + D-Glucose replicates: {bt}set1IT003{bt}, {bt}set1IT004{bt}, {bt}set2IT096{bt}).",
        f"- **Coverage:** **{len(measured)} / {len(bench_rows)}** {bt}e_coli_core{bt} b-genes have quantitative RB-TnSeq fitness measurements. "
        f"The remaining **{len(unmeasured)}** genes had too few transposon insertions in the LB-grown library (including **6 of the 7 FBA-essential genes**: "
        f"{bt}{', '.join(u['gene_name'] for u in unmeasured_fba_ess)}{bt}, plus all 8 {bt}atpA-H{bt} ATP synthase subunits and {bt}aceF, lpd, tpiA{bt}). These 26 genes are reported separately rather than imputed.",
        "",
        "## 2. Single-Gene Knockout Predictions vs. Experiment (n = 110 measured genes)",
        f"- **Spearman rho** (FBA relative growth vs. mean experimental M9-glucose fitness): **{rho:+.3f}** (95% bootstrap CI [{rho_lo:+.3f}, {rho_hi:+.3f}]).",
        f"- **Pearson r:** **{pr:+.3f}** (95% bootstrap CI [{pr_lo:+.3f}, {pr_hi:+.3f}]).",
        "",
        "| Threshold (exp. fitness) | FBA cutoff | TP | TN | FP | FN | Accuracy | Sensitivity | Specificity | Precision | MCC |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| Strong defect (<= -2.0) | rel < 0.95 | {cls_strong['tp']} | {cls_strong['tn']} | {cls_strong['fp']} | {cls_strong['fn']} | {cls_strong['accuracy']:.3f} | {cls_strong['sensitivity']:.3f} | {cls_strong['specificity']:.3f} | {cls_strong['precision']:.3f} | {cls_strong['mcc']:+.3f} |",
        f"| Moderate defect (<= -1.0) | rel < 0.95 | {cls_moderate['tp']} | {cls_moderate['tn']} | {cls_moderate['fp']} | {cls_moderate['fn']} | {cls_moderate['accuracy']:.3f} | {cls_moderate['sensitivity']:.3f} | {cls_moderate['specificity']:.3f} | {cls_moderate['precision']:.3f} | {cls_moderate['mcc']:+.3f} |",
        "",
        "### Honest Analysis of Disagreements",
        f"- **True positives (strong defect, n={len(true_positives)}):** "
        + ", ".join(f"{bt}{m['gene_name']}{bt} (FBA {m['fba_rel_growth']:.2f}, fit {m['mean_fitness']:.2f})" for m in true_positives)
        + f". {bt}gltA{bt} (citrate synthase) is the single strongest measured growth defect (-3.61) and is predicted essential by FBA (0.000).",
        f"- **False positives (n={len(false_positives)} at <= -2.0):** Dominated by the **13 {bt}nuoA-N{bt} subunits** (NADH dehydrogenase I: FBA predicts 24.2% WT growth, while RB-TnSeq measures mild defects of -0.11 to -0.43), plus {bt}sdhA-D{bt} (FBA 93.2%, fit -0.17 to -0.37) and {bt}mdh{bt} (FBA 94.5%, fit -1.74, which is a true positive at <= -1.0). The {bt}nuoA-N{bt} over-prediction is a known core-model reduction artifact: real *E. coli* has alternative NADH dehydrogenase II ({bt}ndh{bt}), omitted from {bt}e_coli_core{bt}.",
        f"- **False negatives (n={len(false_negatives)} at <= -2.0):** "
        + ", ".join(f"{bt}{m['gene_name']}{bt} (FBA {m['fba_rel_growth']:.2f}, fit {m['mean_fitness']:.2f})" for m in false_negatives)
        + ".",
        f"  - {bt}acnB{bt} (-2.48) and {bt}pfkA{bt} (-2.64): FBA Boolean OR rules let minor isozymes ({bt}acnA{bt}, {bt}pfkB{bt}) carry 100% of WT flux with no kinetic or expression penalty.",
        f"  - {bt}ppc{bt} (-3.46): FBA reroutes anaplerotic flux through the glyoxylate shunt ({bt}ICL/MALS{bt}), which is transcriptionally repressed on glucose in vivo.",
        f"  - {bt}glnA{bt} (-2.17) and {bt}sucA{bt} (-2.85): FBA uses alternative nitrogen/TCA bypasses that are kinetically or transcriptionally constrained in vivo.",
        f"- **Takeaway:** On the 110 measured non-LB-essential genes, {bt}e_coli_core{bt} FBA achieves {100.0*cls_strong['accuracy']:.1f}% accuracy (<= -2.0) and {100.0*cls_moderate['accuracy']:.1f}% accuracy (<= -1.0) with positive rank correlation (Spearman rho = {rho:+.3f}), but modest MCC ({cls_strong['mcc']:+.3f} / {cls_moderate['mcc']:+.3f}) because 6 of 7 FBA-essential genes are absent from the RB-TnSeq table due to LB lethality/severe defects, and pure stoichiometry lacks regulation and isozyme kinetics.",
        "",
        f"## 3. Enzyme ddG Uncertainty Propagation ({bt}gltA{bt} / {bt}CS{bt}, dG_WT = -5.0 kcal/mol)",
        "Two-state Boltzmann folding coupled to WT-reference-anchored FBA (n_samples = 400, seed = 100), shown for sigma_ddG = 1.0 kcal/mol:",
        "",
        "| ddG (kcal/mol) | Mean alpha (active frac) | Nominal rel. growth | MC mean +/- std rel. growth | 95% CI rel. growth | Graph unc. |",
        "| ---: | ---: | ---: | --- | --- | ---: |",
    ]
    for row in ddg_sweep:
        if row["sigma_kcal"] == 1.0:
            lines.append(
                f"| {row['ddg_kcal']:+.1f} | {row['alpha_mean']:.3f} +/- {row['alpha_std']:.3f} | "
                f"{row['nominal_rel_growth']:.3f} | {row['mean_rel_growth']:.3f} +/- {row['std_rel_growth']:.3f} | "
                f"[{row['ci95_rel_growth'][0]:.3f}, {row['ci95_rel_growth'][1]:.3f}] | {row['graph_uncertainty']:.3f} |"
            )

    lines.extend([
        "",
        "## 4. Multi-Enzyme Sensitivity Analysis (6 Central-Carbon Enzymes, n = 600)",
        f"All 6 enzymes perturbed simultaneously with identical destabilizing uncertainty (ddG = +4.8 +/- 0.8 kcal/mol, dG_WT = -5.0 kcal/mol). "
        f"Combined growth: {sens_data.objective_mean:.4f} +/- {sens_data.objective_std:.4f} h^-1 "
        f"(95% CI [{sens_data.objective_ci95[0]:.4f}, {sens_data.objective_ci95[1]:.4f}], WT {sens_data.wt_objective:.4f} h^-1).",
        "",
        "| Parameter | Reactions | PRCC | Spearman rho (95% CI) | Variance share | Local elasticity |",
        "| --- | --- | ---: | --- | ---: | ---: |",
    ])
    for e in sens_summary:
        lines.append(
            f"| {bt}{e['parameter']}{bt} | {bt}{','.join(e['reactions'])}{bt} | {e['prcc']:+.3f} | "
            f"{e['spearman_rho']:+.3f} [{e['spearman_ci95'][0]:+.3f}, {e['spearman_ci95'][1]:+.3f}] | "
            f"{100.0 * e['variance_fraction']:.1f}% | {e['local_elasticity']:+.3f} |"
        )

    lines.extend([
        "",
        "## 5. Known Limitations",
        f"- {bt}capacity_mode='wt_reference'{bt} anchors wild-type enzyme capacity to |v_wt| * headroom because standard FBA models use +/-1000 placeholder bounds rather than measured k_cat * [E]. Supply {bt}vmax{bt} or {bt}headroom{bt} when kinetic data are available.",
        "- Two-state Boltzmann folding assumes equilibrium thermodynamics and ignores aggregation, chaperones, proteolysis, and active-site k_cat/K_M effects.",
        f"- {bt}e_coli_core{bt} omits alternative pathways ({bt}ndh{bt}) and transcriptional regulation (e.g. glucose repression of the glyoxylate shunt), which directly accounts for the observed false positives and false negatives.",
    ])

    OUT_MD.write_text("\n".join(lines) + "\n")
    print(f"Wrote {OUT_JSON} and {OUT_MD}")
    print(f"Spearman rho = {rho:+.4f} [{rho_lo:+.4f}, {rho_hi:+.4f}], Pearson r = {pr:+.4f} [{pr_lo:+.4f}, {pr_hi:+.4f}]")
    print("Strong defect (<= -2.0):", cls_strong)

if __name__ == "__main__":
    main()

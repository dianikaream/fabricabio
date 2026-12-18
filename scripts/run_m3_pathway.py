"""End-to-end Milestone 3 example: mutation -> stability ddG -> e_coli_core flux with uncertainty.

Run:
    .venv/bin/python scripts/run_m3_pathway.py
"""

from __future__ import annotations

from fabricabio.backends.metabolic_cobra import CobraMetabolicBackend, cobra_available
from fabricabio.engine import Feature, Result
from fabricabio.features.metabolic import (
    EnzymePerturbation,
    enzyme_activity_feature,
    metabolic_feature,
)
from fabricabio.features.sequence import mutation_feature, sequence_feature
from fabricabio.features.stability import StabilityData


def _mock_stability_from_mutation(
    name: str, mut_node: Feature, ddg_kcal: float, sigma_kcal: float
) -> Feature:
    """Wrap a calibrated ddG +/- sigma estimate as a StabilityData Feature node.

    In a full pipeline this comes from stability_feature(wt_md, mut_md, ...);
    here we wire it to a real mutation_feature so editing the mutation invalidates
    the downstream metabolic node through the normal DAG.
    """

    def compute(params: dict, upstream: list[Result]) -> Result:
        muts = tuple(upstream[0].meta.get("mutations", ()))
        data = StabilityData(
            mutations=muts,
            ddg_kcal=float(params["ddg_kcal"]),
            sigma_kcal=float(params["sigma_kcal"]),
            sampling_sigma_kcal=float(params["sigma_kcal"]),
            model_sigma_kcal=None,
            raw_ddg=float(params["ddg_kcal"]),
            calibrated=True,
            estimator="example",
        )
        unc = data.sigma_kcal / (data.sigma_kcal + 1.0)
        return Result(value=data, uncertainty=unc, fidelity="calibrated_ddg")

    return Feature(
        name=name,
        kind="stability",
        compute=compute,
        params={"ddg_kcal": ddg_kcal, "sigma_kcal": sigma_kcal},
        inputs=[mut_node],
    )


def main() -> None:
    if not cobra_available():
        raise SystemExit('COBRApy is not installed. Run: pip install "fabricabio[metabolic]"')

    backend = CobraMetabolicBackend()

    # 1. Molecule -> Pathway: citrate synthase (gltA / b0720 -> CS reaction)
    #    destabilizing mutation ddG = +5.2 +/- 0.9 kcal/mol (dG_wt = -5.0 kcal/mol)
    wt_seq = sequence_feature(
        "gltA_wt", "MADTKAKLTLNGDTAVELDVLKGTLGQDVIDIRTLGSKGVFTFDPGFTST", "protein"
    )
    mut_seq = mutation_feature("gltA_mut", wt_seq, ["A2V"])
    stab = _mock_stability_from_mutation("gltA_stability", mut_seq, ddg_kcal=5.2, sigma_kcal=0.9)

    # Second uncertain enzyme: isocitrate dehydrogenase (icd / b1136 -> ICDHyr)
    icd_act = enzyme_activity_feature(
        "icd_activity", activity=0.85, sigma=0.15, gene_id="b1136", reactions=("ICDHyr",)
    )

    pathway = metabolic_feature(
        "ecoli_core_pathway",
        "e_coli_core",
        backend,
        upstream_perturbations=[
            (
                stab,
                EnzymePerturbation(
                    name="gltA_ddG",
                    gene_id="b0720",
                    mode="stability_ddg",
                    dg_wt_kcal=-5.0,
                ),
            ),
            (
                icd_act,
                EnzymePerturbation(
                    name="icd_activity",
                    gene_id="b1136",
                    mode="activity_scale",
                ),
            ),
        ],
        tracked_reactions=("CS", "ICDHyr", "EX_glc__D_e", "EX_o2_e"),
        n_samples=250,
        seed=42,
    )

    res = pathway.evaluate()
    m = res.value
    print(f"Model: {m.model_id} ({res.meta['n_reactions']} rxns, {res.meta['n_genes']} genes)")
    print(f"WT growth ({m.objective_reaction}): {m.wt_objective:.4f} 1/h")
    print(
        f"Perturbed growth: {m.objective_mean:.4f} +/- {m.objective_std:.4f} 1/h "
        f"(95% CI [{m.objective_ci95[0]:.4f}, {m.objective_ci95[1]:.4f}], "
        f"{100.0 * m.relative_objective_mean:.1f}% WT, "
        f"feasibility={100.0 * m.feasibility_rate:.1f}%)"
    )
    print(f"Graph uncertainty: {res.uncertainty:.3f}")
    print("\nTracked fluxes (mmol/gDW/h):")
    for rxn, st in m.tracked_fluxes.items():
        print(
            f"  {rxn:26s} WT={st.wt_flux:8.3f}  mean={st.mean:8.3f} +/- {st.std:6.3f}  "
            f"95% CI=[{st.q025:7.3f}, {st.q975:7.3f}]"
        )
    print("\nSensitivity analysis (ranked by |PRCC|):")
    for s in m.sensitivity:
        print(
            f"  {s.parameter:16s} PRCC={s.prcc:+.3f}  Spearman={s.spearman_rho:+.3f} "
            f"[{s.spearman_ci95[0]:+.3f}, {s.spearman_ci95[1]:+.3f}]  "
            f"var_share={100.0 * s.variance_fraction:5.1f}%  elasticity={s.local_elasticity:+.3f}"
        )


if __name__ == "__main__":
    main()

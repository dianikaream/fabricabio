"""End-to-end validation of the full CoLoMoTo toolchain on the APL .zginml model.

Runs the unmodified GINsim model (SanchezVillanueva_RA_APL_model_19Nov2024.zginml)
through:
  1. ginsim.load -> ginsim.to_biolqm -> biolqm.save (SBML-qual round-trip)
  2. biolqm.fixpoints, biolqm.trapspaces, and biolqm.perturbation across:
     - Unperturbed global model (published: 21 FPs, 21 minimal trap spaces)
     - Canonical EZH2 inhibition EZH2:PRC2%0 (published: 21 FPs, 21 minimal trap spaces)
     - Total EZH2 loss EZH2 KO (published: 12 FPs, 12 minimal trap spaces)
     - All 9 RA-dose x genetic-background scenarios
  3. Exact cross-check against mpbn + SBML-qual
  4. biolqm.to_maboss + maboss (MaBoSS CLI) stochastic simulation on PLZF::RARA, RA=2
     for baseline, EZH2:PRC2%0, and EZH2 KO (10,000 trajectories each), cross-checked
     against cmaboss and published values (~0.125 baseline, ~0.125 EZH2:PRC2%0, 0.0 EZH2 KO).

Writes validation/m6_colomoto_toolchain.json and validation/m6_colomoto_toolchain.md.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from fabricabio.backends.logical_base import LogicalPerturbation, parse_sbml_qual
from fabricabio.backends.logical_colomoto import (
    ColomotoLogicalBackend,
    colomoto_toolchain_status,
    export_to_maboss,
    load_zginml,
)
from fabricabio.features.logical import (
    APL_BACKGROUNDS,
    APL_MODEL_RELATIVE_PATH,
    APL_PUBLISHED_REFERENCES,
    apl_gmp_initial_state,
    classify_apl_phenotype,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
APL_SBML = REPO_ROOT / APL_MODEL_RELATIVE_PATH
APL_ZGINML = APL_SBML.with_suffix(".zginml")
OUT_JSON = REPO_ROOT / "validation" / "m6_colomoto_toolchain.json"
OUT_MD = REPO_ROOT / "validation" / "m6_colomoto_toolchain.md"


def _set_gmp_istate_on_maboss_sim(sim: Any, init_state: dict[str, int]) -> None:
    """Apply the APL GMP initial state to a pymaboss Simulation from biolqm.to_maboss."""
    net = sim.network
    all_nodes = list(net.keys())
    for n in all_nodes:
        net.set_istate(n, [1, 0])
    for sp, val in init_state.items():
        if sp == "RA":
            if "RA_b1" in net and "RA_b2" in net:
                b1 = 1 if val >= 1 else 0
                b2 = 1 if val >= 2 else 0
                net.set_istate(["RA_b1", "RA_b2"], {(b1, b2): 1.0})
        elif sp in net:
            net.set_istate(sp, [0, 1] if val else [1, 0])


def main() -> None:
    t_start = time.perf_counter()
    status = colomoto_toolchain_status()
    if not status["full_colomoto_ready"]:
        raise RuntimeError(f"Full CoLoMoTo toolchain not ready: {status}")

    zmodel = load_zginml(APL_ZGINML)
    smodel = parse_sbml_qual(APL_SBML)

    be_biolqm = ColomotoLogicalBackend(engine="biolqm", stochastic_engine="maboss", threads=4)
    be_mpbn = ColomotoLogicalBackend(engine="mpbn", stochastic_engine="cmaboss", threads=4)

    # 1. Global attractors: unperturbed, EZH2:PRC2%0, EZH2 KO
    global_cases: list[tuple[str, tuple[LogicalPerturbation, ...], int]] = [
        ("unperturbed", (), 21),
        (
            "EZH2:PRC2%0",
            (LogicalPerturbation(node="EZH2", mode="edgetic", target="PRC2", value=0),),
            21,
        ),
        ("EZH2 KO", (LogicalPerturbation(node="EZH2", mode="KO"),), 12),
    ]
    global_results: dict[str, Any] = {}
    for label, perts, expected in global_cases:
        t0 = time.perf_counter()
        r_bio = be_biolqm.find_attractors(zmodel, perturbations=perts)
        dt_bio = time.perf_counter() - t0
        r_mp = be_mpbn.find_attractors(smodel, perturbations=perts)
        exact_fp_match = r_bio.fixed_points == r_mp.fixed_points
        exact_ts_match = r_bio.minimal_trap_spaces == r_mp.minimal_trap_spaces
        global_results[label] = {
            "expected_published": expected,
            "biolqm_fixed_points": r_bio.n_fixed_points,
            "biolqm_trap_spaces": r_bio.n_minimal_trap_spaces,
            "mpbn_fixed_points": r_mp.n_fixed_points,
            "mpbn_trap_spaces": r_mp.n_minimal_trap_spaces,
            "exact_match_vs_mpbn": exact_fp_match and exact_ts_match,
            "matches_published": (
                r_bio.n_fixed_points == expected and r_bio.n_minimal_trap_spaces == expected
            ),
            "elapsed_s": round(dt_bio, 3),
        }

    # 2. All 9 RA-dose x background scenarios
    scenario_results: list[dict[str, Any]] = []
    for bg in ("WT", "PML::RARA", "PLZF::RARA"):
        for dose in (0, 1, 2):
            inputs = {**APL_BACKGROUNDS[bg], "RA": dose}
            r_bio = be_biolqm.find_attractors(zmodel, inputs=inputs)
            r_mp = be_mpbn.find_attractors(smodel, inputs=inputs)
            phenos = sorted({classify_apl_phenotype(fp) for fp in r_bio.fixed_point_dicts()})
            pub = APL_PUBLISHED_REFERENCES["scenario_attractors"][(bg, dose)]
            scenario_results.append(
                {
                    "background": bg,
                    "ra_dose": dose,
                    "biolqm_fps": r_bio.n_fixed_points,
                    "mpbn_fps": r_mp.n_fixed_points,
                    "phenotypes": phenos,
                    "expected_phenotypes": list(pub["phenotypes"]),
                    "exact_match_vs_mpbn": r_bio.fixed_points == r_mp.fixed_points,
                    "matches_published": (
                        r_bio.n_fixed_points == pub["n_fixed_points"]
                        and tuple(phenos) == pub["phenotypes"]
                    ),
                }
            )

    # 3. Direct bioLQM -> MaBoSS (pymaboss + MaBoSS CLI) vs cmaboss on PLZF::RARA, RA=2
    inputs_plzf = {**APL_BACKGROUNDS["PLZF::RARA"], "RA": 2}
    init_plzf = apl_gmp_initial_state("PLZF::RARA", 2)
    ezh2_cases: list[tuple[str, tuple[LogicalPerturbation, ...]]] = [
        ("baseline", ()),
        (
            "EZH2:PRC2%0",
            (LogicalPerturbation(node="EZH2", mode="edgetic", target="PRC2", value=0),),
        ),
        ("EZH2 KO", (LogicalPerturbation(node="EZH2", mode="KO"),)),
    ]
    stochastic_results: dict[str, Any] = {}
    for label, perts in ezh2_cases:
        t0 = time.perf_counter()
        mb_sim = export_to_maboss(APL_ZGINML, inputs=inputs_plzf, perturbations=perts)
        mb_sim.update_parameters(
            sample_count=10000,
            max_time=30,
            time_tick=0.5,
            discrete_time=0,
            use_physrandgen=0,
            seed_pseudorandom=42,
            thread_count=4,
        )
        mb_sim.network.set_output(["E2F1", "SPI1"])
        _set_gmp_istate_on_maboss_sim(mb_sim, init_plzf)
        mb_res = mb_sim.run(cmaboss=False)
        dt_mb = time.perf_counter() - t0
        ndf = mb_res.get_last_nodes_probtraj()
        p_e2f1_biolqm_maboss = float(ndf.iloc[-1].get("E2F1", 0.0))
        p_spi1_biolqm_maboss = float(ndf.iloc[-1].get("SPI1", 0.0))

        st_maboss = be_biolqm.simulate_stochastic(
            zmodel,
            inputs=inputs_plzf,
            perturbations=perts,
            initial_state=init_plzf,
            output_nodes=("E2F1", "SPI1"),
            max_time=30.0,
            sample_count=10000,
            seed=42,
        )
        st_cmaboss = be_mpbn.simulate_stochastic(
            smodel,
            inputs=inputs_plzf,
            perturbations=perts,
            initial_state=init_plzf,
            output_nodes=("E2F1", "SPI1"),
            max_time=30.0,
            sample_count=10000,
            seed=42,
        )

        stochastic_results[label] = {
            "biolqm_to_maboss_cli_P_prolif": round(p_e2f1_biolqm_maboss, 4),
            "biolqm_to_maboss_cli_P_diff": round(p_spi1_biolqm_maboss, 4),
            "backend_maboss_cli_P_prolif": round(st_maboss.node_prob_dict().get("E2F1", 0.0), 4),
            "backend_cmaboss_P_prolif": round(st_cmaboss.node_prob_dict().get("E2F1", 0.0), 4),
            "elapsed_s": round(dt_mb, 3),
        }

    total_s = round(time.perf_counter() - t_start, 2)
    payload = {
        "zginml_path": str(APL_ZGINML.relative_to(REPO_ROOT)),
        "zginml_sha256": zmodel.source_sha256,
        "sbml_sha256": smodel.source_sha256,
        "n_species_zginml": len(zmodel.species),
        "n_species_sbml": len(smodel.species),
        "toolchain": status,
        "global_attractors": global_results,
        "scenarios": scenario_results,
        "stochastic_plzf_ra2": stochastic_results,
        "total_elapsed_s": total_s,
    }

    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    v = status["versions"]
    md_lines = [
        "# Milestone 6 — Full CoLoMoTo Toolchain Validation "
        "(`.zginml` -> GINsim -> bioLQM -> MaBoSS)",
        "",
        f"Validated on unmodified `data/models/SanchezVillanueva_RA_APL_model_19Nov2024.zginml` "
        f"(SHA-256 `{zmodel.source_sha256[:16]}...`, {len(zmodel.species)} species) "
        f"in {total_s:.2f} s.",
        "",
        "## Installed Toolchain",
        "",
        "| Component | Version / Binary |",
        "| --- | --- |",
        f"| Java | `{v.get('java')}` |",
        f"| GINsim (`ginsim`) | Python `{v.get('ginsim')}` + `GINsim.jar` (3.1.post20261101) |",
        f"| bioLQM (`biolqm`) | Python `{v.get('biolqm')}` (GINsim gateway) + "
        f"`{v.get('clingo_cli')}` |",
        f"| MaBoSS (`maboss` + CLI) | Python `{v.get('maboss')}` + `{v.get('maboss_cli')}` |",
        f"| cmaboss | `{v.get('cmaboss')}` |",
        f"| mpbn | `{v.get('mpbn')}` |",
        "",
        "## 1. Global Attractors (`.zginml` via `ginsim` + `biolqm` vs `mpbn` + published)",
        "",
        "| Condition | Published | bioLQM FPs | bioLQM Trap Spaces | mpbn FPs | Exact Match |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for label, g in global_results.items():
        ok = "YES" if g["exact_match_vs_mpbn"] and g["matches_published"] else "NO"
        md_lines.append(
            f"| `{label}` | {g['expected_published']} | {g['biolqm_fixed_points']} | "
            f"{g['biolqm_trap_spaces']} | {g['mpbn_fixed_points']} | {ok} |"
        )

    md_lines.extend(
        [
            "",
            "## 2. All 9 RA-Dose x Genetic-Background Scenarios",
            "",
            "| Background | RA | bioLQM FPs | mpbn FPs | Phenotypes | Matches Published |",
            "| --- | ---: | ---: | ---: | --- | --- |",
        ]
    )
    for sc in scenario_results:
        ok = "YES" if sc["matches_published"] and sc["exact_match_vs_mpbn"] else "NO"
        md_lines.append(
            f"| `{sc['background']}` | {sc['ra_dose']} | {sc['biolqm_fps']} | {sc['mpbn_fps']} | "
            f"{', '.join(sc['phenotypes'])} | {ok} |"
        )

    md_lines.extend(
        [
            "",
            "## 3. Stochastic CTMC (`PLZF::RARA, RA=2`, 10,000 samples, `max_time=30`, seed=42)",
            "",
            "| Condition | `biolqm.to_maboss` + MaBoSS CLI P(prolif) | "
            "Backend `maboss` CLI P(prolif) | Backend `cmaboss` P(prolif) | Published |",
            "| --- | ---: | ---: | ---: | --- |",
        ]
    )
    pub_notes = {
        "baseline": "~0.125",
        "EZH2:PRC2%0": "~0.125 (persists)",
        "EZH2 KO": "0.000 (eliminated)",
    }
    for label, st in stochastic_results.items():
        md_lines.append(
            f"| `{label}` | {st['biolqm_to_maboss_cli_P_prolif']:.4f} | "
            f"{st['backend_maboss_cli_P_prolif']:.4f} | {st['backend_cmaboss_P_prolif']:.4f} | "
            f"{pub_notes[label]} |"
        )

    OUT_MD.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON} and {OUT_MD} in {total_s:.2f}s")
    print(json.dumps(payload["global_attractors"], indent=2))
    print(json.dumps(payload["stochastic_plzf_ra2"], indent=2))


if __name__ == "__main__":
    main()

# ruff: noqa: E501
"""Reproducible CPU validation and benchmark for Milestone 5 coarse-grained assemblies.

Runs real OpenMMCoarseGrainedBackend multi-seed simulations on two published
RCSB PDB structures:
  1. 1AY7: Ribonuclease Sa - Barstar heterodimer (X-ray 1.7 A, Sevcik et al. 1998,
     Acta Crystallogr D 54:854-866; 2 chains, 96 + 89 = 185 residues).
  2. 1AFO: Human glycophorin A transmembrane homodimer (solution NMR, MacKenzie
     et al. 1997, Science 276:131-133; 2 chains x 40 = 80 residues).

Outputs:
  - validation/m5_assemblies.json
  - validation/m5_assemblies.md
"""

from __future__ import annotations

import json
import platform
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from fabricabio.backends.cg_base import CGSettings
from fabricabio.backends.cg_openmm import OpenMMCoarseGrainedBackend
from fabricabio.backends.md_base import MDSettings
from fabricabio.backends.md_openmm import OpenMMBackend
from fabricabio.features.assembly import MembraneSpec, load_assembly
from fabricabio.features.coarse_grained import analyze_cg_ensemble, compute_membrane_metrics

ROOT = Path(__file__).resolve().parents[1]
PDB_1AY7 = ROOT / "data" / "structures" / "1AY7.pdb"
PDB_1AFO = ROOT / "data" / "structures" / "1AFO.pdb"
PDB_1PGB = ROOT / "data" / "reference" / "gb1_crystal_1pgb.pdb"
OUT_JSON = ROOT / "validation" / "m5_assemblies.json"
OUT_MD = ROOT / "validation" / "m5_assemblies.md"

SEEDS = (0, 1, 2)
THREADS = 4


def _run_condition(
    backend: OpenMMCoarseGrainedBackend,
    assembly: Any,
    base_cfg: CGSettings,
    membrane: MembraneSpec | None,
    *,
    eval_membrane_frame: MembraneSpec | None = None,
) -> dict[str, Any]:
    runs = [backend.run(assembly, replace(base_cfg, seed=s), membrane=membrane) for s in SEEDS]
    analysis, unc, _conv, signals = analyze_cg_ensemble(
        runs, assembly, base_cfg, membrane=membrane
    )
    mem = analysis.membrane_metrics
    if mem is None and eval_membrane_frame is not None:
        concat = np.concatenate([r.ca_angstrom for r in runs], axis=0)
        mem = compute_membrane_metrics(concat, assembly, eval_membrane_frame)

    out: dict[str, Any] = {
        "n_chains": assembly.n_chains,
        "n_residues": assembly.n_residues,
        "n_interface_contacts": len(assembly.interface_contacts),
        "mutations": [m.label for m in assembly.mutations],
        "n_replicas": analysis.n_replicas,
        "production_ps_per_replica": base_cfg.production_ps,
        "total_production_ns": base_cfg.production_ps * len(runs) / 1000.0,
        "mean_rmsf_angstrom": round(analysis.mean_rmsf_angstrom, 4),
        "per_chain_mean_rmsf_angstrom": {
            k: round(v, 4) for k, v in analysis.per_chain_mean_rmsf_angstrom.items()
        },
        "replica_mean_rmsf_angstrom": [round(x, 4) for x in analysis.replica_mean_rmsf_angstrom],
        "interface_contact_retention": round(analysis.interface_contact_retention, 4),
        "replica_interface_retention": [round(x, 4) for x in analysis.replica_interface_retention],
        "mean_interface_distance_angstrom": round(analysis.mean_interface_distance_angstrom, 4),
        "split_half_rmsf_change": round(analysis.split_half_rmsf_change, 4),
        "split_half_interface_change": round(analysis.split_half_interface_change, 4),
        "uncertainty": round(unc, 4),
        "signals": [
            {
                "kind": s.kind.value,
                "value": round(s.value, 4),
                "raw": round(s.raw, 4),
                "units": s.units,
            }
            for s in signals
        ],
        "mean_ns_per_day": round(analysis.mean_ns_per_day, 1),
        "total_wall_seconds": round(analysis.total_wall_seconds, 2),
    }
    if mem is not None:
        out["membrane_metrics"] = {
            "mean_tilt_deg": round(mem.mean_tilt_deg, 2),
            "std_tilt_deg": round(mem.std_tilt_deg, 2),
            "mean_com_z_angstrom": round(mem.mean_com_z_angstrom, 2),
            "std_com_z_angstrom": round(mem.std_com_z_angstrom, 2),
            "core_residue_fraction": round(mem.core_residue_fraction, 4),
            "mean_transfer_energy_kcal_mol": round(mem.mean_transfer_energy_kcal_mol, 2),
            "std_transfer_energy_kcal_mol": round(mem.std_transfer_energy_kcal_mol, 2),
        }
    return out


def _benchmark_all_atom_gb1() -> dict[str, Any]:
    """Measure all-atom OpenMM GBn2 throughput on 1PGB (56 res) on this same CPU."""
    md_backend = OpenMMBackend(threads=THREADS)
    pdb_lines = [
        line
        for line in PDB_1PGB.read_text(encoding="utf-8").splitlines()
        if line.startswith(("ATOM  ", "TER", "END"))
    ]
    pdb_text = "\n".join(pdb_lines) + "\n"
    cfg = MDSettings.implicit_defaults(
        equilibration_ps=0.2,
        production_ps=2.0,
        report_interval_ps=0.5,
        seed=0,
    )
    t0 = time.perf_counter()
    traj = md_backend.run(pdb_text, cfg)
    wall = time.perf_counter() - t0
    prod_s = float(traj.meta.get("production_seconds", wall))
    ns_per_day = (cfg.production_ps / 1000.0) / (max(prod_s, 1e-6) / 86400.0)
    return {
        "pdb_id": "1PGB",
        "n_residues": 56,
        "solvent": "implicit_gbn2_all_atom",
        "production_ps": cfg.production_ps,
        "wall_seconds": round(wall, 2),
        "ns_per_day": round(ns_per_day, 2),
    }


def _render_markdown(report: dict[str, Any]) -> str:
    ay7_wt = report["systems"]["1AY7_wt"]
    ay7_mut = report["systems"]["1AY7_interface_clash"]
    afo_mem = report["systems"]["1AFO_membrane_on"]
    afo_wat = report["systems"]["1AFO_membrane_off"]
    afo_mut = report["systems"]["1AFO_4xD_membrane_on"]
    aa_ref = report["all_atom_reference"]

    speedup_1afo = afo_mem["mean_ns_per_day"] / max(aa_ref["ns_per_day"], 1e-6)
    speedup_1ay7 = ay7_wt["mean_ns_per_day"] / max(aa_ref["ns_per_day"], 1e-6)
    ddg_mem_4xd = (
        afo_mut["membrane_metrics"]["mean_transfer_energy_kcal_mol"]
        - afo_mem["membrane_metrics"]["mean_transfer_energy_kcal_mol"]
    )
    iface_drop = ay7_wt["interface_contact_retention"] - ay7_mut["interface_contact_retention"]

    lines = [
        "# Milestone 5 Validation: Multi-Protein Assemblies & Coarse-Grained Membrane Dynamics",
        "",
        "## Systems & Provenance",
        "",
        "1. **1AY7 (RNase Sa - Barstar heterodimer)** -- X-ray crystal structure at 1.7 A (Sevcik et al., *Acta Crystallogr D* 1998, 54:854-866). 2 chains (A: 96 res, B: 89 res; 185 residues total; 22 inter-chain C-alpha contacts <= 8.0 A). Stored unmodified at `data/structures/1AY7.pdb`.",
        "2. **1AFO (Human glycophorin A transmembrane homodimer)** -- Solution NMR structure (model 1 of 20; MacKenzie et al., *Science* 1997, 276:131-133). 2 chains (A: 40 res, B: 40 res; 80 residues total; 47 inter-chain C-alpha contacts <= 8.0 A; transmembrane segment residues 73-95). Stored unmodified at `data/structures/1AFO.pdb`.",
        "",
        f"All CG runs used `OpenMMCoarseGrainedBackend(threads={THREADS})` on CPU (`{report['environment']['machine']}`), 3 independent seeds (`{list(SEEDS)}`), 10 fs timestep, 50 ps equilibration + 500 ps production per replica (1.5 ns total per condition).",
        "",
        "## Summary Results",
        "",
        "| System / Condition | Residues | Replicas | Mean RMSF (A) | Interface Retention | Mean Interface Dist (A) | Throughput (ns/day) | Split-Half dRMSF |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| `1AY7` WT (soluble heterodimer) | {ay7_wt['n_residues']} | {ay7_wt['n_replicas']} | {ay7_wt['mean_rmsf_angstrom']:.3f} | {ay7_wt['interface_contact_retention']:.3f} | {ay7_wt['mean_interface_distance_angstrom']:.2f} | {ay7_wt['mean_ns_per_day']:.0f} | {ay7_wt['split_half_rmsf_change']:.3f} |",
        f"| `1AY7` interface clash (`A:R40D,H85D,Y86D + B:A36D`) | {ay7_mut['n_residues']} | {ay7_mut['n_replicas']} | {ay7_mut['mean_rmsf_angstrom']:.3f} | {ay7_mut['interface_contact_retention']:.3f} | {ay7_mut['mean_interface_distance_angstrom']:.2f} | {ay7_mut['mean_ns_per_day']:.0f} | {ay7_mut['split_half_rmsf_change']:.3f} |",
        f"| `1AFO` WT (implicit membrane ON) | {afo_mem['n_residues']} | {afo_mem['n_replicas']} | {afo_mem['mean_rmsf_angstrom']:.3f} | {afo_mem['interface_contact_retention']:.3f} | {afo_mem['mean_interface_distance_angstrom']:.2f} | {afo_mem['mean_ns_per_day']:.0f} | {afo_mem['split_half_rmsf_change']:.3f} |",
        f"| `1AFO` WT (membrane OFF, water-only) | {afo_wat['n_residues']} | {afo_wat['n_replicas']} | {afo_wat['mean_rmsf_angstrom']:.3f} | {afo_wat['interface_contact_retention']:.3f} | {afo_wat['mean_interface_distance_angstrom']:.2f} | {afo_wat['mean_ns_per_day']:.0f} | {afo_wat['split_half_rmsf_change']:.3f} |",
        f"| `1AFO` 4xD core mutant (`A/B:I85D,L75D`, membrane ON) | {afo_mut['n_residues']} | {afo_mut['n_replicas']} | {afo_mut['mean_rmsf_angstrom']:.3f} | {afo_mut['interface_contact_retention']:.3f} | {afo_mut['mean_interface_distance_angstrom']:.2f} | {afo_mut['mean_ns_per_day']:.0f} | {afo_mut['split_half_rmsf_change']:.3f} |",
        "",
        "## Membrane Metrics (`1AFO`, bilayer core half-thickness = 15.0 A, transition width = 2.5 A)",
        "",
        "| Condition | Mean Tilt vs z (deg) | COM z-offset (A) | Core Residue Fraction | Wimley-White dG_mem (kcal/mol) |",
        "| --- | ---: | ---: | ---: | ---: |",
        f"| `1AFO` WT -- membrane ON | {afo_mem['membrane_metrics']['mean_tilt_deg']:.1f} +/- {afo_mem['membrane_metrics']['std_tilt_deg']:.1f} | {afo_mem['membrane_metrics']['mean_com_z_angstrom']:+.2f} +/- {afo_mem['membrane_metrics']['std_com_z_angstrom']:.2f} | {afo_mem['membrane_metrics']['core_residue_fraction']:.3f} | {afo_mem['membrane_metrics']['mean_transfer_energy_kcal_mol']:+.2f} +/- {afo_mem['membrane_metrics']['std_transfer_energy_kcal_mol']:.2f} |",
        f"| `1AFO` WT -- membrane OFF (water)* | {afo_wat['membrane_metrics']['mean_tilt_deg']:.1f} +/- {afo_wat['membrane_metrics']['std_tilt_deg']:.1f} | {afo_wat['membrane_metrics']['mean_com_z_angstrom']:+.2f} +/- {afo_wat['membrane_metrics']['std_com_z_angstrom']:.2f} | {afo_wat['membrane_metrics']['core_residue_fraction']:.3f} | {afo_wat['membrane_metrics']['mean_transfer_energy_kcal_mol']:+.2f} +/- {afo_wat['membrane_metrics']['std_transfer_energy_kcal_mol']:.2f} |",
        f"| `1AFO` 4xD mutant -- membrane ON | {afo_mut['membrane_metrics']['mean_tilt_deg']:.1f} +/- {afo_mut['membrane_metrics']['std_tilt_deg']:.1f} | {afo_mut['membrane_metrics']['mean_com_z_angstrom']:+.2f} +/- {afo_mut['membrane_metrics']['std_com_z_angstrom']:.2f} | {afo_mut['membrane_metrics']['core_residue_fraction']:.3f} | {afo_mut['membrane_metrics']['mean_transfer_energy_kcal_mol']:+.2f} +/- {afo_mut['membrane_metrics']['std_transfer_energy_kcal_mol']:.2f} |",
        "",
        "*Water-only membrane metrics are evaluated post-hoc in the same z-slab coordinate frame for direct geometric comparison.",
        "",
        "## CPU Throughput vs. All-Atom OpenMM",
        "",
        f"- All-atom OpenMM reference (`{aa_ref['pdb_id']}`, {aa_ref['n_residues']} residues, Amber14 + GBn2 implicit solvent, {THREADS} CPU threads): **{aa_ref['ns_per_day']:.2f} ns/day** ({aa_ref['production_ps']} ps in {aa_ref['wall_seconds']:.2f} s).",
        f"- Coarse-grained OpenMM on `1AFO` (80 residues, 2 chains + implicit membrane): **{afo_mem['mean_ns_per_day']:.0f} ns/day** (**~{speedup_1afo:.0f}x faster** than 56-residue all-atom GBn2 on this CPU).",
        f"- Coarse-grained OpenMM on `1AY7` (185 residues, 2 chains, 3.3x more residues than GB1): **{ay7_wt['mean_ns_per_day']:.0f} ns/day** (**~{speedup_1ay7:.0f}x faster** than 56-residue all-atom GBn2 on this CPU).",
        "",
        "## Key Findings",
        "",
        f"1. **Membrane stabilization vs. water tumbling (`1AFO`)**: With the Wimley-White implicit bilayer active, `1AFO` maintains a transmembrane tilt of **{afo_mem['membrane_metrics']['mean_tilt_deg']:.1f} +/- {afo_mem['membrane_metrics']['std_tilt_deg']:.1f} deg** and a favorable transfer energy of **{afo_mem['membrane_metrics']['mean_transfer_energy_kcal_mol']:+.2f} kcal/mol**. With the membrane turned off, the dimer tumbles isotropically toward the random 3D expectation (~57.3 deg; measured **{afo_wat['membrane_metrics']['mean_tilt_deg']:.1f} +/- {afo_wat['membrane_metrics']['std_tilt_deg']:.1f} deg**).",
        f"2. **Transmembrane charged-mutant insertion penalty (`1AFO` 4xD)**: Mutating four buried hydrophobic core residues (`A/B:I85D,L75D`) shifts the mean membrane transfer energy by **{ddg_mem_4xd:+.2f} kcal/mol** (from {afo_mem['membrane_metrics']['mean_transfer_energy_kcal_mol']:+.2f} to {afo_mut['membrane_metrics']['mean_transfer_energy_kcal_mol']:+.2f} kcal/mol).",
        f"3. **Interface perturbation (`1AY7`)**: Introducing four like-charged Asp mutations across the RNase Sa-Barstar interface (`A:R40D,H85D,Y86D + B:A36D`) changes interface contact retention by **{-iface_drop:+.3f}** (from {ay7_wt['interface_contact_retention']:.3f} to {ay7_mut['interface_contact_retention']:.3f}) and shifts mean interface distance from {ay7_wt['mean_interface_distance_angstrom']:.2f} A to {ay7_mut['mean_interface_distance_angstrom']:.2f} A.",
        "",
        "## Honest Limitations & Physical Approximations",
        "",
        "- **C-alpha reduced representation**: One bead per residue captures backbone-level fluctuations, complex geometry, and coarse electrostatic/hydrophobic perturbations, not atomistic side-chain packing, hydrogen-bond networks, or explicit steric clashes (e.g., glycophorin A `G83I` steric disruption of the GxxxG helix-packing motif is not resolved at C-alpha resolution).",
        "- **Implicit continuum bilayer slab (not explicit-lipid Martini)**: The Wimley-White sigmoidal z-potential captures hydrophobic matching and residue insertion penalties at ~2,000-4,000 ns/day on CPU, but omits explicit lipid headgroup interactions, membrane curvature/thinning, lipid-mediated lateral sorting, and bilayer phase transitions.",
        "- **Go-like native contact bias**: Intra-chain and inter-chain Gaussian native contacts stabilize the input fold and interface. While breakable and sequence-modulated, they bias the complex toward the starting structure; this model is suited for interface stability screening, flexibility, and membrane-orientation perturbations, not *de novo* folding or unbound protein-protein docking.",
        "- **Uncalibrated uncertainty floor**: `md_convergence` and `ensemble_disagreement` signals report split-half drift and replica spread honestly, but the sampling floor (`TARGET_PRODUCTION_PS = 100 ns`) is inherited from Milestone 1/2 and has not been empirically calibrated against experimental binding ddG or membrane insertion assays.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    backend = OpenMMCoarseGrainedBackend(threads=THREADS)
    cfg = CGSettings(
        equilibration_ps=50.0,
        production_ps=500.0,
        report_interval_ps=5.0,
        seed=0,
    )

    ay7 = load_assembly(PDB_1AY7, name="1AY7")
    ay7_mut = ay7.with_mutations(["A:R40D", "A:H85D", "A:Y86D", "B:A36D"])

    mem = MembraneSpec(
        half_thickness_angstrom=15.0,
        transition_width_angstrom=2.5,
        auto_orient=True,
        auto_center=True,
    )
    afo_mem = load_assembly(PDB_1AFO, name="1AFO", membrane=mem)
    afo_wat = replace(afo_mem, membrane=None)
    afo_mut = afo_mem.with_mutations(["A:I85D", "B:I85D", "A:L75D", "B:L75D"])

    report: dict[str, Any] = {
        "environment": {
            "python": platform.python_version(),
            "machine": platform.machine(),
            "threads": THREADS,
        },
        "all_atom_reference": _benchmark_all_atom_gb1(),
        "systems": {
            "1AY7_wt": _run_condition(backend, ay7, cfg, membrane=None),
            "1AY7_interface_clash": _run_condition(backend, ay7_mut, cfg, membrane=None),
            "1AFO_membrane_on": _run_condition(backend, afo_mem, cfg, membrane=mem),
            "1AFO_membrane_off": _run_condition(
                backend, afo_wat, cfg, membrane=None, eval_membrane_frame=mem
            ),
            "1AFO_4xD_membrane_on": _run_condition(backend, afo_mut, cfg, membrane=mem),
        },
    }

    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    OUT_MD.write_text(_render_markdown(report), encoding="utf-8")
    print(f"Wrote {OUT_JSON} and {OUT_MD}")


if __name__ == "__main__":
    main()

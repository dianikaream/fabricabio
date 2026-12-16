"""Milestone 2: MACE-OFF as an optional intermediate fidelity, measured on GB1.

What this measures (no new MD; the 24 cached OpenMM runs of the calibration are only
read, for the adaptive replay):

1. cost: MACE-OFF23 small and medium single points (energy + forces) on the full GB1
   wild type (56 residues, 855 atoms with hydrogens), CPU, time.perf_counter (so a
   paused box does not inflate the numbers), plus the cost of the short MACE
   relaxation the ML-potential node does;
2. the ML-potential node (features/ml_potential.py) on all 12 calibration structures
   (wild type + 11 alanine mutants, the same structure nodes as the MD), with a short
   L-BFGS relaxation; per-structure relaxation energy and forces around the mutated
   site (8 A);
3. agreement with the MD force field: Pearson correlation of MACE and Amber14 force
   components on the same prepared wild-type geometry (vacuum, no cutoff), before and
   after the MACE relaxation;
4. whether the ML focus scores rank anything: Spearman against the surrogate's
   leave-one-structure-out RMSF error (validation/m2_ranking.json) and against the
   experimental ddG (Nisthal 2019), n = 11 mutants, exploratory;
5. the adaptive run replayed on the cached MD with and without the ML tier (same
   budget as validation/m2_ranking.md): which structures get MD.

    python validation/m2_mace.py                 # writes validation/m2_mace.json and .md

Needs mace-torch and the MACE-OFF23 model files (see README); exits with a clear
message if they are missing.
"""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from run_m2_calibration_md import DEFAULT_VARIANTS, WT, build_nodes, md_settings  # noqa: E402

from fabricabio.backends.mlpotential_mace import MACEBackend, mace_installed  # noqa: E402
from fabricabio.engine import DiskCache, Feature  # noqa: E402
from fabricabio.features.ml_potential import ml_potential_feature  # noqa: E402
from fabricabio.fidelity import Candidate, ThresholdPolicy, run_adaptive  # noqa: E402
from fabricabio.fidelity.calibration import spearman  # noqa: E402
from fabricabio.fidelity.ranking import mutation_site  # noqa: E402

EV_A_TO_KJ_MOL_NM = 96.485332 * 10.0


def _r(x, nd=4):
    return None if x is None else round(float(x), nd)


def spearman_p(a, b):
    from scipy.stats import spearmanr

    res = spearmanr(a, b)
    return {"rho": _r(res.statistic, 3), "p": _r(res.pvalue, 3), "n": len(a),
            "rho_check": _r(spearman(a, b), 3)}


def experimental_ddg():
    rows = [line for line in open(ROOT / "data/benchmark/gb1_nisthal2019_ddg.csv")
            if not line.startswith("#")]
    return {r["mutation"]: (float(r["ddg_kcal"]), float(r["rosetta_somemin_ddg"]))
            for r in csv.DictReader(rows)}


def timing(model_dir, pdb, threads, sizes, repeats=3):
    from ase import Atoms

    out = {}
    elements, _, pos = MACEBackend.prepare(pdb)
    for size in sizes:
        b = MACEBackend(model=size, model_dir=model_dir, allow_download=False, threads=threads)
        t = time.perf_counter()
        calc = b._calculator()  # noqa: SLF001
        load = time.perf_counter() - t
        times, energy = [], None
        for _ in range(repeats):
            calc.reset()  # otherwise ASE serves the previous result for the same geometry
            atoms = Atoms(symbols=elements, positions=pos)
            atoms.calc = calc
            t = time.perf_counter()
            energy = atoms.get_potential_energy()
            atoms.get_forces()
            times.append(time.perf_counter() - t)
        out[size] = {"model_sha256": b.config()["model_sha256"], "load_s": _r(load, 2),
                     "single_point_s": [_r(x, 2) for x in times],
                     "single_point_median_s": _r(np.median(times), 2),
                     "energy_ev": _r(energy, 3), "n_atoms": len(elements)}
    return out


def force_agreement(pdb, relaxed_positions_a, calc):
    """Pearson r of MACE vs Amber14 (vacuum) force components on the same geometry."""
    import openmm as mm
    from ase import Atoms
    from openmm import app, unit

    topology, positions = MACEBackend.fixed_structure(pdb)
    elements = [a.element.symbol for a in topology.atoms()]
    is_h = np.array([e == "H" for e in elements])
    ff = app.ForceField("amber14-all.xml")
    system = ff.createSystem(topology, nonbondedMethod=app.NoCutoff, constraints=None)
    ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CPU"))
    out = {}
    start = np.asarray(positions.value_in_unit(unit.angstrom))
    for label, xyz in (("input_geometry", start), ("mace_relaxed_geometry", relaxed_positions_a)):
        ctx.setPositions(xyz * 0.1)
        fa = ctx.getState(getForces=True).getForces(asNumpy=True).value_in_unit(
            unit.kilojoule_per_mole / unit.nanometer)
        atoms = Atoms(symbols=elements, positions=xyz)
        atoms.calc = calc
        fm = atoms.get_forces() * EV_A_TO_KJ_MOL_NM
        out[label] = {
            "pearson_all_atoms": _r(np.corrcoef(fm.ravel(), fa.ravel())[0, 1], 3),
            "pearson_heavy_atoms": _r(np.corrcoef(fm[~is_h].ravel(), fa[~is_h].ravel())[0, 1], 3),
            "rms_force_mace_kj_mol_nm": _r(np.sqrt((fm**2).sum(1).mean()), 1),
            "rms_force_amber_kj_mol_nm": _r(np.sqrt((fa**2).sum(1).mean()), 1),
        }
    return out


def adaptive_replay(structures, nodes, ml_nodes, cache, budget):
    def evaluate(feature: Feature):
        if feature.kind == "md":
            result = cache.get(feature.key())
            if result is None:
                raise RuntimeError("MD not precomputed; this report never runs MD")
            feature._result = result  # noqa: SLF001
            return result
        return feature.evaluate(cache)

    out = {}
    for label, use_ml in (("without_ml", False), ("with_ml", True)):
        cands = []
        for v in structures:
            fold, gnm, md = nodes[v]
            md._result = None  # noqa: SLF001
            cands.append(Candidate(v, gnm, md, ml_nodes[v] if use_ml else None))
        rep = run_adaptive(cands, policy=ThresholdPolicy(), evaluate=evaluate,
                           lookup=Feature.peek, seed_count=2, max_md_calls=budget,
                           md_per_round=1)
        out[label] = {
            "summary": rep.summary(),
            "md_order": [e["candidate"] for e in rep.events if e["what"] == "run MD"],
            "outcomes": {c.name: c.outcome.value for c in rep.candidates},
            "ml_evaluations": rep.ml_evaluations,
            "ml_unavailable": rep.ml_unavailable,
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default=str(ROOT / "cache"))
    ap.add_argument("--model-dir", default=os.environ.get("FABRICABIO_MACE_MODEL_DIR",
                                                         "/workspace/fabricabio-models"))
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--relax-steps", type=int, default=60)
    ap.add_argument("--relax-fmax", type=float, default=0.1)
    ap.add_argument("--focus-radius", type=float, default=8.0)
    ap.add_argument("--adaptive-budget", type=int, default=6)
    ap.add_argument("--timing-sizes", nargs="*", default=["small", "medium"])
    ap.add_argument("--out", default=str(ROOT / "validation/m2_mace.json"))
    args = ap.parse_args()

    ok, why = mace_installed()
    if not ok:
        sys.exit(f"MACE unavailable: {why}")
    backend = MACEBackend(model="small", model_dir=args.model_dir, allow_download=False,
                          relax_steps=args.relax_steps, relax_fmax_ev_a=args.relax_fmax,
                          threads=args.threads)
    ok, why = backend.available()
    if not ok:
        sys.exit(f"MACE unavailable: {why}")
    started = time.perf_counter()
    cache = DiskCache(args.cache)
    params = {"equilibration_ps": 10.0, "production_ps": 40.0, "report_interval_ps": 0.5}
    structures = [WT, *DEFAULT_VARIANTS]
    nodes = {v: build_nodes(v, md_settings(params, 0), str(ROOT / "predictions"))
             for v in structures}
    wt_pdb = nodes[WT][0].evaluate(cache).value.pdb

    import torch

    report = {
        "schema": "fabricabio.m2_mace/1",
        "environment": {
            "packages": {p: importlib.metadata.version(p)
                         for p in ("mace-torch", "torch", "e3nn", "ase", "openmm", "pdbfixer")},
            "torch_threads": torch.get_num_threads(),
            "cpu_count": os.cpu_count(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "model": {
            "name": "MACE-OFF23 (small for the node; medium timed only)",
            "source": "https://github.com/ACEsuit/mace-off (mace_off23/)",
            "license": "Academic Software License (non-commercial)",
            "citation": "Kovacs et al., arXiv:2312.15211",
            "config": backend.config(),
        },
    }
    print("timing ...", flush=True)
    report["timing_wild_type_full_protein"] = timing(args.model_dir, wt_pdb, args.threads,
                                                     args.timing_sizes)
    print(json.dumps(report["timing_wild_type_full_protein"]), flush=True)

    ml_nodes, per = {}, {}
    for v in structures:
        site = mutation_site(v)
        ml = ml_potential_feature(f"{v}/ml", nodes[v][0], backend,
                                  focus_residues=[] if site is None else [site + 1],
                                  focus_radius_a=args.focus_radius)
        ml_nodes[v] = ml
        t = time.perf_counter()
        cached = ml.key() in cache
        r = ml.evaluate(cache)
        val = r.value
        region = [i - 1 for i in val.focus_neighbourhood]
        per[v] = {
            "cached": bool(cached),
            "wall_s": _r(time.perf_counter() - t, 1),
            "timings_s": r.meta["timings_s"],
            "n_atoms": val.n_atoms,
            "energy_ev": _r(val.energy_ev, 3),
            "interaction_energy_ev": _r(val.interaction_energy_ev, 3),
            "relaxation_energy_ev": _r(val.relaxation_energy_ev, 3),
            "relax_steps": val.relax_steps,
            "relax_hit_step_limit": val.relax_steps >= args.relax_steps,
            "force_rms_input_ev_a": _r(val.force_rms_ev_a, 3),
            "force_max_input_ev_a": _r(val.force_max_ev_a, 3),
            "force_rms_after_relax_ev_a": _r(val.final_force_rms_ev_a, 3),
            "focus_residues": list(val.focus_residues),
            "focus_region_size": len(region),
            "focus_relax_energy_ev": _r(val.focus_score, 3),
            "focus_force_rms_input_ev_a": _r(
                np.mean(np.array(val.residue_force_rms_ev_a)[region]), 3),
            "site_relax_energy_ev": None if mutation_site(v) is None else _r(
                val.residue_relax_energy_ev[mutation_site(v)], 3),
        }
        print(v, json.dumps(per[v]), flush=True)
    report["structures"] = per

    print("force agreement ...", flush=True)
    wt_ev = backend.evaluate(wt_pdb)  # same deterministic preparation as the node
    report["force_agreement_amber14_vacuum"] = force_agreement(
        wt_pdb, wt_ev.final_positions_a, backend._calculator())  # noqa: SLF001

    # ranking against surrogate error and experiment (mutants only)
    ranking = json.loads((ROOT / "validation/m2_ranking.json").read_text())
    table = {row["structure"]: row for row in
             ranking["ranking"]["gnm_current"]["leave_one_structure_out"]["table"]}
    exp = experimental_ddg()
    muts = list(DEFAULT_VARIANTS)
    loso = [table[v]["rmse"] for v in muts]
    ddg = [exp[v][0] for v in muts]
    scores = {
        "focus_relax_energy_ev": [per[v]["focus_relax_energy_ev"] for v in muts],
        "focus_force_rms_input_ev_a": [per[v]["focus_force_rms_input_ev_a"] for v in muts],
        "site_relax_energy_ev": [per[v]["site_relax_energy_ev"] for v in muts],
    }
    size = [per[v]["focus_region_size"] for v in muts]
    per_res = [per[v]["focus_relax_energy_ev"] / per[v]["focus_region_size"] for v in muts]
    report["ranking_mutants"] = {
        "n": len(muts),
        "vs_surrogate_loso_rmse": {k: spearman_p(s, loso) for k, s in scores.items()},
        "vs_experimental_ddg": {k: spearman_p(s, ddg) for k, s in scores.items()},
        "reference_rosetta_vs_experimental_ddg": spearman_p([exp[v][1] for v in muts], ddg),
        # the focus score is a SUM over the 8 A region, so it grows with how many residues
        # surround the site (burial); these separate the two
        "confound_region_size": {
            "score_vs_region_size": spearman_p(scores["focus_relax_energy_ev"], size),
            "region_size_vs_experimental_ddg": spearman_p(size, ddg),
            "region_size_vs_surrogate_loso_rmse": spearman_p(size, loso),
            "per_residue_relax_vs_experimental_ddg": spearman_p(per_res, ddg),
            "per_residue_relax_vs_surrogate_loso_rmse": spearman_p(per_res, loso),
        },
        "note": "n = 11, exploratory; nothing was tuned on these numbers",
    }

    print("adaptive replay ...", flush=True)
    replay = adaptive_replay(structures, nodes, ml_nodes, cache, args.adaptive_budget)
    for label in replay:
        out = replay[label]["outcomes"]
        got = [v for v in muts if out[v] == "md_computed"]
        rest = [v for v in muts if out[v] != "md_computed"]
        replay[label]["mean_loso_rmse_md_mutants"] = _r(np.mean([table[v]["rmse"] for v in got]))
        replay[label]["mean_loso_rmse_deferred_mutants"] = _r(
            np.mean([table[v]["rmse"] for v in rest]))
    report["adaptive_replay"] = replay
    report["analysis_seconds_perf_counter"] = _r(time.perf_counter() - started, 1)
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n")
    print("wrote", args.out)


if __name__ == "__main__":
    main()

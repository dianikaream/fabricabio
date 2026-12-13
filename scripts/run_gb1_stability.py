"""One script, Milestone 1 end to end: mutation -> structure -> MD -> stability.

    sequence (GB1) --mutation--> mutant sequence
    WT structure (Boltz, stored prediction) --template rebuild--> mutant structure
    WT structure, mutant structure --OpenMM MD (GBn2 implicit by default)--> snapshots
    both MD nodes --LRA/GBn2 rescoring--> ddG with an error bar

Examples (project root):
    python scripts/run_gb1_stability.py T25A                       # dev settings
    python scripts/run_gb1_stability.py L5A --production-ps 200 --seeds 0
    python scripts/run_gb1_stability.py T25A --calibration validation/gb1_stability_calibration.json

The default MD is deliberately tiny so it finishes on a laptop CPU; it is far too
short for a trustworthy number (the reported error bar only covers sampling noise
across the snapshots you have). Every result is cached, so reruns are instant.
"""

import argparse
import json
from pathlib import Path

from fabricabio.backends.folder import FolderStructureBackend
from fabricabio.backends.md_base import MDSettings
from fabricabio.backends.md_openmm import OpenMMBackend
from fabricabio.backends.stability_lra import LRAStabilityEstimator
from fabricabio.engine import DiskCache
from fabricabio.features import mutation_feature, sequence_feature
from fabricabio.features.md import md_feature
from fabricabio.features.mutant_structure import mutant_structure_feature
from fabricabio.features.stability import Calibration, stability_feature
from fabricabio.features.structure import structure_feature

GB1 = "MTYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNGVDGEWTYDDATKTFTVTE"


def build_pipeline(mutations, settings, n_snapshots, estimator, calibration=None,
                   predictions="predictions", threads=None):
    """Return (wt_md, mut_md, stability) nodes for GB1 + mutations."""
    wt = sequence_feature("gb1", GB1, "protein")
    mut = mutation_feature("mutant", wt, mutations)
    wt_fold = structure_feature("wt_fold", wt, FolderStructureBackend(predictions))
    mut_fold = mutant_structure_feature("mut_fold", mut, wt_fold)
    backend = OpenMMBackend(n_snapshots=n_snapshots, threads=threads)
    wt_md = md_feature("wt_md", wt_fold, backend, settings)
    mut_md = md_feature("mut_md", mut_fold, backend, settings)
    ddg = stability_feature("ddg", wt_md, mut_md, mutations, estimator, calibration)
    return wt_md, mut_md, ddg


def load_calibration(path):
    data = json.loads(Path(path).read_text())
    return Calibration(data["slope"], data["intercept"], data["model_rmse_kcal"], source=str(path))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mutations", nargs="+", help="e.g. T25A (1-based GB1 numbering)")
    p.add_argument("--solvent", choices=("implicit", "explicit"), default="implicit")
    p.add_argument("--equilibration-ps", type=float, default=2.0)
    p.add_argument("--production-ps", type=float, default=8.0)
    p.add_argument("--report-interval-ps", type=float, default=2.0)
    p.add_argument("--snapshots", type=int, default=4)
    p.add_argument("--frames", type=int, default=4, help="snapshots per side used for rescoring")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--calibration", default=None, help="JSON written by validate_gb1_stability.py")
    p.add_argument("--cache", default="cache")
    p.add_argument("--json-out", default=None)
    args = p.parse_args()

    kw = dict(equilibration_ps=args.equilibration_ps, production_ps=args.production_ps,
              report_interval_ps=args.report_interval_ps, seed=args.seed)
    settings = MDSettings.implicit_defaults(**kw) if args.solvent == "implicit" else MDSettings(**kw)
    calibration = load_calibration(args.calibration) if args.calibration else None
    _, _, ddg = build_pipeline(args.mutations, settings, args.snapshots,
                               LRAStabilityEstimator(max_frames=args.frames, threads=args.threads),
                               calibration, threads=args.threads)
    r = ddg.evaluate(DiskCache(args.cache))
    v = r.value
    low, high = v.interval_95
    unit = "kcal/mol" if v.calibrated else "raw units (uncalibrated)"
    print(f"\n{'+'.join(v.mutations)}: ddG = {v.ddg_kcal:+.2f} +/- {v.sigma_kcal:.2f} {unit} "
          f"(95%: {low:+.2f} to {high:+.2f}); positive = destabilizing")
    print(f"sampling sigma {v.sampling_sigma_kcal:.2f}, model sigma {v.model_sigma_kcal}, "
          f"graph uncertainty {r.uncertainty:.2f}, fidelity {r.fidelity}")
    print("diagnostics:", json.dumps(r.meta["estimate"], default=float))
    if "warning" in r.meta:
        print("WARNING:", r.meta["warning"])
    if args.json_out:
        Path(args.json_out).write_text(json.dumps({
            "mutations": list(v.mutations), "ddg": v.ddg_kcal, "sigma": v.sigma_kcal,
            "raw_ddg": v.raw_ddg, "calibrated": v.calibrated, "uncertainty": r.uncertainty,
            "meta": r.meta}, indent=1, default=float))


if __name__ == "__main__":
    main()

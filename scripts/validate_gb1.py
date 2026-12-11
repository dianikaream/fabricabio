"""Validate the Amber baseline on GB1 against experimental flexibility.

Examples (run from the project root):

  # B-factor reference from a crystal structure you downloaded:
  python scripts/validate_gb1.py --reference-pdb data/reference/gb1_crystal.pdb

  # NMR order parameters from a CSV (columns: residue,value) you obtained yourself,
  # compared like-for-like with simulated N-H order parameters:
  python scripts/validate_gb1.py --reference-csv data/reference/gb1_s2.csv --observable s2

Start with the default short runs to check the plumbing. They are far too short
for scientific conclusions; raise --production-ps (and keep --seeds >= 3) for that.
"""

import argparse
from pathlib import Path

from fabricabio.backends.folder import FolderStructureBackend
from fabricabio.backends.md_base import MDSettings
from fabricabio.backends.md_openmm import OpenMMBackend
from fabricabio.engine import DiskCache
from fabricabio.features import sequence_feature
from fabricabio.features.structure import structure_feature
from fabricabio.validation.harness import (
    Condition,
    Criteria,
    evaluate_condition,
    judge,
    write_residue_csv,
    write_summary_csv,
)
from fabricabio.validation.reference import reference_from_csv, reference_from_pdb_bfactors

GB1 = "MTYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNGVDGEWTYDDATKTFTVTE"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--reference-pdb", help="crystal structure PDB; B-factors become RMSF")
    source.add_argument("--reference-csv", help="CSV with columns residue,value (NMR S2)")
    parser.add_argument("--reference-offset", type=int, default=0,
                        help="added to reference residue numbers to match positions in the sequence")
    parser.add_argument("--observable", choices=("rmsf", "s2"), default="rmsf",
                        help="simulated quantity to compare: C-alpha RMSF, or backbone N-H order "
                             "parameters (like-for-like with NMR S2)")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--production-ps", type=float, default=2000.0)
    parser.add_argument("--equilibration-ps", type=float, default=100.0)
    parser.add_argument("--criteria", default="validation/criteria.json")
    parser.add_argument("--predictions", default="predictions")
    parser.add_argument("--out", default="validation/results")
    parser.add_argument("--cache", default="cache", help="folder for cached results (e.g. on Google Drive in Colab)")
    parser.add_argument("--checkpoint-every", type=int, default=50,
                        help="frames between checkpoint saves (use ~200 for 100 ns runs; each save rewrites the frames file)")
    parser.add_argument("--checkpoint-dir", default=None,
                        help="if set, long MD runs save progress here and resume after an interruption")
    args = parser.parse_args()

    if args.reference_pdb:
        reference = reference_from_pdb_bfactors(Path(args.reference_pdb).read_text(), GB1)
    else:
        reference = reference_from_csv(args.reference_csv, "order_parameter_s2")

    cache = DiskCache(args.cache)
    wt = sequence_feature("gb1", GB1, "protein")
    fold = structure_feature("fold", wt, FolderStructureBackend(args.predictions))

    baseline = Condition(
        "amber14-baseline",
        OpenMMBackend(checkpoint_dir=args.checkpoint_dir, checkpoint_every=args.checkpoint_every),
        MDSettings(production_ps=args.production_ps, equilibration_ps=args.equilibration_ps),
    )
    result = evaluate_condition(
        fold, baseline, reference, seeds=list(range(args.seeds)), cache=cache,
        reference_offset=args.reference_offset, observable=args.observable,
    )

    out = Path(args.out)
    write_summary_csv([result], out / "summary.csv")
    write_residue_csv([result], reference, out / "per_residue.csv", args.reference_offset)

    print(f"\nreference: {reference.name} ({reference.kind}), {result.n_compared} residues compared")
    print(f"Spearman of seed-averaged {args.observable}: {result.spearman_of_mean:.2f} "
          f"(95% bootstrap over residues: {result.ci_low:.2f} to {result.ci_high:.2f})")
    print("per-seed Spearman:", [round(x, 2) for x in result.spearman_per_seed])
    print(f"mean uncertainty reported by the MD nodes: {result.mean_uncertainty:.2f}")
    speeds = [m.get("ns_per_day") for m in result.run_meta if m.get("ns_per_day")]
    if speeds:
        print(f"measured speed: {min(speeds):.0f} to {max(speeds):.0f} ns/day")

    criteria_path = Path(args.criteria)
    if criteria_path.exists():
        verdict = judge(result, baseline=None, criteria=Criteria.from_json(criteria_path))
        print("\nbaseline vs criteria:", "PASS" if verdict.passed else "FAIL")
        for reason in verdict.reasons:
            print("  -", reason)
    print(f"\nwrote {out / 'summary.csv'} and {out / 'per_residue.csv'}")


if __name__ == "__main__":
    main()

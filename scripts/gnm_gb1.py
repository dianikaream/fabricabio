"""Score the instant GNM flexibility layer on GB1. Run from the project root:

    python scripts/gnm_gb1.py                # GNM vs the crystal B-factor references
    python scripts/gnm_gb1.py --with-md      # also compare with the 1 ns Amber run

--with-md reads the MD result from ./cache. If that exact run is not cached it
will run the simulation (about 7 minutes on a GTX 1650), so only use it after
scripts/run_gb1_md.py or the validation script has populated the cache.
"""

import argparse
from pathlib import Path

import numpy as np

from fabricabio.backends.folder import FolderStructureBackend
from fabricabio.backends.md_base import MDSettings
from fabricabio.backends.md_openmm import OpenMMBackend
from fabricabio.engine import DiskCache
from fabricabio.features import sequence_feature
from fabricabio.features.gnm import gnm_feature
from fabricabio.features.md import md_feature
from fabricabio.features.structure import structure_feature
from fabricabio.validation.harness import score_profile
from fabricabio.validation.metrics import pearson, spearman
from fabricabio.validation.reference import reference_from_pdb_bfactors

GB1 = "MTYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNGVDGEWTYDDATKTFTVTE"
REFERENCES = {
    "1PGA B-factors": Path("data/reference/gb1_crystal_1pga.pdb"),
    "1PGB B-factors": Path("data/reference/gb1_crystal_1pgb.pdb"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--with-md", action="store_true", help="also compare with the cached 1 ns Amber run")
    parser.add_argument("--cutoff", type=float, default=7.3, help="contact cutoff in angstroms")
    parser.add_argument("--predictions", default="predictions")
    args = parser.parse_args()

    wt = sequence_feature("gb1", GB1, "protein")
    fold = structure_feature("fold", wt, FolderStructureBackend(args.predictions))
    result = gnm_feature("gnm", fold, args.cutoff).evaluate()
    profile = np.array(result.value.profile)

    print(f"GNM on GB1 (cutoff {args.cutoff} A): uncertainty {result.uncertainty:.2f} (model-error floor, uncalibrated)")
    ranked = sorted(range(len(profile)), key=lambda i: -profile[i])[:8]
    print("most flexible residues (1-based):", [(i + 1, round(float(profile[i]), 2)) for i in ranked])

    print("\nAgreement with experiment (Spearman, 95% bootstrap over residues):")
    for name, path in REFERENCES.items():
        if not path.exists():
            print(f"  {name}: {path} not found, skipped")
            continue
        reference = reference_from_pdb_bfactors(path.read_text(), GB1, name=name)
        score = score_profile("gnm", profile, reference)
        indices, flexibility = reference.align(len(profile))
        b_like = flexibility**2  # B-factor is proportional to RMSF squared
        print(f"  {name}: {score.spearman:.2f} ({score.ci_low:.2f} to {score.ci_high:.2f}), "
              f"Pearson against B: {pearson(profile[indices], b_like):.2f}, {score.n_compared} residues")
    print("  for scale: the Amber MD scored 0.44 (Spearman) against 1PGA, and 1PGA vs 1PGB agree at 0.45")

    if args.with_md:
        cache = DiskCache("cache")
        md = md_feature("md", fold, OpenMMBackend(), MDSettings()).evaluate(cache)
        rmsf = np.array(md.value.rmsf_angstrom)
        print(f"\nGNM vs the 1 ns Amber RMSF profile: Spearman {spearman(profile, rmsf):.2f}")
        top_md = sorted(range(len(rmsf)), key=lambda i: -rmsf[i])[:8]
        print("MD most flexible (1-based):", [i + 1 for i in top_md])


if __name__ == "__main__":
    main()

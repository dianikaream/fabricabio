"""Put the GB1 validation score in context. Run from the project root:

    python scripts/diagnose_gb1.py

1. Reference ceiling: how well do the two crystal forms (1PGA, 1PGB) agree with
   EACH OTHER? A simulation cannot sensibly be expected to match a B-factor
   profile better than a second crystal of the same protein does.
2. Biggest disagreements: residues where the simulation's flexibility rank
   differs most from the reference's, from validation/results/per_residue.csv.
"""

import csv
from pathlib import Path

from fabricabio.validation.metrics import rankdata, spearman
from fabricabio.validation.reference import reference_from_pdb_bfactors

GB1 = "MTYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNGVDGEWTYDDATKTFTVTE"
PDB_A = Path("data/reference/gb1_crystal_1pga.pdb")
PDB_B = Path("data/reference/gb1_crystal_1pgb.pdb")
PER_RESIDUE = Path("validation/results/per_residue.csv")


def reference_ceiling() -> None:
    if not (PDB_A.exists() and PDB_B.exists()):
        print("Reference ceiling: download both 1PGA and 1PGB into data/reference/ to compute it.")
        return
    a = reference_from_pdb_bfactors(PDB_A.read_text(), GB1)
    b = reference_from_pdb_bfactors(PDB_B.read_text(), GB1)
    values_a, values_b = dict(zip(a.residues, a.values)), dict(zip(b.residues, b.values))
    common = sorted(set(values_a) & set(values_b))
    score = spearman([values_a[r] for r in common], [values_b[r] for r in common])
    print(f"Reference ceiling: 1PGA vs 1PGB B-factor profiles, Spearman {score:.2f} over {len(common)} residues")


def biggest_disagreements(top: int = 6) -> None:
    if not PER_RESIDUE.exists():
        print(f"{PER_RESIDUE} not found; run scripts/validate_gb1.py first.")
        return
    with PER_RESIDUE.open() as f:
        rows = list(csv.DictReader(f))
    label = [name for name in rows[0] if name not in ("residue", "reference_flexibility")][0]
    n = len(rows)
    reference_rank = rankdata([float(r["reference_flexibility"]) for r in rows]) / n
    simulated_rank = rankdata([float(r[label]) for r in rows]) / n
    gaps = sorted(
        ((100 * (simulated_rank[i] - reference_rank[i]), int(rows[i]["residue"])) for i in range(n)),
        key=lambda item: item[0],
    )
    print(f"\nRank gaps for '{label}' (percentile points, simulation minus reference):")
    print("  simulation LESS flexible than the crystal suggests:",
          [(res, round(gap)) for gap, res in gaps[:top]])
    print("  simulation MORE flexible than the crystal suggests:",
          [(res, round(gap)) for gap, res in reversed(gaps[-top:])])


if __name__ == "__main__":
    reference_ceiling()
    biggest_disagreements()

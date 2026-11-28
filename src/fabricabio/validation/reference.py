"""Experimental reference data that simulated flexibility is compared against.

Two kinds are supported:

* "bfactor_rmsf": per-residue RMSF derived from crystallographic B-factors of
  the C-alpha atoms. Easy to get (any crystal structure) but a weak reference:
  crystal contacts and static disorder also contribute to B-factors.
* "order_parameter_s2": NMR Lipari-Szabo S2 order parameters, supplied as a CSV
  you obtain from the literature or BMRB. S2 = 1 is rigid, so flexibility is
  taken as 1 - S2. Generally the better reference, but it never ships with
  this code: you must provide the data and check its provenance.

Residue numbers in a reference are matched to positions in the simulated
sequence (position 1 = first residue), shifted by an optional offset.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

KINDS = ("bfactor_rmsf", "order_parameter_s2")

_THREE_TO_ONE = {
    "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
    "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
    "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
    "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
}  # fmt: skip


@dataclass(frozen=True)
class Reference:
    name: str
    kind: str
    residues: tuple[int, ...]  # residue numbers as given in the source
    values: tuple[float, ...]

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {self.kind!r}")
        if len(self.residues) != len(self.values):
            raise ValueError("residues and values must be the same length")

    def flexibility(self) -> np.ndarray:
        """Per-residue score where higher always means more flexible."""
        values = np.asarray(self.values, dtype=float)
        return 1.0 - values if self.kind == "order_parameter_s2" else values

    def align(self, n_residues: int, offset: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """Match reference residues to simulated residues.

        Returns (simulated indices, reference flexibility) for the residues
        present in both. `offset` is added to reference numbers before matching.
        """
        indices, scores = [], []
        for residue, score in zip(self.residues, self.flexibility()):
            position = residue + offset
            if 1 <= position <= n_residues:
                indices.append(position - 1)
                scores.append(score)
        if len(indices) < 10:
            raise ValueError(
                f"only {len(indices)} residues overlap the simulation; check the numbering offset"
            )
        return np.array(indices), np.array(scores)


def reference_from_pdb_bfactors(
    pdb_text: str, sequence: str, name: str = "crystal B-factors", chain: str | None = None
) -> Reference:
    """RMSF from C-alpha B-factors: RMSF = sqrt(3 B / (8 pi^2)).

    Uses the first model and first chain (or `chain`). The residue names must
    match `sequence` at the same positions, so a numbering or construct
    mismatch fails loudly instead of silently misaligning.
    """
    sequence = sequence.upper()
    seen: dict[int, float] = {}
    chain_id = chain
    for line in pdb_text.splitlines():
        if line.startswith("ENDMDL"):
            break
        if not line.startswith("ATOM") or line[12:16].strip() != "CA":
            continue
        if chain_id is None:
            chain_id = line[21]
        if line[21] != chain_id:
            continue
        residue = int(line[22:26])
        if residue in seen:  # alternate locations: keep the first
            continue
        letter = _THREE_TO_ONE.get(line[17:20].strip())
        if letter is None or not 1 <= residue <= len(sequence) or sequence[residue - 1] != letter:
            raise ValueError(
                f"residue {residue} ({line[17:20].strip()}) does not match the simulated sequence"
            )
        bfactor = float(line[60:66])
        if bfactor > 0:
            seen[residue] = bfactor
    if not seen:
        raise ValueError("no usable C-alpha atoms found")
    residues = tuple(sorted(seen))
    values = tuple(math.sqrt(3.0 * seen[r] / (8.0 * math.pi**2)) for r in residues)
    return Reference(name, "bfactor_rmsf", residues, values)


def reference_from_csv(path: str | Path, kind: str, name: str | None = None) -> Reference:
    """CSV with a header row `residue,value`. Lines starting with # are skipped."""
    path = Path(path)
    with path.open(newline="") as f:
        rows = csv.DictReader(line for line in f if line.strip() and not line.startswith("#"))
        residues, values = [], []
        for row in rows:
            residues.append(int(row["residue"]))
            values.append(float(row["value"]))
    if not residues:
        raise ValueError(f"no data rows in {path}")
    return Reference(name or path.stem, kind, tuple(residues), tuple(values))

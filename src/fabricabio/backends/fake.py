"""A stand-in structure backend for development and tests.

It does NOT predict anything real. It lays the C-alpha atoms on an ideal
alpha-helix and invents deterministic per-residue confidence scores derived
from the sequence. Use it to exercise the graph, caching and the UI without a
GPU. Anything it produces must never be mistaken for a scientific result.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any

from .base import Prediction

_THREE_LETTER = {
    "A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE",
    "G": "GLY", "H": "HIS", "I": "ILE", "K": "LYS", "L": "LEU",
    "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN", "R": "ARG",
    "S": "SER", "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR",
}  # fmt: skip


def _ca_line(serial: int, residue: str, x: float, y: float, z: float, bfactor: float) -> str:
    """One fixed-column PDB ATOM record for a C-alpha atom (chain A)."""
    name = _THREE_LETTER.get(residue, "UNK")
    return (
        f"ATOM  {serial:5d}  CA  {name:>3s} A{serial:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}{1.0:6.2f}{bfactor:6.2f}          {'C':>2s}"
    )


class FakeStructureBackend:
    name = "fake-helix"
    version = "1"

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed
        self.calls: list[str] = []  # sequences predicted, so tests can count work

    def config(self) -> dict[str, Any]:
        return {"seed": self.seed}

    def predict(self, sequence: str, molecule: str) -> Prediction:
        if molecule != "protein":
            raise ValueError(f"{self.name} only supports proteins, got {molecule!r}")
        self.calls.append(sequence)

        lines: list[str] = []
        confidence: list[float] = []
        for i, residue in enumerate(sequence):
            angle = math.radians(100.0 * i)  # alpha-helix: 100 degrees per residue
            x, y, z = 2.3 * math.cos(angle), 2.3 * math.sin(angle), 1.5 * i
            digest = hashlib.sha256(f"{self.seed}:{sequence}:{i}".encode()).digest()
            score = 50.0 + digest[0] % 46  # 50..95, deterministic
            confidence.append(score)
            lines.append(_ca_line(i + 1, residue, x, y, z, score))

        lines += ["TER", "END"]
        return Prediction(pdb="\n".join(lines) + "\n", plddt=tuple(confidence))

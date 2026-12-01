"""Gaussian network model (GNM): the cheapest flexibility layer.

No simulation. Each residue is a point (its C-alpha) and every pair closer than
a cutoff is joined by an identical spring. Per-residue flexibility then follows
from one matrix inverse, in milliseconds.

    Kirchhoff matrix:  G_ij = -1 if residues i, j are within the cutoff, else 0
                       G_ii = number of contacts of residue i
    flexibility:       <dr_i^2>  is proportional to  (G^-1)_ii   (zero mode removed)

The profile is RELATIVE: the spring constant sets the overall scale, so use it
for rank-style comparisons (or calibrate the scale against data). Published
work reports an average correlation with crystallographic B-factors of roughly
0.6 and a best cutoff near 7.3 angstroms; both are averages over many proteins,
not promises for any one protein.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..engine import Feature, Result
from .structure import StructureData

DEFAULT_CUTOFF_ANGSTROM = 7.3

# Placeholder model-error floor: 1 - (a typical published correlation with
# B-factors, about 0.6). A crude layer must not report more certainty than this.
# To be calibrated against our own validation results in Milestone 2.
TYPICAL_B_FACTOR_CORRELATION = 0.6


def ca_positions(pdb: str) -> np.ndarray:
    """C-alpha coordinates (n, 3) in angstroms from fixed-column PDB text."""
    rows = [
        (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        for line in pdb.splitlines()
        if line.startswith("ATOM") and line[12:16].strip() == "CA"
    ]
    if not rows:
        raise ValueError("no C-alpha atoms found in PDB text")
    return np.array(rows)


def kirchhoff(ca: np.ndarray, cutoff: float) -> np.ndarray:
    """The Kirchhoff (graph Laplacian) matrix for residues closer than `cutoff`."""
    distances = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=-1)
    contact = (distances < cutoff) & ~np.eye(len(ca), dtype=bool)
    matrix = -contact.astype(float)
    np.fill_diagonal(matrix, contact.sum(axis=1))
    return matrix


def gnm_profile(ca: np.ndarray, cutoff: float = DEFAULT_CUTOFF_ANGSTROM) -> tuple[np.ndarray, np.ndarray]:
    """Relative flexibility (G^-1)_ii and contacts per residue.

    Raises ValueError if the contact network falls into disconnected pieces,
    which makes the answer meaningless; use a larger cutoff.
    """
    if len(ca) < 3:
        raise ValueError("need at least 3 residues")
    matrix = kirchhoff(ca, cutoff)
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    zero = eigenvalues < 1e-8
    if zero.sum() != 1:
        raise ValueError(
            f"contact network at {cutoff} A has {int(zero.sum())} disconnected pieces; "
            "increase the cutoff"
        )
    vectors = eigenvectors[:, ~zero]
    inverse = (vectors / eigenvalues[~zero]) @ vectors.T
    return np.diag(inverse).copy(), matrix.diagonal().astype(int)


@dataclass(frozen=True)
class GNMData:
    """The value carried by a "gnm" node."""

    sequence_id: str
    n_residues: int
    cutoff_angstrom: float
    contacts: tuple[int, ...]  # contacts per residue
    profile: tuple[float, ...]  # relative flexibility, (G^-1)_ii; higher = more flexible

    def relative_rmsf(self) -> tuple[float, ...]:
        """sqrt of the profile: proportional to RMSF, in arbitrary units."""
        return tuple(float(np.sqrt(p)) for p in self.profile)

    def calibrated_rmsf(self, mean_rmsf_angstrom: float) -> tuple[float, ...]:
        """Rescale so the mean equals a target mean RMSF (e.g. from a simulation)."""
        relative = np.array(self.relative_rmsf())
        return tuple(float(x) for x in relative * mean_rmsf_angstrom / relative.mean())


def gnm_feature(
    name: str, structure: Feature, cutoff_angstrom: float = DEFAULT_CUTOFF_ANGSTROM
) -> Feature:
    """A node computing a GNM flexibility profile from a structure node."""
    if not 4.0 <= cutoff_angstrom <= 20.0:
        raise ValueError("cutoff must be between 4 and 20 angstroms")

    def compute(params: dict[str, Any], upstream: list[Result]) -> Result:
        parent = upstream[0]
        structure_data = parent.value
        if not isinstance(structure_data, StructureData):
            raise TypeError("gnm input must be a structure node")

        ca = ca_positions(structure_data.pdb)
        if len(ca) != len(structure_data.plddt):
            raise ValueError(
                f"found {len(ca)} C-alpha atoms for a {len(structure_data.plddt)}-residue structure"
            )
        profile, contacts = gnm_profile(ca, params["cutoff_angstrom"])
        data = GNMData(
            sequence_id=structure_data.sequence_id,
            n_residues=len(ca),
            cutoff_angstrom=float(params["cutoff_angstrom"]),
            contacts=tuple(int(c) for c in contacts),
            profile=tuple(float(p) for p in profile),
        )
        return Result(
            value=data,
            uncertainty=max(parent.uncertainty, 1.0 - TYPICAL_B_FACTOR_CORRELATION),
            fidelity="gnm",
            meta={"cutoff_angstrom": data.cutoff_angstrom, "relative_scale": True},
        )

    return Feature(
        name, "gnm", compute, params={"cutoff_angstrom": float(cutoff_angstrom)}, inputs=[structure]
    )

"""Region-only MD: interface, region selection and the trajectory it returns.

A region-only MD backend simulates a residue region of a structure plus a buffer shell
around it, not the whole structure, so the per-residue adaptive mode
(fidelity/peresidue.py) can buy MD for a region at less than the cost of a full run.

    select_region(heavy_atoms, region, buffer_angstrom, fill_gap)
        which residues to keep: the region, every residue with a heavy atom within
        buffer_angstrom of a region heavy atom, and short gaps between kept stretches
        (so each cut can be capped without two caps claiming the same residue).
        Pure numpy, so the choice is testable without OpenMM.

The OpenMM implementation is backends/md_region_openmm.py (cut, ACE/NME caps,
harmonically restrained buffer, the same amber14/GBn2 physics as the full run); a fake
for tests is md_fake.FakeRegionMDBackend.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from .md_base import MDSettings


@dataclass(frozen=True)
class RegionSelection:
    n_residues: int
    region: tuple[int, ...]  # 0-based residues whose RMSF is wanted
    kept: tuple[int, ...]  # region + buffer (+ filled gaps), sorted
    segments: tuple[tuple[int, int], ...]  # contiguous kept stretches (first, last)

    @property
    def buffer(self) -> tuple[int, ...]:
        r = set(self.region)
        return tuple(i for i in self.kept if i not in r)

    @property
    def caps(self) -> tuple[tuple[str, int], ...]:
        """("ACE", i): residue i (outside) becomes an acetyl cap before a stretch;
        ("NME", i): residue i becomes an N-methylamide cap after a stretch."""
        out = []
        for a, b in self.segments:
            if a > 0:
                out.append(("ACE", a - 1))
            if b < self.n_residues - 1:
                out.append(("NME", b + 1))
        return tuple(out)


def _segments(kept: Sequence[int]) -> tuple[tuple[int, int], ...]:
    segs: list[list[int]] = []
    for i in kept:
        if segs and i == segs[-1][1] + 1:
            segs[-1][1] = i
        else:
            segs.append([i, i])
    return tuple((a, b) for a, b in segs)


def select_region(
    heavy_atoms: Sequence[np.ndarray],
    region: Sequence[int],
    buffer_angstrom: float,
    fill_gap: int = 2,
) -> RegionSelection:
    """Residues to simulate for the region.

    heavy_atoms: per residue, an (k, 3) array of heavy-atom positions (angstroms).
    A residue joins the buffer when any of its heavy atoms is within buffer_angstrom of
    any heavy atom of the region. Gaps of at most fill_gap residues between kept stretches
    are filled (a gap of 1 cannot hold an NME and an ACE cap at once; 2 is filled too, so
    the two caps of a gap are not left facing each other).
    """
    n = len(heavy_atoms)
    reg = tuple(sorted({int(i) for i in region}))
    if not reg:
        raise ValueError("region must not be empty")
    if reg[0] < 0 or reg[-1] >= n:
        raise ValueError(f"region residues must lie in 0..{n - 1}")
    if buffer_angstrom < 0:
        raise ValueError("buffer_angstrom must be >= 0")
    if fill_gap < 1:
        raise ValueError("fill_gap must be at least 1 (a 1-residue gap cannot be capped)")
    ref = np.concatenate([np.asarray(heavy_atoms[i], dtype=float).reshape(-1, 3) for i in reg])
    kept = set(reg)
    for i, atoms in enumerate(heavy_atoms):
        a = np.asarray(atoms, dtype=float).reshape(-1, 3)
        if not len(a):
            continue
        dmin = float(np.min(np.linalg.norm(a[:, None] - ref[None], axis=2)))
        if dmin <= buffer_angstrom:
            kept.add(i)
    order = sorted(kept)
    for a, b in zip(order, order[1:], strict=False):
        if 1 < b - a <= fill_gap + 1:
            kept.update(range(a + 1, b))
    order = sorted(kept)
    return RegionSelection(n, reg, tuple(order), _segments(order))


@dataclass
class RegionTrajectory:
    """C-alpha positions of the KEPT residues (region + buffer) over production.

    ca_angstrom: (frames, len(selection.kept), 3); time_ps: (frames,).
    meta: timings (setup_seconds, equilibration_seconds, wall_seconds = production,
    total_seconds), atom counts (n_atoms, n_atoms_full), restraint details. Provenance.
    """

    selection: RegionSelection
    ca_angstrom: np.ndarray
    time_ps: np.ndarray
    meta: dict[str, Any] = field(default_factory=dict)


class RegionMDBackend(Protocol):
    name: str
    version: str

    def config(self) -> dict[str, Any]:
        """JSON-serializable settings that affect results; part of the cache key."""
        ...

    def run_region(self, pdb: str, residues: Sequence[int],
                   settings: MDSettings) -> RegionTrajectory: ...

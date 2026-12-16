"""Interface for machine-learned interatomic potentials (an intermediate fidelity).

An ML potential sits between the cheap tiers (structure, GNM, surrogate) and full
MD: it scores an all-atom structure with near-quantum-chemistry accuracy at a cost of
seconds, not hours, but it gives energies and forces of ONE geometry (optionally a
short local relaxation), not dynamics. The graph only sees
evaluate(pdb) -> MLPotentialEvaluation.

ML potential packages are heavy (torch, e3nn, model weights) and optional. A backend
reports whether it can run with available() and raises MLPotentialUnavailable from
evaluate() when it cannot, so callers can skip the tier with a clear reason instead
of failing the whole run. Nothing about an unavailable backend is cached.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np


class MLPotentialUnavailable(RuntimeError):
    """The ML potential cannot run here (package not installed, model not obtainable)."""


@dataclass(frozen=True)
class MLPotentialEvaluation:
    """Per-atom output of one evaluation, on the prepared (protonated) structure.

    Energies in eV, forces in eV/A, positions in A. residue_index maps each atom to
    the 0-based index of its residue in the input structure.

    atom_energy_ev: per-atom energy contribution relative to the isolated-atom
        reference energies (so it sums to the interaction energy), at the FINAL
        geometry (after relaxation if any).
    initial_forces_ev_a: forces on the input geometry (before relaxation).
    """

    elements: tuple[str, ...]
    residue_index: np.ndarray  # (n_atoms,) int
    initial_positions_a: np.ndarray  # (n_atoms, 3)
    final_positions_a: np.ndarray  # (n_atoms, 3)
    initial_energy_ev: float  # total potential energy, input geometry
    final_energy_ev: float  # total potential energy after relaxation (== initial if none)
    reference_energy_ev: float  # sum of isolated-atom reference energies
    initial_forces_ev_a: np.ndarray  # (n_atoms, 3)
    final_forces_ev_a: np.ndarray  # (n_atoms, 3)
    initial_atom_energy_ev: np.ndarray  # (n_atoms,)
    final_atom_energy_ev: np.ndarray  # (n_atoms,)
    relax_steps: int  # optimizer steps actually taken (0 = single point)
    timings_s: dict[str, float] = field(default_factory=dict)  # perf_counter, excludes pauses
    meta: dict[str, Any] = field(default_factory=dict)


class MLPotentialBackend(Protocol):
    name: str
    version: str

    def config(self) -> dict[str, Any]:
        """Everything that changes the numbers (model, weights hash, dtype, relaxation)."""
        ...

    def available(self) -> tuple[bool, str]:
        """(True, "") if evaluate() can run, else (False, why). Must be cheap."""
        ...

    def evaluate(self, pdb: str) -> MLPotentialEvaluation: ...

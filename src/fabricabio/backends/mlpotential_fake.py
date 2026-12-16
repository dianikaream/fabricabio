"""A tiny fake ML potential for tests: no torch, no model download.

Per-atom energy 0.5 * k * |x_i - centroid|^2 (eV), exact forces -k (x_i - centroid).
"Relaxation" moves every atom halfway to the centroid in one step. It parses only
ATOM/HETATM records and adds no hydrogens. Its numbers mean nothing physically.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .mlpotential_base import MLPotentialEvaluation, MLPotentialUnavailable


class FakeMLPotential:
    name = "fake-mlp"
    version = "1"

    def __init__(self, k: float = 0.01, relax: bool = False, available: bool = True,
                 reason: str = "fake backend switched off") -> None:
        self.k = k
        self.relax = relax
        self._available = available
        self._reason = reason
        self.calls = 0

    def config(self) -> dict[str, Any]:
        return {"model": "fake", "k": self.k, "relax": self.relax}

    def available(self) -> tuple[bool, str]:
        return (True, "") if self._available else (False, self._reason)

    def evaluate(self, pdb: str) -> MLPotentialEvaluation:
        if not self._available:
            raise MLPotentialUnavailable(self._reason)
        self.calls += 1
        elements, residues, coords, keys = [], [], [], {}
        for line in pdb.splitlines():
            if line.startswith(("ATOM", "HETATM")):
                key = (line[21], line[22:27])
                keys.setdefault(key, len(keys))
                residues.append(keys[key])
                coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
                elements.append((line[76:78].strip() or line[12:16].strip()[0]).title())
        x0 = np.array(coords)
        center = x0.mean(axis=0)

        def at(x: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
            d = x - center
            atom_e = 0.5 * self.k * (d**2).sum(axis=1)
            return float(atom_e.sum()), -self.k * d, atom_e

        e0, f0, a0 = at(x0)
        x1 = center + 0.5 * (x0 - center) if self.relax else x0
        e1, f1, a1 = at(x1)
        return MLPotentialEvaluation(
            elements=tuple(elements), residue_index=np.array(residues, dtype=int),
            initial_positions_a=x0, final_positions_a=x1,
            initial_energy_ev=e0, final_energy_ev=e1, reference_energy_ev=0.0,
            initial_forces_ev_a=f0, final_forces_ev_a=f1,
            initial_atom_energy_ev=a0, final_atom_energy_ev=a1,
            relax_steps=1 if self.relax else 0, timings_s={"single_point_s": 0.0},
        )

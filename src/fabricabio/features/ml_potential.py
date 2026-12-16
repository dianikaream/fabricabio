"""ML-potential node: a structure node in, ML-potential energies and forces out.

The intermediate fidelity of Milestone 2, between the cheap tiers (structure, GNM,
surrogate; milliseconds) and full MD (hours on a CPU). An MLPotentialBackend (MACE-OFF
by default, backends/mlpotential_mace.py) scores the all-atom structure: total and
per-residue energies, per-residue forces on the input geometry, and, when the
backend relaxes, how much energy each residue releases on a short local relaxation
(a strain measure). Seconds per structure, but ONE geometry, not dynamics: it says
nothing about flexibility (RMSF) and is not a free energy or a ddG.

focus_residues (1-based, e.g. the mutated positions) define a neighbourhood
(residues with a centroid within focus_radius_a of a focus residue's centroid) and a
single focus_score for that region: the relaxation energy released there when the
backend relaxed, else the mean per-residue RMS force there. The adaptive run can use
it to order candidates that the surrogate cannot tell apart (see fidelity/adaptive.py).
Nothing about it is calibrated against MD error or experiment.

Uncertainty: the node passes on the structure's uncertainty. A single ML model has no
predictive uncertainty of its own, so the node adds none and says so in meta.

If the backend is not available (MACE not installed, weights not obtainable),
evaluating the node raises MLPotentialUnavailable with the reason; nothing is cached.
Use ml_potential_available() to check first.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..backends.mlpotential_base import MLPotentialBackend, MLPotentialUnavailable
from ..engine import Feature, Result
from .structure import StructureData

FOCUS_RADIUS_A = 8.0


@dataclass(frozen=True)
class MLPotentialData:
    """The value carried by an "ml_potential" node. eV, eV/A, A."""

    sequence_id: str
    n_residues: int
    n_atoms: int
    backend: str
    model: str
    energy_ev: float  # total potential energy at the final geometry
    initial_energy_ev: float  # total potential energy of the input geometry
    interaction_energy_ev: float  # energy_ev minus isolated-atom reference energies
    relaxation_energy_ev: float  # initial - final (0 for a single point)
    relax_steps: int
    force_rms_ev_a: float  # input geometry
    force_max_ev_a: float  # input geometry, largest per-atom force norm
    final_force_rms_ev_a: float
    residue_energy_ev: tuple[float, ...]  # per-residue interaction energy, final geometry
    residue_force_rms_ev_a: tuple[float, ...]  # input geometry
    residue_relax_energy_ev: tuple[float, ...] | None  # per residue, None for a single point
    residue_displacement_a: tuple[float, ...] | None  # RMS atom displacement on relaxation
    residue_centroid_a: tuple[tuple[float, float, float], ...]
    focus_residues: tuple[int, ...]  # 1-based
    focus_radius_a: float
    focus_neighbourhood: tuple[int, ...]  # 1-based residues inside the focus region
    focus_score: float
    focus_score_kind: str  # "relax_energy_ev" or "force_rms_ev_a"


def _identity(backend: MLPotentialBackend) -> dict[str, Any]:
    return {"name": backend.name, "version": backend.version, "config": backend.config()}


def ml_potential_available(backend: MLPotentialBackend) -> tuple[bool, str]:
    """(True, "") if the backend can run here, else (False, the reason)."""
    try:
        return backend.available()
    except Exception as error:  # a check must never take the caller down
        return False, f"{type(error).__name__}: {error}"


def _per_residue(values: np.ndarray, index: np.ndarray, n: int, how: str) -> np.ndarray:
    out = np.zeros(n)
    for r in range(n):
        sel = values[index == r]
        if how == "sum":
            out[r] = float(sel.sum()) if len(sel) else 0.0
        else:  # rms of vectors
            out[r] = float(np.sqrt((sel**2).sum(axis=1).mean())) if len(sel) else 0.0
    return out


def neighbourhood(centroids: np.ndarray, focus: tuple[int, ...], radius: float) -> list[int]:
    """0-based residues with a centroid within radius of any focus residue's centroid."""
    if not focus:
        return list(range(len(centroids)))
    f = centroids[[p - 1 for p in focus]]
    d = np.linalg.norm(centroids[:, None, :] - f[None, :, :], axis=2).min(axis=1)
    return [int(i) for i in np.flatnonzero(d <= radius)]


def ml_potential_feature(
    name: str,
    structure: Feature,
    backend: MLPotentialBackend,
    focus_residues: list[int] | tuple[int, ...] = (),
    focus_radius_a: float = FOCUS_RADIUS_A,
) -> Feature:
    """A node scoring the structure node with an ML potential.

    focus_residues: 1-based positions (e.g. the mutated sites) for focus_score; empty =
        the whole structure.
    """
    focus = tuple(sorted({int(p) for p in focus_residues}))
    if any(p < 1 for p in focus):
        raise ValueError("focus_residues are 1-based positions")
    if focus_radius_a <= 0:
        raise ValueError("focus_radius_a must be positive")

    def compute(params: dict[str, Any], upstream: list[Result]) -> Result:
        parent = upstream[0]
        data = parent.value
        if not isinstance(data, StructureData):
            raise TypeError("ml_potential input must be a structure node")
        ok, why = ml_potential_available(backend)
        if not ok:
            raise MLPotentialUnavailable(why)
        ev = backend.evaluate(data.pdb)
        n = len(data.plddt)
        index = np.asarray(ev.residue_index, dtype=int)
        if index.max() + 1 != n:
            raise ValueError(
                f"prepared structure has {index.max() + 1} residues, the structure node {n}"
            )
        if focus and focus[-1] > n:
            raise ValueError(f"focus residue {focus[-1]} beyond the {n}-residue structure")
        pos0 = np.asarray(ev.initial_positions_a, dtype=float)
        pos1 = np.asarray(ev.final_positions_a, dtype=float)
        f0 = np.asarray(ev.initial_forces_ev_a, dtype=float)
        f1 = np.asarray(ev.final_forces_ev_a, dtype=float)
        a0 = np.asarray(ev.initial_atom_energy_ev, dtype=float)
        a1 = np.asarray(ev.final_atom_energy_ev, dtype=float)
        centroids = np.array([pos0[index == r].mean(axis=0) for r in range(n)])
        res_energy = _per_residue(a1, index, n, "sum")
        res_force = _per_residue(f0, index, n, "rms")
        relaxed = ev.relax_steps > 0
        res_relax = _per_residue(a0 - a1, index, n, "sum") if relaxed else None
        res_disp = _per_residue(pos1 - pos0, index, n, "rms") if relaxed else None
        region = neighbourhood(centroids, focus, focus_radius_a)
        if relaxed:
            score, kind = float(res_relax[region].sum()), "relax_energy_ev"
        else:
            score, kind = float(res_force[region].mean()), "force_rms_ev_a"
        cfg = backend.config()
        value = MLPotentialData(
            sequence_id=data.sequence_id,
            n_residues=n,
            n_atoms=int(len(index)),
            backend=backend.name,
            model=str(cfg.get("model", backend.name)),
            energy_ev=float(ev.final_energy_ev),
            initial_energy_ev=float(ev.initial_energy_ev),
            interaction_energy_ev=float(ev.final_energy_ev - ev.reference_energy_ev),
            relaxation_energy_ev=float(ev.initial_energy_ev - ev.final_energy_ev),
            relax_steps=int(ev.relax_steps),
            force_rms_ev_a=float(np.sqrt((f0**2).sum(axis=1).mean())),
            force_max_ev_a=float(np.linalg.norm(f0, axis=1).max()),
            final_force_rms_ev_a=float(np.sqrt((f1**2).sum(axis=1).mean())),
            residue_energy_ev=tuple(float(x) for x in res_energy),
            residue_force_rms_ev_a=tuple(float(x) for x in res_force),
            residue_relax_energy_ev=None if res_relax is None else tuple(map(float, res_relax)),
            residue_displacement_a=None if res_disp is None else tuple(map(float, res_disp)),
            residue_centroid_a=tuple(tuple(float(c) for c in row) for row in centroids),
            focus_residues=focus,
            focus_radius_a=float(focus_radius_a),
            focus_neighbourhood=tuple(i + 1 for i in region),
            focus_score=score,
            focus_score_kind=kind,
        )
        meta = {
            "backend": _identity(backend),
            "timings_s": {k: round(float(v), 3) for k, v in ev.timings_s.items()},
            "evaluation": dict(ev.meta),
            "uncertainty_note": (
                "passes on the structure's uncertainty; a single ML potential has no "
                "predictive uncertainty of its own (no committee), so none is added"
            ),
            "warning": (
                "energies and forces of one geometry in vacuum: not dynamics, not a free "
                "energy, not a ddG; focus_score is not calibrated against MD error"
            ),
        }
        return Result(value=value, uncertainty=parent.uncertainty,
                      fidelity=f"ml-{backend.name}", meta=meta)

    params = {"backend": _identity(backend), "focus_residues": list(focus),
              "focus_radius_a": float(focus_radius_a)}
    return Feature(name, "ml_potential", compute, params=params, inputs=[structure])

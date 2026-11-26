"""MD feature: a structure node in, dynamics out.

Runs an MDBackend on the structure's PDB and reduces the trajectory to
per-residue flexibility (RMSF), a drift trace (RMSD) and an uncertainty. The
structure is an input, so mutating the sequence, getting a new structure and
re-running MD all flow through the graph automatically.

Version 1 keeps only these summaries, not the trajectory itself. Saving
trajectories to disk (for a viewer) is a later addition.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..backends.md_base import MDBackend, MDSettings
from ..engine import Feature, Result
from .md_analysis import analyze
from .structure import StructureData


@dataclass(frozen=True)
class MDData:
    """The value carried by an "md" node."""

    sequence_id: str
    n_residues: int
    time_ps: tuple[float, ...]
    rmsd_angstrom: tuple[float, ...]  # drift from the first production frame
    rmsf_angstrom: tuple[float, ...]  # per-residue flexibility
    mean_rmsd: float
    mean_rmsf: float
    production_ps: float
    backend: str


def _backend_identity(backend: MDBackend) -> dict[str, Any]:
    return {"name": backend.name, "version": backend.version, "config": backend.config()}


def md_feature(
    name: str,
    structure: Feature,
    backend: MDBackend,
    settings: MDSettings | None = None,
) -> Feature:
    """A node running MD on `structure` with `backend`.

    Settings and the backend's identity are part of the node's parameters, so
    they are part of its cache key. Settings are validated immediately.

    The node's uncertainty is the larger of the input structure's uncertainty
    and a convergence heuristic (see md_analysis): treat it as a rough warning
    light, not a calibrated error bar.
    """
    settings = settings or MDSettings()
    settings.validate()

    def compute(params: dict[str, Any], upstream: list[Result]) -> Result:
        parent = upstream[0]
        structure_data = parent.value
        if not isinstance(structure_data, StructureData):
            raise TypeError("md input must be a structure node")

        trajectory = backend.run(structure_data.pdb, settings)
        frames = np.asarray(trajectory.ca_angstrom, dtype=float)
        n_residues = len(structure_data.plddt)
        if frames.ndim != 3 or frames.shape[1] != n_residues:
            raise ValueError(
                f"backend {backend.name!r} returned trajectory of shape {frames.shape} "
                f"for a {n_residues}-residue structure"
            )

        metrics = analyze(frames, settings.production_ps)
        data = MDData(
            sequence_id=structure_data.sequence_id,
            n_residues=n_residues,
            time_ps=tuple(float(t) for t in trajectory.time_ps),
            rmsd_angstrom=metrics.rmsd,
            rmsf_angstrom=metrics.rmsf,
            mean_rmsd=metrics.mean_rmsd,
            mean_rmsf=metrics.mean_rmsf,
            production_ps=settings.production_ps,
            backend=backend.name,
        )
        return Result(
            value=data,
            uncertainty=max(parent.uncertainty, metrics.uncertainty),
            fidelity=backend.name,
            meta={
                "backend": _backend_identity(backend),
                "settings": settings.to_params(),
                "run": dict(trajectory.meta),
                "convergence": {
                    "split_half_rmsf_change": metrics.d_rmsf,
                    "split_half_rmsd_change": metrics.d_rmsd,
                    "md_uncertainty": metrics.uncertainty,
                },
            },
        )

    return Feature(
        name,
        "md",
        compute,
        params={"settings": settings.to_params(), "backend": _backend_identity(backend)},
        inputs=[structure],
    )

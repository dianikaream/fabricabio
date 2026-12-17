"""Region MD: the MD flexibility (RMSF) of a chosen set of residues of one structure.

The per-residue mode of the adaptive run (fidelity/peresidue.py) spends MD on residue
REGIONS rather than whole structures. A "md_region" node carries the MD RMSF of only
the residues in its region, so the surrogate can train on partial labels: the
residues of a structure that got MD, not the ones that did not.

How the region's MD is obtained is a question of the executor. The only executor
that exists is the masked one built here: the node's input is the structure's FULL
md node, and the region node keeps the RMSF of its residues and drops the rest. So
with this executor the compute behind a region is a full-structure MD run (cached and
shared by every region of that structure). It is the right executor for replaying
the per-residue loop on cached MD, which is what validation/m2_peresidue.py does, but
it saves no compute. region_only_md_feature() is the executor that does save compute: it runs a
region-only MD backend (backends/md_region_openmm.py: the region plus a buffer shell,
cut boundaries capped, buffer restrained) on the structure and keeps the region's
RMSF. validation/m2_region_md.md measures what it costs and how close it is to the
full run.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..engine import Feature, Result
from ..fidelity.signals import SIGNALS_META_KEY, md_convergence_signal, signals_to_meta
from .md import MDData, _backend_identity
from .md_analysis import analyze
from .structure import StructureData

MASKED_EXECUTOR = "masked-full-md"
REGION_ONLY_PREFIX = "region-only:"


@dataclass(frozen=True)
class RegionMDData:
    """The value carried by an "md_region" node."""

    sequence_id: str
    n_residues: int  # residues of the whole structure
    residues: tuple[int, ...]  # 0-based indices of the region, sorted, unique
    rmsf_angstrom: tuple[float, ...]  # RMSF of those residues, same order
    production_ps: float
    backend: str
    executor: str  # how the region's MD was obtained (MASKED_EXECUTOR for now)


def normalize_residues(residues: Sequence[int]) -> tuple[int, ...]:
    """Sorted unique non-negative residue indices; raises on an empty or invalid set."""
    out = tuple(sorted({int(r) for r in residues}))
    if not out:
        raise ValueError("a region needs at least one residue")
    if out[0] < 0:
        raise ValueError("residue indices must be >= 0")
    return out


def region_label(residues: Sequence[int]) -> str:
    """Short human label, e.g. "8-15" for a contiguous run, "3,9,12" otherwise."""
    r = normalize_residues(residues)
    if r[-1] - r[0] + 1 == len(r):
        return f"{r[0]}-{r[-1]}" if len(r) > 1 else str(r[0])
    return ",".join(str(i) for i in r)


def region_md_feature(name: str, md: Feature, residues: Sequence[int]) -> Feature:
    """A md_region node that takes its residues' RMSF from the full md node (masked)."""
    region = normalize_residues(residues)

    def compute(params: dict[str, Any], upstream: list[Result]) -> Result:
        (full,) = upstream
        if not isinstance(full.value, MDData):
            raise TypeError("a masked md_region node needs an md node as its input")
        data: MDData = full.value
        res = tuple(params["residues"])
        if res[-1] >= data.n_residues:
            raise ValueError(
                f"region residue {res[-1]} is outside the structure ({data.n_residues} residues)"
            )
        value = RegionMDData(
            sequence_id=data.sequence_id,
            n_residues=data.n_residues,
            residues=res,
            rmsf_angstrom=tuple(float(data.rmsf_angstrom[i]) for i in res),
            production_ps=data.production_ps,
            backend=data.backend,
            executor=MASKED_EXECUTOR,
        )
        meta = dict(full.meta)
        meta.update({
            "executor": MASKED_EXECUTOR,
            "region": list(res),
            "note": "RMSF of the region's residues taken from a full-structure MD run; "
                    "no compute is saved by this executor",
        })
        return Result(value, full.uncertainty, full.fidelity, meta)

    return Feature(name, "md_region", compute, params={"residues": list(region)}, inputs=[md])


def region_only_md_feature(name: str, structure: Feature, residues: Sequence[int],
                           backend: Any, settings: Any) -> Feature:
    """A md_region node that simulates only the region plus a buffer (a RegionMDBackend).

    The RMSF is computed like the full md node's (md_analysis.analyze: superpose the
    C-alpha atoms of every simulated residue on their mean, per-residue spread), over
    the fragment's C-alphas, and the region's residues are kept. The buffer residues'
    RMSF is stored in meta (rmsf_kept) for diagnostics; it is damped by the restraints
    and not a prediction of anything.
    """
    region = normalize_residues(residues)
    settings.validate()

    def compute(params: dict[str, Any], upstream: list[Result]) -> Result:
        (parent,) = upstream
        if not isinstance(parent.value, StructureData):
            raise TypeError("a region-only md_region node needs a structure node as input")
        sd: StructureData = parent.value
        n = len(sd.plddt)
        res = tuple(params["residues"])
        if res[-1] >= n:
            raise ValueError(f"region residue {res[-1]} is outside the structure ({n} residues)")
        traj = backend.run_region(sd.pdb, res, settings)
        kept = list(traj.selection.kept)
        frames = np.asarray(traj.ca_angstrom, dtype=float)
        if frames.ndim != 3 or frames.shape[1] != len(kept):
            raise ValueError(f"backend {backend.name!r} returned frames of shape "
                             f"{frames.shape} for {len(kept)} kept residues")
        metrics = analyze(frames, settings.production_ps)
        where = {r: i for i, r in enumerate(kept)}
        rmsf = tuple(float(metrics.rmsf[where[i]]) for i in res)
        executor = REGION_ONLY_PREFIX + backend.name
        value = RegionMDData(
            sequence_id=sd.sequence_id, n_residues=n, residues=res, rmsf_angstrom=rmsf,
            production_ps=settings.production_ps, backend=backend.name, executor=executor,
        )
        convergence = {"split_half_rmsf_change": metrics.d_rmsf,
                       "split_half_rmsd_change": metrics.d_rmsd,
                       "md_uncertainty": metrics.uncertainty}
        return Result(
            value, max(parent.uncertainty, metrics.uncertainty), backend.name,
            meta={
                "executor": executor, "region": list(res),
                "backend": _backend_identity(backend), "settings": settings.to_params(),
                "run": dict(traj.meta),
                "selection": {"kept": kept, "buffer": list(traj.selection.buffer),
                              "caps": [list(c) for c in traj.selection.caps]},
                "rmsf_kept": [float(x) for x in metrics.rmsf],
                "convergence": convergence,
                SIGNALS_META_KEY: signals_to_meta(
                    [md_convergence_signal(convergence, settings.production_ps, backend.name)]),
            },
        )

    return Feature(name, "md_region", compute,
                   params={"residues": list(region), "settings": settings.to_params(),
                           "backend": _backend_identity(backend)},
                   inputs=[structure])

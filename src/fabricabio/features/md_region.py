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
it saves no compute. A real saving needs a backend that simulates only a region (for
example restrained or fragment MD around it), which is not written; a Candidate can
take such a backend through its region_md factory.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ..engine import Feature, Result
from .md import MDData

MASKED_EXECUTOR = "masked-full-md"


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

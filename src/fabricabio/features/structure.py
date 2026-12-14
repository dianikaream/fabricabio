"""Structure feature: a sequence node in, a predicted 3D structure out.

The node asks a StructureBackend for a structure and converts the backend's
per-residue confidence (pLDDT, 0-100) into the graph's uncertainty scale
(0 = exact, 1 = no information).

Because the sequence is an input, editing or mutating the sequence
automatically invalidates the structure and everything downstream of it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..backends.base import StructureBackend
from ..engine import Feature, Result
from ..fidelity.signals import SIGNALS_META_KEY, plddt_signal, signals_to_meta
from .sequence import SequenceData


@dataclass(frozen=True)
class StructureData:
    """The value carried by a "structure" node."""

    sequence_id: str
    pdb: str  # structure in PDB format
    plddt: tuple[float, ...]  # per-residue confidence, 0-100
    backend: str

    @property
    def mean_plddt(self) -> float:
        return sum(self.plddt) / len(self.plddt)

    def residue_uncertainty(self) -> tuple[float, ...]:
        """Per-residue uncertainty in [0, 1], for colouring a structure."""
        return tuple(1.0 - p / 100.0 for p in self.plddt)


def _backend_identity(backend: StructureBackend) -> dict[str, Any]:
    return {"name": backend.name, "version": backend.version, "config": backend.config()}


def structure_feature(name: str, sequence: Feature, backend: StructureBackend) -> Feature:
    """A node predicting the structure of `sequence` with `backend`.

    The backend's name, version and config are part of the node's parameters,
    so they are part of its cache key: swapping or reconfiguring a backend never
    serves another backend's cached result.
    """

    def compute(params: dict[str, Any], upstream: list[Result]) -> Result:
        parent = upstream[0]
        data = parent.value
        if not isinstance(data, SequenceData):
            raise TypeError("structure input must be a sequence or mutation node")

        prediction = backend.predict(data.sequence, data.molecule)

        if len(prediction.plddt) != len(data.sequence):
            raise ValueError(
                f"backend {backend.name!r} returned {len(prediction.plddt)} confidence values "
                f"for a sequence of length {len(data.sequence)}"
            )
        if not all(0.0 <= p <= 100.0 for p in prediction.plddt):
            raise ValueError(f"backend {backend.name!r} returned confidence outside 0-100")

        structure = StructureData(
            sequence_id=data.id,
            pdb=prediction.pdb,
            plddt=tuple(prediction.plddt),
            backend=backend.name,
        )
        # Never report more certainty than the input sequence had.
        uncertainty = max(parent.uncertainty, 1.0 - structure.mean_plddt / 100.0)
        return Result(
            value=structure,
            uncertainty=uncertainty,
            fidelity=backend.name,
            meta={
                "mean_plddt": structure.mean_plddt,
                "backend": _backend_identity(backend),
                "prediction": dict(prediction.meta),
                SIGNALS_META_KEY: signals_to_meta([plddt_signal(structure.plddt, backend.name)]),
            },
        )

    return Feature(
        name,
        "structure",
        compute,
        params={"backend": _backend_identity(backend)},
        inputs=[sequence],
    )

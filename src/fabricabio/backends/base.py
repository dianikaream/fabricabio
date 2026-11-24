"""The interface every structure-prediction backend implements.

A backend turns a sequence into a structure plus per-residue confidence. The
feature graph only ever talks to this interface, so a fake backend (tests), a
local model, and a remote GPU service are interchangeable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class Prediction:
    """What a backend returns.

    pdb: structure in PDB format.
    plddt: per-residue confidence, 0 (no confidence) to 100 (high), one value
        per residue, in sequence order. Same scale AlphaFold and Boltz use.
    """

    pdb: str
    plddt: tuple[float, ...]


class StructureBackend(Protocol):
    name: str  # short identifier, becomes the Result's fidelity label
    version: str  # bump when the backend's behaviour changes

    def config(self) -> dict[str, Any]:
        """JSON-serializable settings that affect output (seed, model, ...).

        Included in the cache key, so changing them never serves stale results.
        """
        ...

    def predict(self, sequence: str, molecule: str) -> Prediction: ...

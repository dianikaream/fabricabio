"""A structure backend that reads predictions made elsewhere (the Colab notebook).

The notebook saves each prediction in a folder named by a hash of the sequence:

    <root>/<key>/model.pdb      structure
    <root>/<key>/plddt.json     per-residue confidence, 0-100
    <root>/<key>/sequence.txt   the sequence it was run on (sanity check)
    <root>/<key>/meta.json      model, seed, software version (optional)

This backend never runs a model. If a sequence has no folder yet it raises
PredictionNotAvailable, telling you exactly what to run in the notebook. A
future automated GPU backend can replace this one without touching the graph.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .base import Prediction


def sequence_key(sequence: str) -> str:
    """Folder name for a sequence. Must match the notebook's hashing exactly."""
    cleaned = "".join(sequence.split()).upper()
    return hashlib.sha256(cleaned.encode()).hexdigest()[:16]


class PredictionNotAvailable(LookupError):
    """No stored prediction exists yet for this sequence."""

    def __init__(self, sequence: str, key: str, root: Path) -> None:
        self.sequence = sequence
        self.key = key
        super().__init__(
            f"No stored prediction for this sequence yet (key {key}). In the Colab notebook run:\n"
            f'    predict("{sequence}")\n'
            f"then copy the folder {key} from Drive into {root}"
        )


class FolderStructureBackend:
    name = "boltz"
    version = "1"

    def __init__(self, root: str | Path, label: str = "boltz-colab") -> None:
        """root: folder holding the <key>/ subfolders.

        label: part of the cache key. Change it whenever you regenerate the
        stored predictions with different settings (model, seed, version), so
        results cached from the old ones are not reused.
        """
        self.root = Path(root)
        self.label = label

    def config(self) -> dict[str, Any]:
        return {"label": self.label}

    def predict(self, sequence: str, molecule: str) -> Prediction:
        if molecule != "protein":
            raise ValueError(f"{self.name} backend only supports proteins, got {molecule!r}")

        key = sequence_key(sequence)
        folder = self.root / key
        pdb_path, plddt_path = folder / "model.pdb", folder / "plddt.json"
        if not pdb_path.exists() or not plddt_path.exists():
            raise PredictionNotAvailable(sequence, key, self.root)

        recorded = folder / "sequence.txt"
        if recorded.exists() and recorded.read_text().strip().upper() != sequence.upper():
            raise ValueError(f"{folder} was made for a different sequence than the one requested")

        plddt = tuple(float(p) for p in json.loads(plddt_path.read_text()))
        meta_path = folder / "meta.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        return Prediction(pdb=pdb_path.read_text(), plddt=plddt, meta=meta)

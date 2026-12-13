"""JSON payloads for the UI: node summaries, node views and the instant preview.

Nothing here computes: views read results that already exist (memory or disk
cache) and the preview only reads a stored prediction file or draws the
placeholder helix, with mutation markers. No MD, no rebuild, no rescoring.
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np

from ..backends.fake import FakeStructureBackend
from ..backends.folder import sequence_key
from ..engine import Result
from ..features.md import MDData
from ..features.sequence import SequenceData, parse_mutation
from ..features.stability import StabilityData
from ..features.structure import StructureData


def jsonable(value: Any) -> Any:
    """Make meta dicts JSON-safe (numpy scalars/arrays, tuples, NaN -> None)."""
    return json.loads(json.dumps(value, default=_default, allow_nan=True).replace("NaN", "null"))


def _default(o: Any) -> Any:
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    return str(o)


def _f(x: float | None, digits: int = 2) -> float | None:
    if x is None or not math.isfinite(float(x)):
        return None
    return round(float(x), digits)


def summarize(kind: str, result: Result) -> dict[str, Any]:
    """One-line value + uncertainty for the feature tree."""
    v = result.value
    out: dict[str, Any] = {"uncertainty": _f(result.uncertainty, 3), "fidelity": result.fidelity}
    if isinstance(v, SequenceData):
        out["summary"] = f"{len(v.sequence)} residues"
    elif isinstance(v, StructureData):
        out["summary"] = f"mean pLDDT {v.mean_plddt:.1f}"
    elif isinstance(v, MDData):
        out["summary"] = (
            f"RMSF {v.mean_rmsf:.2f} A, RMSD {v.mean_rmsd:.2f} A over {v.production_ps:g} ps"
        )
    elif isinstance(v, StabilityData):
        unit = "kcal/mol" if v.calibrated else "raw units"
        out["summary"] = f"ddG {v.ddg_kcal:+.2f} +/- {v.sigma_kcal:.2f} {unit}"
    else:
        out["summary"] = type(v).__name__
    return out


def _mutated_positions(session, variant: str | None) -> list[int]:
    if variant is None:
        return []
    return [parse_mutation(m)[1] for m in session.doc.variant(variant).mutations]


def node_view(session, name: str) -> dict[str, Any]:
    """Everything the viewer needs for one node, from results that already exist."""
    info = session.node(name)
    status = session.node_status(name)
    out: dict[str, Any] = {
        "name": name, "kind": info.kind, "label": info.label, "status": status,
        "variant": info.variant, "mutated": _mutated_positions(session, info.variant),
    }
    result = session.result(name) if status in ("computed", "cached") else None
    if result is None:
        if status in ("error", "blocked"):
            out["error"] = session._errors[name][1]
        return out
    v = result.value
    out.update(summarize(info.kind, result))
    out["meta"] = jsonable(result.meta)
    if isinstance(v, SequenceData):
        out["sequence"] = v.sequence
    elif isinstance(v, StructureData):
        out["pdb"] = v.pdb
        out["per_residue"] = {"plddt": list(v.plddt)}
    elif isinstance(v, MDData):
        structure = session.result(info.inputs[0])
        out["frames"] = list(v.snapshots or ())
        if structure is not None:
            out["pdb"] = structure.value.pdb
            out["per_residue"] = {"plddt": list(structure.value.plddt)}
        else:
            out["per_residue"] = {}
        out["per_residue"]["rmsf"] = list(v.rmsf_angstrom)
        if v.s2_nh is not None:
            out["per_residue"]["s2"] = [None if s is None else float(s) for s in v.s2_nh]
        out["series"] = {"time_ps": list(v.time_ps), "rmsd": list(v.rmsd_angstrom)}
    elif isinstance(v, StabilityData):
        mut_structure = session.result(f"{info.variant}/structure")
        if mut_structure is not None:
            out["pdb"] = mut_structure.value.pdb
            out["per_residue"] = {"plddt": list(mut_structure.value.plddt)}
        out["stability"] = {
            "ddg": _f(v.ddg_kcal), "sigma": _f(v.sigma_kcal),
            "interval_95": [_f(x) for x in v.interval_95], "calibrated": v.calibrated,
            "sampling_sigma": _f(v.sampling_sigma_kcal), "model_sigma": _f(v.model_sigma_kcal),
            "estimator": v.estimator,
            "warning": result.meta.get("warning"),
        }
    return out


def preview(session) -> dict[str, Any]:
    """Instant, physics-free view of the design: a template structure + mutation markers.

    Uses, in order: the target structure if it is already computed or cached;
    the stored prediction file for the target sequence (folder backend, a file
    read); otherwise a placeholder helix (fake backend geometry), labelled as such.
    """
    doc = session.doc
    t = doc.target
    out: dict[str, Any] = {
        "sequence": t.sequence, "molecule": t.molecule, "target": t.name,
        "variants": {v.name: [parse_mutation(m)[1] for m in v.mutations] for v in doc.variants},
        "mutations": {v.name: list(v.mutations) for v in doc.variants},
    }
    if t.molecule != "protein":
        out["source"] = "none"
        return out
    name = f"{t.name}/structure"
    status = session.node_status(name)
    result = session.result(name) if status in ("computed", "cached") else None
    if result is not None:
        out.update(source="computed", pdb=result.value.pdb, plddt=list(result.value.plddt))
        return out
    if doc.structure.backend == "folder":
        root = session.registry._path(doc.structure.root)
        folder = root / sequence_key(t.sequence)
        pdb, plddt = folder / "model.pdb", folder / "plddt.json"
        if pdb.is_file() and plddt.is_file():
            out.update(
                source="stored-prediction", pdb=pdb.read_text(),
                plddt=[float(p) for p in json.loads(plddt.read_text())],
                note="stored Boltz prediction (not yet run through the graph)",
            )
            return out
        out["note"] = (
            f"no stored prediction for this sequence (key {sequence_key(t.sequence)}); "
            "showing a placeholder helix"
        )
    placeholder = FakeStructureBackend().predict(t.sequence, "protein")
    out.update(source="placeholder", pdb=placeholder.pdb, plddt=None)
    out.setdefault("note", "placeholder helix geometry, not a prediction")
    return out

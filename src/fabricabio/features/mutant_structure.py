"""Mutant structure node: wild-type structure + mutated sequence -> mutant structure.

Folding every mutant with Boltz needs a GPU round trip per variant. For point
mutants this node instead takes the wild-type structure (from any structure
backend, e.g. the Boltz folder backend) as a template and rebuilds only the
mutated side chains with a MutantBuilder (default: PDBFixer + local
minimization, see backends/mutate.py).

Both the template and the mutated sequence are inputs, so editing either
invalidates the mutant structure and everything downstream (MD, stability).

Confidence: the template's per-residue pLDDT is carried over, and each mutated
residue gets min(template, MUTATED_PLDDT_CAP) because its side chain was placed
by a template rebuild, not predicted. That is a documented heuristic, not a
calibrated score.
"""

from __future__ import annotations

from typing import Any, Protocol

from ..engine import Feature, Result
from ..fidelity.signals import SIGNALS_META_KEY, plddt_signal, signals_to_meta
from .sequence import SequenceData, parse_mutation
from .structure import StructureData

MUTATED_PLDDT_CAP = 70.0


class MutantBuilder(Protocol):
    name: str
    version: str

    def config(self) -> dict[str, Any]: ...

    def build(self, template_pdb: str, mutations: list[str]) -> str: ...


def _identity(builder: MutantBuilder) -> dict[str, Any]:
    return {"name": builder.name, "version": builder.version, "config": builder.config()}


def mutant_structure_feature(
    name: str, mutant: Feature, template: Feature, builder: MutantBuilder | None = None
) -> Feature:
    """mutant: a "mutation" node. template: the wild-type "structure" node."""
    if builder is None:
        from ..backends.mutate import PDBFixerMutantBuilder

        builder = PDBFixerMutantBuilder()

    def compute(params: dict[str, Any], upstream: list[Result]) -> Result:
        mutant_result, template_result = upstream
        data, structure = mutant_result.value, template_result.value
        if not isinstance(data, SequenceData):
            raise TypeError("mutant input must be a mutation node")
        if not isinstance(structure, StructureData):
            raise TypeError("template input must be a structure node")
        mutations = list(mutant_result.meta.get("mutations", []))
        if not mutations:
            raise ValueError("mutant input carries no mutations (use a mutation node)")
        if len(structure.plddt) != len(data.sequence):
            raise ValueError("template structure and mutant sequence differ in length")

        pdb = builder.build(structure.pdb, mutations)
        mutated = {parse_mutation(m)[1] - 1 for m in mutations}
        plddt = tuple(
            min(p, MUTATED_PLDDT_CAP) if i in mutated else p for i, p in enumerate(structure.plddt)
        )
        value = StructureData(
            sequence_id=data.id, pdb=pdb, plddt=plddt, backend=f"{structure.backend}+{builder.name}"
        )
        uncertainty = max(
            mutant_result.uncertainty, template_result.uncertainty, 1.0 - value.mean_plddt / 100.0
        )
        return Result(
            value=value,
            uncertainty=uncertainty,
            fidelity=builder.name,
            meta={
                "mutations": mutations,
                "template_backend": structure.backend,
                "builder": _identity(builder),
                "mean_plddt": value.mean_plddt,
                "note": "side chains rebuilt on the template backbone; backbone not re-predicted",
                # pLDDT at the mutated sites is a cap, not a prediction; the signal records that.
                SIGNALS_META_KEY: signals_to_meta(
                    [plddt_signal(plddt, value.backend, sorted(mutated))]
                ),
            },
        )

    return Feature(
        name, "mutant_structure", compute, params={"builder": _identity(builder)},
        inputs=[mutant, template],
    )

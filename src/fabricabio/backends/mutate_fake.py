"""A stand-in mutant builder for demos and tests. Runs no physics.

It copies the template PDB, renames each mutated residue and drops its side
chain beyond C-beta (all of it for glycine). Cheap enough for an instant demo;
never mistake its output for a modelled mutant structure.
"""

from __future__ import annotations

from typing import Any

from ..features.sequence import parse_mutation
from .fake import _THREE_LETTER

_BACKBONE = {"N", "CA", "C", "O", "OXT", "H", "H1", "H2", "H3", "HA"}


class FakeMutantBuilder:
    name = "fake-mutant"
    version = "1"

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def config(self) -> dict[str, Any]:
        return {}

    def build(self, template_pdb: str, mutations: list[str]) -> str:
        self.calls.append(list(mutations))
        new_residue = {}
        for text in mutations:
            _, position, new = parse_mutation(text)
            new_residue[position] = new
        out = []
        for line in template_pdb.splitlines():
            if line.startswith(("ATOM", "HETATM")) and len(line) >= 26:
                position = int(line[22:26])
                if position in new_residue:
                    new = new_residue[position]
                    keep = _BACKBONE if new == "G" else _BACKBONE | {"CB"}
                    if line[12:16].strip() not in keep:
                        continue
                    line = f"{line[:17]}{_THREE_LETTER.get(new, 'UNK'):>3s}{line[20:]}"
            out.append(line)
        return "\n".join(out) + "\n"

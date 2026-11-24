"""Sequence features: the starting point of most designs.

Two node kinds:

* "sequence": holds a DNA, RNA or protein sequence (typed in or loaded from a
  file). Exact, so uncertainty is 0.
* "mutation": takes a sequence node as input and applies point substitutions
  such as "A123G" (wild-type residue, 1-based position, new residue).

Mutations are checked against the actual parent sequence when the node is
evaluated, so editing the parent re-validates every downstream mutation.

Biopython is only needed for loading files and is imported lazily, so the rest
of the module works without it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from ..engine import Feature, Result

ALPHABETS: dict[str, frozenset[str]] = {
    "protein": frozenset("ACDEFGHIKLMNPQRSTVWYX*"),
    "dna": frozenset("ACGTN"),
    "rna": frozenset("ACGUN"),
}

_MUTATION = re.compile(r"^([A-Z*])(\d+)([A-Z*])$")


@dataclass(frozen=True)
class SequenceData:
    """The value carried by "sequence" and "mutation" nodes."""

    id: str
    molecule: str  # "protein", "dna" or "rna"
    sequence: str

    def __len__(self) -> int:
        return len(self.sequence)


# -- validation --------------------------------------------------------------


def normalize_sequence(sequence: str, molecule: str) -> str:
    """Uppercase, drop whitespace, and check every character is valid."""
    if molecule not in ALPHABETS:
        raise ValueError(f"molecule must be one of {sorted(ALPHABETS)}, got {molecule!r}")
    cleaned = "".join(sequence.split()).upper()
    if not cleaned:
        raise ValueError("sequence is empty")
    invalid = sorted(set(cleaned) - ALPHABETS[molecule])
    if invalid:
        raise ValueError(f"invalid {molecule} characters: {''.join(invalid)}")
    return cleaned


def parse_mutation(text: str) -> tuple[str, int, str]:
    """Parse "A123G" into ("A", 123, "G"). Positions are 1-based."""
    match = _MUTATION.match(text.strip().upper())
    if match is None:
        raise ValueError(
            f"bad mutation {text!r}: expected wild-type residue, position, new residue (e.g. A123G)"
        )
    wild, position, new = match.group(1), int(match.group(2)), match.group(3)
    if position < 1:
        raise ValueError(f"bad mutation {text!r}: positions start at 1")
    if wild == new:
        raise ValueError(f"bad mutation {text!r}: does not change the residue")
    return wild, position, new


def apply_mutations(data: SequenceData, mutations: list[str]) -> SequenceData:
    """Apply point substitutions to a sequence, checking each against it."""
    alphabet = ALPHABETS[data.molecule]
    residues = list(data.sequence)
    seen: set[int] = set()
    for text in mutations:
        wild, position, new = parse_mutation(text)
        if position > len(residues):
            raise ValueError(f"{text}: position {position} is beyond the sequence length {len(residues)}")
        if position in seen:
            raise ValueError(f"{text}: position {position} is mutated more than once")
        if residues[position - 1] != wild:
            raise ValueError(
                f"{text}: sequence has {residues[position - 1]} at position {position}, not {wild}"
            )
        if new not in alphabet:
            raise ValueError(f"{text}: {new} is not a valid {data.molecule} character")
        seen.add(position)
        residues[position - 1] = new
    return replace(data, sequence="".join(residues))


# -- feature constructors ------------------------------------------------------


def _compute_sequence(params: dict[str, Any], upstream: list[Result]) -> Result:
    data = SequenceData(id=params["id"], molecule=params["molecule"], sequence=params["sequence"])
    return Result(value=data, uncertainty=0.0, fidelity="exact")


def sequence_feature(
    name: str, sequence: str, molecule: str, seq_id: str | None = None
) -> Feature:
    """A node holding a sequence. Validated immediately, not at evaluation."""
    params = {
        "id": seq_id or name,
        "molecule": molecule,
        "sequence": normalize_sequence(sequence, molecule),
    }
    return Feature(name, "sequence", _compute_sequence, params=params)


def _compute_mutation(params: dict[str, Any], upstream: list[Result]) -> Result:
    parent = upstream[0]
    if not isinstance(parent.value, SequenceData):
        raise TypeError("mutation input must be a sequence node")
    mutated = apply_mutations(parent.value, params["mutations"])
    mutated = replace(mutated, id=f"{parent.value.id}|{'+'.join(params['mutations'])}")
    return Result(
        value=mutated,
        uncertainty=parent.uncertainty,
        fidelity=parent.fidelity,
        meta={"mutations": list(params["mutations"]), "parent_id": parent.value.id},
    )


def mutation_feature(name: str, parent: Feature, mutations: list[str]) -> Feature:
    """Point mutations applied to a parent sequence node.

    Syntax is checked now; the wild-type residues are checked against the
    parent's actual sequence when the node is evaluated. Mutations are stored
    in canonical form, sorted by position, so listing order does not change the
    node's cache key.
    """
    parsed = sorted((parse_mutation(m) for m in mutations), key=lambda t: t[1])
    if not parsed:
        raise ValueError("at least one mutation is required")
    canonical = [f"{wild}{position}{new}" for wild, position, new in parsed]
    return Feature(
        name, "mutation", _compute_mutation, params={"mutations": canonical}, inputs=[parent]
    )


# -- file IO ---------------------------------------------------------------------


def _guess_molecule(sequence: str) -> str:
    """Guess from the alphabet. A short protein made only of A, C, G, T looks
    like DNA, so pass molecule= explicitly when that matters."""
    letters = set(sequence.upper())
    if letters <= ALPHABETS["dna"]:
        return "dna"
    if letters <= ALPHABETS["rna"]:
        return "rna"
    return "protein"


def _molecule_from_genbank(molecule_type: str, sequence: str) -> str:
    kind = molecule_type.lower()
    if "protein" in kind:
        return "protein"
    if "rna" in kind:
        return "rna"
    if "dna" in kind:
        return "dna"
    return _guess_molecule(sequence)


def load_fasta(path: str | Path, molecule: str | None = None) -> list[Feature]:
    """One sequence node per FASTA record. Needs Biopython."""
    from Bio import SeqIO

    features = []
    for record in SeqIO.parse(str(path), "fasta"):
        text = str(record.seq)
        features.append(
            sequence_feature(record.id, text, molecule or _guess_molecule(text), seq_id=record.id)
        )
    if not features:
        raise ValueError(f"no FASTA records found in {path}")
    return features


def load_genbank(path: str | Path, molecule: str | None = None) -> list[Feature]:
    """One sequence node per GenBank record. Needs Biopython.

    Only the sequence is kept for now; GenBank feature annotations (genes,
    promoters, ...) are not imported yet.
    """
    from Bio import SeqIO

    features = []
    for record in SeqIO.parse(str(path), "genbank"):
        text = str(record.seq)
        kind = molecule or _molecule_from_genbank(record.annotations.get("molecule_type", ""), text)
        features.append(sequence_feature(record.id, text, kind, seq_id=record.id))
    if not features:
        raise ValueError(f"no GenBank records found in {path}")
    return features


def write_fasta(data: SequenceData | Result, path: str | Path, width: int = 60) -> None:
    """Write one sequence (or a node's Result) as a FASTA file."""
    if isinstance(data, Result):
        data = data.value
    if not isinstance(data, SequenceData):
        raise TypeError("write_fasta needs a SequenceData or a Result holding one")
    lines = [f">{data.id}"]
    lines += [data.sequence[i : i + width] for i in range(0, len(data.sequence), width)]
    Path(path).write_text("\n".join(lines) + "\n")

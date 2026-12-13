"""Build point-mutant structures from a template structure (local, no GPU).

This is the "local backend" for mutants: rather than re-predicting every mutant
with Boltz, the wild-type structure is kept and only the mutated side chains are
rebuilt (PDBFixer.applyMutations + addMissingAtoms), then relaxed by a short
implicit-solvent minimization in which every atom except the mutated residues'
side chains is held fixed.

Honest limits: assumes the backbone does not change on mutation (reasonable for
most surface and conservative core substitutions, poor for proline or glycine
changes and for mutations that unfold the protein). MD downstream lets the
structure adapt. Needs openmm + pdbfixer (imported lazily).
"""

from __future__ import annotations

import io
from typing import Any

from ..features.sequence import parse_mutation

BACKBONE = frozenset({"N", "CA", "C", "O", "OXT", "H", "H1", "H2", "H3", "HA"})

THREE = {
    "A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE",
    "G": "GLY", "H": "HIS", "I": "ILE", "K": "LYS", "L": "LEU",
    "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN", "R": "ARG",
    "S": "SER", "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR",
}  # fmt: skip
ONE = {v: k for k, v in THREE.items()}

IMPLICIT_FF = ("amber14-all.xml", "implicit/gbn2.xml")


def pdb_sequence(pdb: str) -> tuple[str, list[int], str]:
    """(one-letter sequence, residue numbers, chain id) of the first chain."""
    seq, numbers, chain, last = [], [], None, None
    for line in pdb.splitlines():
        if not line.startswith("ATOM"):
            continue
        if chain is None:
            chain = line[21]
        if line[21] != chain:
            continue
        key = line[22:27]
        if key != last:
            last = key
            seq.append(ONE.get(line[17:20].strip(), "X"))
            numbers.append(int(line[22:26]))
    if chain is None:
        raise ValueError("no ATOM records in PDB text")
    return "".join(seq), numbers, chain


def mutate_and_relax(
    pdb: str,
    mutations: list[str],
    forcefield: tuple[str, ...] = IMPLICIT_FF,
    max_iterations: int = 500,
    relax: bool = True,
    threads: int | None = None,
) -> tuple[str, float | None]:
    """Apply point mutations (1-based sequence positions) to a structure.

    Returns (PDB text with hydrogens, relaxed potential energy in kcal/mol, or
    None when relax=False). An empty mutation list just relaxes the given
    residues' side chains -- not useful on its own; see relax_side_chains.
    """
    from pdbfixer import PDBFixer

    sequence, numbers, chain = pdb_sequence(pdb)
    specs, positions = [], []
    for text in mutations:
        wild, position, new = parse_mutation(text)
        if position > len(sequence) or sequence[position - 1] != wild:
            raise ValueError(f"{text}: structure has {sequence[position - 1:position] or '-'} there")
        specs.append(f"{THREE[wild]}-{numbers[position - 1]}-{THREE[new]}")
        positions.append(position)

    fixer = PDBFixer(pdbfile=io.StringIO(pdb))
    if specs:
        fixer.applyMutations(specs, chain)
    fixer.findMissingResidues()
    fixer.missingResidues = {}  # never invent loops here
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(7.0)
    return relax_side_chains(
        fixer.topology, fixer.positions, positions, forcefield, max_iterations, relax, threads
    )


def relax_side_chains(
    topology,
    positions,
    residue_positions: list[int],
    forcefield: tuple[str, ...] = IMPLICIT_FF,
    max_iterations: int = 500,
    relax: bool = True,
    threads: int | None = None,
) -> tuple[str, float | None]:
    """Minimize only the side chains of the given residues (1-based order in the
    chain); every other atom is frozen. Returns (PDB, energy kcal/mol)."""
    import openmm as mm
    from openmm import app, unit

    ff = app.ForceField(*forcefield)
    system = ff.createSystem(topology, nonbondedMethod=app.NoCutoff, constraints=None)
    mobile_residues = {p - 1 for p in residue_positions}
    for atom in topology.atoms():
        if atom.residue.index not in mobile_residues or atom.name in BACKBONE:
            system.setParticleMass(atom.index, 0.0)  # frozen in the minimizer
    integrator = mm.VerletIntegrator(0.001)
    platform = mm.Platform.getPlatformByName("CPU")
    properties = {"Threads": str(threads)} if threads else {}
    context = mm.Context(system, integrator, platform, properties)
    context.setPositions(positions)
    energy = None
    if relax:
        mm.LocalEnergyMinimizer.minimize(context, 1.0, max_iterations)
        state = context.getState(getEnergy=True, getPositions=True)
        energy = state.getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole)
        positions = state.getPositions()
    buffer = io.StringIO()
    app.PDBFile.writeFile(topology, positions, buffer, keepIds=True)
    return buffer.getvalue(), energy


class PDBFixerMutantBuilder:
    """Template-based mutant builder used by mutant_structure_feature."""

    name = "template-pdbfixer"
    version = "1"

    def __init__(self, max_iterations: int = 500, threads: int | None = None) -> None:
        self.max_iterations = max_iterations
        self.threads = threads

    def config(self) -> dict[str, Any]:
        return {"max_iterations": self.max_iterations, "forcefield": list(IMPLICIT_FF)}

    def build(self, template_pdb: str, mutations: list[str]) -> str:
        pdb, _ = mutate_and_relax(
            template_pdb, mutations, max_iterations=self.max_iterations, threads=self.threads
        )
        return pdb

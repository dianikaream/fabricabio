"""Physics-based ddG from MD snapshots: linear response over a thermodynamic cycle.

    ddG_fold = dG_mutate(folded) - dG_mutate(unfolded)

dG_mutate in each state is estimated with the linear response approximation
(LRA, Warshel), using BOTH endpoint ensembles:

    dG_mutate ~ 1/2 ( <E_mut - E_wt>_wt-frames  +  <E_mut - E_wt>_mut-frames )

For a wild-type MD snapshot, the mutant is built on that frame (side chain
rebuilt, then only mutated side chains minimized, everything else frozen) and
compared with the same snapshot after the same restricted minimization; for a
mutant MD snapshot the wild type is built back. Energies: amber14 + GBn2
implicit solvent.

Unfolded state: a local fragment (residues p-w .. p+w, default w=3) excised
from the same snapshots, scored the same way. This cancels the mutated
residue's intrinsic (bonded, self-solvation) energy differences, leaving the
contribution of tertiary contacts and burial. The fragment ends are charged
termini (no ACE/NME caps yet) -- a known approximation.

What this is NOT: a free-energy calculation (no alchemical sampling, no
conformational entropy, no explicit water). Raw values are on an arbitrary
scale and are expected to need an empirical linear calibration; the validation
script fits and reports one with cross-validation.
"""

from __future__ import annotations

import io
from typing import Any

import numpy as np

from ..features.sequence import parse_mutation
from .mutate import IMPLICIT_FF, mutate_and_relax, pdb_sequence
from .stability_base import StabilityEstimate

GROUPS = ("fold_fwd", "fold_rev", "frag_fwd", "frag_rev")


def _reverse(mutations: list[str]) -> list[str]:
    out = []
    for m in mutations:
        wild, position, new = parse_mutation(m)
        out.append(f"{new}{position}{wild}")
    return out


def excise_fragment(pdb: str, positions: list[int], halfwidth: int) -> tuple[str, list[str], int]:
    """Residues within halfwidth of any mutated position (contiguous window).

    Returns (PDB text without hydrogens, renumbered mutations helper offset,
    first kept sequence position). Hydrogens are dropped so terminal
    hydrogens are rebuilt for the new chain ends.
    """
    _, numbers, chain = pdb_sequence(pdb)
    lo = max(1, min(positions) - halfwidth)
    hi = min(len(numbers), max(positions) + halfwidth)
    keep = {numbers[i - 1] for i in range(lo, hi + 1)}
    lines = []
    for line in pdb.splitlines():
        if line.startswith("ATOM") and line[21] == chain and int(line[22:26]) in keep:
            element = line[76:78].strip() or line[12:16].strip()[0]
            if element == "H" or line[12:16].strip() == "OXT":
                continue
            lines.append(line)
    lines += ["TER", "END"]
    return "\n".join(lines) + "\n", [], lo


class LRAStabilityEstimator:
    name = "lra-gbn2"
    version = "1"

    def __init__(
        self,
        max_frames: int = 10,
        fragment_halfwidth: int = 3,
        max_iterations: int = 300,
        threads: int | None = None,
    ) -> None:
        self.max_frames = max_frames
        self.fragment_halfwidth = fragment_halfwidth
        self.max_iterations = max_iterations
        self.threads = threads  # does not affect results

    def config(self) -> dict[str, Any]:
        return {
            "max_frames": self.max_frames,
            "fragment_halfwidth": self.fragment_halfwidth,
            "max_iterations": self.max_iterations,
            "forcefield": list(IMPLICIT_FF),
        }

    # -- energy differences -------------------------------------------------

    def _delta(self, pdb: str, mutations: list[str]) -> float:
        """E(after applying mutations) - E(as is), both side-chain relaxed, kcal/mol."""
        positions = [parse_mutation(m)[1] for m in mutations]
        kwargs = {"max_iterations": self.max_iterations, "threads": self.threads}
        # "as is": rebuild via a null pass that relaxes the same side chains.
        _, e_same = _relax_only(pdb, positions, **kwargs)
        _, e_other = mutate_and_relax(pdb, mutations, **kwargs)
        return float(e_other - e_same)

    def _fragment_delta(self, pdb: str, mutations: list[str]) -> float:
        positions = [parse_mutation(m)[1] for m in mutations]
        fragment, _, first = excise_fragment(pdb, positions, self.fragment_halfwidth)
        shifted = []
        for m in mutations:
            wild, position, new = parse_mutation(m)
            shifted.append(f"{wild}{position - first + 1}{new}")
        return self._delta(fragment, shifted)

    def estimate(
        self, wt_snapshots: tuple[str, ...], mut_snapshots: tuple[str, ...], mutations: list[str]
    ) -> StabilityEstimate:
        if not wt_snapshots or not mut_snapshots:
            raise ValueError("need at least one wild-type and one mutant snapshot")
        wt = _thin(wt_snapshots, self.max_frames)
        mut = _thin(mut_snapshots, self.max_frames)
        back = _reverse(mutations)
        samples = {
            # E_mut - E_wt on wild-type frames
            "fold_fwd": tuple(self._delta(f, mutations) for f in wt),
            # E_mut - E_wt on mutant frames (sign flipped from the build direction)
            "fold_rev": tuple(-self._delta(f, back) for f in mut),
            "frag_fwd": tuple(self._fragment_delta(f, mutations) for f in wt),
            "frag_rev": tuple(-self._fragment_delta(f, back) for f in mut),
        }
        means = {k: float(np.mean(v)) for k, v in samples.items()}
        return StabilityEstimate(
            raw_ddg_kcal=self.combine(samples),
            samples=samples,
            meta={
                "group_means_kcal": means,
                # Large values mean the two endpoint ensembles overlap poorly.
                "folded_fwd_rev_gap_kcal": means["fold_fwd"] - means["fold_rev"],
                "n_wt_frames": len(wt),
                "n_mut_frames": len(mut),
                "method": "LRA endpoint average, folded minus local fragment, amber14/GBn2",
            },
        )

    @staticmethod
    def combine(samples: dict[str, Any]) -> float:
        m = {k: float(np.mean(samples[k])) for k in GROUPS}
        return 0.5 * (m["fold_fwd"] + m["fold_rev"]) - 0.5 * (m["frag_fwd"] + m["frag_rev"])


def _thin(frames: tuple[str, ...], n: int) -> list[str]:
    if len(frames) <= n:
        return list(frames)
    picks = np.linspace(0, len(frames) - 1, n).round().astype(int)
    return [frames[i] for i in picks]


def _relax_only(pdb: str, positions: list[int], max_iterations: int, threads: int | None):
    from pdbfixer import PDBFixer

    from .mutate import relax_side_chains

    fixer = PDBFixer(pdbfile=io.StringIO(pdb))
    fixer.findMissingResidues()
    fixer.missingResidues = {}
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(7.0)
    return relax_side_chains(
        fixer.topology, fixer.positions, positions, max_iterations=max_iterations, threads=threads
    )

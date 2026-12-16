"""Ranking diagnostics for the adaptive loop (Milestone 2), on cached MD.

Why this exists: the calibration (validation/m2_calibration.md) found that the
predictive_spread score the adaptive loop ranks structures by correlated
NEGATIVELY with the measured per-structure error (Spearman -0.923, 12 GB1
structures, leave one structure out). This module holds the small, testable
pieces used by validation/m2_ranking.py to find out why, to score candidate
ranking signals against held-out errors, and to compare surrogate variants with
the mean-profile baseline on the same split.

Nothing here changes the surrogate, the signals or the adaptive loop.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .calibration import spearman


def rmse(a: Sequence[float], b: Sequence[float]) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def mutation_site(variant: str) -> int | None:
    """0-based mutated position from a name like "T25A"; None for "WT"."""
    if variant == "WT":
        return None
    digits = variant[1:-1]
    if not digits.isdigit():
        raise ValueError(f"cannot read a mutation position from {variant!r}")
    return int(digits) - 1


def mutation_features(n_residues: int, site: int | None, cap: float = 20.0) -> np.ndarray:
    """(n, 2): 1 at the mutated residue, and the sequence distance to it (capped).

    Wild type: 0 everywhere and cap everywhere.
    """
    if site is None:
        return np.column_stack([np.zeros(n_residues), np.full(n_residues, cap)])
    idx = np.arange(n_residues)
    is_site = (idx == site).astype(float)
    return np.column_stack([is_site, np.minimum(np.abs(idx - site), cap)])


def parse_pdb_residues(pdb: str) -> list[tuple[str, list[tuple[str, np.ndarray]]]]:
    """[(residue name, [(atom name, xyz), ...]), ...] for the first model, hydrogens dropped."""
    residues: list[tuple[str, list[tuple[str, np.ndarray]]]] = []
    last_key = None
    for line in pdb.splitlines():
        if line.startswith("ENDMDL"):
            break
        if not line.startswith(("ATOM", "HETATM")):
            continue
        element = line[76:78].strip() or line[12:16].strip()[:1]
        if element.upper() == "H":
            continue
        key = (line[21], line[22:27])
        atom = line[12:16].strip()
        xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
        if key != last_key:
            residues.append((line[17:20].strip(), []))
            last_key = key
        residues[-1][1].append((atom, xyz))
    return residues


BACKBONE = frozenset({"N", "CA", "C", "O", "OXT"})


def sidechain_features(
    residues: Sequence[tuple[str, Sequence[tuple[str, np.ndarray]]]], cutoff: float = 4.5
) -> np.ndarray:
    """(n, 3): side-chain heavy atoms, side-chain contacts, backbone (CA) contacts.

    side-chain contacts: other residues with any heavy atom within cutoff of one of
    this residue's side-chain heavy atoms (0 for glycine).
    """
    n = len(residues)
    heavy = [np.array([xyz for _, xyz in atoms]) for _, atoms in residues]
    side = [
        np.array([xyz for name, xyz in atoms if name not in BACKBONE]).reshape(-1, 3)
        for _, atoms in residues
    ]
    ca = []
    for _, atoms in residues:
        names = dict(atoms)
        ca.append(names.get("CA", atoms[0][1]))
    ca = np.array(ca)
    out = np.zeros((n, 3))
    for i in range(n):
        out[i, 0] = len(side[i])
        if len(side[i]):
            count = 0
            for j in range(n):
                if i == j or not len(heavy[j]):
                    continue
                d = np.sqrt(((side[i][:, None, :] - heavy[j][None, :, :]) ** 2).sum(-1)).min()
                count += d < cutoff
            out[i, 1] = count
    dca = np.sqrt(((ca[:, None, :] - ca[None, :, :]) ** 2).sum(-1))
    out[:, 2] = ((dca < 7.3) & ~np.eye(n, dtype=bool)).sum(axis=1)
    return out


def within_group_spearman(
    groups: Sequence[Sequence[tuple[float, float]]]
) -> dict[str, float | int | None]:
    """Rank correlation of (score, error) WITHIN each group, averaged over groups.

    A group is a set of candidates scored by the same trained model, which is the
    situation the adaptive loop ranks in. Groups with fewer than 3 candidates, or
    whose scores are all equal (the score cannot order them), are counted but not
    averaged. Also returns the correlation of ranks centred within each group.
    """
    rhos: list[float] = []
    constant = 0
    small = 0
    xa: list[float] = []
    xb: list[float] = []
    for g in groups:
        if len(g) < 3:
            small += 1
            continue
        a = np.array([p[0] for p in g], dtype=float)
        b = np.array([p[1] for p in g], dtype=float)
        if len(np.unique(a)) < 2:
            constant += 1
            continue
        rho = spearman(a, b)
        if rho is not None:
            rhos.append(float(rho))
        ra, rb = _rank(a), _rank(b)
        xa.extend(ra - ra.mean())
        xb.extend(rb - rb.mean())
    centred = None
    if len(xa) > 2 and np.std(xa) > 0 and np.std(xb) > 0:
        centred = float(np.corrcoef(xa, xb)[0, 1])
    return {
        "mean_spearman": float(np.mean(rhos)) if rhos else None,
        "groups_used": len(rhos),
        "groups_constant_score": constant,
        "groups_too_small": small,
        "centred_rank_correlation": centred,
    }


def _rank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="stable")
    ranks = np.empty(len(x))
    ranks[order] = np.arange(len(x), dtype=float)
    # average ties
    for v in np.unique(x):
        m = x == v
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    return ranks


def bootstrap_rmse_difference(
    err_a: Sequence[np.ndarray], err_b: Sequence[np.ndarray], n: int = 2000, seed: int = 0
) -> tuple[float, float]:
    """95% interval of RMSE(a) - RMSE(b), resampling STRUCTURES (each item is one
    structure's per-residue errors)."""
    rng = np.random.default_rng(seed)
    k = len(err_a)
    diffs = []
    for _ in range(n):
        idx = rng.integers(0, k, k)
        a = np.sqrt(np.mean(np.concatenate([err_a[i] for i in idx]) ** 2))
        b = np.sqrt(np.mean(np.concatenate([err_b[i] for i in idx]) ** 2))
        diffs.append(a - b)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(lo), float(hi)

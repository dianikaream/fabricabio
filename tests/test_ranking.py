"""Ranking diagnostics (fidelity/ranking.py) on synthetic inputs: fast, no MD."""

import numpy as np
import pytest

from fabricabio.fidelity.ranking import (
    bootstrap_rmse_difference,
    mutation_features,
    mutation_site,
    parse_pdb_residues,
    rmse,
    sidechain_features,
    within_group_spearman,
)

PDB = """MODEL        1
ATOM      1  N   GLY A   1       0.000   0.000   0.000  1.00 90.00           N
ATOM      2  CA  GLY A   1       1.450   0.000   0.000  1.00 90.00           C
ATOM      3  C   GLY A   1       2.000   1.400   0.000  1.00 90.00           C
ATOM      4  O   GLY A   1       1.300   2.400   0.000  1.00 90.00           O
ATOM      5  N   ALA A   2       3.300   1.500   0.000  1.00 90.00           N
ATOM      6  CA  ALA A   2       4.000   2.800   0.000  1.00 90.00           C
ATOM      7  C   ALA A   2       5.500   2.700   0.000  1.00 90.00           C
ATOM      8  O   ALA A   2       6.100   1.600   0.000  1.00 90.00           O
ATOM      9  CB  ALA A   2       3.500   3.600   1.200  1.00 90.00           C
ATOM     10  H   ALA A   2       3.500   3.600   2.200  1.00 90.00           H
ENDMDL
"""


def test_mutation_site_and_features():
    assert mutation_site("WT") is None
    assert mutation_site("T25A") == 24
    with pytest.raises(ValueError):
        mutation_site("nonsense")
    f = mutation_features(6, 2, cap=3.0)
    assert f.shape == (6, 2)
    assert list(f[:, 0]) == [0, 0, 1, 0, 0, 0]
    assert list(f[:, 1]) == [2, 1, 0, 1, 2, 3]
    wt = mutation_features(6, None, cap=3.0)
    assert wt[:, 0].sum() == 0 and (wt[:, 1] == 3.0).all()
    # different mutation sites give different features: that is what the GNM features lack
    assert not np.array_equal(mutation_features(56, 1), mutation_features(56, 21))


def test_pdb_parsing_drops_hydrogens_and_counts_side_chains():
    residues = parse_pdb_residues(PDB)
    assert [r[0] for r in residues] == ["GLY", "ALA"]
    assert len(residues[0][1]) == 4
    assert len(residues[1][1]) == 5  # H dropped
    sc = sidechain_features(residues)
    assert sc.shape == (2, 3)
    assert sc[0, 0] == 0  # glycine has no side chain
    assert sc[1, 0] == 1  # alanine CB
    assert sc[0, 1] == 0
    assert sc[1, 1] == 1  # CB is within 4.5 A of glycine atoms
    assert list(sc[:, 2]) == [1, 1]  # CA-CA distance about 3.8 A


def test_within_group_spearman_ignores_constant_scores():
    rising = [(0.1, 1.0), (0.2, 2.0), (0.3, 3.0), (0.4, 4.0)]
    falling = [(0.1, 4.0), (0.2, 3.0), (0.3, 2.0), (0.4, 1.0)]
    out = within_group_spearman([rising, falling])
    assert out["mean_spearman"] == pytest.approx(0.0)
    assert out["groups_used"] == 2
    tied = [(0.5, 1.0), (0.5, 3.0), (0.5, 2.0)]
    out = within_group_spearman([rising, tied, [(0.1, 1.0), (0.2, 2.0)]])
    assert out["mean_spearman"] == pytest.approx(1.0)
    assert out["groups_constant_score"] == 1
    assert out["groups_too_small"] == 1
    assert out["centred_rank_correlation"] == pytest.approx(1.0)
    none = within_group_spearman([tied])
    assert none["mean_spearman"] is None and none["centred_rank_correlation"] is None


def test_within_group_spearman_is_not_fooled_by_between_group_shifts():
    # Each group ranks correctly inside itself, but groups sit at different score levels
    # that run opposite to their errors. Pooling would look negative; within groups it is +1.
    g1 = [(0.10, 0.01), (0.11, 0.02), (0.12, 0.03)]
    g2 = [(0.01, 0.10), (0.02, 0.20), (0.03, 0.30)]
    out = within_group_spearman([g1, g2])
    assert out["mean_spearman"] == pytest.approx(1.0)


def test_rmse_and_bootstrap_difference():
    assert rmse([1.0, 2.0], [1.0, 4.0]) == pytest.approx(np.sqrt(2.0))
    a = [np.array([0.1, -0.2, 0.3])] * 6
    lo, hi = bootstrap_rmse_difference(a, a)
    assert lo == 0.0 and hi == 0.0
    b = [np.array([0.01, 0.02, -0.01])] * 6
    lo, hi = bootstrap_rmse_difference(a, b)
    assert lo > 0 and hi >= lo

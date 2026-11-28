import math

import numpy as np
import pytest

from fabricabio.backends.fake import FakeStructureBackend
from fabricabio.validation.metrics import bootstrap_ci, pearson, rankdata, spearman
from fabricabio.validation.reference import (
    Reference,
    reference_from_csv,
    reference_from_pdb_bfactors,
)

SEQUENCE = "MKTAYIAKQRMKTAYIAKQR"  # 20 residues


# -- metrics ----------------------------------------------------------------------


def test_rankdata_averages_ties():
    assert list(rankdata([10, 20, 20, 30])) == [1.0, 2.5, 2.5, 4.0]
    assert list(rankdata([5, 5, 5])) == [2.0, 2.0, 2.0]


def test_spearman_of_monotonic_relationships():
    x = np.arange(1, 21, dtype=float)
    assert spearman(x, x**3) == pytest.approx(1.0)
    assert spearman(x, -x) == pytest.approx(-1.0)


def test_spearman_agrees_with_scipy():
    scipy_stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(3)
    x = rng.integers(0, 8, size=60).astype(float)  # plenty of ties
    y = x + rng.normal(0, 2, size=60)
    assert spearman(x, y) == pytest.approx(scipy_stats.spearmanr(x, y)[0])


def test_pearson_known_value():
    assert pearson([1, 2, 3, 4], [2, 4, 6, 8]) == pytest.approx(1.0)


@pytest.mark.parametrize("x,y", [([1, 1, 1, 1], [1, 2, 3, 4]), ([1, 2], [1, 2]), ([1, 2, 3], [1, 2])])
def test_correlation_rejects_bad_input(x, y):
    with pytest.raises(ValueError):
        spearman(x, y)


def test_bootstrap_interval_brackets_the_estimate_and_narrows_with_more_data():
    rng = np.random.default_rng(0)

    def make(n):
        x = rng.normal(size=n)
        return x, x + rng.normal(0, 1.0, size=n)

    small_x, small_y = make(20)
    big_x, big_y = make(400)
    low, high = bootstrap_ci(small_x, small_y, n_boot=500)
    assert low < spearman(small_x, small_y) < high
    big_low, big_high = bootstrap_ci(big_x, big_y, n_boot=500)
    assert (big_high - big_low) < (high - low)


# -- references --------------------------------------------------------------------


def make_pdb(bfactors, sequence=SEQUENCE):
    """The fake backend's PDB, with chosen B-factors written into columns 61-66."""
    lines = FakeStructureBackend().predict(sequence, "protein").pdb.splitlines()
    out, k = [], 0
    for line in lines:
        if line.startswith("ATOM"):
            line = line[:60] + f"{bfactors[k]:6.2f}" + line[66:]
            k += 1
        out.append(line)
    return "\n".join(out) + "\n"


def test_bfactor_conversion_matches_the_formula():
    # B = 8*pi^2/3 corresponds to an RMSF of exactly 1 angstrom.
    b_for_one = 8 * math.pi**2 / 3
    pdb = make_pdb([b_for_one] * 20)
    reference = reference_from_pdb_bfactors(pdb, SEQUENCE)
    assert reference.kind == "bfactor_rmsf"
    assert len(reference.residues) == 20
    assert reference.values[0] == pytest.approx(1.0, abs=0.01)  # B is rounded to 2 decimals


def test_bfactor_reference_rejects_a_sequence_mismatch():
    pdb = make_pdb([20.0] * 20)
    with pytest.raises(ValueError):
        reference_from_pdb_bfactors(pdb, "A" * 20)


def test_bfactor_reference_skips_zero_bfactors():
    values = [20.0] * 20
    values[4] = 0.0
    reference = reference_from_pdb_bfactors(make_pdb(values), SEQUENCE)
    assert 5 not in reference.residues and len(reference.residues) == 19


def test_csv_reference_and_s2_orientation(tmp_path):
    path = tmp_path / "s2.csv"
    rows = "\n".join(f"{r},{0.95 - 0.01 * r}" for r in range(1, 16))
    path.write_text("# made-up numbers for a test\nresidue,value\n" + rows + "\n")
    reference = reference_from_csv(path, "order_parameter_s2")
    flexibility = reference.flexibility()
    assert flexibility[0] == pytest.approx(0.05 + 0.01)  # 1 - S2, higher = more flexible
    assert flexibility[-1] > flexibility[0]  # S2 falls with residue number here


def test_alignment_applies_the_offset_and_drops_missing_residues():
    reference = Reference("r", "bfactor_rmsf", tuple(range(1, 16)), tuple(float(i) for i in range(15)))
    indices, scores = reference.align(n_residues=20)
    assert list(indices) == list(range(15))
    shifted, _ = reference.align(n_residues=20, offset=3)
    assert list(shifted) == list(range(3, 18))
    cut, _ = reference.align(n_residues=12)
    assert len(cut) == 12  # residues 13-15 are beyond the simulation


def test_alignment_refuses_tiny_overlap():
    reference = Reference("r", "bfactor_rmsf", (1, 2, 3), (1.0, 2.0, 3.0))
    with pytest.raises(ValueError):
        reference.align(n_residues=20)


def test_reference_rejects_unknown_kind():
    with pytest.raises(ValueError):
        Reference("r", "vibes", (1,), (1.0,))

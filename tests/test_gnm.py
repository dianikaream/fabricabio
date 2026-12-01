import numpy as np
import pytest

from fabricabio.backends.fake import FakeStructureBackend
from fabricabio.engine import DiskCache, Feature, Result
from fabricabio.features import mutation_feature, sequence_feature
from fabricabio.features.gnm import (
    TYPICAL_B_FACTOR_CORRELATION,
    ca_positions,
    gnm_feature,
    gnm_profile,
    kirchhoff,
)
from fabricabio.features.structure import structure_feature

PROTEIN = "MKTAYIAKQRMKTAYIAKQR"  # 20 residues


def straight_chain(n=5, spacing=3.8):
    return np.stack([np.arange(n) * spacing, np.zeros(n), np.zeros(n)], axis=1)


def random_rotation(rng):
    q = rng.normal(size=4)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])  # fmt: skip


def helix(n=20):
    i = np.arange(n)
    angle = np.radians(100.0 * i)
    return np.stack([2.3 * np.cos(angle), 2.3 * np.sin(angle), 1.5 * i], axis=1)


# -- the maths ------------------------------------------------------------------------


def test_kirchhoff_matrix_is_symmetric_with_zero_row_sums():
    matrix = kirchhoff(helix(), cutoff=7.3)
    assert np.allclose(matrix, matrix.T)
    assert np.allclose(matrix.sum(axis=1), 0.0)
    assert np.all(matrix[~np.eye(20, dtype=bool)] <= 0)


def test_kirchhoff_respects_the_cutoff():
    chain = straight_chain(4, spacing=3.8)
    near = kirchhoff(chain, cutoff=5.0)  # only neighbours (3.8 A) are in contact
    assert near[0, 1] == -1 and near[0, 2] == 0
    far = kirchhoff(chain, cutoff=8.0)  # second neighbours (7.6 A) join too
    assert far[0, 2] == -1


def test_profile_of_a_chain_matches_the_analytic_answer():
    # For a path of 5 nodes the pseudo-inverse diagonal is exactly (1.2, 0.6, 0.4, 0.6, 1.2).
    profile, contacts = gnm_profile(straight_chain(5), cutoff=5.0)
    assert np.allclose(profile, [1.2, 0.6, 0.4, 0.6, 1.2])
    assert list(contacts) == [1, 2, 2, 2, 1]


def test_profile_matches_a_direct_pseudoinverse():
    ca = helix()
    profile, _ = gnm_profile(ca, cutoff=7.3)
    assert np.allclose(profile, np.diag(np.linalg.pinv(kirchhoff(ca, 7.3))))


def test_profile_ignores_rotation_and_translation():
    ca = helix()
    rng = np.random.default_rng(0)
    moved = ca @ random_rotation(rng).T + np.array([5.0, -3.0, 12.0])
    assert np.allclose(gnm_profile(ca)[0], gnm_profile(moved)[0])


def test_ends_are_more_flexible_than_the_middle_of_a_chain():
    profile, _ = gnm_profile(straight_chain(21), cutoff=5.0)
    assert profile[0] > profile[10] and profile[-1] > profile[10]


def test_disconnected_contact_network_is_rejected():
    ca = np.vstack([straight_chain(5), straight_chain(5) + np.array([0.0, 100.0, 0.0])])
    with pytest.raises(ValueError):
        gnm_profile(ca, cutoff=5.0)


def test_too_few_residues_is_rejected():
    with pytest.raises(ValueError):
        gnm_profile(straight_chain(2), cutoff=5.0)


def test_ca_positions_parses_pdb_text():
    pdb = FakeStructureBackend().predict(PROTEIN, "protein").pdb
    assert ca_positions(pdb).shape == (len(PROTEIN), 3)
    with pytest.raises(ValueError):
        ca_positions("HEADER nothing here\n")


# -- the node ---------------------------------------------------------------------------


def build(cutoff=7.3, sequence=PROTEIN):
    wt = sequence_feature("wt", sequence, "protein")
    fold = structure_feature("fold", wt, FakeStructureBackend())
    return wt, fold, gnm_feature("gnm", fold, cutoff)


def test_gnm_node_end_to_end():
    _, fold, node = build()
    result = node.evaluate()
    data = result.value
    assert data.n_residues == len(PROTEIN) and len(data.profile) == len(PROTEIN)
    assert all(p > 0 for p in data.profile)
    assert result.fidelity == "gnm"
    assert result.uncertainty >= 1.0 - TYPICAL_B_FACTOR_CORRELATION
    assert result.uncertainty >= fold.evaluate().uncertainty


def test_calibration_rescales_to_a_target_mean():
    data = build()[2].evaluate().value
    rmsf = data.calibrated_rmsf(0.5)
    assert np.mean(rmsf) == pytest.approx(0.5)
    ratios = np.array(rmsf) / np.array(data.relative_rmsf())
    assert np.allclose(ratios, ratios[0])  # pure rescaling, ordering unchanged


def test_cutoff_is_part_of_the_cache_key_and_is_validated():
    assert build(cutoff=7.3)[2].key() != build(cutoff=9.0)[2].key()
    assert build(cutoff=7.3)[2].key() == build(cutoff=7.3)[2].key()
    for bad in (2.0, 30.0):
        with pytest.raises(ValueError):
            build(cutoff=bad)


def test_gnm_node_requires_a_structure_input():
    not_a_structure = Feature("x", "test", lambda p, u: Result("oops", 0.0, "test"))
    with pytest.raises(TypeError):
        gnm_feature("gnm", not_a_structure).evaluate()


def test_editing_the_sequence_recomputes_the_gnm():
    wt, _, node = build()
    node.evaluate()
    wt.set_params(sequence="MQTAYIAKQRMKTAYIAKQR")
    assert not node.is_fresh
    assert node.evaluate().value.sequence_id == "wt"


def test_gnm_results_cache_to_disk(tmp_path):
    cache = DiskCache(tmp_path)
    first = build()[2].evaluate(cache)
    wt2 = sequence_feature("wt", PROTEIN, "protein")
    structure_backend = FakeStructureBackend()
    second = gnm_feature("gnm", structure_feature("fold", wt2, structure_backend)).evaluate(cache)
    assert structure_backend.calls == []  # served from cache, nothing recomputed
    assert second == first


def test_a_mutant_gets_its_own_profile():
    wt = sequence_feature("wt", PROTEIN, "protein")
    mutant = mutation_feature("k2a", wt, ["K2A"])
    backend = FakeStructureBackend()
    one = gnm_feature("g1", structure_feature("f1", wt, backend)).evaluate()
    two = gnm_feature("g2", structure_feature("f2", mutant, backend)).evaluate()
    # The fake backend lays every sequence on the same helix, so the profiles agree;
    # what matters is that both evaluate independently.
    assert len(one.value.profile) == len(two.value.profile) == len(PROTEIN)

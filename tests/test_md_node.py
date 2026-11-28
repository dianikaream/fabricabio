import numpy as np
import pytest

from fabricabio.backends.fake import FakeStructureBackend
from fabricabio.backends.md_base import MDSettings, Trajectory
from fabricabio.backends.md_fake import FakeMDBackend, parse_ca_positions
from fabricabio.engine import DiskCache, Feature, Result
from fabricabio.features import mutation_feature, sequence_feature
from fabricabio.features.md import md_feature
from fabricabio.features.structure import structure_feature
from fabricabio.validation.metrics import spearman

PROTEIN = "MKTAYIAKQRMKTAYIAKQR"  # 20 residues
SETTINGS = MDSettings(production_ps=200, report_interval_ps=5)  # 40 frames


def build(md_backend=None, settings=None, structure_backend=None, sequence=PROTEIN):
    wt = sequence_feature("wt", sequence, "protein")
    fold = structure_feature("fold", wt, structure_backend or FakeStructureBackend())
    md = md_feature("md", fold, md_backend or FakeMDBackend(), settings or SETTINGS)
    return wt, fold, md


# -- settings -----------------------------------------------------------------


def test_settings_derive_frame_counts():
    s = MDSettings(production_ps=1000, report_interval_ps=10, timestep_fs=2.0)
    assert s.n_frames == 100
    assert s.steps_per_frame == 5000


@pytest.mark.parametrize(
    "kwargs",
    [
        {"production_ps": 10, "report_interval_ps": 5},  # only 2 frames
        {"timestep_fs": 0},
        {"report_interval_ps": 0.0013, "timestep_fs": 2.0},  # not a whole number of steps
        {"padding_nm": 0},
        {"equilibration_ps": -1},
    ],
)
def test_bad_settings_are_rejected_when_the_node_is_created(kwargs):
    fold = structure_feature(
        "fold", sequence_feature("wt", PROTEIN, "protein"), FakeStructureBackend()
    )
    with pytest.raises(ValueError):
        md_feature("md", fold, FakeMDBackend(), MDSettings(**kwargs))


# -- the node ---------------------------------------------------------------------


def test_fake_backend_reads_ca_atoms_from_the_structure_pdb():
    pdb = FakeStructureBackend().predict(PROTEIN, "protein").pdb
    assert parse_ca_positions(pdb).shape == (len(PROTEIN), 3)


def test_md_node_end_to_end():
    _, fold, md = build()
    result = md.evaluate()
    data = result.value

    assert data.n_residues == len(PROTEIN)
    assert len(data.rmsf_angstrom) == len(PROTEIN)
    assert len(data.rmsd_angstrom) == len(data.time_ps) == 40
    assert data.production_ps == 200
    assert data.mean_rmsf > 0
    assert result.fidelity == "fake-md"
    assert result.uncertainty >= fold.evaluate().uncertainty
    assert result.meta["settings"]["production_ps"] == 200
    assert "split_half_rmsf_change" in result.meta["convergence"]


def test_short_runs_never_claim_to_be_well_sampled():
    # 200 ps is far below the sampling target, so uncertainty stays high even
    # for a perfectly stable fake trajectory.
    _, _, md = build(md_backend=FakeMDBackend(drift=0.0))
    assert md.evaluate().uncertainty > 0.4


def test_a_drifting_run_is_less_certain_than_a_stable_one():
    stable = build(md_backend=FakeMDBackend(noise=0.1, drift=0.0))[2].evaluate()
    drifting = build(md_backend=FakeMDBackend(noise=0.1, drift=5.0))[2].evaluate()
    assert drifting.uncertainty > stable.uncertainty


def test_md_node_requires_a_structure_input():
    not_a_structure = Feature("x", "test", lambda p, u: Result("oops", 0.0, "test"))
    node = md_feature("md", not_a_structure, FakeMDBackend(), SETTINGS)
    with pytest.raises(TypeError):
        node.evaluate()


def test_wrong_residue_count_from_a_backend_is_rejected():
    class WrongShape:
        name = "wrong"
        version = "1"

        def config(self):
            return {}

        def run(self, pdb, settings):
            return Trajectory(np.zeros((40, 3, 3)), np.arange(40.0))

    with pytest.raises(ValueError):
        build(md_backend=WrongShape())[2].evaluate()


# -- graph behaviour --------------------------------------------------------------


def test_mutating_the_sequence_reruns_structure_and_md():
    md_backend = FakeMDBackend()
    wt = sequence_feature("wt", PROTEIN, "protein")
    mutant = mutation_feature("k2a", wt, ["K2A"])
    fold_wt = structure_feature("fold_wt", wt, FakeStructureBackend())
    fold_mut = structure_feature("fold_mut", mutant, FakeStructureBackend())
    md_wt = md_feature("md_wt", fold_wt, md_backend, SETTINGS)
    md_mut = md_feature("md_mut", fold_mut, md_backend, SETTINGS)

    assert md_wt.evaluate().value.rmsf_angstrom != md_mut.evaluate().value.rmsf_angstrom
    assert len(md_backend.calls) == 2


def test_editing_the_sequence_invalidates_md():
    md_backend = FakeMDBackend()
    wt, _, md = build(md_backend=md_backend)
    md.evaluate()
    wt.set_params(sequence="MQTAYIAKQRMKTAYIAKQR")
    assert not md.is_fresh
    md.evaluate()
    assert len(md_backend.calls) == 2


def test_settings_and_backend_config_are_part_of_the_cache_key():
    base = build()[2].key()
    assert build(settings=MDSettings(production_ps=400, report_interval_ps=5))[2].key() != base
    assert build(settings=MDSettings(production_ps=200, report_interval_ps=5, seed=1))[2].key() != base
    assert build(md_backend=FakeMDBackend(noise=0.9))[2].key() != base
    assert build()[2].key() == base


def test_md_results_cache_to_disk(tmp_path):
    cache = DiskCache(tmp_path)
    first_md, first_structure = FakeMDBackend(), FakeStructureBackend()
    first = build(md_backend=first_md, structure_backend=first_structure)[2].evaluate(cache)
    assert len(first_md.calls) == 1

    second_md, second_structure = FakeMDBackend(), FakeStructureBackend()
    second = build(md_backend=second_md, structure_backend=second_structure)[2].evaluate(cache)
    assert second_md.calls == [] and second_structure.calls == []  # nothing recomputed
    assert second == first


# -- N-H order parameters ---------------------------------------------------------------


def test_nh_order_parameters_flow_through_the_node():
    result = build(md_backend=FakeMDBackend(noise=0.05, nh_wobble=0.1))[2].evaluate()
    s2 = result.value.s2_nh
    assert len(s2) == len(PROTEIN)
    assert all(0.85 < v <= 1.0 for v in s2)
    assert "split_half_s2_change" in result.meta["convergence"]


def test_order_parameters_follow_a_per_residue_wobble_profile():
    wobble = np.linspace(0.05, 0.4, len(PROTEIN))
    s2 = build(md_backend=FakeMDBackend(noise=0.05, nh_wobble=wobble))[2].evaluate().value.s2_nh
    assert spearman(wobble, [-v for v in s2]) > 0.9


def test_no_nh_data_means_no_order_parameters():
    result = build()[2].evaluate()
    assert result.value.s2_nh is None
    assert "split_half_s2_change" not in result.meta["convergence"]


def test_wobble_setting_is_part_of_the_cache_key():
    plain = build(md_backend=FakeMDBackend())[2].key()
    assert build(md_backend=FakeMDBackend(nh_wobble=0.1))[2].key() != plain
    assert build(md_backend=FakeMDBackend(nh_wobble=0.2))[2].key() != build(md_backend=FakeMDBackend(nh_wobble=0.1))[2].key()


def test_mismatched_amide_arrays_are_rejected():
    class BadAmide:
        name = "bad-amide"
        version = "1"

        def config(self):
            return {}

        def run(self, pdb, settings):
            frames = np.zeros((40, len(PROTEIN), 3))
            return Trajectory(frames + np.random.default_rng(0).normal(size=frames.shape),
                              np.arange(40.0), amide_n=np.zeros((40, 3, 3)), amide_h=np.zeros((40, 3, 3)))

    with pytest.raises(ValueError):
        build(md_backend=BadAmide())[2].evaluate()

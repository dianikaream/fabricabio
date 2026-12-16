"""ML potential as an optional intermediate fidelity (Milestone 2): MACE-OFF.

Most tests use FakeMLPotential (no torch, no model download) to check the node, the
cache round trip, the "unavailable" path and the adaptive-run integration. The tests
marked "needs MACE" run the real MACE-OFF23 model on the GB1 wild type; they skip
cleanly when mace-torch is not installed or no model file is on disk (they never
download one).
"""

import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest

from fabricabio.backends.fake import FakeStructureBackend
from fabricabio.backends.mlpotential_base import MLPotentialUnavailable
from fabricabio.backends.mlpotential_fake import FakeMLPotential
from fabricabio.backends.mlpotential_mace import MACEBackend, mace_installed
from fabricabio.engine import DiskCache, Feature, Result
from fabricabio.features import sequence_feature
from fabricabio.features.ml_potential import (
    MLPotentialData,
    ml_potential_available,
    ml_potential_feature,
)
from fabricabio.features.structure import StructureData, structure_feature
from fabricabio.fidelity import Candidate, Outcome, run_adaptive
from test_adaptive import Counter, StubSurrogates, make_candidate

GB1 = "MTYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNGVDGEWTYDDATKTFTVTE"


def fake_structure(seq=GB1):
    return structure_feature("fold", sequence_feature("gb1", seq, "protein"),
                             FakeStructureBackend())


# -- the node, with the fake backend ---------------------------------------------------------


def test_node_reports_per_residue_energies_forces_and_a_focus_score():
    fold = fake_structure()
    node = ml_potential_feature("ml", fold, FakeMLPotential(), focus_residues=[25])
    r = node.evaluate()
    v = r.value
    assert isinstance(v, MLPotentialData) and node.kind == "ml_potential"
    assert r.fidelity == "ml-fake-mlp"
    assert v.n_residues == len(GB1) == len(v.residue_force_rms_ev_a) == len(v.residue_energy_ev)
    assert v.relax_steps == 0 and v.residue_relax_energy_ev is None
    assert v.focus_score_kind == "force_rms_ev_a"
    assert 25 in v.focus_neighbourhood and len(v.focus_neighbourhood) < len(GB1)
    region = [i - 1 for i in v.focus_neighbourhood]
    assert v.focus_score == pytest.approx(np.mean(np.array(v.residue_force_rms_ev_a)[region]))
    assert sum(v.residue_energy_ev) == pytest.approx(v.interaction_energy_ev)
    # a single model adds no uncertainty: the structure's is passed on
    assert r.uncertainty == pytest.approx(fold.evaluate().uncertainty)
    assert "no committee" in r.meta["uncertainty_note"]


def test_relaxing_backend_gives_a_strain_score():
    node = ml_potential_feature("ml", fake_structure(), FakeMLPotential(relax=True),
                                focus_residues=[5, 30])
    v = node.evaluate().value
    assert v.relax_steps == 1 and v.focus_score_kind == "relax_energy_ev"
    assert v.relaxation_energy_ev > 0 and v.energy_ev < v.initial_energy_ev
    assert sum(v.residue_relax_energy_ev) == pytest.approx(v.relaxation_energy_ev)
    region = [i - 1 for i in v.focus_neighbourhood]
    assert v.focus_score == pytest.approx(sum(np.array(v.residue_relax_energy_ev)[region]))


def test_result_round_trips_through_the_disk_cache(tmp_path):
    cache = DiskCache(tmp_path / "c")
    backend = FakeMLPotential()
    first = ml_potential_feature("ml", fake_structure(), backend, [10]).evaluate(cache)
    again = ml_potential_feature("ml", fake_structure(), backend, [10]).evaluate(cache)
    assert backend.calls == 1  # second evaluation came from the cache
    assert again.value == first.value and again.fidelity == first.fidelity


def test_backend_identity_and_focus_are_part_of_the_cache_key():
    fold = fake_structure()
    a = ml_potential_feature("ml", fold, FakeMLPotential(k=0.01), [10])
    assert a.key() != ml_potential_feature("ml", fold, FakeMLPotential(k=0.02), [10]).key()
    assert a.key() != ml_potential_feature("ml", fold, FakeMLPotential(k=0.01), [11]).key()


def test_bad_arguments_and_inputs():
    fold = fake_structure()
    with pytest.raises(ValueError):
        ml_potential_feature("ml", fold, FakeMLPotential(), focus_residues=[0])
    with pytest.raises(ValueError):
        ml_potential_feature("ml", fold, FakeMLPotential(), focus_radius_a=0)
    with pytest.raises(ValueError, match="beyond"):
        ml_potential_feature("ml", fold, FakeMLPotential(), focus_residues=[999]).evaluate()
    seq = sequence_feature("gb1", GB1, "protein")
    with pytest.raises(TypeError):
        ml_potential_feature("ml", seq, FakeMLPotential()).evaluate()


def test_unavailable_backend_raises_a_clear_error_and_caches_nothing(tmp_path):
    cache = DiskCache(tmp_path / "c")
    backend = FakeMLPotential(available=False, reason="MACE is not installed")
    assert ml_potential_available(backend) == (False, "MACE is not installed")
    node = ml_potential_feature("ml", fake_structure(), backend)
    with pytest.raises(MLPotentialUnavailable, match="not installed"):
        node.evaluate(cache)
    assert node.key() not in cache


# -- adaptive run integration ----------------------------------------------------------------


def add_ml(candidate, score=None, unavailable=False, fail=False):
    """Give a stub candidate an ML node whose focus_score the test sets."""
    structure = candidate.gnm.inputs[0]

    def compute(params, upstream):
        if unavailable:
            raise MLPotentialUnavailable("MACE is not installed (test)")
        if fail:
            raise RuntimeError("ML crashed")
        v = MLPotentialData(candidate.name, 1, 1, "stub", "stub", 0.0, 0.0, 0.0, 0.0, 0, 0.0,
                            0.0, 0.0, (0.0,), (0.0,), None, None, ((0.0, 0.0, 0.0),), (), 8.0,
                            (1,), float(score), "force_rms_ev_a")
        return Result(v, 0.1, "ml-stub")

    ml = Feature(f"{candidate.name}/ml", "ml_potential", compute,
                 params={"n": candidate.name, "s": score}, inputs=[structure])
    return Candidate(candidate.name, candidate.gnm, candidate.md, ml)


def test_ml_tier_orders_md_among_candidates_the_surrogate_cannot_tell_apart():
    c = Counter()
    scores = {"B": 0.1, "C": 0.9, "D": 0.5}
    cands = [make_candidate("A", c)] + [add_ml(make_candidate(n, c), s) for n, s in scores.items()]
    report = run_adaptive(cands, surrogate_factory=StubSurrogates(lambda t, n: 0.5),
                          max_md_calls=3, md_per_round=1)
    # all three get the same surrogate score; ML strain decides who runs MD first
    assert c.md == ["A", "C", "D"]
    by = {r.name: r for r in report.candidates}
    assert by["B"].outcome is Outcome.DEFERRED and by["B"].ml_score == pytest.approx(0.1)
    assert report.ml_evaluations == 3 and report.ml_unavailable is None
    assert report.settings["ml_tier"] is True and report.counts()["ml_evaluations"] == 3


def test_without_ml_nodes_the_order_is_unchanged():
    c = Counter()
    cands = [make_candidate(n, c) for n in "ABCD"]
    report = run_adaptive(cands, surrogate_factory=StubSurrogates(lambda t, n: 0.5),
                          max_md_calls=3)
    assert c.md == ["A", "B", "C"] and report.ml_evaluations == 0
    assert report.settings["ml_tier"] is False


def test_policy_score_still_comes_before_ml_score():
    c = Counter()
    levels = {"B": 0.55, "C": 0.45}
    cands = [make_candidate("A", c), add_ml(make_candidate("B", c), 0.0),
             add_ml(make_candidate("C", c), 10.0)]
    run_adaptive(cands, surrogate_factory=StubSurrogates(lambda t, n: levels.get(t, 0.5)),
                 max_md_calls=2)
    assert c.md == ["A", "B"]


def test_unavailable_ml_tier_is_switched_off_and_the_run_goes_on():
    c = Counter()
    cands = [make_candidate("A", c)] + [add_ml(make_candidate(n, c), unavailable=True)
                                        for n in "BCD"]
    report = run_adaptive(cands, surrogate_factory=StubSurrogates(lambda t, n: 0.5),
                          max_md_calls=3)
    assert c.md == ["A", "B", "C"]  # same as without ML
    assert "not installed" in report.ml_unavailable and report.ml_evaluations == 0
    assert report.to_dict()["ml_unavailable"] == report.ml_unavailable
    assert sum(1 for e in report.events if "ML tier unavailable" in e["what"]) == 1


def test_a_failing_ml_node_is_recorded_and_does_not_stop_the_run():
    c = Counter()
    cands = [make_candidate("A", c), add_ml(make_candidate("B", c), fail=True),
             add_ml(make_candidate("C", c), 1.0)]
    report = run_adaptive(cands, surrogate_factory=StubSurrogates(lambda t, n: 0.5),
                          max_md_calls=3)
    by = {r.name: r for r in report.candidates}
    assert "ML crashed" in by["B"].ml_error and by["B"].outcome is Outcome.MD_COMPUTED
    assert c.md == ["A", "C", "B"] and report.ml_evaluations == 1


# -- design session and HTTP options ---------------------------------------------------------


def test_design_session_runs_the_ml_tier_with_a_fake_backend(tmp_path):
    from fabricabio.design import DesignSession
    from test_design import SpyRegistry, make_doc

    s = DesignSession(make_doc(), SpyRegistry(), DiskCache(tmp_path / "cache"))
    backend = FakeMLPotential()
    report = s.run_adaptive(ml_potential=backend)
    assert report.settings["ml_tier"] is True
    assert report.ml_evaluations == backend.calls >= 1
    scored = [r for r in report.candidates if r.ml_score is not None]
    assert scored and all(r.ml_fidelity == "ml-fake-mlp" for r in scored)


def test_design_session_without_mace_still_runs(tmp_path):
    from fabricabio.design import DesignSession
    from test_design import SpyRegistry, make_doc

    s = DesignSession(make_doc(), SpyRegistry(), DiskCache(tmp_path / "cache"))
    report = s.run_adaptive(ml_potential=FakeMLPotential(available=False, reason="no MACE"))
    assert report.ml_unavailable == "no MACE"
    assert report.counts()["failed"] == 0 and report.counts()["md_calls"] >= 1


def test_http_adaptive_options_accept_mace_and_reject_unknown_models():
    from fabricabio.design import DesignError
    from fabricabio.gui.server import adaptive_options

    _, options = adaptive_options({"ml_potential": "mace-off23-small"})
    assert isinstance(options["ml_potential"], MACEBackend)
    assert options["ml_potential"].model == "small"
    _, options = adaptive_options({"ml_potential": None})
    assert "ml_potential" not in options
    with pytest.raises(DesignError, match="ml_potential"):
        adaptive_options({"ml_potential": "aimnet2"})


# -- MACE backend without running the model --------------------------------------------------


def test_mace_backend_is_cheap_to_build_and_reports_availability(monkeypatch, tmp_path):
    b = MACEBackend(model="small", model_dir=tmp_path, allow_download=False)
    cfg = b.config()
    assert cfg["model"] == "MACE-OFF23_small" and cfg["environment"] == "vacuum"
    assert cfg["relax_steps"] == 0 and cfg["relax_fmax_ev_a"] is None
    if b.resolve_model() is None:  # nothing in tmp_path or ~/.cache/mace
        assert cfg["model_sha256"] is None
        assert b.available()[0] is False
    # pretend the packages are missing: unavailable with an install hint, no import
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda n, *a: None if n in ("torch", "mace") else real(n, *a))
    ok, why = mace_installed()
    assert not ok and "mace-torch" in why and "torch" in why
    node = ml_potential_feature("ml", fake_structure(), MACEBackend(model_dir=tmp_path))
    with pytest.raises(MLPotentialUnavailable, match="not installed"):
        node.evaluate()


def test_model_file_hash_goes_into_the_config(tmp_path):
    fake_weights = tmp_path / "MACE-OFF23_small.model"
    fake_weights.write_bytes(b"not really a model")
    b = MACEBackend(model="small", model_dir=tmp_path, allow_download=False)
    assert b.resolve_model() == fake_weights
    import hashlib

    assert b.config()["model_sha256"] == hashlib.sha256(b"not really a model").hexdigest()
    with pytest.raises(ValueError):
        MACEBackend(model="huge")
    with pytest.raises(ValueError):
        MACEBackend(relax_steps=-1)


# -- the real model (skips without mace-torch or local weights) ------------------------------


def _local_mace():
    if not mace_installed()[0]:
        pytest.skip("mace-torch not installed")
    model_dir = os.environ.get("FABRICABIO_MACE_MODEL_DIR", "/workspace/fabricabio-models")
    b = MACEBackend(model="small", model_dir=model_dir, allow_download=False, threads=4)
    if b.resolve_model() is None:
        pytest.skip("MACE-OFF23_small.model not on disk (tests never download it)")
    return b


def gb1_wild_type():
    predictions = Path(__file__).resolve().parents[1] / "predictions"
    from fabricabio.backends.folder import FolderStructureBackend

    try:
        p = FolderStructureBackend(str(predictions)).predict(GB1, "protein")
    except Exception as error:  # no prediction file for GB1 in this checkout
        pytest.skip(f"GB1 structure not available: {error}")
    return Feature("fold", "structure",
                   lambda params, up: Result(StructureData("gb1", p.pdb, p.plddt, "folder"),
                                             0.1, "folder"),
                   params={"gb1": True})


def test_needs_mace_single_point_on_gb1():
    pytest.importorskip("pdbfixer")
    backend = _local_mace()
    r = ml_potential_feature("ml", gb1_wild_type(), backend, focus_residues=[25]).evaluate()
    v = r.value
    assert v.n_residues == 56 and v.n_atoms == 855  # PDBFixer adds hydrogens, like the MD
    assert np.isfinite(v.energy_ev) and v.energy_ev < 0
    assert sum(v.residue_energy_ev) == pytest.approx(v.interaction_energy_ev, abs=1e-6)
    assert all(np.isfinite(v.residue_force_rms_ev_a)) and v.force_rms_ev_a > 0
    assert r.meta["backend"]["config"]["model_sha256"]
    assert r.meta["evaluation"]["packages"]["mace-torch"]


def test_needs_mace_forces_match_finite_differences():
    """The forces the node reports are minus the energy gradient (one atom, one axis)."""
    pytest.importorskip("pdbfixer")
    backend = _local_mace()
    from ase import Atoms

    p = gb1_wild_type().evaluate().value.pdb
    elements, _, positions = MACEBackend.prepare(p)
    atoms = Atoms(symbols=elements, positions=positions)
    atoms.calc = backend._calculator()
    i, h = 100, 1e-3
    f = atoms.get_forces()[i, 0]
    e = []
    for sign in (1, -1):
        moved = positions.copy()
        moved[i, 0] += sign * h
        atoms.positions = moved
        e.append(atoms.get_potential_energy())
    assert f == pytest.approx(-(e[0] - e[1]) / (2 * h), rel=1e-3, abs=1e-3)

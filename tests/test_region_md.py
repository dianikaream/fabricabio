"""Region-only MD (backends/md_region_base.py, md_region_openmm.py, md_fake.py) and its
use as the region MD source of the per-residue adaptive mode.

Selection, the node, the fake backend and the adaptive wiring run everywhere in well
under a second. The OpenMM fragment build (cut, caps, restraints, a finite energy) runs
when OpenMM, PDBFixer and the stored GB1 prediction are present; a tiny real region run
needs FABRICABIO_RUN_MD=1 like the other real-MD tests.
"""

import os
from pathlib import Path

import numpy as np
import pytest

from fabricabio.backends.fake import FakeStructureBackend
from fabricabio.backends.md_base import MDSettings
from fabricabio.backends.md_fake import FakeRegionMDBackend
from fabricabio.backends.md_region_base import select_region
from fabricabio.backends.md_region_openmm import OpenMMRegionBackend
from fabricabio.design import DesignError
from fabricabio.design.registry import BackendRegistry
from fabricabio.engine import Feature, Result
from fabricabio.features import sequence_feature
from fabricabio.features.md_region import (
    REGION_ONLY_PREFIX,
    RegionMDData,
    region_only_md_feature,
)
from fabricabio.features.structure import structure_feature
from fabricabio.fidelity import Candidate, Outcome, run_adaptive
from test_adaptive import Counter, make_candidate
from test_peresidue import PerResidueStub

GB1 = "MTYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNGVDGEWTYDDATKTFTVTE"
PREDICTIONS = Path(__file__).resolve().parent.parent / "predictions"
SETTINGS = MDSettings.implicit_defaults(equilibration_ps=1.0, production_ps=4.0,
                                        report_interval_ps=1.0)


def line_of_residues(n, spacing=3.8):
    """One heavy atom per residue on a straight line."""
    return [np.array([[spacing * i, 0.0, 0.0]]) for i in range(n)]


# -- selection -------------------------------------------------------------------------------


def test_select_region_buffer_gaps_and_caps():
    atoms = line_of_residues(20)
    sel = select_region(atoms, [8, 9], buffer_angstrom=4.0)
    assert sel.kept == (7, 8, 9, 10) and sel.buffer == (7, 10)
    assert sel.segments == ((7, 10),) and sel.caps == (("ACE", 6), ("NME", 11))
    # a residue folded back next to the region joins the buffer; the gap to it is
    # filled when it is at most fill_gap residues wide, else it becomes its own stretch
    atoms[13] = np.array([[8 * 3.8, 3.0, 0.0]])
    sel = select_region(atoms, [8], buffer_angstrom=4.0, fill_gap=2)
    assert sel.kept == (7, 8, 9, 13)  # the gap 10-12 is 3 wide: not filled
    assert sel.segments == ((7, 9), (13, 13))
    assert sel.caps == (("ACE", 6), ("NME", 10), ("ACE", 12), ("NME", 14))
    sel = select_region(atoms, [8], buffer_angstrom=4.0, fill_gap=3)
    assert sel.kept == tuple(range(7, 14)) and sel.caps == (("ACE", 6), ("NME", 14))
    # chain ends are not capped
    sel = select_region(line_of_residues(5), [0], buffer_angstrom=4.0)
    assert sel.kept == (0, 1) and sel.caps == (("NME", 2),)
    sel = select_region(line_of_residues(5), [4], buffer_angstrom=0.0)
    assert sel.kept == (4,) and sel.caps == (("ACE", 3),)


def test_select_region_never_leaves_a_one_residue_gap():
    rng = np.random.default_rng(0)
    for _ in range(30):
        atoms = [rng.normal(size=(3, 3)) * 6 for _ in range(30)]
        sel = select_region(atoms, [10, 11, 12], buffer_angstrom=4.0, fill_gap=1)
        claimed = [i for _, i in sel.caps]
        assert len(claimed) == len(set(claimed))  # no residue is two caps
        assert not set(claimed) & set(sel.kept)


def test_select_region_validates():
    atoms = line_of_residues(5)
    for bad in (dict(region=[]), dict(region=[5]), dict(region=[-1]),
                dict(region=[1], buffer_angstrom=-1), dict(region=[1], fill_gap=0)):
        kw = {"buffer_angstrom": 4.0, **bad}
        with pytest.raises(ValueError):
            select_region(atoms, **kw)


# -- node with the fake backend --------------------------------------------------------------


def fake_fold(seq=GB1):
    return structure_feature("fold", sequence_feature("s", seq, "protein"),
                             FakeStructureBackend())


def test_region_only_node_keeps_the_region_and_reports_cost():
    backend = FakeRegionMDBackend(buffer_angstrom=6.0)
    node = region_only_md_feature("r", fake_fold(), range(8, 16), backend, SETTINGS)
    result = node.evaluate()
    v = result.value
    assert isinstance(v, RegionMDData) and v.residues == tuple(range(8, 16))
    assert len(v.rmsf_angstrom) == 8 and all(x > 0 for x in v.rmsf_angstrom)
    assert v.executor == REGION_ONLY_PREFIX + "fake-md-region" and v.n_residues == len(GB1)
    meta = result.meta
    assert set(meta["selection"]["kept"]) >= set(range(8, 16))
    assert set(meta["selection"]["buffer"]).isdisjoint(range(8, 16))
    assert len(meta["rmsf_kept"]) == len(meta["selection"]["kept"])
    assert meta["run"]["total_seconds"] >= 0 and meta["executor"].startswith(REGION_ONLY_PREFIX)
    assert backend.calls == [tuple(range(8, 16))]
    # the damped buffer moves less than the free region (fake physics, but the plumbing
    # of rmsf_kept vs the region is what is checked)
    kept = meta["selection"]["kept"]
    buf = [meta["rmsf_kept"][kept.index(i)] for i in meta["selection"]["buffer"]]
    assert np.mean(buf) < np.mean(v.rmsf_angstrom)
    # cache key: region, backend config and settings all count
    fold = fake_fold()
    k = region_only_md_feature("a", fold, range(8), backend, SETTINGS).key()
    assert k != region_only_md_feature("a", fold, range(1, 9), backend, SETTINGS).key()
    assert k != region_only_md_feature("a", fold, range(8), FakeRegionMDBackend(damping=0.9),
                                       SETTINGS).key()


def test_region_only_node_validates():
    backend = FakeRegionMDBackend()
    with pytest.raises(ValueError, match="outside"):
        region_only_md_feature("r", fake_fold(), [len(GB1)], backend, SETTINGS).evaluate()
    not_structure = Feature("x", "gnm", lambda p, u: Result(1, 0.0, "x"))
    with pytest.raises(TypeError):
        region_only_md_feature("r", not_structure, [0], backend, SETTINGS).evaluate()
    with pytest.raises(ValueError):
        region_only_md_feature("r", fake_fold(), [], backend, SETTINGS)


# -- adaptive wiring -------------------------------------------------------------------------


def test_region_only_executor_in_the_per_residue_loop_runs_no_full_md():
    c = Counter()
    backend = FakeRegionMDBackend()
    folds = {}

    def with_region_only(cand):
        fold = fake_fold()
        folds[cand.name] = fold

        def make(residues):
            return region_only_md_feature(f"{cand.name}/md[{residues[0]}]", fold, residues,
                                          backend, SETTINGS)
        return Candidate(cand.name, cand.gnm, cand.md, region_md=make)

    cands = [make_candidate("A", c)] + [with_region_only(make_candidate(n, c)) for n in "BC"]
    # the stub surrogate's N is 30 residues; regions are cut from the gnm node (30)
    report = run_adaptive(cands, allocation="residue", region_size=10, residue_threshold=0.5,
                          md_per_round=2, max_md_residues=30 + 40,
                          surrogate_factory=PerResidueStub(lambda t, tr: [0.9] * 30))
    assert c.md == ["A"]  # only the seed ran full MD
    assert report.masked_full_md == [] and report.region_md_calls == 4
    assert len(backend.calls) == 4
    assert {r.name: r.outcome for r in report.candidates}["B"] is Outcome.PARTIAL_MD
    assert report.md_seconds_total >= report.md_seconds_production >= 0
    d = report.to_dict()
    assert "md_seconds_total" in d and d["residue_counts"]["full_md_runs_behind_regions"] == 0


def test_md_cost_is_added_up_from_backend_timings():
    c = Counter()
    cands = [make_candidate(n, c) for n in "AB"]

    def evaluate(feature):
        r = feature.evaluate()
        if feature.kind in ("md", "md_region"):  # a masked region carries its full run's meta
            return Result(r.value, r.uncertainty, r.fidelity,
                          {**r.meta, "run": {"wall_seconds": 10.0, "total_seconds": 12.5}})
        return r

    report = run_adaptive(cands, evaluate=evaluate, md_per_round=2,
                          surrogate_factory=PerResidueStub(lambda t, tr: [0.9] * 30))
    assert report.md_calls == 2
    assert report.md_seconds_production == 20.0 and report.md_seconds_total == 25.0
    # masked regions: the full run behind a structure's regions is counted once
    c2 = Counter()
    report = run_adaptive([make_candidate(n, c2) for n in "AB"], evaluate=evaluate,
                          allocation="residue", region_size=10, residue_threshold=0.5,
                          md_per_round=3,
                          surrogate_factory=PerResidueStub(lambda t, tr: [0.9] * 30))
    assert report.region_md_calls == 3 and report.masked_full_md == ["B"]
    assert report.md_seconds_production == 20.0  # seed A + the one full run behind B


# -- registry, session, API ------------------------------------------------------------------


def test_registry_region_backend():
    from fabricabio.design.document import MDSpec

    reg = BackendRegistry(threads=3)
    assert isinstance(reg.region_md(MDSpec(backend="fake")), FakeRegionMDBackend)
    b = reg.region_md(MDSpec(backend="openmm", solvent="implicit"))
    assert isinstance(b, OpenMMRegionBackend) and b.threads == 3
    with pytest.raises(DesignError):
        reg.region_md(MDSpec(backend="amoeba"))
    with pytest.raises(DesignError):
        reg.region_md(MDSpec(backend="openmm", solvent="explicit"))


def test_openmm_region_backend_config_and_validation():
    b = OpenMMRegionBackend()
    assert b.config()["buffer_angstrom"] == 6.0 and b.config()["restraint_kcal_per_a2"] == 1.0
    assert "threads" not in b.config()  # does not change results, not in the cache key
    for bad in (dict(buffer_angstrom=-1), dict(restraint_kcal_per_a2=-1), dict(fill_gap=0)):
        with pytest.raises(ValueError):
            OpenMMRegionBackend(**bad)
    with pytest.raises(ValueError, match="implicit"):
        b.build_fragment("", [0], MDSettings())


# -- real OpenMM fragment ---------------------------------------------------------------------


def gb1_pdb():
    pytest.importorskip("openmm")
    pytest.importorskip("pdbfixer")
    if not (PREDICTIONS / "7e859d8217104770" / "model.pdb").exists():
        pytest.skip("GB1 prediction not found in ./predictions")
    from fabricabio.backends.folder import FolderStructureBackend

    return FolderStructureBackend(PREDICTIONS).predict(GB1, "protein").pdb


def test_openmm_fragment_is_capped_restrained_and_has_a_finite_energy():
    pdb = gb1_pdb()
    import openmm as mm
    from openmm import app, unit

    b = OpenMMRegionBackend(buffer_angstrom=6.0)
    top, pos, sel, restrained, n_full, ff, ca = b.build_fragment(pdb, range(8, 16), SETTINGS)
    names = [r.name for r in top.residues()]
    assert names.count("ACE") == sum(1 for k, _ in sel.caps if k == "ACE") > 0
    assert names.count("NME") == sum(1 for k, _ in sel.caps if k == "NME") > 0
    assert top.getNumAtoms() < n_full == 855
    assert len(ca) == len(sel.kept)
    atoms = list(top.atoms())
    assert restrained
    # every restrained atom is a heavy atom outside the region
    free_ca = [ca[sel.kept.index(i)] for i in sel.region]
    assert not set(free_ca) & set(restrained)
    assert all(atoms[i].element.symbol != "H" for i in restrained)
    # caps got their hydrogens and the system builds with amber14/GBn2
    ace = next(r for r in top.residues() if r.name == "ACE")
    assert sorted(a.name for a in ace.atoms() if a.element.symbol == "H") == ["H1", "H2", "H3"]
    system = ff.createSystem(top, nonbondedMethod=app.NoCutoff, constraints=app.HBonds)
    ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CPU"))
    ctx.setPositions(pos)
    energy = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(
        unit.kilojoule_per_mole)
    assert np.isfinite(energy)


def test_openmm_region_run_tiny():
    if not os.environ.get("FABRICABIO_RUN_MD"):
        pytest.skip("set FABRICABIO_RUN_MD=1 to run real MD")
    pdb = gb1_pdb()
    tiny = MDSettings.implicit_defaults(equilibration_ps=0.2, production_ps=0.8,
                                        report_interval_ps=0.2)
    traj = OpenMMRegionBackend(threads=1).run_region(pdb, range(8, 16), tiny)
    assert traj.ca_angstrom.shape == (4, len(traj.selection.kept), 3)
    assert np.isfinite(traj.ca_angstrom).all()
    assert traj.meta["n_atoms"] < traj.meta["n_atoms_full"]
    assert traj.meta["total_seconds"] >= traj.meta["wall_seconds"] > 0

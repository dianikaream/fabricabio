"""AMOEBA MD backend (OpenMM AMOEBA plugin).

Fast tests check the interface, validation and wiring without running MD. The
real-simulation test is slow (polarizable MD on a CPU) and gated like the other
MD tests:

    FABRICABIO_RUN_MD=1 pytest tests/test_md_amoeba.py -s
"""

import os
from pathlib import Path

import numpy as np
import pytest

from fabricabio.backends.md_amoeba import AmoebaBackend, AmoebaUnavailable, amoeba_support
from fabricabio.backends.md_base import MDSettings
from fabricabio.backends.md_openmm import OpenMMBackend
from fabricabio.design import BackendRegistry, DesignDocument, DesignError, MDSpec
from fabricabio.features.md import MDData, md_feature

ROOT = Path(__file__).resolve().parents[1]
GB1_PDB = ROOT / "predictions" / "7e859d8217104770" / "model.pdb"
RUN_MD = os.environ.get("FABRICABIO_RUN_MD") == "1"


def peptide(n=5):
    """The first n residues of the stored GB1 prediction, as PDB text."""
    lines = [
        line for line in GB1_PDB.read_text().splitlines()
        if line.startswith("ATOM") and int(line[22:26]) <= n
    ]
    return "\n".join(lines) + "\nEND\n"


def test_identity_differs_from_amber_backend():
    a, b = AmoebaBackend(), OpenMMBackend()
    assert a.name != b.name
    assert a.config()["polarization"] == "mutual" and "polarization" not in b.config()
    assert AmoebaBackend(polarization="direct").config() != a.config()


def test_amoeba_defaults_are_tiny_and_valid():
    s = MDSettings.amoeba_defaults()
    s.validate()
    assert s.forcefield == ("amoeba2018.xml", "amoeba2018_gk.xml")
    assert s.timestep_fs == 1.0 and s.production_ps <= 1.0 and s.solvent == "implicit"


def test_bad_backend_arguments():
    with pytest.raises(ValueError, match="polarization"):
        AmoebaBackend(polarization="none")
    with pytest.raises(ValueError, match="induced_epsilon"):
        AmoebaBackend(induced_epsilon=0)


@pytest.mark.parametrize(
    "settings, message",
    [
        (MDSettings.implicit_defaults(production_ps=8, report_interval_ps=2), "AMOEBA force field"),
        (MDSettings.amoeba_defaults(solvent="explicit"), "Generalized Kirkwood"),
        (MDSettings.amoeba_defaults(forcefield=("amoeba2018.xml",)), "Generalized Kirkwood"),
        (MDSettings.amoeba_defaults(timestep_fs=2.0, report_interval_ps=0.2), "timestep"),
    ],
)
def test_unsupported_settings_fail_before_any_work(settings, message):
    with pytest.raises(ValueError, match=message):
        AmoebaBackend().run(peptide(), settings)


def test_support_probe_matches_this_environment():
    info = amoeba_support()
    assert {"openmm_version", "forcefield_files", "forces", "platforms", "available"} <= set(info)
    if not info["available"]:
        pytest.skip(f"no AMOEBA in this OpenMM build: {info}")
    assert "amoeba2018_gk.xml" in info["forcefield_files"]
    assert "AmoebaMultipoleForce" in info["forces"]


def test_unavailable_is_reported_clearly(monkeypatch):
    import fabricabio.backends.md_amoeba as module

    monkeypatch.setattr(module, "amoeba_support", lambda: {
        "openmm_version": "x", "forcefield_files": [], "forces": [], "platforms": [],
        "available": False,
    })
    with pytest.raises(AmoebaUnavailable, match="no usable AMOEBA"):
        AmoebaBackend().run(peptide(), MDSettings.amoeba_defaults())


# -- design document / registry ------------------------------------------------


def test_design_spec_and_registry():
    spec = MDSpec(backend="amoeba", timestep_fs=1.0, production_ps=1.0, report_interval_ps=0.25,
                  equilibration_ps=0.1, polarization="extrapolated").validated()
    assert spec.settings().forcefield == ("amoeba2018.xml", "amoeba2018_gk.xml")
    backend = BackendRegistry().md(spec)
    assert isinstance(backend, AmoebaBackend) and backend.polarization == "extrapolated"
    with pytest.raises(DesignError, match="implicit"):
        MDSpec(backend="amoeba", solvent="explicit", timestep_fs=1.0).validated()
    with pytest.raises(DesignError, match="timestep"):
        MDSpec(backend="amoeba", timestep_fs=2.0).validated()
    with pytest.raises(DesignError, match="polarization"):
        MDSpec(polarization="none").validated()


def test_shipped_amoeba_design_loads_and_old_md_sections_default():
    doc = DesignDocument.load(ROOT / "designs" / "gb1_amoeba.json")
    assert doc.md.backend == "amoeba" and doc.md.polarization == "mutual"
    assert DesignDocument.load(ROOT / "designs" / "gb1_demo.json").md.polarization == "mutual"


def test_amoeba_md_node_key_differs_and_building_runs_nothing(monkeypatch):
    from fabricabio.backends.fake import FakeStructureBackend
    from fabricabio.features import sequence_feature
    from fabricabio.features.structure import structure_feature

    def boom(*a, **k):
        raise AssertionError("MD must not run while building the graph")

    monkeypatch.setattr(AmoebaBackend, "run", boom)
    seq = sequence_feature("p", "MTYKL", "protein")
    fold = structure_feature("fold", seq, FakeStructureBackend())
    amoeba = md_feature("md", fold, AmoebaBackend(), MDSettings.amoeba_defaults())
    amber = md_feature("md", fold, OpenMMBackend(), MDSettings.implicit_defaults(
        production_ps=8, report_interval_ps=2))
    assert amoeba.key() != amber.key()


# -- real simulation (slow, gated) ------------------------------------------------


@pytest.mark.skipif(not RUN_MD, reason="set FABRICABIO_RUN_MD=1 to run real AMOEBA MD")
def test_real_amoeba_run_on_a_peptide():
    settings = MDSettings.amoeba_defaults(
        equilibration_ps=0.05, production_ps=0.4, report_interval_ps=0.1
    )
    backend = AmoebaBackend(n_snapshots=2)
    trajectory = backend.run(peptide(5), settings)
    ca = np.asarray(trajectory.ca_angstrom)
    assert ca.shape == (4, 5, 3) and np.isfinite(ca).all()
    assert len(trajectory.snapshots) == 2 and "ATOM" in trajectory.snapshots[0]
    assert trajectory.meta["platform"] in ("CPU", "CUDA", "OpenCL", "HIP")
    assert trajectory.meta["forcefield"] == ["amoeba2018.xml", "amoeba2018_gk.xml"]
    print("AMOEBA peptide speed:", trajectory.meta["ns_per_day"], "ns/day on",
          trajectory.meta["platform"], "with", trajectory.meta["n_atoms"], "atoms")


@pytest.mark.skipif(not RUN_MD, reason="set FABRICABIO_RUN_MD=1 to run real AMOEBA MD")
def test_real_amoeba_through_the_graph(tmp_path):
    from fabricabio.backends.base import Prediction
    from fabricabio.engine import DiskCache
    from fabricabio.features import sequence_feature
    from fabricabio.features.structure import structure_feature

    class Stored:
        name, version = "stored", "1"

        def config(self):
            return {}

        def predict(self, sequence, molecule):
            return Prediction(pdb=peptide(5), plddt=(90.0,) * 5)

    seq = sequence_feature("p", "MTYKL", "protein")
    fold = structure_feature("fold", seq, Stored())
    node = md_feature("md", fold, AmoebaBackend(), MDSettings.amoeba_defaults(
        equilibration_ps=0.05, production_ps=0.4, report_interval_ps=0.1))
    result = node.evaluate(DiskCache(tmp_path))
    assert isinstance(result.value, MDData) and result.fidelity == "openmm-amoeba2018"
    assert len(result.value.rmsf_angstrom) == 5 and 0.0 <= result.uncertainty <= 1.0

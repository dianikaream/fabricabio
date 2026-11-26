"""Runs REAL molecular dynamics, so it is skipped unless you ask for it:

    FABRICABIO_RUN_MD=1 pytest tests/test_md_openmm.py -s

It needs OpenMM, PDBFixer and the stored GB1 prediction in ./predictions.
Expect a minute or two: most of the time is system setup, not the 20 ps run.
"""

import os
from pathlib import Path

import pytest

from fabricabio.backends.folder import FolderStructureBackend
from fabricabio.backends.md_base import MDSettings
from fabricabio.backends.md_openmm import OpenMMBackend
from fabricabio.features import sequence_feature
from fabricabio.features.md import md_feature
from fabricabio.features.structure import structure_feature

GB1 = "MTYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNGVDGEWTYDDATKTFTVTE"
PREDICTIONS = Path(__file__).resolve().parent.parent / "predictions"
QUICK = MDSettings(equilibration_ps=10, production_ps=20, report_interval_ps=5)  # 4 frames


def require_real_md():
    if not os.environ.get("FABRICABIO_RUN_MD"):
        pytest.skip("set FABRICABIO_RUN_MD=1 to run real MD")
    pytest.importorskip("openmm")
    pytest.importorskip("pdbfixer")
    if not (PREDICTIONS / "7e859d8217104770" / "model.pdb").exists():
        pytest.skip("GB1 prediction not found in ./predictions")


def test_openmm_runs_on_the_gb1_structure():
    require_real_md()
    structure = FolderStructureBackend(PREDICTIONS).predict(GB1, "protein")

    trajectory = OpenMMBackend().run(structure.pdb, QUICK)

    assert trajectory.ca_angstrom.shape == (4, len(GB1), 3)
    assert trajectory.ca_angstrom.max() < 1e4  # finite and sane
    print("\nplatform:", trajectory.meta["platform"], "| atoms:", trajectory.meta["n_atoms"])
    print("speed:", trajectory.meta["ns_per_day"], "ns/day (very rough: the run is tiny)")


def test_openmm_through_the_graph():
    require_real_md()
    wt = sequence_feature("gb1", GB1, "protein")
    fold = structure_feature("fold", wt, FolderStructureBackend(PREDICTIONS))
    md = md_feature("md", fold, OpenMMBackend(), QUICK)

    result = md.evaluate()
    assert result.fidelity == "openmm-amber14"
    assert len(result.value.rmsf_angstrom) == len(GB1)
    assert 0.0 <= result.uncertainty <= 1.0
    print("\nmean RMSF (A):", round(result.value.mean_rmsf, 2), "| uncertainty:", round(result.uncertainty, 2))

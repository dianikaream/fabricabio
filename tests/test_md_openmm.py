"""Runs REAL molecular dynamics, so it is skipped unless you ask for it:

    FABRICABIO_RUN_MD=1 pytest tests/test_md_openmm.py -s

It needs OpenMM, PDBFixer and the stored GB1 prediction in ./predictions.
Expect a minute or two: most of the time is system setup, not the 20 ps run.
"""

import os
from pathlib import Path

import numpy as np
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
    assert trajectory.amide_n.shape == trajectory.amide_h.shape == (4, len(GB1), 3)
    has_amide = np.isfinite(trajectory.amide_h[0]).all(axis=1)
    assert has_amide.sum() >= len(GB1) - 3  # all but the N-terminus (and any prolines)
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
    s2 = [v for v in result.value.s2_nh if v is not None]
    assert len(s2) >= len(GB1) - 3 and all(0.0 <= v <= 1.0 for v in s2)
    print("mean N-H S2:", round(sum(s2) / len(s2), 2), "(a 20 ps run, so expect values near 1)")
    print("\nmean RMSF (A):", round(result.value.mean_rmsf, 2), "| uncertainty:", round(result.uncertainty, 2))


def test_openmm_resumes_after_an_interruption(tmp_path):
    require_real_md()
    pdb = FolderStructureBackend(PREDICTIONS).predict(GB1, "protein").pdb

    first = OpenMMBackend(checkpoint_dir=tmp_path, checkpoint_every=2)
    first._crash_after_frames = 3  # die after frame 3; the last save was at frame 2
    with pytest.raises(RuntimeError):
        first.run(pdb, QUICK)

    (folder,) = [p for p in tmp_path.iterdir() if p.is_dir()]
    with np.load(folder / "frames.npz") as saved:
        saved_ca = saved["ca"][:2]

    second = OpenMMBackend(checkpoint_dir=tmp_path, checkpoint_every=2)
    trajectory = second.run(pdb, QUICK)

    assert trajectory.meta["resumed_from_frame"] == 2
    assert trajectory.ca_angstrom.shape == (4, len(GB1), 3)
    assert np.array_equal(trajectory.ca_angstrom[:2], saved_ca)  # the saved frames were kept
    assert np.isfinite(trajectory.ca_angstrom).all()
    print("\nresumed from frame", trajectory.meta["resumed_from_frame"], "on", trajectory.meta["platform"])

    # A finished run is recoverable from its checkpoint without simulating again.
    again = OpenMMBackend(checkpoint_dir=tmp_path, checkpoint_every=2).run(pdb, QUICK)
    assert again.meta["resumed_from_frame"] == 4
    assert np.array_equal(again.ca_angstrom, trajectory.ca_angstrom)

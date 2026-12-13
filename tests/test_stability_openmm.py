"""Real (OpenMM/PDBFixer) mutant building and LRA rescoring on a static structure.

Slow-ish (~30 s on a CPU), so gated like the MD tests: FABRICABIO_RUN_MD=1.
"""

import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("FABRICABIO_RUN_MD") != "1", reason="set FABRICABIO_RUN_MD=1")

PDB = Path("predictions/7e859d8217104770/model.pdb")


def test_mutate_and_lra_estimate():
    pytest.importorskip("openmm")
    from fabricabio.backends.mutate import mutate_and_relax, pdb_sequence
    from fabricabio.backends.stability_lra import LRAStabilityEstimator

    wt, _ = mutate_and_relax(PDB.read_text(), [], relax=False)
    mut, energy = mutate_and_relax(wt, ["T25A"])
    assert pdb_sequence(mut)[0][24] == "A" and energy is not None
    est = LRAStabilityEstimator(max_frames=1, max_iterations=100)
    r = est.estimate((wt,), (mut,), ["T25A"])
    assert set(r.samples) == {"fold_fwd", "fold_rev", "frag_fwd", "frag_rev"}
    assert abs(r.raw_ddg_kcal) < 200

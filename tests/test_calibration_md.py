"""Calibration pipeline on REAL (tiny) MD, so it is skipped unless you ask for it:

    FABRICABIO_RUN_MD=1 pytest tests/test_calibration_md.py -s

Runs a few picoseconds of GBn2 MD for GB1 wild type and one mutant (two replica seeds
of the wild type), trains the surrogate on one structure, predicts the other, and
checks that the calibration metrics and the replica comparison come out finite and
in range. A plumbing test: picoseconds of MD say nothing about accuracy.
"""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(os.environ.get("FABRICABIO_RUN_MD") != "1",
                                reason="set FABRICABIO_RUN_MD=1 to run real MD")


def test_surrogate_calibration_on_real_md(tmp_path):
    pytest.importorskip("openmm")
    pytest.importorskip("pdbfixer")
    if not (ROOT / "predictions" / "7e859d8217104770" / "model.pdb").exists():
        pytest.skip("GB1 prediction not found in ./predictions")
    sys.path.insert(0, str(ROOT / "scripts"))
    from run_m2_calibration_md import build_nodes, md_settings

    from fabricabio.engine import DiskCache
    from fabricabio.features.surrogate import SurrogateModel, cheap_features
    from fabricabio.fidelity.calibration import calibration_metrics

    cache = DiskCache(tmp_path / "cache")
    params = {"equilibration_ps": 1.0, "production_ps": 4.0, "report_interval_ps": 1.0}
    out = {}
    for variant, seed in (("WT", 0), ("WT", 1), ("T25A", 0)):
        _, gnm, md = build_nodes(variant, md_settings(params, seed), str(ROOT / "predictions"))
        out[(variant, seed)] = (gnm.evaluate(cache).value, md.evaluate(cache).value)

    g_wt, m_wt = out[("WT", 0)]
    g_mut, m_mut = out[("T25A", 0)]
    model = SurrogateModel(n_members=4, seed=0, n_estimators=30).fit(
        cheap_features(g_wt), np.array(m_wt.rmsf_angstrom))
    mean, std, _ = model.predict(cheap_features(g_mut))
    m = calibration_metrics(mean, std, m_mut.rmsf_angstrom)
    assert m.n == 56 and np.isfinite(m.rmse) and m.rmse > 0
    assert 0.0 <= m.frac_within_1sigma <= m.frac_within_2sigma <= 1.0

    replica = np.array(out[("WT", 0)][1].rmsf_angstrom) - np.array(out[("WT", 1)][1].rmsf_angstrom)
    assert np.isfinite(replica).all() and np.abs(replica).max() > 0  # different seeds differ

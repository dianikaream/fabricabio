"""Per-residue allocation and calibrated thresholds through the design layer and the API.

Fake backends only, as in test_adaptive_session.py.
"""

import pytest

from fabricabio.design import DesignError, DesignSession
from fabricabio.engine import DiskCache
from fabricabio.fidelity import Outcome, save_thresholds, thresholds_from_calibration
from fabricabio.fidelity import thresholds as thresholds_module
from fabricabio.gui.server import adaptive_options
from test_adaptive_session import md_calls, server, small_surrogate  # noqa: F401
from test_design import SpyRegistry, call, make_doc

N = 56  # residues of the test sequence


@pytest.fixture
def session(tmp_path, monkeypatch):
    monkeypatch.setenv(thresholds_module.ENV_VAR, "")  # placeholders unless a test sets a file
    reg = SpyRegistry()
    return DesignSession(make_doc(), reg, DiskCache(tmp_path / "cache")), reg


def test_residue_allocation_through_the_session(session):
    s, reg = session
    report = s.run_adaptive(allocation="residue", region_size=14, residue_threshold=0.0,
                            max_md_residues=N + 14, stability=True)
    assert report.allocation == "residue"
    assert report.labels["gb1"] == list(range(N))  # the seed
    assert sum(len(v) for v in report.labels.values()) == N + 14
    by = {c.name: c for c in report.candidates}
    assert by["gb1"].outcome is Outcome.MD_COMPUTED
    partial = [c for c in report.candidates if c.outcome is Outcome.PARTIAL_MD]
    assert len(partial) == 1 and partial[0].residues_md == 14
    # masked executor: the region needed its structure's full MD
    assert md_calls(reg) == 2 and report.masked_full_md == [partial[0].name]
    # ddG needs both full MD results; the masked run made the variant's full MD available
    assert s.run.adaptive["allocation"] == "residue"
    assert s.run.adaptive["residue_counts"]["region_md_calls"] == 1


def test_session_default_policy_reads_the_calibrated_file(tmp_path, monkeypatch):
    calib = {"thresholds": {"tolerance_angstrom": 0.15, "per_structure_accept": {
        "threshold": None, "tolerance": 0.15, "covered": 0, "n": 3,
        "observed_error_below": None, "rule": "r"}, "per_residue_std": {
        "threshold": 10.0, "tolerance": 0.15, "covered": 9, "n": 9,
        "observed_error_below": 0.1, "rule": "r"}}}
    f = save_thresholds(thresholds_from_calibration(calib), tmp_path / "t.json")
    monkeypatch.setenv(thresholds_module.ENV_VAR, str(f))
    reg = SpyRegistry()
    s = DesignSession(make_doc(), reg, DiskCache(tmp_path / "cache"))
    report = s.run_adaptive(allocation="residue", region_size=14)
    assert report.policy == "threshold-calibrated(residue_std_angstrom)"
    assert report.settings["residue_threshold_angstrom"] == 10.0
    # a 10 A std threshold accepts every region: only the seed ran MD
    assert md_calls(reg) == 1 and report.residue_counts()["regions_md"] == N // 14
    # the structure mode keeps the placeholder per-structure thresholds (accept not
    # calibrated), so it behaves exactly as before
    reg2 = SpyRegistry()
    s2 = DesignSession(make_doc(), reg2, DiskCache(tmp_path / "cache2"))
    assert s2.run_adaptive().counts()["md_calls"] == 3 and md_calls(reg2) == 3
    # a broken file is an error, not a silent fallback
    monkeypatch.setenv(thresholds_module.ENV_VAR, str(tmp_path / "missing.json"))
    s3 = DesignSession(make_doc(), SpyRegistry(), DiskCache(tmp_path / "cache3"))
    with pytest.raises(DesignError, match="calibrated thresholds"):
        s3.run_adaptive()
    assert not s3.run.running


def test_session_validates_residue_options(session):
    s, reg = session
    for bad in ({"allocation": "atom"}, {"allocation": "residue", "region_size": 0},
                {"allocation": "residue", "max_md_residues": -3},
                {"allocation": "residue", "residue_threshold": -0.1},
                {"allocation": "residue", "residue_threshold": True},
                {"max_md_residues": 10}, {"residue_threshold": 0.1}):
        with pytest.raises(DesignError):
            s.run_adaptive(**bad)
    assert reg.calls() == (0, 0, 0, 0) and not s.run.running


def test_adaptive_options_parse_residue_settings():
    policy, opts = adaptive_options({"allocation": "residue", "region_size": 4,
                                     "max_md_residues": 100, "residue_threshold": "0.2"})
    assert policy is None
    assert opts == {"allocation": "residue", "region_size": 4, "max_md_residues": 100,
                    "residue_threshold": 0.2}
    with pytest.raises(DesignError):
        adaptive_options({"allocation": "everything"})
    with pytest.raises(DesignError):
        adaptive_options({"residue_threshold": "abc"})


def test_api_residue_allocation(server, monkeypatch):  # noqa: F811
    monkeypatch.setenv(thresholds_module.ENV_VAR, "")
    base, reg = server
    body = {"adaptive": {"allocation": "residue", "region_size": 14, "residue_threshold": 0.0,
                         "max_md_residues": N + 28}, "wait": True}
    status, r = call(base, "/api/execute", body)
    assert status == 200 and r["state"]["run"]["failed"] == {}
    a = r["state"]["run"]["adaptive"]
    assert a["allocation"] == "residue" and a["residue_counts"]["md_residues_computed"] == N + 28
    status, r = call(base, "/api/execute", {"adaptive": {"allocation": "residue",
                                                         "region_size": 0}, "wait": True})
    assert status == 400 and "region_size" in r["error"]

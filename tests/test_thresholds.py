"""Calibrated thresholds (fidelity/thresholds.py): calibration output -> ThresholdPolicy."""

import json
from pathlib import Path

import pytest

from fabricabio.fidelity import (
    CalibratedThresholds,
    ThresholdPolicy,
    default_policy,
    default_thresholds,
    load_thresholds,
    placeholder_thresholds,
    save_thresholds,
    suggest_accept_threshold,
    suggest_std_threshold,
    thresholds_from_calibration,
)
from fabricabio.fidelity import thresholds as thresholds_module

REPO = Path(__file__).resolve().parent.parent


def calibration(accept=None, residue=0.19, tol=0.15):
    def sug(t):
        return {"threshold": t, "tolerance": tol, "covered": 0 if t is None else 5, "n": 12,
                "observed_error_below": None if t is None else 0.1, "rule": "r"}

    return {"thresholds": {"tolerance_angstrom": tol, "tolerance_source": "replicas",
                           "per_structure_accept": sug(accept), "per_residue_std": sug(residue)}}


def test_placeholders_are_the_documented_fallback():
    th = placeholder_thresholds()
    assert (th.accept.value, th.refine.value, th.structure_unreliable.value) == (0.2, 0.6, 0.5)
    assert th.residue_std_angstrom.value is None and not th.any_calibrated
    p = th.policy()
    assert isinstance(p, ThresholdPolicy) and p.name == "threshold-placeholder"
    assert p.residue_std_angstrom is None and p.thresholds is th


def test_no_qualifying_accept_level_keeps_the_placeholder_with_the_reason():
    th = thresholds_from_calibration(calibration(accept=None, residue=0.19), source="x.json")
    assert th.accept.value == 0.2 and not th.accept.calibrated
    assert "no per-structure score level" in th.accept.source
    assert th.accept.evidence["n"] == 12
    assert th.residue_std_angstrom.value == 0.19 and th.residue_std_angstrom.calibrated
    p = th.policy()
    assert p.accept == 0.2 and p.refine == 0.6 and p.residue_std_angstrom == 0.19
    assert p.name == "threshold-calibrated(residue_std_angstrom)"
    assert th.provenance["tolerance_angstrom"] == 0.15 and th.provenance["source"] == "x.json"


def test_calibrated_accept_is_applied_unless_it_breaks_the_ordering():
    th = thresholds_from_calibration(calibration(accept=0.35, residue=None))
    assert th.accept.value == 0.35 and th.accept.calibrated
    assert th.residue_std_angstrom.value is None and not th.residue_std_angstrom.calibrated
    assert th.policy().accept == 0.35 and "accept" in th.policy().name
    too_high = thresholds_from_calibration(calibration(accept=0.8))
    assert too_high.accept.value == 0.2 and "exceeds refine" in too_high.accept.source
    # the whole file or only its thresholds section both work
    assert thresholds_from_calibration(calibration(0.3)["thresholds"]).accept.value == 0.3
    with pytest.raises(ValueError):
        thresholds_from_calibration({"thresholds": {}})


def test_from_the_calibration_functions_themselves():
    std = [0.05 * i for i in range(1, 21)]
    err = [0.01] * 15 + [1.0] * 5
    scores = [0.1, 0.2, 0.3, 0.4]
    errors = [0.05, 0.08, 0.5, 0.6]
    calib = {"thresholds": {
        "tolerance_angstrom": 0.1,
        "per_residue_std": suggest_std_threshold(std, err, 0.1).to_dict(),
        "per_structure_accept": suggest_accept_threshold(scores, errors, 0.1).to_dict()}}
    th = thresholds_from_calibration(calib)
    assert th.accept.value == pytest.approx(0.2) and th.accept.calibrated
    assert th.residue_std_angstrom.calibrated and th.residue_std_angstrom.value > 0


def test_save_load_roundtrip_and_schema(tmp_path):
    th = thresholds_from_calibration(calibration(accept=0.3, residue=0.2))
    path = save_thresholds(th, tmp_path / "sub" / "t.json")
    back = load_thresholds(path)
    assert back == th and isinstance(back, CalibratedThresholds)
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"schema": "nope"}))
    with pytest.raises(ValueError, match="schema"):
        load_thresholds(bad)
    d = th.to_dict()
    d["accept"]["value"] = 0.9  # accept > refine: rejected on load
    bad.write_text(json.dumps(d))
    with pytest.raises(ValueError):
        load_thresholds(bad)


def test_default_policy_lookup_order(tmp_path, monkeypatch):
    th = thresholds_from_calibration(calibration(accept=0.3, residue=0.2))
    f = save_thresholds(th, tmp_path / "t.json")
    # explicit path
    assert default_policy(f).accept == 0.3
    # environment variable
    monkeypatch.setenv(thresholds_module.ENV_VAR, str(f))
    assert default_thresholds() == th
    # empty environment variable: no file, placeholders
    monkeypatch.setenv(thresholds_module.ENV_VAR, "")
    assert default_policy().name == "threshold-placeholder"
    # an explicit file that does not exist is an error, not a silent fallback
    monkeypatch.setenv(thresholds_module.ENV_VAR, str(tmp_path / "missing.json"))
    with pytest.raises(OSError):
        default_policy()
    # no env var: the repo default file if present, else placeholders
    monkeypatch.delenv(thresholds_module.ENV_VAR)
    monkeypatch.setattr(thresholds_module, "DEFAULT_PATH", tmp_path / "absent.json")
    assert default_policy().name == "threshold-placeholder"
    monkeypatch.setattr(thresholds_module, "DEFAULT_PATH", f)
    assert default_policy().accept == 0.3


def test_repo_thresholds_file_matches_the_calibration_report():
    path = REPO / "validation" / "calibrated_thresholds.json"
    calib = REPO / "validation" / "m2_calibration.json"
    if not path.is_file() or not calib.is_file():
        pytest.skip("validation outputs not present")
    stored = load_thresholds(path)
    fresh = thresholds_from_calibration(json.loads(calib.read_text()),
                                        source="validation/m2_calibration.json")
    assert stored.to_dict() == fresh.to_dict()
    # per-structure thresholds stay the placeholders: the calibration found no level
    assert stored.accept.value == 0.2 and not stored.accept.calibrated


def test_policy_validates_residue_threshold():
    with pytest.raises(ValueError):
        ThresholdPolicy(residue_std_angstrom=-1.0)
    assert ThresholdPolicy(residue_std_angstrom=0.1).residue_std_angstrom == 0.1

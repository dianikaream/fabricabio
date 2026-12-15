"""Calibration module (fidelity/calibration.py) on synthetic data: fast, no MD."""

import numpy as np
import pytest

from fabricabio.fidelity.calibration import (
    GAUSSIAN_1SIGMA,
    GAUSSIAN_2SIGMA,
    calibration_metrics,
    pearson,
    reliability_bins,
    spearman,
    std_scale_factor,
    suggest_accept_threshold,
    suggest_std_threshold,
)


def _gaussian(n=20000, scale=1.0, seed=0):
    rng = np.random.default_rng(seed)
    std = rng.uniform(0.1, 1.0, n)
    predicted = rng.normal(0.0, 2.0, n)
    observed = predicted + rng.normal(0.0, 1.0, n) * std * scale
    return predicted, std, observed


def test_calibrated_errors_cover_like_a_gaussian():
    m = calibration_metrics(*_gaussian())
    assert m.frac_within_1sigma == pytest.approx(GAUSSIAN_1SIGMA, abs=0.01)
    assert m.frac_within_2sigma == pytest.approx(GAUSSIAN_2SIGMA, abs=0.01)
    assert m.z_std == pytest.approx(1.0, abs=0.03)
    assert m.rms_error_over_std == pytest.approx(1.0, abs=0.03)
    assert m.scale_factor_68 == pytest.approx(1.0, abs=0.03)
    assert abs(m.z_mean) < 0.03
    assert m.verdict == "roughly calibrated at 1 sigma"
    # larger std really does mean larger errors here
    assert m.std_error_spearman > 0.2
    assert m.n == 20000


def test_overconfident_and_underconfident_are_detected():
    over = calibration_metrics(*_gaussian(scale=3.0))
    under = calibration_metrics(*_gaussian(scale=0.3))
    assert over.frac_within_1sigma < 0.4 and over.z_std == pytest.approx(3.0, rel=0.05)
    assert over.scale_factor_68 == pytest.approx(3.0, rel=0.05)
    assert over.verdict.startswith("overconfident")
    assert under.frac_within_1sigma > 0.99 and under.verdict.startswith("underconfident")


def test_reliability_bins_track_the_std():
    p, s, o = _gaussian()
    bins = reliability_bins(s, o - p, n_bins=4)
    assert len(bins) == 4 and sum(b.count for b in bins) == len(s)
    for b in bins:
        assert b.observed_rmse == pytest.approx(b.rms_std, rel=0.08)
    assert [b.mean_std for b in bins] == sorted(b.mean_std for b in bins)


def test_accuracy_numbers_and_correlations():
    predicted = [1.0, 2.0, 3.0, 4.0]
    observed = [1.5, 2.5, 3.5, 4.5]
    m = calibration_metrics(predicted, [0.5] * 4, observed)
    assert m.rmse == pytest.approx(0.5) and m.mae == pytest.approx(0.5)
    assert m.bias == pytest.approx(-0.5)
    assert m.pearson == pytest.approx(1.0) and m.spearman == pytest.approx(1.0)
    assert m.frac_within_1sigma == 1.0  # |error| == std counts as within
    assert m.std_error_spearman is None  # constant std
    assert pearson([1, 1, 1], [1, 2, 3]) is None
    assert spearman([1, 2, 2, 3], [10, 20, 20, 30]) == pytest.approx(1.0)


def test_scale_factor_recalibrates():
    p, s, o = _gaussian(scale=2.0, seed=3)
    k = std_scale_factor(p, s, o)
    fixed = calibration_metrics(p, s * k, o)
    assert fixed.frac_within_1sigma == pytest.approx(GAUSSIAN_1SIGMA, abs=0.005)


def test_std_threshold_finds_the_level_where_error_stays_within_tolerance():
    std = np.linspace(0.1, 1.0, 100)
    error = std.copy()  # error grows with std
    s = suggest_std_threshold(std, error, tolerance=0.5)
    covered = std[std <= s.threshold]
    assert np.sqrt(np.mean(covered**2)) <= 0.5
    assert s.covered == len(covered) and 0 < s.coverage < 1
    nxt = std[std > s.threshold][0]
    assert np.sqrt(np.mean(std[std <= nxt] ** 2)) > 0.5  # one more step breaks it
    assert s.observed_error_below <= 0.5


def test_std_threshold_none_when_nothing_qualifies_and_min_count():
    std = np.linspace(0.1, 1.0, 50)
    assert suggest_std_threshold(std, np.full(50, 5.0), tolerance=1.0).threshold is None
    few = suggest_std_threshold(std, np.r_[np.zeros(3), np.full(47, 5.0)], 1.0, min_count=5)
    assert few.threshold is None and few.covered == 0


def test_accept_threshold_is_strict_about_every_node_below_it():
    scores = [0.1, 0.2, 0.3, 0.4, 0.5]
    errors = [0.1, 0.2, 0.9, 0.1, 0.1]
    s = suggest_accept_threshold(scores, errors, tolerance=0.5)
    assert s.threshold == pytest.approx(0.2) and s.covered == 2
    assert suggest_accept_threshold(scores, [0.9] * 5, 0.5).threshold is None
    assert suggest_accept_threshold(scores, [0.1] * 5, 0.5).threshold == pytest.approx(0.5)


def test_input_validation():
    with pytest.raises(ValueError):
        calibration_metrics([1, 2], [1, 0], [1, 2])  # std must be positive
    with pytest.raises(ValueError):
        calibration_metrics([1, 2], [1], [1, 2])
    with pytest.raises(ValueError):
        calibration_metrics([1, np.nan], [1, 1], [1, 2])
    with pytest.raises(ValueError):
        suggest_std_threshold([1, 2], [1, 2], tolerance=0)
    with pytest.raises(ValueError):
        reliability_bins([1, 2], [1, 2], n_bins=0)
    d = calibration_metrics([1.0, 2.0, 3.0], [1.0, 1.0, 1.0], [1.0, 2.5, 2.0]).to_dict()
    assert d["gaussian_reference"]["within_1sigma"] == pytest.approx(GAUSSIAN_1SIGMA)
    assert "verdict" in d and len(d["reliability"]) == 3

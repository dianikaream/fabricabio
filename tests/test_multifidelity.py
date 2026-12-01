import numpy as np
import pytest

from fabricabio.engine import DiskCache, Feature, Result
from fabricabio.features.gnm import GNMData
from fabricabio.features.md import MDData
from fabricabio.features.multifidelity import TwoFidelityModel, multifidelity_feature

N = 40
POSITION = np.linspace(0.0, 1.0, N)
LOW = 0.3 + 1.2 * POSITION**2 + 0.1 * np.sin(9 * POSITION)  # cheap profile
DELTA = 0.25 * np.sin(5 * POSITION)  # the smooth discrepancy to be learned
HIGH = 2.0 * LOW + DELTA  # "expensive" profile


def truth(low):
    return 2.0 * low + DELTA


# -- the model -------------------------------------------------------------------------------


def test_model_reproduces_the_training_data_with_tiny_uncertainty():
    rng = np.random.default_rng(0)
    model = TwoFidelityModel().fit(POSITION, LOW, HIGH + rng.normal(0, 0.01, N))
    mean, std = model.predict(POSITION, LOW)
    assert np.max(np.abs(mean - HIGH)) < 0.05
    assert np.max(std) < 0.02


def test_model_tracks_a_mildly_changed_cheap_profile():
    model = TwoFidelityModel().fit(POSITION, LOW, HIGH)
    perturbed = LOW + np.random.default_rng(1).normal(0, 0.02, N)
    mean, std = model.predict(POSITION, perturbed)
    assert np.max(np.abs(mean - truth(perturbed))) < 0.06
    assert np.max(std) < 0.02


def test_uncertainty_grows_when_the_cheap_value_is_unlike_the_training_data():
    model = TwoFidelityModel().fit(POSITION, LOW, HIGH)
    odd = LOW.copy()
    odd[[5, 20, 33]] = [3.0, 4.0, -1.5]
    _, std = model.predict(POSITION, odd)
    ordinary = np.delete(std, [5, 20, 33]).max()
    assert std[[5, 20, 33]].min() > 10 * ordinary


def test_a_constant_cheap_layer_falls_back_to_the_discrepancy_alone():
    model = TwoFidelityModel().fit(POSITION, np.ones(N), HIGH)
    assert model.rho == 0.0
    mean, _ = model.predict(POSITION, np.ones(N))
    assert np.max(np.abs(mean - HIGH)) < 0.05


@pytest.mark.parametrize("kwargs", [{"length_scale": 0.0}, {"noise": 0.0}])
def test_model_rejects_bad_settings(kwargs):
    with pytest.raises(ValueError):
        TwoFidelityModel(**kwargs)


def test_model_needs_enough_matching_data():
    with pytest.raises(ValueError):
        TwoFidelityModel().fit(POSITION[:4], LOW[:4], HIGH[:4])
    with pytest.raises(ValueError):
        TwoFidelityModel().fit(POSITION, LOW, HIGH[:-1])


# -- the node ------------------------------------------------------------------------------------


def gnm_node(name, low, uncertainty=0.4):
    data = GNMData("s", len(low), 7.3, tuple([4] * len(low)), tuple(float(v) ** 2 for v in low))
    # The data is part of the node's parameters, so different data means a different cache key.
    params = {"values": [round(float(v), 9) for v in low]}
    return Feature(name, "gnm_test", lambda p, u: Result(data, uncertainty, "gnm"), params=params)


def md_node(name, rmsf, uncertainty=0.5):
    data = MDData("s", len(rmsf), (1.0, 2.0), (0.1, 0.2), tuple(float(v) for v in rmsf), 0.1, 0.4, 1000.0, "md")
    params = {"values": [round(float(v), 9) for v in rmsf]}
    return Feature(name, "md_test", lambda p, u: Result(data, uncertainty, "md"), params=params)


ODD = LOW.copy()
ODD[[5, 20, 33]] = [3.0, 4.0, 2.5]  # cheap values far above anything in training


def build(target=LOW, threshold_fraction=0.05, **kwargs):
    return multifidelity_feature(
        "mf", gnm_node("lt", LOW), md_node("ht", HIGH), gnm_node("tg", target),
        threshold_fraction=threshold_fraction, **kwargs,
    )


def test_node_predicts_and_flags_only_the_unfamiliar_residues():
    result = build(target=ODD).evaluate()
    data = result.value
    assert result.fidelity == "multifidelity" and data.n_residues == N
    flagged = {i for i, flag in enumerate(data.needs_refinement) if flag}
    assert flagged == {5, 20, 33} and data.n_flagged == 3
    ordinary = [i for i in range(N) if i not in flagged]
    assert max(abs(data.predicted[i] - truth(ODD)[i]) for i in ordinary) < 0.06


def test_node_flags_nothing_for_a_familiar_target():
    assert build().evaluate().value.n_flagged == 0


def test_node_uncertainty_is_at_least_that_of_its_inputs():
    assert build().evaluate().uncertainty >= 0.5  # the MD input's uncertainty


def test_node_rejects_wrong_input_kinds_and_mismatched_lengths():
    with pytest.raises(TypeError):
        multifidelity_feature("mf", md_node("a", HIGH), md_node("b", HIGH), gnm_node("c", LOW)).evaluate()
    with pytest.raises(TypeError):
        multifidelity_feature("mf", gnm_node("a", LOW), gnm_node("b", LOW), gnm_node("c", LOW)).evaluate()
    with pytest.raises(ValueError):
        multifidelity_feature("mf", gnm_node("a", LOW), md_node("b", HIGH), gnm_node("c", LOW[:-1])).evaluate()
    with pytest.raises(ValueError):
        build(threshold_fraction=0.0)


def test_node_key_depends_on_its_settings_and_its_inputs():
    assert build().key() == build().key()
    assert build(threshold_fraction=0.2).key() != build().key()
    assert build(length_scale=2.0).key() != build().key()
    assert build(target=LOW * 1.1).key() != build().key()


def test_node_results_cache_to_disk(tmp_path):
    cache = DiskCache(tmp_path)
    first = build(target=ODD).evaluate(cache)
    second = build(target=ODD).evaluate(cache)
    assert second == first
    assert isinstance(second.value.needs_refinement, tuple)

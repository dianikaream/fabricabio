"""Fast surrogate (Milestone 2): gradient-boosted ensemble on cheap features.

All data here is SYNTHETIC: profiles generated from a known formula, so the
tests check the machinery (fit, predict, uncertainty, out-of-domain handling,
signals, caching, controller interaction), not accuracy on real proteins.
"""

import numpy as np
import pytest

from fabricabio.engine import DiskCache, Feature, Result
from fabricabio.features.gnm import GNMData
from fabricabio.features.md import MDData
from fabricabio.features.surrogate import (
    FEATURE_NAMES,
    GradientBoostedTrees,
    RegressionTree,
    SurrogateData,
    SurrogateModel,
    cheap_features,
    surrogate_feature,
)
from fabricabio.fidelity import (
    SIGNALS_META_KEY,
    Action,
    SignalKind,
    ThresholdPolicy,
    assess,
    signals_from_result,
)


def synthetic_protein(n, seed):
    """A fake GNM profile and the 'MD' RMSF that a known formula assigns to it."""
    rng = np.random.default_rng(seed)
    contacts = rng.integers(4, 12, size=n)
    index = np.arange(n)
    terminal = np.minimum(np.minimum(index, n - 1 - index), 10)
    rel = 1.0 / np.sqrt(contacts) * (1 + 0.6 * np.exp(-terminal / 2.0))
    profile = rel**2
    gnm = GNMData(
        f"p{seed}", n, 7.3, tuple(int(c) for c in contacts), tuple(float(p) for p in profile)
    )
    features = cheap_features(gnm)
    rmsf = 0.3 + 0.8 * features[:, 0] + 0.4 * np.exp(-terminal / 2.0) + rng.normal(0, 0.02, n)
    return gnm, rmsf


def truth_of(gnm):
    f = cheap_features(gnm)
    return 0.3 + 0.8 * f[:, 0] + 0.4 * np.exp(-f[:, 3] / 2.0)


def _md(rmsf):
    rmsf = tuple(float(v) for v in rmsf)
    mean = float(np.mean(rmsf))
    return MDData("s", len(rmsf), (0.0, 1.0), (0.0, 0.1), rmsf, 0.05, mean, 1000.0, "md")


def gnm_node(name, gnm, uncertainty=0.4):
    params = {"profile": [round(p, 9) for p in gnm.profile], "contacts": list(gnm.contacts)}
    return Feature(name, "gnm", lambda p, u: Result(gnm, uncertainty, "gnm"), params=params)


def md_node(name, rmsf, uncertainty=0.1):
    data = _md(rmsf)
    params = {"rmsf": [round(v, 9) for v in data.rmsf_angstrom]}
    return Feature(name, "md", lambda p, u: Result(data, uncertainty, "md"), params=params)


TRAIN = [synthetic_protein(n, seed) for n, seed in ((50, 1), (60, 2), (45, 3))]


def training_pairs():
    return [(gnm_node(f"g{i}", g), md_node(f"m{i}", r)) for i, (g, r) in enumerate(TRAIN)]


def build(target_gnm, **kwargs):
    kwargs.setdefault("n_members", 4)
    kwargs.setdefault("n_estimators", 60)
    return surrogate_feature("sur", training_pairs(), gnm_node("tg", target_gnm), **kwargs)


# -- features and the model ------------------------------------------------------------------


def test_cheap_features_shape_and_scale():
    gnm, _ = TRAIN[0]
    f = cheap_features(gnm)
    assert f.shape == (50, len(FEATURE_NAMES))
    assert f[:, 0].mean() == pytest.approx(1.0)  # GNM profile is scale-free
    assert f[0, 2] == 0.0 and f[-1, 2] == 1.0
    assert f[:, 3].max() == 10 and f[0, 3] == 0
    with pytest.raises(TypeError):
        cheap_features("not a gnm")


def test_tree_fits_a_step_exactly():
    x = np.linspace(0, 1, 40)[:, None]
    y = np.where(x[:, 0] > 0.5, 2.0, -1.0)
    tree = RegressionTree(max_depth=1, min_samples_leaf=2).fit(x, y)
    assert np.allclose(tree.predict(x), y)


def test_boosting_beats_the_mean_on_training_data():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1, (200, 2))
    y = np.sin(4 * x[:, 0]) + x[:, 1] ** 2
    model = GradientBoostedTrees(n_estimators=80).fit(x, y)
    assert np.sqrt(np.mean((model.predict(x) - y) ** 2)) < 0.25 * np.std(y)


@pytest.mark.parametrize(
    "kwargs",
    [{"n_estimators": 0}, {"learning_rate": 0.0}, {"max_depth": 0}, {"subsample": 1.5}],
)
def test_boosting_rejects_bad_settings(kwargs):
    with pytest.raises(ValueError):
        GradientBoostedTrees(**kwargs)


def test_surrogate_model_needs_data_and_members():
    with pytest.raises(ValueError):
        SurrogateModel(n_members=1)
    with pytest.raises(ValueError):
        SurrogateModel().fit(np.zeros((5, 2)), np.zeros(5))
    with pytest.raises(ValueError):
        SurrogateModel().fit(np.zeros((20, 2)), np.full(20, np.nan))


def test_surrogate_model_is_deterministic_for_a_seed():
    x = np.vstack([cheap_features(g) for g, _ in TRAIN])
    y = np.concatenate([r for _, r in TRAIN])
    a = SurrogateModel(n_members=3, n_estimators=30, seed=7).fit(x, y).predict(x)
    b = SurrogateModel(n_members=3, n_estimators=30, seed=7).fit(x, y).predict(x)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_surrogate_model_marks_out_of_domain_rows_with_wide_spread():
    x = np.vstack([cheap_features(g) for g, _ in TRAIN])
    y = np.concatenate([r for _, r in TRAIN])
    model = SurrogateModel(n_members=3, n_estimators=30).fit(x, y)
    odd = x[:3].copy()
    odd[:, 1] = 40.0  # far more contacts than any training residue
    _, std, ood = model.predict(np.vstack([x[:3], odd]))
    assert list(ood) == [False] * 3 + [True] * 3
    assert std[3:].min() >= model.spread > std[:3].max()


# -- the node --------------------------------------------------------------------------------


def test_node_predicts_a_held_out_synthetic_protein_better_than_the_mean():
    target, _ = synthetic_protein(55, 99)
    result = build(target).evaluate()
    data = result.value
    assert isinstance(data, SurrogateData) and result.fidelity == "surrogate"
    assert data.n_residues == 55 and data.n_train == 155 and data.n_train_structures == 3
    truth = truth_of(target)
    error = np.sqrt(np.mean((np.array(data.predicted) - truth) ** 2))
    baseline = np.sqrt(np.mean((np.concatenate([r for _, r in TRAIN]).mean() - truth) ** 2))
    assert error < 0.5 * baseline  # synthetic data only; says nothing about real MD
    assert not any(data.out_of_domain)
    assert result.meta["validated"] is False


def test_node_attaches_a_predictive_spread_signal_that_round_trips():
    target, _ = synthetic_protein(55, 99)
    result = build(target).evaluate()
    (s,) = signals_from_result(result)
    assert s.kind is SignalKind.PREDICTIVE_SPREAD and s.source == "sur"
    assert len(s.per_residue) == 55
    assert s.details["reference_spread"] == pytest.approx(result.meta["reference_spread"])
    # Older cached results without stored signals: derived from the value.
    meta = {k: v for k, v in result.meta.items() if k != SIGNALS_META_KEY}
    (d,) = signals_from_result(Result(result.value, result.uncertainty, "surrogate", meta))
    assert d.value == pytest.approx(s.value) and d.source == "surrogate"


def test_node_flags_out_of_domain_residues_for_md():
    target, _ = synthetic_protein(55, 99)
    contacts = list(target.contacts)
    contacts[10] = contacts[30] = 40
    odd = GNMData("odd", 55, 7.3, tuple(contacts), target.profile)
    data = build(odd, threshold_fraction=10.0).evaluate().value  # threshold alone flags nothing
    assert {i for i, f in enumerate(data.out_of_domain) if f} == {10, 30}
    assert {i for i, f in enumerate(data.needs_refinement) if f} == {10, 30}


def test_node_uncertainty_is_at_least_that_of_its_inputs():
    target, _ = synthetic_protein(55, 99)
    assert build(target).evaluate().uncertainty >= 0.4  # the target gnm's uncertainty


def test_node_rejects_bad_inputs_and_settings():
    target, _ = synthetic_protein(30, 5)
    with pytest.raises(ValueError):
        surrogate_feature("s", [], gnm_node("t", target))
    with pytest.raises(ValueError):
        build(target, threshold_fraction=0.0)
    with pytest.raises(ValueError):
        build(target, n_members=1)
    g, r = TRAIN[0]
    with pytest.raises(TypeError):
        surrogate_feature("s", [(gnm_node("a", g), gnm_node("b", g))], gnm_node("t", target)
                          ).evaluate()
    with pytest.raises(ValueError):
        short = md_node("b", r[:-1])
        surrogate_feature("s", [(gnm_node("a", g), short)], gnm_node("t", target)).evaluate()


def test_node_key_depends_on_settings_training_and_target():
    target, _ = synthetic_protein(30, 5)
    other, _ = synthetic_protein(30, 6)
    assert build(target).key() == build(target).key()
    assert build(target, seed=1).key() != build(target).key()
    assert build(target, threshold_fraction=0.2).key() != build(target).key()
    assert build(other).key() != build(target).key()
    fewer = surrogate_feature("sur", training_pairs()[:2], gnm_node("tg", target),
                              n_members=4, n_estimators=60)
    assert fewer.key() != build(target).key()


def test_node_results_cache_to_disk(tmp_path):
    target, _ = synthetic_protein(30, 5)
    cache = DiskCache(tmp_path)
    first = build(target).evaluate(cache)
    second = build(target).evaluate(cache)
    assert second == first
    assert isinstance(second.value.out_of_domain, tuple)


# -- controller interaction ---------------------------------------------------------------------


def test_controller_uses_a_confident_surrogate_and_runs_md_where_it_is_not():
    target, _ = synthetic_protein(55, 99)
    familiar = build(target)
    familiar.evaluate()
    # The thresholds are placeholders either way; 0.4 suits this synthetic set.
    policy = ThresholdPolicy(accept=0.4)
    (d,) = assess([familiar], policy)
    assert d.action is Action.USE_SURROGATE
    assert d.driver is SignalKind.PREDICTIVE_SPREAD

    contacts = list(target.contacts)
    for i in range(0, 55, 2):
        contacts[i] = 40  # half the protein unlike anything trained on
    odd = build(GNMData("odd", 55, 7.3, tuple(contacts), target.profile))
    odd.evaluate()
    (d,) = assess([odd], policy)
    assert d.action is Action.RUN_MD  # spread is sampling-fixable: more MD, then retrain


def test_controller_still_defers_to_unconverged_training_md():
    from fabricabio.fidelity import md_convergence_signal, signals_to_meta

    target, _ = synthetic_protein(55, 99)
    g, r = TRAIN[0]
    conv = md_convergence_signal({"split_half_rmsd_change": 0.5, "md_uncertainty": 0.5}, 10.0, "md")
    data = _md(r)
    md = Feature("m", "md", lambda p, u: Result(data, 0.5, "md",
                                                 meta={SIGNALS_META_KEY: signals_to_meta([conv])}))
    pairs = training_pairs()[1:] + [(gnm_node("g0", g), md)]
    node = surrogate_feature("sur", pairs, gnm_node("tg", target), n_members=4, n_estimators=60)
    node.evaluate()
    (d,) = assess([node], ThresholdPolicy())
    assert d.action is Action.RUN_MD and d.driver is SignalKind.MD_CONVERGENCE

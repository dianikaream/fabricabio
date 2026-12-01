import pytest

from fabricabio.engine import DiskCache, Feature, Result


def make_node(name, calls, inputs=(), params=None, version="1"):
    """A node that sums upstream values plus params['x'] and records each run."""

    def compute(p, upstream):
        calls.append(name)
        total = sum(r.value for r in upstream) + p.get("x", 0)
        uncertainty = max([r.uncertainty for r in upstream], default=0.0)
        return Result(value=total, uncertainty=uncertainty, fidelity="test")

    return Feature(name, "test", compute, params=params, inputs=inputs, version=version)


def build_chain(calls):
    """a -> b -> c, plus an unrelated node d."""
    a = make_node("a", calls, params={"x": 1})
    b = make_node("b", calls, inputs=[a], params={"x": 10})
    c = make_node("c", calls, inputs=[b], params={"x": 100})
    d = make_node("d", calls, params={"x": 5})
    return a, b, c, d


# -- Result ----------------------------------------------------------------


@pytest.mark.parametrize("bad", [-0.1, 1.1, float("nan")])
def test_result_rejects_out_of_range_uncertainty(bad):
    with pytest.raises(ValueError):
        Result(value=1, uncertainty=bad, fidelity="test")


def test_result_requires_fidelity():
    with pytest.raises(ValueError):
        Result(value=1, uncertainty=0.0, fidelity="")


# -- in-memory behaviour ---------------------------------------------------


def test_evaluate_is_memoized():
    calls = []
    a, b, c, d = build_chain(calls)
    assert c.evaluate().value == 111
    assert c.evaluate().value == 111
    assert calls == ["a", "b", "c"]


def test_edit_invalidates_only_downstream():
    calls = []
    a, b, c, d = build_chain(calls)
    c.evaluate()
    d.evaluate()
    calls.clear()

    a.set_params(x=2)
    assert not a.is_fresh and not b.is_fresh and not c.is_fresh
    assert d.is_fresh

    assert c.evaluate().value == 112
    d.evaluate()
    assert calls == ["a", "b", "c"]  # d was not recomputed


def test_setting_same_value_does_not_invalidate():
    calls = []
    a, b, c, d = build_chain(calls)
    c.evaluate()
    calls.clear()

    a.set_params(x=1)
    assert c.is_fresh
    c.evaluate()
    assert calls == []


def test_uncertainty_propagates_through_compute():
    calls = []
    a = Feature(
        "a", "test", lambda p, u: Result(1, 0.3, "test"), params={}, inputs=[]
    )
    b = make_node("b", calls, inputs=[a])
    assert b.evaluate().uncertainty == 0.3


def test_compute_must_return_result():
    bad = Feature("bad", "test", lambda p, u: 42)
    with pytest.raises(TypeError):
        bad.evaluate()


# -- keys -------------------------------------------------------------------


def test_key_changes_with_params_and_version():
    calls = []
    base = make_node("n", calls, params={"x": 1}).key()
    assert make_node("n", calls, params={"x": 2}).key() != base
    assert make_node("n", calls, params={"x": 1}, version="2").key() != base
    assert make_node("n", calls, params={"x": 1}).key() == base


def test_upstream_change_changes_downstream_key():
    calls = []
    a, b, c, d = build_chain(calls)
    before = c.key()
    a.set_params(x=2)
    assert c.key() != before


# -- disk cache ---------------------------------------------------------------


def test_disk_cache_reused_by_a_fresh_graph(tmp_path):
    cache = DiskCache(tmp_path)

    calls1 = []
    *_, c1, _d1 = build_chain(calls1)
    assert c1.evaluate(cache).value == 111
    assert calls1 == ["a", "b", "c"]

    # A brand-new, identical graph: nothing should run, not even upstream nodes.
    calls2 = []
    *_, c2, _d2 = build_chain(calls2)
    assert c2.evaluate(cache).value == 111
    assert calls2 == []


def test_disk_cache_misses_after_param_change(tmp_path):
    cache = DiskCache(tmp_path)
    calls = []
    a, b, c, d = build_chain(calls)
    c.evaluate(cache)
    calls.clear()

    a.set_params(x=2)
    assert c.evaluate(cache).value == 112
    assert calls == ["a", "b", "c"]


def test_partial_cache_reuse(tmp_path):
    """Editing c's params reuses the cached a and b."""
    cache = DiskCache(tmp_path)
    calls = []
    a, b, c, d = build_chain(calls)
    c.evaluate(cache)
    calls.clear()

    c.set_params(x=200)
    assert c.evaluate(cache).value == 211
    assert calls == ["c"]  # b's result came from memory; only c reran


def test_corrupt_cache_entry_is_recomputed(tmp_path):
    cache = DiskCache(tmp_path)
    calls = []
    a = make_node("a", calls, params={"x": 1})
    a.evaluate(cache)

    cache._manifest_path(a.key()).write_text("{ this is not valid json")

    calls.clear()
    fresh = make_node("a", calls, params={"x": 1})
    assert fresh.evaluate(cache).value == 1
    assert calls == ["a"]

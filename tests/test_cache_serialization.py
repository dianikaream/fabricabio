import json
import pickle
import warnings
from dataclasses import dataclass

import numpy as np
import pytest

from fabricabio.engine import DiskCache, Feature, Result
from fabricabio.engine.serialization import decode, encode
from fabricabio.features import SequenceData
from fabricabio.features.gnm import GNMData
from fabricabio.features.md import MDData
from fabricabio.features.multifidelity import MultiFidelityData
from fabricabio.features.structure import StructureData

KEY = "ab" + "0" * 62


def roundtrip(tmp_path, result, key=KEY):
    cache = DiskCache(tmp_path)
    cache.put(key, result)
    return cache.get(key)


# -- every real result type survives a round trip -----------------------------------------


@pytest.mark.parametrize(
    "value",
    [
        SequenceData("p1", "protein", "MKTAYIAKQR"),
        StructureData("p1", "ATOM  ...\nEND\n", (91.5, 80.0, 95.25), "boltz"),
        MDData("p1", 3, (10.0, 20.0), (0.1, 0.2), (0.3, 0.5, 0.4), 0.15, 0.4, 1000.0, "openmm", (0.9, None, 0.8)),
        GNMData("p1", 3, 7.3, (2, 4, 2), (1.2, 0.6, 1.2)),
        MultiFidelityData(3, (0.5, 0.6, 0.7), (0.01, 0.02, 0.2), (False, False, True), 1.5, 0.1, 1),
    ],
)
def test_every_result_type_round_trips_exactly(value, tmp_path):
    original = Result(value=value, uncertainty=0.25, fidelity="test", meta={"seed": 0, "note": "x"})
    assert roundtrip(tmp_path, original) == original


def test_types_are_preserved_not_just_values(tmp_path):
    meta = {"t": (1, 2), "l": [1, 2], "none": None, "flag": True, "n": 3, "x": 0.5, "nested": {"a": (None, 1.5)}}
    loaded = roundtrip(tmp_path, Result(1, 0.0, "t", meta=meta))
    assert loaded.meta == meta
    assert isinstance(loaded.meta["t"], tuple) and isinstance(loaded.meta["l"], list)
    assert loaded.meta["flag"] is True and isinstance(loaded.meta["n"], int)


def test_numpy_arrays_and_scalars_round_trip(tmp_path):
    meta = {"profile": np.linspace(0.0, 1.0, 7), "counts": np.arange(5), "scalar": np.float64(2.5)}
    loaded = roundtrip(tmp_path, Result(1, 0.0, "t", meta=meta))
    assert np.allclose(loaded.meta["profile"], meta["profile"])
    assert loaded.meta["counts"].dtype.kind == "i" and list(loaded.meta["counts"]) == [0, 1, 2, 3, 4]
    assert loaded.meta["scalar"] == 2.5


def test_entries_are_plain_json_and_npz_never_pickle(tmp_path):
    cache = DiskCache(tmp_path)
    cache.put(KEY, Result(1, 0.0, "t", meta={"a": np.arange(3)}))
    entry = tmp_path / KEY[:2] / KEY
    assert sorted(p.name for p in entry.iterdir()) == ["arrays.npz", "manifest.json"]
    assert json.loads((entry / "manifest.json").read_text())["format"] == 1
    assert not list(tmp_path.rglob("*.pkl"))
    assert not list(tmp_path.rglob(".tmp-*"))  # no half-written leftovers


def test_put_is_idempotent_and_contains_works(tmp_path):
    cache = DiskCache(tmp_path)
    assert KEY not in cache
    cache.put(KEY, Result(1, 0.0, "t"))
    cache.put(KEY, Result(1, 0.0, "t"))
    assert KEY in cache


# -- what must be refused ----------------------------------------------------------------------


def test_unsupported_values_are_refused_not_pickled(tmp_path):
    cache = DiskCache(tmp_path)
    with pytest.raises(TypeError):
        cache.put(KEY, Result(object(), 0.0, "t"))
    with pytest.raises(TypeError):
        cache.put(KEY, Result(1, 0.0, "t", meta={"bad": np.array([object()], dtype=object)}))
    with pytest.raises(TypeError):
        cache.put(KEY, Result(1, 0.0, "t", meta={"d": {1: "non-string key"}}))
    assert KEY not in cache


@dataclass(frozen=True)
class NotOurs:  # defined in the test module, outside the fabricabio package
    x: int = 1


def test_dataclasses_from_outside_the_package_are_refused():
    with pytest.raises(TypeError):
        encode(NotOurs(), {})


@pytest.mark.parametrize("name", ["os:system", "builtins:eval", "fabricabio:x", "fabricabio.engine.result:Result.__init__"])
def test_loading_refuses_types_outside_the_allowed_set(name):
    with pytest.raises(ValueError):
        decode({"__dc__": name, "fields": {}}, {})


def test_loading_refuses_non_dataclasses_even_inside_the_package():
    with pytest.raises(ValueError):
        decode({"__dc__": "fabricabio.engine.cache:json", "fields": {}}, {})
    with pytest.raises(ValueError):
        decode({"unknown": 1}, {})


def test_a_tampered_manifest_is_a_cache_miss_not_code_execution(tmp_path):
    cache = DiskCache(tmp_path)
    cache.put(KEY, Result(1, 0.0, "t"))
    manifest = tmp_path / KEY[:2] / KEY / "manifest.json"
    manifest.write_text(json.dumps({"format": 1, "value": {"__dc__": "os:system", "fields": {"command": "echo hi"}}}))
    assert cache.get(KEY) is None


@pytest.mark.parametrize("damage", ["manifest", "arrays", "both-missing"])
def test_damaged_entries_are_misses(damage, tmp_path):
    cache = DiskCache(tmp_path)
    cache.put(KEY, Result(1, 0.0, "t", meta={"a": np.arange(3)}))
    entry = tmp_path / KEY[:2] / KEY
    if damage == "manifest":
        (entry / "manifest.json").write_text("{ not json")
    elif damage == "arrays":
        (entry / "arrays.npz").write_bytes(b"garbage")
    else:
        (entry / "manifest.json").unlink()
        (entry / "arrays.npz").unlink()
    assert cache.get(KEY) is None


# -- the graph keeps working around the cache ---------------------------------------------------


def test_an_uncacheable_result_is_returned_with_a_warning_not_lost(tmp_path):
    node = Feature("odd", "test", lambda p, u: Result(object(), 0.0, "test"))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = node.evaluate(DiskCache(tmp_path))
    assert result.fidelity == "test"
    assert any("not cached" in str(w.message) for w in caught)


# -- migrating an old pickle cache ---------------------------------------------------------------


def test_legacy_pickle_entries_can_be_migrated(tmp_path):
    original = Result(SequenceData("p1", "protein", "MKT"), 0.0, "exact", meta={"a": (1, 2)})
    legacy = tmp_path / KEY[:2] / f"{KEY}.pkl"
    legacy.parent.mkdir(parents=True)
    legacy.write_bytes(pickle.dumps(original))
    bad_key = "cd" + "1" * 62
    (tmp_path / "cd").mkdir()
    (tmp_path / "cd" / f"{bad_key}.pkl").write_bytes(b"not a pickle")

    cache = DiskCache(tmp_path)
    assert cache.get(KEY) is None  # the safe cache never reads pickles
    assert cache.migrate_legacy() == {"migrated": 1, "skipped": 0, "failed": 1}
    assert cache.get(KEY) == original
    assert cache.migrate_legacy() == {"migrated": 0, "skipped": 1, "failed": 1}
    assert legacy.exists()  # originals are left alone

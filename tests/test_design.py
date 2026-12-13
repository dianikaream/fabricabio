"""Design layer: editing never computes, execute computes only what is dirty."""

import json
import threading
import urllib.error
import urllib.request

import pytest

from fabricabio.backends.fake import FakeStructureBackend
from fabricabio.backends.md_fake import FakeMDBackend
from fabricabio.backends.mutate_fake import FakeMutantBuilder
from fabricabio.backends.stability_fake import FakeStabilityEstimator
from fabricabio.design import (
    BackendRegistry,
    DesignDocument,
    DesignError,
    DesignSession,
    MDSpec,
    StabilitySpec,
    StructureSpec,
    Target,
    Variant,
)
from fabricabio.design.views import node_view, preview
from fabricabio.engine import DiskCache
from fabricabio.gui.server import Workspace, make_server

SEQ = "MTYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNGVDGEWTYDDATKTFTVTE"


class SpyRegistry(BackendRegistry):
    """Hands out one shared fake backend of each kind, so tests can count calls."""

    def __init__(self):
        super().__init__(".")
        self.fold = FakeStructureBackend()
        self.builder = FakeMutantBuilder()
        self.md_backend = FakeMDBackend(n_snapshots=4)
        self.estimator = FakeStabilityEstimator()

    def structure(self, spec):
        return self.fold

    def mutant_builder(self, spec):
        return self.builder

    def md(self, spec):
        return self.md_backend

    def stability(self, spec):
        return self.estimator

    def calls(self):
        return (len(self.fold.calls), len(self.builder.calls), len(self.md_backend.calls),
                len(self.estimator.calls))


def make_doc(**kw):
    base = dict(
        name="test",
        target=Target("gb1", SEQ),
        structure=StructureSpec(backend="fake", mutant_builder="fake"),
        variants=(Variant("T25A", ("T25A",)), Variant("L5A", ("L5A",))),
        md=MDSpec(backend="fake", production_ps=8.0, report_interval_ps=1.0, snapshots=4),
        stability=StabilitySpec(estimator="fake"),
    )
    base.update(kw)
    return DesignDocument(**base)


@pytest.fixture
def session(tmp_path):
    reg = SpyRegistry()
    return DesignSession(make_doc(), reg, DiskCache(tmp_path / "cache")), reg


def statuses(s):
    """Statuses of the nodes that can compute (scale levels without a model are separate)."""
    return {n["name"]: n["status"] for n in s.status() if n["status"] != "not_modeled"}


# -- document --------------------------------------------------------------------


def test_round_trip_through_file(tmp_path):
    doc = make_doc().validated()
    path = doc.save(tmp_path / "d.json")
    again = DesignDocument.load(path)
    assert again == doc
    assert json.loads(path.read_text())["schema"] == "fabricabio.design/1"


def test_shipped_designs_load():
    for name in ("designs/gb1_demo.json", "designs/gb1_t25a.json"):
        assert DesignDocument.load(name).target.sequence == SEQ


def test_mutations_canonicalized_and_checked_against_target():
    doc = make_doc(variants=(Variant("double", ("L5A", "T2A")),)).validated()
    assert doc.variants[0].mutations == ("T2A", "L5A")
    with pytest.raises(DesignError, match="did you mean L5T"):
        make_doc(variants=(Variant("bad", ("A5T",)),)).validated()
    with pytest.raises(DesignError, match="beyond"):
        make_doc(variants=(Variant("bad", ("T99A",)),)).validated()
    with pytest.raises(DesignError, match="duplicate"):
        make_doc(variants=(Variant("x", ("T2A",)), Variant("x", ("L5A",)))).validated()


def test_bad_settings_rejected():
    with pytest.raises(DesignError, match="stability needs MD"):
        make_doc(md=MDSpec(enabled=False)).validated()
    with pytest.raises(DesignError, match="md settings"):
        make_doc(md=MDSpec(production_ps=2.0, report_interval_ps=1.0)).validated()
    with pytest.raises(DesignError, match="schema"):
        DesignDocument.from_dict({"schema": "other/9"})


# -- laziness ---------------------------------------------------------------------


def test_building_and_editing_never_calls_backends(session):
    s, reg = session
    assert set(statuses(s).values()) == {"not_computed"}
    s.apply({"op": "add_variant", "name": "K10A", "mutations": ["K10A"]})
    s.apply({"op": "update_variant", "name": "T25A", "mutations": ["T25G"]})
    s.apply({"op": "set_md", "production_ps": 16.0})
    s.apply({"op": "set_target", "sequence": SEQ[:-1] + "A"})
    s.undo()
    s.redo()
    s.apply({"op": "remove_variant", "name": "L5A"})
    preview(s)
    for name in s.nodes:
        node_view(s, name)
    assert reg.calls() == (0, 0, 0, 0)


def test_execute_computes_everything_once_then_reuses(session):
    s, reg = session
    run = s.execute()
    assert not run.failed
    # one WT fold, two mutant rebuilds, WT + 2 mutant MD runs, 2 stability estimates
    assert reg.calls() == (1, 2, 3, 2)
    assert set(statuses(s).values()) == {"computed"}
    again = s.execute()
    assert again.computed == []
    assert reg.calls() == (1, 2, 3, 2)


def test_edit_recomputes_only_dirty_nodes(session):
    s, reg = session
    s.execute()
    s.apply({"op": "update_variant", "name": "T25A", "mutations": ["T25G"]})
    st = statuses(s)
    assert st["T25A/stability"] == "stale" and st["T25A/structure"] == "stale"
    assert st["L5A/stability"] == "computed" and st["gb1/md"] == "computed"
    assert reg.calls() == (1, 2, 3, 2)  # marking stale computed nothing
    run = s.execute()
    assert sorted(run.computed) == sorted(
        ["T25A/sequence", "T25A/structure", "T25A/md", "T25A/stability"])
    assert reg.calls() == (1, 3, 4, 3)


def test_execute_only_requested_targets(session):
    s, reg = session
    run = s.execute(["gb1/structure"])
    assert run.computed == ["gb1/sequence", "gb1/structure"]
    assert reg.calls() == (1, 0, 0, 0)
    assert statuses(s)["T25A/md"] == "not_computed"


def test_undo_restores_computed_state_without_work(session):
    s, reg = session
    s.execute()
    s.apply({"op": "set_md", "seed": 7})
    assert statuses(s)["gb1/md"] == "stale"
    s.undo()
    assert statuses(s)["gb1/md"] == "computed"
    assert reg.calls() == (1, 2, 3, 2)


def test_new_session_reuses_disk_cache(tmp_path):
    reg = SpyRegistry()
    DesignSession(make_doc(), reg, DiskCache(tmp_path / "c")).execute()
    reg2 = SpyRegistry()
    s2 = DesignSession(make_doc(), reg2, DiskCache(tmp_path / "c"))
    assert set(statuses(s2).values()) == {"cached"}
    run = s2.execute(["T25A/stability"])
    assert run.computed == [] and reg2.calls() == (0, 0, 0, 0)


def test_failures_are_reported_per_node(session):
    s, reg = session

    def boom(*a, **k):
        raise RuntimeError("no GPU")

    reg.md_backend.run = boom
    run = s.execute()
    st = statuses(s)
    assert st["gb1/structure"] == "computed" and st["T25A/structure"] == "computed"
    assert st["gb1/md"] == "error" and st["T25A/stability"] == "blocked"
    assert "no GPU" in run.failed["gb1/md"]


def test_preview_uses_stored_prediction_without_graph(tmp_path):
    doc = make_doc(structure=StructureSpec(backend="folder", root="predictions"))
    s = DesignSession(doc, BackendRegistry("."), DiskCache(tmp_path / "c"))
    p = preview(s)
    assert p["source"] == "stored-prediction" and len(p["plddt"]) == len(SEQ)
    assert p["variants"] == {"T25A": [25], "L5A": [5]}
    assert statuses(s)["gb1/structure"] == "not_computed"


def test_node_views_after_execute(session):
    s, _ = session
    s.execute()
    md = node_view(s, "T25A/md")
    assert len(md["frames"]) == 4 and len(md["per_residue"]["rmsf"]) == len(SEQ)
    assert md["mutated"] == [25]
    ddg = node_view(s, "T25A/stability")
    assert ddg["stability"]["calibrated"] is False and ddg["stability"]["sigma"] >= 0
    assert "pdb" in ddg and ddg["uncertainty"] is not None


# -- HTTP API -----------------------------------------------------------------------


@pytest.fixture
def server(tmp_path):
    reg = SpyRegistry()
    designs = tmp_path / "designs"
    path = make_doc().validated().save(designs / "d.json")
    s = DesignSession(DesignDocument.load(path), reg, DiskCache(tmp_path / "cache"))
    ws = Workspace(s, path, designs)
    srv = make_server(ws, port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    yield base, ws, reg
    srv.shutdown()
    srv.server_close()


def call(base, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    headers = {"Content-Type": "application/json"}
    req = urllib.request.Request(base + path, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            raw = r.read()
            return r.status, (json.loads(raw) if "json" in r.headers["Content-Type"] else raw)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_api_page_and_static(server):
    base, _, _ = server
    status, page = call(base, "/")
    assert status == 200 and b"Feature tree" in page
    assert call(base, "/static/app.js")[0] == 200
    assert call(base, "/static/vendor/3Dmol-min.js")[0] == 200
    assert call(base, "/static/../server.py")[0] == 404


def test_api_edit_execute_cycle(server):
    base, ws, reg = server
    status, st = call(base, "/api/state")
    assert status == 200
    assert {n["status"] for n in st["nodes"]} == {"not_computed", "not_modeled"}
    op = {"op": "add_variant", "name": "K10A", "mutations": ["K10A"]}
    status, r = call(base, "/api/edit", op)
    assert status == 200 and r["state"]["dirty_file"] is True
    assert reg.calls() == (0, 0, 0, 0)
    status, r = call(base, "/api/execute", {"targets": ["K10A/stability"], "wait": True})
    assert status == 200 and r["state"]["run"]["failed"] == {}
    nodes = {n["name"]: n for n in r["state"]["nodes"]}
    assert nodes["K10A/stability"]["status"] == "computed"
    assert "ddG" in nodes["K10A/stability"]["summary"]
    assert nodes["T25A/md"]["status"] == "not_computed"
    status, view = call(base, "/api/node?name=K10A/md")
    assert status == 200 and len(view["frames"]) == 4


def test_api_rejects_bad_edits_and_paths(server):
    base, _, reg = server
    status, r = call(base, "/api/edit", {"op": "add_variant", "name": "x", "mutations": ["A5T"]})
    assert status == 400 and "did you mean" in r["error"]
    status, r = call(base, "/api/save", {"file": "../escape.json"})
    assert status == 400
    assert reg.calls() == (0, 0, 0, 0)


def test_api_save_load_undo(server):
    base, ws, _ = server
    call(base, "/api/edit", {"op": "set_name", "name": "renamed"})
    status, r = call(base, "/api/save", {"file": "copy.json"})
    assert status == 200 and (ws.designs_dir / "copy.json").is_file()
    assert DesignDocument.load(ws.designs_dir / "copy.json").name == "renamed"
    status, r = call(base, "/api/undo", {})
    assert r["state"]["document"]["name"] == "test"
    status, r = call(base, "/api/load", {"file": "copy.json"})
    assert r["state"]["document"]["name"] == "renamed"
    status, p = call(base, "/api/preview")
    assert status == 200 and p["source"] == "placeholder"

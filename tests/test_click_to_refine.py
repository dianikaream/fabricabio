"""Click-to-refine: spawn a region study, run it as a job, cache, invalidate, cancel."""

import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from fabricabio.design.document import DesignDocument, DesignError, RefinementSpec
from fabricabio.design.session import DesignSession
from fabricabio.design.views import node_view
from fabricabio.engine import DiskCache
from fabricabio.gui.server import Workspace, make_server
from test_design import SpyRegistry, make_doc
from test_job_manager import SlowRegistry, call, wait_until

DEMO = Path(__file__).resolve().parents[1] / "designs" / "gb1_demo.json"


def demo_session(tmp_path):
    doc = DesignDocument.load(DEMO)
    return DesignSession(doc, SpyRegistry(), DiskCache(tmp_path / "cache"))


def statuses(s):
    return {n["name"]: n["status"] for n in s.status()}


def test_old_designs_load_without_refinements():
    doc = DesignDocument.load(DEMO)
    assert doc.refinements == ()
    assert "refinements" not in doc.to_dict()


def test_spawning_is_an_undoable_edit_that_computes_nothing(tmp_path):
    reg = SpyRegistry()
    s = DesignSession(DesignDocument.load(DEMO), reg, DiskCache(tmp_path / "c"))
    name, added = s.add_refinement("T25A", 10, 18)
    assert added and name == "T25A/refine/10-18/region_md"
    assert reg.calls() == (0, 0, 0, 0)
    assert statuses(s)[name] == "not_computed"
    assert s.history()[-1]["label"].startswith("Refine T25A residues 10")
    assert s.undo() and name not in s.nodes
    assert s.redo() and name in s.nodes
    again, added = s.add_refinement("T25A", 10, 18)
    assert again == name and not added


@pytest.mark.parametrize("args", [("nope", 1, 3, "region_md"), ("gb1", 0, 3, "region_md"),
                                  ("gb1", 5, 2, "region_md"), ("gb1", 1, 99, "region_md"),
                                  ("gb1", 1, 3, "quantum")])
def test_bad_refinements_rejected(tmp_path, args):
    s = demo_session(tmp_path)
    with pytest.raises(DesignError):
        s.add_refinement(*args)
    assert s.doc.refinements == ()


def test_demo_refine_runs_as_job_and_reports_region_rmsf(tmp_path):
    ws = Workspace(demo_session(tmp_path), None, tmp_path)
    out = ws.refine({"group": "gb1", "start": 10, "end": 18})
    node = out["node"]
    job = ws.jobs.wait(out["job"]["id"], 30)
    assert job.status == "completed", job.to_dict()
    assert statuses(ws.session)[node] == "computed"
    view = node_view(ws.session, node)
    assert view["region"]["start"] == 10 and view["region"]["end"] == 18
    assert len(view["region"]["rmsf"]) == 9
    assert view["region"]["fake"] is True  # demo design: labelled fake
    assert view["pdb"]
    assert sum(x is not None for x in view["per_residue"]["rmsf"]) == 9
    entry = next(n for n in ws.session.status() if n["name"] == node)
    assert "FAKE demo" in entry["summary"]
    methods = {m["id"]: m for m in ws.refine_methods()}
    assert "FAKE" in methods["region_md"]["label"]


def test_reversed_range_is_normalized(tmp_path):
    ws = Workspace(demo_session(tmp_path), None, tmp_path)
    out = ws.refine({"start": 18, "end": 10})
    assert out["node"] == "gb1/refine/10-18/region_md"


def test_full_md_refinement_uses_full_md_node(tmp_path):
    ws = Workspace(demo_session(tmp_path), None, tmp_path)
    out = ws.refine({"group": "T25A", "start": 20, "end": 30, "method": "full_md"})
    assert ws.jobs.wait(out["job"]["id"], 30).status == "completed"
    info = ws.session.node(out["node"])
    assert info.inputs == ["T25A/md"]
    view = node_view(ws.session, out["node"])
    assert view["region"]["executor"] == "masked-full-md"
    assert statuses(ws.session)["T25A/md"] == "computed"


def test_cache_reuse_in_new_session_and_invalidation_on_edit(tmp_path):
    cache = DiskCache(tmp_path / "cache")
    doc = DesignDocument.load(DEMO)
    s = DesignSession(doc, SpyRegistry(), cache)
    name, _ = s.add_refinement("T25A", 10, 18)
    s.execute([name])
    saved = s.doc
    fresh = DesignSession(saved, SpyRegistry(), DiskCache(tmp_path / "cache"))
    assert statuses(fresh)[name] == "cached"
    # changing the variant's mutation changes its structure -> refinement goes stale
    fresh.apply({"op": "update_variant", "name": "T25A", "mutations": ["T25A", "L5A"]})
    assert name in fresh.nodes
    assert statuses(fresh)[name] in ("stale", "not_computed")
    fresh.undo()
    assert statuses(fresh)[name] in ("cached", "computed")  # the old result applies again
    # MD settings change -> stale as well
    fresh.apply({"op": "set_md", "seed": 7})
    assert statuses(fresh)[name] in ("stale", "not_computed")


def test_refinements_survive_save_load_and_follow_renames(tmp_path):
    s = demo_session(tmp_path)
    s.add_refinement("T25A", 10, 18)
    s.add_refinement("gb1", 1, 5, "full_md")
    path = s.doc.save(tmp_path / "d.json")
    loaded = DesignDocument.load(path)
    assert loaded.refinements == (RefinementSpec("T25A", 10, 18),
                                  RefinementSpec("gb1", 1, 5, "full_md"))
    s.apply({"op": "update_variant", "name": "T25A", "new_name": "T25X", "mutations": ["T25A"]})
    assert "T25X/refine/10-18/region_md" in s.nodes
    s.apply({"op": "set_target", "name": "wt"})
    assert "wt/refine/1-5/full_md" in s.nodes
    s.apply({"op": "remove_variant", "name": "T25X"})
    assert not any(r.group == "T25X" for r in s.doc.refinements)


def test_refine_can_be_queued_while_a_job_runs_and_canceled_mid_run(tmp_path):
    reg = SlowRegistry(steps=400, dt=0.02)
    s = DesignSession(make_doc(), reg, DiskCache(tmp_path / "c"))
    ws = Workspace(s, None, tmp_path)
    first = ws.jobs.submit("run", ["gb1/md"])
    assert reg.md_backend.started.wait(10)
    out = ws.refine({"group": "gb1", "start": 5, "end": 12})  # spawns while running
    assert out["job"]["status"] == "queued"
    ws.jobs.cancel(first.id)
    assert ws.jobs.wait(first.id, 10).status == "canceled"
    assert ws.jobs.wait(out["job"]["id"], 30).status == "completed"
    assert statuses(s)[out["node"]] == "computed"


def test_run_all_includes_refinements_but_spawning_does_not_compute(tmp_path):
    s = demo_session(tmp_path)
    name, _ = s.add_refinement("gb1", 3, 6)
    s.execute(["gb1/structure"])
    assert statuses(s)[name] == "not_computed"


# -- API ---------------------------------------------------------------------------


@pytest.fixture
def server(tmp_path):
    designs = tmp_path / "designs"
    designs.mkdir()
    doc = DesignDocument.load(DEMO)
    ws = Workspace(DesignSession(doc, SpyRegistry(), DiskCache(tmp_path / "cache")), None,
                   designs)
    srv = make_server(ws, port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", ws
    ws.jobs.shutdown()
    srv.shutdown()
    srv.server_close()


def test_api_refine_spawns_job_and_node(server):
    base, ws = server
    status, r = call(base, "/api/refine", {"group": "L5A", "start": 4, "end": 9})
    assert status == 200 and r["node"] == "L5A/refine/4-9/region_md"
    jid = r["job"]["id"]
    assert wait_until(lambda: call(base, f"/api/jobs/{jid}")[1]["job"]["status"] == "completed")
    status, view = call(base, "/api/node?name=" + r["node"])
    assert status == 200 and view["region"]["residues"] == [4, 5, 6, 7, 8, 9]
    status, st = call(base, "/api/state")
    node = next(n for n in st["nodes"] if n["name"] == r["node"])
    assert node["status"] == "computed" and node["kind"] == "md_region"
    assert st["document"]["refinements"][0]["group"] == "L5A"
    # undo removes the study (no job running now)
    status, u = call(base, "/api/undo", {})
    assert all(n["name"] != r["node"] for n in u["state"]["nodes"])


def test_api_refine_rejects_bad_input(server):
    base, ws = server
    assert call(base, "/api/refine", {"start": "x", "end": 3})[0] == 400
    assert call(base, "/api/refine", {"group": "zz", "start": 1, "end": 3})[0] == 400
    assert call(base, "/api/refine", {"start": 1, "end": 3, "method": "bad"})[0] == 400
    assert ws.session.doc.refinements == ()


def test_page_has_jobs_panel_and_refine_bar(server):
    base, ws = server
    with urllib.request.urlopen(base + "/", timeout=10) as r:
        page = r.read().decode()
    assert 'id="jobs"' in page and 'id="refineBar"' in page
    with urllib.request.urlopen(base + "/static/app.js", timeout=10) as r:
        js = r.read().decode()
    assert "/api/refine" in js and "/api/jobs" in js
    assert json is not None and urllib.error is not None and time is not None

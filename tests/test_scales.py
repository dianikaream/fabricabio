"""Scale levels (cell / tissue / organism): part of the design, never computed."""

import json

import pytest

from fabricabio.design import (
    DesignDocument,
    DesignError,
    DesignSession,
    ScaleLevelSpec,
    ScalesSpec,
)
from fabricabio.design import document as document_module
from fabricabio.design.views import node_view, scale_overview
from fabricabio.engine import DiskCache, Feature, Result
from test_design import SEQ, SpyRegistry, call, make_doc, server, statuses  # noqa: F401

LEVELS = ("cell", "tissue", "organism")


def scaled_doc():
    return make_doc(scales=ScalesSpec(
        cell=ScaleLevelSpec(context="HEK293", notes="adherent line"),
        tissue=ScaleLevelSpec(context="liver"),
        organism=ScaleLevelSpec(context="mouse"),
    ))


@pytest.fixture
def session(tmp_path):
    reg = SpyRegistry()
    return DesignSession(scaled_doc(), reg, DiskCache(tmp_path / "cache")), reg


def test_scales_round_trip(tmp_path):
    doc = scaled_doc().validated()
    again = DesignDocument.load(doc.save(tmp_path / "d.json"))
    assert again == doc
    saved = json.loads((tmp_path / "d.json").read_text())
    assert saved["schema"] == "fabricabio.design/1"
    expected = {"context": "HEK293", "model": "none", "notes": "adherent line"}
    assert saved["scales"]["cell"] == expected


def test_old_files_without_scales_still_load(tmp_path):
    old = make_doc().validated().to_dict()
    del old["scales"]
    path = tmp_path / "old.json"
    path.write_text(json.dumps(old))
    doc = DesignDocument.load(path)
    assert doc.scales == ScalesSpec()
    assert all(doc.scales.level(lv).model == "none" for lv in LEVELS)
    # a file saved by the version before the Scale tab: the shipped designs
    for name in ("designs/gb1_demo.json", "designs/gb1_t25a.json"):
        assert DesignDocument.load(name).scales == ScalesSpec()


def test_scale_validation():
    with pytest.raises(DesignError, match="model must be one of"):
        ScalesSpec(cell=ScaleLevelSpec(model="fba")).validated()
    with pytest.raises(DesignError, match="at most"):
        ScalesSpec(tissue=ScaleLevelSpec(context="x" * 500)).validated()
    with pytest.raises(DesignError, match="unknown scale levels"):
        ScalesSpec.from_dict({"galaxy": {}})
    with pytest.raises(DesignError, match="malformed scales"):
        ScalesSpec.from_dict({"cell": {"bogus": 1}})


def test_scale_nodes_exist_but_never_compute(session):
    s, reg = session
    names = [n["name"] for n in s.status() if n["name"].startswith("scale/")]
    assert names == ["scale/cell", "scale/tissue", "scale/organism"]
    st = {n["name"]: n for n in s.status()}
    assert all(st[n]["status"] == "not_modeled" for n in names)
    assert all("summary" not in st[n] and "uncertainty" not in st[n] for n in names)
    assert st["scale/cell"]["label"] == "Cell: HEK293"
    run = s.execute()  # run everything: scale levels are not part of it
    assert not run.failed and not any(n.startswith("scale/") for n in run.computed)
    assert reg.calls() == (1, 2, 3, 2)
    assert s.node_status("scale/cell") == "not_modeled"
    assert s.result("scale/cell") is None


def test_running_a_scale_node_is_skipped_not_faked(session):
    s, reg = session
    run = s.execute(["scale/organism"])
    assert run.computed == [] and "not modeled" in run.skipped["scale/organism"]
    assert reg.calls() == (0, 0, 0, 0)
    assert node_view(s, "scale/tissue")["status"] == "not_modeled"
    assert "summary" not in node_view(s, "scale/tissue")
    assert "uncertainty" not in node_view(s, "scale/cell")


def test_editing_scales_computes_nothing_and_keeps_results(session):
    s, reg = session
    s.execute()
    calls = reg.calls()
    label = s.apply({"op": "set_scale", "level": "cell", "context": "HeLa"})
    assert "cell" in label and s.doc.scales.cell.context == "HeLa"
    s.apply({"op": "set_scale", "level": "organism", "notes": "n=3"})
    assert s.node("scale/cell").label == "Cell: HeLa"
    assert set(statuses(s).values()) == {"computed"}  # protein results untouched
    assert reg.calls() == calls
    s.undo()
    s.undo()
    assert s.doc.scales.cell.context == "HEK293"
    with pytest.raises(DesignError):
        s.apply({"op": "set_scale", "level": "galaxy", "context": "x"})
    with pytest.raises(DesignError, match="model must be one of"):
        s.apply({"op": "set_scale", "level": "cell", "model": "fba"})
    with pytest.raises(DesignError, match="unknown scale settings"):
        s.apply({"op": "set_scale", "level": "cell", "size": 3})
    assert reg.calls() == calls


def test_overview_has_real_protein_values_and_no_numbers_above(session):
    s, _ = session
    before = scale_overview(s)
    protein = before["levels"][0]
    assert [lv["id"] for lv in before["levels"]] == ["protein", *LEVELS]
    assert protein["status"] == "modeled" and protein["length"] == len(SEQ)
    assert all(i["status"] == "not_computed" and i["summary"] is None for i in protein["items"])
    s.execute()
    after = scale_overview(s)["levels"]
    assert any("ddG" in (i["summary"] or "") for i in after[0]["items"])
    assert all(i["uncertainty"] is not None for i in after[0]["items"])
    for lv in after[1:]:
        assert lv["status"] == "not_modeled" and "items" not in lv
        assert "uncertainty" not in lv and "summary" not in lv
    assert after[1]["context"] == "HEK293"
    assert "approximate" in scale_overview(s)["disclaimer"]


def test_future_backend_plugs_in_through_registry(tmp_path, monkeypatch):
    """A model registered for a level becomes a normal lazily computed node."""
    monkeypatch.setitem(document_module.SCALE_MODELS, "cell", ("none", "toy"))
    calls = []

    def build(doc, spec, nodes):
        def compute(params, upstream):
            calls.append(params["context"])
            return Result(value=len(upstream), uncertainty=0.5, fidelity="toy")

        return Feature("cell", "scale_cell", compute, params={"context": spec.context}), []

    reg = SpyRegistry()
    reg.scale_builders[("cell", "toy")] = build
    doc = make_doc(scales=ScalesSpec(cell=ScaleLevelSpec(context="HeLa", model="toy")))
    s = DesignSession(doc, reg, DiskCache(tmp_path / "c"))
    assert calls == [] and s.node_status("scale/cell") == "not_computed"
    s.execute(["scale/cell"])
    assert calls == ["HeLa"] and s.node_status("scale/cell") == "computed"
    s.apply({"op": "set_scale", "level": "cell", "context": "HEK293"})
    assert s.node_status("scale/cell") == "stale" and calls == ["HeLa"]
    # a model with no registered builder is an error, not a silent no-op
    with pytest.raises(DesignError, match="no cell model"):
        DesignSession(doc, SpyRegistry(), None)


def test_api_scales(server):  # noqa: F811
    base, ws, reg = server
    status, data = call(base, "/api/scales")
    assert status == 200 and [lv["id"] for lv in data["levels"]] == ["protein", *LEVELS]
    status, r = call(base, "/api/edit", {"op": "set_scale", "level": "tissue", "context": "lung"})
    assert status == 200 and r["state"]["document"]["scales"]["tissue"]["context"] == "lung"
    status, data = call(base, "/api/scales")
    assert data["levels"][2]["context"] == "lung"
    status, r = call(base, "/api/edit", {"op": "set_scale", "level": "cell", "model": "fba"})
    assert status == 400
    status, r = call(base, "/api/execute", {"targets": ["scale/cell"], "wait": True})
    assert status == 200 and "scale/cell" in r["state"]["run"]["skipped"]
    assert reg.calls() == (0, 0, 0, 0)
    nodes = {n["name"]: n["status"] for n in r["state"]["nodes"]}
    assert nodes["scale/cell"] == "not_modeled"
    status, r = call(base, "/api/save", {"file": "scaled.json"})
    saved = DesignDocument.load(ws.designs_dir / "scaled.json")
    assert saved.scales.tissue.context == "lung"

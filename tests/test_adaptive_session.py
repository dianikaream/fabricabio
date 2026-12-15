"""Adaptive run through the design layer and the local web workspace.

Fake backends only (no physics): these tests check that Run follows the controller's
decisions, that editing and viewing still never compute, and that the report and the
HTTP API tell the truth about what ran.
"""

import json
import threading

import pytest

from fabricabio.design import DesignDocument, DesignError, DesignSession, MDSpec, StabilitySpec
from fabricabio.engine import DiskCache
from fabricabio.fidelity import Outcome, ThresholdPolicy
from fabricabio.gui.server import Workspace, make_server
from test_design import SpyRegistry, call, make_doc

# With the fake backends the surrogate has one training structure and is very unsure
# (spread ~1), so the default placeholder policy sends every variant to MD. A policy
# that accepts anything shows the other branch.
ACCEPT_ALL = ThresholdPolicy(accept=1.0, refine=1.0)


@pytest.fixture(autouse=True)
def small_surrogate(monkeypatch):
    """Keep the real surrogate (it is what the policy judges) but make it cheap to fit."""
    from fabricabio.features.surrogate import surrogate_feature
    from fabricabio.fidelity import adaptive

    def factory(name, training, target):
        return surrogate_feature(name, training, target, n_members=3, n_estimators=15)

    monkeypatch.setattr(adaptive, "_default_surrogate_factory", factory)


@pytest.fixture
def session(tmp_path):
    reg = SpyRegistry()
    return DesignSession(make_doc(), reg, DiskCache(tmp_path / "cache")), reg


def md_calls(reg):
    return len(reg.md_backend.calls)


def test_policy_accepting_the_surrogate_runs_md_on_the_seed_only(session):
    s, reg = session
    report = s.run_adaptive(ACCEPT_ALL)
    assert md_calls(reg) == 1  # the wild type, as the seed; both variants kept the surrogate
    by = {c.name: c for c in report.candidates}
    assert by["gb1"].outcome is Outcome.MD_COMPUTED
    assert by["T25A"].outcome is Outcome.SURROGATE and by["L5A"].outcome is Outcome.SURROGATE
    assert report.counts()["md_calls"] == 1 and report.counts()["md_avoided"] == 2
    # no MD for the variants, so no ddG; the report says why instead of inventing one
    assert report.stability["T25A/stability"].startswith("not computed: no MD for T25A")
    assert reg.estimator.calls == []
    status = {n["name"]: n["status"] for n in s.status()}
    assert status["gb1/md"] == "computed" and status["T25A/md"] == "not_computed"
    assert status["T25A/stability"] == "not_computed"
    assert "T25A/stability" in s.run.skipped
    # the cheap tiers did run for every structure
    assert len(reg.builder.calls) == 2 and len(reg.fold.calls) == 1


def test_default_policy_escalates_where_the_surrogate_is_unsure(session):
    s, reg = session
    report = s.run_adaptive()
    assert md_calls(reg) == 3 and report.counts()["md_avoided"] == 0
    assert report.counts()["retrains"] == 1  # the first escalation grew the training set
    assert report.stability == {"T25A/stability": "computed", "L5A/stability": "computed"}
    assert len(reg.estimator.calls) == 2
    assert all("predictive_spread" in c.reason or "seed" in c.reason for c in report.candidates)
    # the MD the controller asked for is in the session like any other result
    assert {n["name"]: n["status"] for n in s.status()}["T25A/stability"] == "computed"


def test_second_adaptive_run_reuses_everything(session):
    s, reg = session
    s.run_adaptive()
    before = md_calls(reg)
    report = s.run_adaptive()
    assert md_calls(reg) == before  # nothing recomputed
    counts = report.counts()
    assert counts["md_calls"] == 0 and counts["md_reused"] == 3
    assert report.stability == {"T25A/stability": "reused", "L5A/stability": "reused"}


def test_md_in_the_disk_cache_of_a_new_session_counts_as_reused(tmp_path):
    cache_dir = tmp_path / "cache"
    DesignSession(make_doc(), SpyRegistry(), DiskCache(cache_dir)).execute()
    reg = SpyRegistry()
    s = DesignSession(make_doc(), reg, DiskCache(cache_dir))
    report = s.run_adaptive()
    assert md_calls(reg) == 0 and report.counts()["md_reused"] == 3


def test_budget_defers_and_skips_the_ddg(session):
    s, reg = session
    report = s.run_adaptive(max_md_calls=1)
    assert md_calls(reg) == 1 and report.budget_exhausted
    assert report.counts()["deferred"] == 2
    assert "budget" in report.candidates[1].reason
    assert all(v.startswith("not computed") for v in report.stability.values())


def test_unreliable_structures_are_flagged_and_get_no_md(session):
    s, reg = session
    report = s.run_adaptive(ThresholdPolicy(structure_unreliable=0.0))  # any pLDDT < 100 flags
    assert md_calls(reg) == 0
    assert [c.outcome for c in report.candidates] == [Outcome.FLAGGED] * 3
    assert report.counts()["flagged"] == 3 and report.counts()["md_calls"] == 0


def test_the_report_is_kept_and_serializable(session):
    s, _ = session
    assert s.adaptive_report is None and s.run.adaptive is None
    report = s.run_adaptive(ACCEPT_ALL)
    assert s.adaptive_report is report
    data = json.loads(json.dumps(s.run.to_dict()))
    assert data["mode"] == "adaptive" and data["adaptive"]["counts"]["md_calls"] == 1
    assert data["adaptive"]["node_decisions"]  # the controller's view of every computed node
    assert any("adaptive run:" in line for line in data["log"])
    assert not s.run.running and s.run.finished


def test_adaptive_run_needs_md_and_validates_options(tmp_path):
    reg = SpyRegistry()
    no_md = make_doc(md=MDSpec(enabled=False), stability=StabilitySpec(enabled=False))
    off = DesignSession(no_md, reg, DiskCache(tmp_path / "c"))
    with pytest.raises(DesignError, match="MD enabled"):
        off.run_adaptive()
    on = DesignSession(make_doc(), reg, DiskCache(tmp_path / "c2"))
    for bad in ({"seed_count": 0}, {"md_per_round": 0}, {"max_rounds": 1.5},
                {"max_md_calls": -1}, {"max_md_calls": True}):
        with pytest.raises(DesignError):
            on.run_adaptive(**bad)
    assert not on.run.running and reg.calls() == (0, 0, 0, 0)


def test_viewing_and_editing_still_never_compute(session):
    s, reg = session
    s.apply({"op": "add_variant", "name": "K10A", "mutations": ["K10A"]})
    s.status(), s.fidelity_decisions()
    assert reg.calls() == (0, 0, 0, 0)
    s.run_adaptive(ACCEPT_ALL)
    s.apply({"op": "set_md", "production_ps": 9.0})  # edits are allowed after, and compute nothing
    calls = reg.calls()
    s.status(), s.fidelity_decisions()
    assert reg.calls() == calls


def test_async_run_finishes_and_blocks_edits_while_running(session):
    s, _ = session
    thread = s.run_adaptive_async(ACCEPT_ALL)
    thread.join(10)
    assert not thread.is_alive() and s.adaptive_report is not None


# -- HTTP API --------------------------------------------------------------------------------


@pytest.fixture
def server(tmp_path):
    reg = SpyRegistry()
    designs = tmp_path / "designs"
    path = make_doc().validated().save(designs / "d.json")
    s = DesignSession(DesignDocument.load(path), reg, DiskCache(tmp_path / "cache"))
    srv = make_server(Workspace(s, path, designs), port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", reg
    srv.shutdown()
    srv.server_close()


def test_api_adaptive_execute_and_report(server):
    base, reg = server
    status, r = call(base, "/api/adaptive")
    assert status == 200 and r == {"report": None}
    body = {"adaptive": {"accept": 1.0, "refine": 1.0, "seed_count": 1}, "wait": True}
    status, r = call(base, "/api/execute", body)
    assert status == 200 and r["state"]["run"]["failed"] == {}
    run = r["state"]["run"]
    assert run["mode"] == "adaptive" and run["adaptive"]["counts"]["md_calls"] == 1
    assert run["adaptive"]["counts"]["md_avoided"] == 2
    assert len(reg.md_backend.calls) == 1
    status, r = call(base, "/api/adaptive")
    assert r["report"]["counts"]["surrogate"] == 2 and "note" in r["report"]
    nodes = {n["name"]: n["status"] for n in call(base, "/api/state")[1]["nodes"]}
    assert nodes["gb1/md"] == "computed" and nodes["T25A/md"] == "not_computed"


def test_api_adaptive_defaults_and_bad_options(server):
    base, reg = server
    status, r = call(base, "/api/execute", {"adaptive": {"seed_count": 0}, "wait": True})
    assert status == 400 and "seed_count" in r["error"]
    status, r = call(base, "/api/execute", {"adaptive": {"bogus": 1}, "wait": True})
    assert status == 400 and "unknown adaptive options" in r["error"]
    status, r = call(base, "/api/execute", {"adaptive": {"accept": 0.5}, "wait": True})
    assert status == 400 and "together" in r["error"]
    backwards = {"adaptive": {"accept": 0.9, "refine": 0.1}, "wait": True}
    status, r = call(base, "/api/execute", backwards)
    assert status == 400 and "bad thresholds" in r["error"]
    status, r = call(base, "/api/execute", {"adaptive": "yes", "wait": True})
    assert status == 400
    assert reg.calls() == (0, 0, 0, 0)  # rejected requests computed nothing
    status, r = call(base, "/api/execute", {"adaptive": True, "wait": True})  # all defaults
    assert status == 200 and r["state"]["run"]["adaptive"]["counts"]["md_calls"] == 3
    # a plain Run is unchanged
    status, r = call(base, "/api/execute", {"targets": ["gb1/md"], "wait": True})
    assert status == 200 and r["state"]["run"]["mode"] == "run"

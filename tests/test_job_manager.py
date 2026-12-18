"""Job manager: lifecycle, queueing, progress, mid-run cancellation, API."""

import json
import threading
import time
import urllib.error
import urllib.request

import pytest

from fabricabio.backends.md_fake import FakeMDBackend
from fabricabio.design.document import DesignError
from fabricabio.design.jobs import JobManager
from fabricabio.design.session import DesignSession
from fabricabio.engine import DiskCache
from fabricabio.engine.control import RunCancelled, checkpoint, current_control
from fabricabio.gui.server import Workspace, make_server
from test_design import SpyRegistry, make_doc


class SlowMD(FakeMDBackend):
    """Fake MD that loops like an integrator: checks for cancellation every step."""

    def __init__(self, steps=200, dt=0.02, **kw):
        super().__init__(**kw)
        self.steps, self.dt = steps, dt
        self.started = threading.Event()
        self.steps_done = 0

    def run(self, pdb, settings):
        self.started.set()
        for i in range(self.steps):
            checkpoint(f"fake frame {i}/{self.steps}", i, self.steps)
            time.sleep(self.dt)
            self.steps_done += 1
        return super().run(pdb, settings)


class SlowRegistry(SpyRegistry):
    def __init__(self, **kw):
        super().__init__()
        self.md_backend = SlowMD(**kw)


def make(tmp_path, reg=None):
    reg = reg or SpyRegistry()
    session = DesignSession(make_doc(), reg, DiskCache(tmp_path / "cache"))
    return session, reg, JobManager(session)


def wait_until(pred, timeout=10.0):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.01)
    return False


def test_job_lifecycle_and_record_fields(tmp_path):
    session, reg, jobs = make(tmp_path)
    job = jobs.submit("run")
    assert job.status in ("queued", "running")
    done = jobs.wait(job.id, 30)
    d = jobs.snapshot(job.id)
    assert done.status == "completed"
    assert d["progress"] == 1.0 and d["backend_kind"] == "local"
    assert d["created_at"] <= d["started_at"] <= d["finished_at"]
    assert d["result_summary"]["failed"] == {}
    assert all(v["status"] in ("done", "reused") for v in d["nodes"].values())
    assert {n["status"] for n in session.status() if n["status"] != "not_modeled"} == {"computed"}
    assert [j["id"] for j in jobs.list()] == [job.id]


def test_submission_never_computes_before_the_worker_and_lazy_state(tmp_path):
    session, reg, jobs = make(tmp_path)
    assert reg.calls() == (0, 0, 0, 0)
    assert jobs.list() == []
    assert reg.calls() == (0, 0, 0, 0)


def test_jobs_are_serialized_in_submission_order(tmp_path):
    session, reg, jobs = make(tmp_path, SlowRegistry(steps=20, dt=0.01))
    a = jobs.submit("run", ["gb1/md"])
    b = jobs.submit("run", ["T25A/md"])
    assert wait_until(lambda: jobs.get(a.id).status == "running")
    assert jobs.snapshot(b.id)["status"] == "queued"
    assert jobs.snapshot(b.id)["queue_position"] == 1
    jobs.wait(b.id, 30)
    assert jobs.get(a.id).status == jobs.get(b.id).status == "completed"
    assert jobs.get(a.id).finished_at <= jobs.get(b.id).started_at


def test_concurrent_submissions_all_recorded(tmp_path):
    session, reg, jobs = make(tmp_path)
    ids = []
    lock = threading.Lock()

    def submit():
        j = jobs.submit("run", ["gb1/structure"])
        with lock:
            ids.append(j.id)

    threads = [threading.Thread(target=submit) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for i in ids:
        jobs.wait(i, 30)
    assert len(set(ids)) == 8
    assert all(jobs.get(i).status == "completed" for i in ids)


def test_progress_is_reported_inside_a_running_node(tmp_path):
    session, reg, jobs = make(tmp_path, SlowRegistry(steps=40, dt=0.02))
    job = jobs.submit("run", ["gb1/md"])
    seen = []

    def sample():
        while jobs.get(job.id).status in ("queued", "running"):
            snap = jobs.snapshot(job.id)
            if snap["nodes"].get("gb1/md", {}).get("status") == "running":
                seen.append((snap["progress"], snap["stage"]))
            time.sleep(0.02)

    t = threading.Thread(target=sample)
    t.start()
    jobs.wait(job.id, 30)
    t.join()
    partial = [p for p, _ in seen if 0 < p < 1]
    assert partial, seen
    assert any("fake frame" in s for _, s in seen)
    assert jobs.get(job.id).progress == 1.0


def test_cancel_interrupts_a_running_simulation(tmp_path):
    reg = SlowRegistry(steps=500, dt=0.02)  # would take ~10 s uninterrupted
    session, reg, jobs = make(tmp_path, reg)
    job = jobs.submit("run", ["gb1/md"])
    assert reg.md_backend.started.wait(10)
    time.sleep(0.2)
    t0 = time.time()
    jobs.cancel(job.id)
    jobs.wait(job.id, 10)
    latency = time.time() - t0
    d = jobs.snapshot(job.id)
    assert d["status"] == "canceled", d
    assert latency < 2.0, f"cancellation took {latency:.2f}s"
    assert reg.md_backend.steps_done < 500
    assert session.node_status("gb1/md") in ("not_computed", "stale")
    assert session.result("gb1/md") is None
    assert not session.run.running
    # the session is usable again and the node computes normally afterwards
    reg.md_backend.steps = 1
    again = jobs.submit("run", ["gb1/md"])
    assert jobs.wait(again.id, 30).status == "completed"
    assert session.node_status("gb1/md") == "computed"


def test_cancel_queued_job_never_runs(tmp_path):
    session, reg, jobs = make(tmp_path, SlowRegistry(steps=30, dt=0.01))
    a = jobs.submit("run", ["gb1/md"])
    b = jobs.submit("run", ["T25A/stability"])
    assert jobs.cancel(b.id)["status"] == "canceled"
    jobs.wait(a.id, 30)
    time.sleep(0.1)
    assert jobs.get(b.id).status == "canceled"
    assert session.node_status("T25A/stability") == "not_computed"


def test_failed_job_records_error(tmp_path):
    session, reg, jobs = make(tmp_path)

    class Boom:
        kind = "local"

        def run(self, job, control):
            raise ValueError("boom")

        def cancel(self, job, control):
            control.cancel()

    jobs.backend = Boom()
    job = jobs.submit("run")
    d = jobs.wait(job.id, 10)
    assert d.status == "failed" and "boom" in d.error


def test_unknown_job_and_kind(tmp_path):
    session, reg, jobs = make(tmp_path)
    with pytest.raises(DesignError):
        jobs.get("nope")
    with pytest.raises(DesignError):
        jobs.submit("teleport")
    with pytest.raises(DesignError):
        jobs.submit("run", ["no/such"])


def test_control_is_not_installed_outside_jobs():
    assert current_control() is None
    checkpoint("nothing installed")  # no-op
    assert issubclass(RunCancelled, BaseException) and not issubclass(RunCancelled, Exception)


# -- API -------------------------------------------------------------------------


@pytest.fixture
def server(tmp_path):
    reg = SlowRegistry(steps=300, dt=0.02)
    designs = tmp_path / "designs"
    designs.mkdir()
    doc = make_doc()
    path = doc.save(designs / "test.json")
    ws = Workspace(DesignSession(doc, reg, DiskCache(tmp_path / "cache")), path, designs)
    srv = make_server(ws, port=0)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", ws, reg
    ws.jobs.shutdown()
    srv.shutdown()
    srv.server_close()


def call(base, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_api_jobs_submit_poll_and_cancel(server):
    base, ws, reg = server
    status, r = call(base, "/api/jobs", {"kind": "run", "targets": ["gb1/md"]})
    assert status == 200
    jid = r["job"]["id"]
    assert reg.md_backend.started.wait(10)
    status, r = call(base, "/api/jobs")
    assert status == 200 and r["jobs"][0]["id"] == jid
    status, r = call(base, f"/api/jobs/{jid}")
    assert r["job"]["status"] == "running"
    status, st = call(base, "/api/state")
    assert st["jobs"][0]["id"] == jid
    # legacy execute refuses while a job runs
    status, r = call(base, "/api/execute", {"wait": True})
    assert status == 400 and "in progress" in r["error"]
    t0 = time.time()
    status, r = call(base, f"/api/jobs/{jid}/cancel", {})
    assert status == 200
    assert wait_until(lambda: call(base, f"/api/jobs/{jid}")[1]["job"]["status"] == "canceled", 5)
    assert time.time() - t0 < 3
    status, r = call(base, "/api/jobs/does-not-exist")
    assert status == 400


def test_api_execute_still_works_and_jobs_wait(server):
    base, ws, reg = server
    reg.md_backend.steps = 1
    status, r = call(base, "/api/execute", {"targets": ["gb1/structure"], "wait": True})
    assert status == 200 and r["state"]["run"]["failed"] == {}
    status, r = call(base, "/api/jobs", {"kind": "run", "targets": ["T25A/md"], "wait": True})
    assert status == 200 and r["job"]["status"] == "completed"
    status, r = call(base, "/api/jobs", {"kind": "adaptive", "adaptive": {"seed_count": 1},
                                         "wait": True})
    assert status == 200 and r["job"]["status"] == "completed", r
    assert r["state"]["run"]["mode"] == "adaptive"


def test_api_legacy_cancel_cancels_jobs(server):
    base, ws, reg = server
    _, r = call(base, "/api/jobs", {"kind": "run", "targets": ["gb1/md"]})
    jid = r["job"]["id"]
    assert reg.md_backend.started.wait(10)
    assert call(base, "/api/cancel", {})[0] == 200
    assert wait_until(lambda: ws.jobs.get(jid).status == "canceled", 5)



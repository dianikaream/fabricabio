"""Job manager for the design workspace: background runs with progress and cancellation.

A Job is one unit of work on the session: a normal run ("run", optionally limited to
some target nodes), a controller-driven run ("adaptive"), or a click-to-refine study
("refine"). Jobs are submitted concurrently and safely; one worker thread runs them
one at a time in submission order (the session runs one computation at a time), so a
job waits as "queued" while another runs.

    queued -> running -> completed | canceled | failed
    queued -> canceled                 (never started)

Progress is a float 0..1 plus a stage text and per-node progress. For a run it is
the share of planned nodes finished, refined by the running MD node's own frame
progress (backends report frames through engine.control). Every job records its
backend_kind ("local" today; JobBackend is the interface a remote runner would
implement).

Cancellation is real for running simulations: cancel() sets the session's cancel
event, which the MD integration loops check between frames (and between slices of
equilibration), and which execute() checks between nodes. A cancelled node raises
engine.control.RunCancelled before anything is cached, so no partial result is
stored. Limits: energy minimization and the non-MD parts of a node (structure
loading, mutant rebuild, stability rescoring) are single calls that cannot be
interrupted, so cancellation there takes effect when that call returns.
"""

from __future__ import annotations

import itertools
import threading
import time
import traceback
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from ..engine.control import RunCancelled, RunControl, use_control
from .document import DesignError

JOB_STATUSES = ("queued", "running", "completed", "canceled", "failed")
ACTIVE = ("queued", "running")
JOB_KINDS = ("run", "adaptive", "refine", "logical", "lifespan")
HISTORY_LIMIT = 100


class JobBackend(Protocol):
    """Where a job runs. LocalJobBackend runs it in this process; a remote runner
    (not implemented) would implement the same three methods."""

    kind: str

    def run(self, job: Job, control: RunControl) -> dict[str, Any]: ...

    def cancel(self, job: Job, control: RunControl) -> None: ...


@dataclass
class Job:
    id: str
    kind: str
    target: list[str]
    params: dict[str, Any] = field(default_factory=dict)
    status: str = "queued"
    progress: float = 0.0
    stage: str = "queued"
    message: str = ""
    nodes: dict[str, dict[str, Any]] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    result_summary: dict[str, Any] | None = None
    error: str | None = None
    backend_kind: str = "local"
    cancel_requested: bool = False
    cancel_requested_at: float | None = None

    def to_dict(self) -> dict[str, Any]:
        end = self.finished_at or time.time()
        return {
            "id": self.id, "kind": self.kind, "target": list(self.target),
            "params": {k: v for k, v in self.params.items() if not k.startswith("_")},
            "status": self.status,
            "progress": round(self.progress, 4), "stage": self.stage, "message": self.message,
            "nodes": {k: dict(v) for k, v in self.nodes.items()},
            "created_at": self.created_at, "started_at": self.started_at,
            "finished_at": self.finished_at,
            "elapsed_s": None if self.started_at is None else round(end - self.started_at, 2),
            "result_summary": self.result_summary, "error": self.error,
            "backend_kind": self.backend_kind, "cancel_requested": self.cancel_requested,
            "cancel_latency_s": (
                None if self.cancel_requested_at is None or self.finished_at is None
                else round(self.finished_at - self.cancel_requested_at, 2)),
        }


class LocalJobBackend:
    """Runs jobs on the DesignSession in this process."""

    kind = "local"

    def __init__(self, session: Any) -> None:
        self.session = session

    def cancel(self, job: Job, control: RunControl) -> None:
        control.cancel()
        self.session.cancel()

    def run(self, job: Job, control: RunControl) -> dict[str, Any]:
        s = self.session
        if job.kind == "logical":
            from ..gui.logical_api import run_apl_logical_query

            res = run_apl_logical_query(s.registry.root, dict(job.params))
            if control.cancelled:
                raise RunCancelled("logical run cancelled")
            return {"logical": res}
        if job.kind == "lifespan":
            from pathlib import Path
            from ..gui.organism_api import run_organism_lifespan_query

            save_dir = Path(job.params.get("_save_dir") or (s.registry.root / "lifespan_runs"))
            def _prog(frac: float, stage: str, msg: str) -> None:
                job.progress = max(0.0, min(1.0, float(frac)))
                job.stage = stage
                job.message = msg
            res = run_organism_lifespan_query(
                dict(job.params),
                save_dir=save_dir,
                genome=s.doc.genome,
                control=control,
                progress_cb=_prog,
            )
            if control.cancelled:
                raise RunCancelled("lifespan run cancelled")
            return {"lifespan": res}
        if job.kind == "adaptive":
            policy = job.params.get("_policy")
            options = {k: v for k, v in job.params.items() if k != "_policy"}
            report = s.run_adaptive(policy, **options)
            if s.run.cancelled or control.cancelled:
                raise RunCancelled("adaptive run cancelled")
            return {"adaptive": None if report is None else report.summary()}
        run = s.execute(list(job.target) or None)
        if run.cancelled or control.cancelled:
            raise RunCancelled("run cancelled")
        if job.kind == "refine":
            failed = {n: m for n, m in run.failed.items() if n in job.target}
            if failed:
                raise RuntimeError("; ".join(f"{n}: {m}" for n, m in failed.items()))
        return {
            "computed": list(run.computed), "reused": list(run.reused),
            "failed": dict(run.failed), "skipped": dict(run.skipped),
        }


class JobManager:
    def __init__(self, session: Any, backend: JobBackend | None = None) -> None:
        self.session = session
        self.backend = backend or LocalJobBackend(session)
        self._jobs: dict[str, Job] = {}
        self._order: list[str] = []
        self._queue: list[str] = []
        self._controls: dict[str, RunControl] = {}
        self._cond = threading.Condition(threading.RLock())
        self._counter = itertools.count(1)
        self._worker: threading.Thread | None = None
        self._closed = False
        self._running: str | None = None

    # -- queries (never compute) ---------------------------------------------------

    def get(self, job_id: str) -> Job:
        with self._cond:
            try:
                return self._jobs[job_id]
            except KeyError:
                raise DesignError(f"no job {job_id!r}") from None

    def list(self) -> list[dict[str, Any]]:
        with self._cond:
            return [self._snapshot_locked(self._jobs[i]) for i in reversed(self._order)]

    def snapshot(self, job_id: str) -> dict[str, Any]:
        with self._cond:
            return self._snapshot_locked(self.get(job_id))

    def _snapshot_locked(self, job: Job) -> dict[str, Any]:
        if job.status == "running":
            self._refresh_progress_locked(job)
        out = job.to_dict()
        if job.status == "queued":
            out["queue_position"] = self._queue.index(job.id) + 1 if job.id in self._queue else None
        return out

    def active(self) -> bool:
        with self._cond:
            return any(self._jobs[i].status in ACTIVE for i in self._order)

    def wait(self, job_id: str, timeout: float | None = None) -> Job:
        deadline = None if timeout is None else time.time() + timeout
        with self._cond:
            job = self.get(job_id)
            while job.status in ACTIVE:
                remaining = None if deadline is None else deadline - time.time()
                if remaining is not None and remaining <= 0:
                    break
                self._cond.wait(remaining)
            return job

    # -- submission and cancellation -----------------------------------------------

    def submit(self, kind: str, target: list[str] | None = None,
               params: dict[str, Any] | None = None) -> Job:
        if kind not in JOB_KINDS:
            raise DesignError(f"job kind must be one of {JOB_KINDS}")
        target = list(target or [])
        for n in target:
            self.session.node(n)
        with self._cond:
            if self._closed:
                raise DesignError("the job manager is closed")
            job = Job(id=f"job-{next(self._counter)}-{uuid.uuid4().hex[:6]}", kind=kind,
                      target=target, params=dict(params or {}),
                      backend_kind=getattr(self.backend, "kind", "local"))
            job.message = self._describe(job)
            self._jobs[job.id] = job
            self._order.append(job.id)
            self._queue.append(job.id)
            self._trim_locked()
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(target=self._work, daemon=True,
                                                name="fabricabio-jobs")
                self._worker.start()
            self._cond.notify_all()
            return job

    @staticmethod
    def _describe(job: Job) -> str:
        if job.kind == "adaptive":
            return "adaptive run"
        if job.kind == "refine":
            return "refine " + ", ".join(job.target)
        if job.kind == "lifespan":
            return f"lifespan ({job.params.get('species', 'mouse')})"
        return "run " + (", ".join(job.target) if job.target else "all")

    def cancel(self, job_id: str) -> dict[str, Any]:
        with self._cond:
            job = self.get(job_id)
            if job.status == "queued":
                self._queue.remove(job.id)
                job.status, job.stage = "canceled", "canceled before it started"
                job.finished_at = job.cancel_requested_at = time.time()
                job.cancel_requested = True
            elif job.status == "running":
                if not job.cancel_requested:
                    job.cancel_requested = True
                    job.cancel_requested_at = time.time()
                    job.stage = "canceling"
                    control = self._controls[job.id]
                    self.backend.cancel(job, control)
            self._cond.notify_all()
            return self._snapshot_locked(job)

    def cancel_all(self) -> None:
        with self._cond:
            ids = [i for i in self._order if self._jobs[i].status in ACTIVE]
        for i in ids:
            self.cancel(i)

    def shutdown(self) -> None:
        self.cancel_all()
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    def _trim_locked(self) -> None:
        finished = [i for i in self._order if self._jobs[i].status not in ACTIVE]
        while len(self._order) > HISTORY_LIMIT and finished:
            old = finished.pop(0)
            self._order.remove(old)
            self._jobs.pop(old, None)

    # -- worker --------------------------------------------------------------------

    def _work(self) -> None:
        while True:
            with self._cond:
                while not self._queue and not self._closed:
                    self._cond.wait()
                if self._closed and not self._queue:
                    return
                if self.session.run.running:
                    # a run started outside the job manager (legacy path): wait for it
                    self._cond.wait(0.2)
                    continue
                job = self._jobs[self._queue.pop(0)]
                job.status, job.stage, job.started_at = "running", "starting", time.time()
                control = RunControl(cancel_event=threading.Event())
                control.on_progress = self._progress_callback(job)
                self._controls[job.id] = control
                self._running = job.id
                plan = self._plan(job)
                job.nodes = {n: {"status": "pending", "progress": 0.0} for n in plan}
            try:
                with use_control(control):
                    summary = self.backend.run(job, control)
                with self._cond:
                    self._refresh_progress_locked(job)
                    if control.cancelled or self.session.run.cancelled:
                        job.status, job.stage = "canceled", "canceled"
                    else:
                        job.status, job.stage, job.progress = "completed", "done", 1.0
                        job.result_summary = summary
                        for n in job.nodes:
                            if job.nodes[n]["status"] in ("pending", "running"):
                                job.nodes[n] = {"status": "done", "progress": 1.0}
            except RunCancelled:
                with self._cond:
                    self._refresh_progress_locked(job)
                    job.status, job.stage = "canceled", "canceled"
            except BaseException as error:  # noqa: BLE001 - recorded on the job
                with self._cond:
                    job.status, job.stage = "failed", "failed"
                    job.error = f"{type(error).__name__}: {error}"
                    job.message = traceback.format_exc(limit=3)
            finally:
                with self._cond:
                    job.finished_at = time.time()
                    if job.status == "canceled":
                        job.message = "canceled; no partial result was stored"
                        for n, v in job.nodes.items():
                            if v["status"] == "running":
                                job.nodes[n] = {"status": "canceled", "progress": v["progress"]}
                    self._controls.pop(job.id, None)
                    self._running = None
                    self._cond.notify_all()

    def _progress_callback(self, job: Job) -> Callable[[str, float | None], None]:
        def on_progress(stage: str, fraction: float | None) -> None:
            with self._cond:
                if job.status != "running" or job.cancel_requested:
                    return
                current = self.session.run.current
                text = f"{current}: {stage}" if current and stage else (stage or job.stage)
                job.stage = text
                if current in job.nodes and fraction is not None:
                    job.nodes[current] = {"status": "running", "progress": round(fraction, 4)}
        return on_progress

    def _plan(self, job: Job) -> list[str]:
        nodes = self.session.nodes
        if job.kind == "adaptive":
            return [n for n, i in nodes.items() if i.feature is not None
                    and not n.startswith("scale/")]
        roots = job.target or [n for n, i in nodes.items() if i.feature is not None]
        seen: list[str] = []

        def visit(n: str) -> None:
            if n in seen or n not in nodes or nodes[n].feature is None:
                return
            for up in nodes[n].inputs:
                visit(up)
            seen.append(n)

        for r in roots:
            visit(r)
        return seen

    def _refresh_progress_locked(self, job: Job) -> None:
        run = self.session.run
        computed, reused = set(run.computed), set(run.reused)
        failed = set(run.failed)
        current = run.current
        done = 0.0
        for n, v in job.nodes.items():
            if n in computed or n in reused:
                job.nodes[n] = {"status": "done" if n in computed else "reused", "progress": 1.0}
                done += 1
            elif n in failed:
                job.nodes[n] = {"status": "failed", "progress": 1.0}
                done += 1
            elif n == current:
                frac = v["progress"] if v["status"] == "running" else 0.0
                job.nodes[n] = {"status": "running", "progress": frac}
                done += frac
        if job.nodes:
            job.progress = min(0.99, done / len(job.nodes))
        if current and not job.cancel_requested and not job.stage.startswith(current):
            job.stage = f"computing {current}"

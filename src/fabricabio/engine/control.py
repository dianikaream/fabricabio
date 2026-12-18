"""Run control: a cooperative cancellation token and progress reports for long computations.

A job (design/jobs.py) or a session run installs a RunControl for the duration of
its work with use_control(). Long-running code deep in the stack, such as the MD
integration loops in backends/, calls checkpoint(stage, done, total) between
chunks of work. checkpoint() reports progress to whoever installed the control and
raises RunCancelled when cancellation was requested, so a running simulation stops
within one chunk (one MD frame, or a slice of equilibration) instead of at the end
of its node.

With no control installed, checkpoint() does nothing and costs one context-variable
lookup, so scripts and tests that call backends directly behave exactly as before.
Cancelling never writes a partial result: the exception propagates out of the
node's compute function before anything is stored in memory or the disk cache.

RunCancelled derives from BaseException on purpose: node evaluation catches
Exception to report per-node failures, and a cancellation is not a failure.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any


class RunCancelled(BaseException):
    """Raised at a checkpoint when the current run was cancelled."""


class RunControl:
    """Cancellation flag plus progress callback shared by a run and its backends."""

    def __init__(self, on_progress: Callable[[str, float | None], None] | None = None,
                 cancel_event: threading.Event | None = None) -> None:
        self.cancel_event = cancel_event or threading.Event()
        self.on_progress = on_progress
        self.cancelled_at: float | None = None
        self.last_stage: str | None = None

    def cancel(self) -> None:
        if self.cancelled_at is None:
            self.cancelled_at = time.time()
        self.cancel_event.set()

    @property
    def cancelled(self) -> bool:
        return self.cancel_event.is_set()

    def check(self) -> None:
        if self.cancel_event.is_set():
            raise RunCancelled(self.last_stage or "cancelled")

    def report(self, stage: str, fraction: float | None = None) -> None:
        self.last_stage = stage
        if self.on_progress is not None:
            try:
                self.on_progress(stage, fraction)
            except Exception:  # progress reporting must never break a computation
                pass


_CURRENT: ContextVar[RunControl | None] = ContextVar("fabricabio_run_control", default=None)


def current_control() -> RunControl | None:
    return _CURRENT.get()


@contextmanager
def use_control(control: RunControl | None) -> Iterator[RunControl | None]:
    token = _CURRENT.set(control)
    try:
        yield control
    finally:
        _CURRENT.reset(token)


def checkpoint(stage: str = "", done: int | None = None, total: int | None = None) -> None:
    """Report progress and raise RunCancelled if cancellation was requested."""
    control = _CURRENT.get()
    if control is None:
        return
    fraction = None
    if done is not None and total:
        fraction = max(0.0, min(1.0, done / total))
    if stage or fraction is not None:
        control.report(stage, fraction)
    control.check()


def cancel_requested() -> bool:
    control = _CURRENT.get()
    return control is not None and control.cancelled


def step_chunks(simulation: Any, steps: int, chunk: int, stage: str,
                done_before: int = 0, total: int | None = None) -> None:
    """simulation.step(steps) in slices of `chunk` steps, checking for cancellation
    between slices. Without an installed control it is one plain step() call."""
    if _CURRENT.get() is None or chunk <= 0:
        simulation.step(steps)
        return
    left = steps
    while left > 0:
        n = min(chunk, left)
        simulation.step(n)
        left -= n
        checkpoint(stage, None if total is None else done_before + (steps - left), total)
    checkpoint(stage)

"""A stand-in stability estimator for tests. Runs no physics.

Its raw ddG is a deterministic function of the mutation text plus a small
per-snapshot jitter, so the stability node, its uncertainty and the validation
plumbing can be exercised without OpenMM. Never mistake it for a prediction.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from .stability_base import StabilityEstimate


class FakeStabilityEstimator:
    name = "fake-stability"
    version = "1"

    def __init__(self, jitter: float = 0.3, table: dict[str, float] | None = None) -> None:
        self.jitter = jitter
        self.table = dict(table or {})  # mutation string -> raw ddG to return
        self.calls: list[list[str]] = []

    def config(self) -> dict[str, Any]:
        return {"jitter": self.jitter, "table": dict(sorted(self.table.items()))}

    def estimate(self, wt_snapshots, mut_snapshots, mutations) -> StabilityEstimate:
        self.calls.append(list(mutations))
        key = "+".join(mutations)
        digest = hashlib.sha256(key.encode()).digest()
        centre = self.table.get(key, (digest[0] / 255.0) * 4.0 - 1.0)
        rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
        n = max(len(wt_snapshots), 2)
        samples = {"all": tuple(float(x) for x in centre + rng.normal(0, self.jitter, n))}
        return StabilityEstimate(self.combine(samples), samples, meta={"fake": True})

    @staticmethod
    def combine(samples: dict[str, Any]) -> float:
        return float(np.mean(samples["all"]))

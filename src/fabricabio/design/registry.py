"""Turns the backend names in a design document into backend objects.

Constructing a backend is cheap (no model is loaded, nothing runs); work only
happens when a node is evaluated. Tests pass their own registry with spy
backends to prove that editing a design never calls one.

The real backends are configured exactly like scripts/run_gb1_stability.py, so
a design with the same settings produces the same cache keys and reuses results
the script already computed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .document import MDSpec, StabilitySpec, StructureSpec


class BackendRegistry:
    def __init__(self, root: str | Path = ".", threads: int | None = None) -> None:
        """root: folder that relative paths in the design (predictions, calibration)
        are resolved against, normally the project root."""
        self.root = Path(root)
        self.threads = threads

    def _path(self, value: str) -> Path:
        p = Path(value)
        return p if p.is_absolute() else self.root / p

    def structure(self, spec: StructureSpec) -> Any:
        if spec.backend == "fake":
            from ..backends.fake import FakeStructureBackend

            return FakeStructureBackend(seed=spec.seed)
        from ..backends.folder import FolderStructureBackend

        return FolderStructureBackend(self._path(spec.root), label=spec.label)

    def mutant_builder(self, spec: StructureSpec) -> Any:
        if spec.mutant_builder == "fake":
            from ..backends.mutate_fake import FakeMutantBuilder

            return FakeMutantBuilder()
        from ..backends.mutate import PDBFixerMutantBuilder

        return PDBFixerMutantBuilder(threads=self.threads)

    def md(self, spec: MDSpec) -> Any:
        if spec.backend == "fake":
            from ..backends.md_fake import FakeMDBackend

            # Small jitter keeps the demo animation readable (secondary structure survives).
            return FakeMDBackend(noise=0.15, n_snapshots=spec.snapshots)
        from ..backends.md_openmm import OpenMMBackend

        return OpenMMBackend(n_snapshots=spec.snapshots, threads=self.threads)

    def stability(self, spec: StabilitySpec) -> Any:
        if spec.estimator == "fake":
            from ..backends.stability_fake import FakeStabilityEstimator

            return FakeStabilityEstimator()
        from ..backends.stability_lra import LRAStabilityEstimator

        return LRAStabilityEstimator(max_frames=spec.frames, threads=self.threads)

    def calibration(self, spec: StabilitySpec) -> Any:
        if not spec.calibration:
            return None
        from ..features.stability import Calibration

        path = self._path(spec.calibration)
        data = json.loads(path.read_text())
        return Calibration(
            data["slope"], data["intercept"], data["model_rmse_kcal"], source=spec.calibration
        )

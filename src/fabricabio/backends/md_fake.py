"""A stand-in MD backend for tests and development.

It runs no physics. It takes the C-alpha positions from the input PDB and adds
random jitter (and, optionally, a slow per-residue drift) so the node, the
caching and the analysis can be exercised without OpenMM or a GPU. Never
mistake its output for a simulation.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from .md_base import MDSettings, Trajectory


def parse_ca_positions(pdb: str) -> np.ndarray:
    """C-alpha coordinates (n, 3) in angstroms from fixed-column PDB text."""
    rows = [
        (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        for line in pdb.splitlines()
        if line.startswith("ATOM") and line[12:16].strip() == "CA"
    ]
    if not rows:
        raise ValueError("no C-alpha atoms found in PDB text")
    return np.array(rows)


class FakeMDBackend:
    name = "fake-md"
    version = "1"

    def __init__(self, noise: float = 0.5, drift: float = 0.0, seed: int = 0) -> None:
        """noise: per-coordinate jitter in angstroms. drift: total per-residue
        wander over the run in angstroms (0 = a perfectly stable run)."""
        self.noise, self.drift, self.seed = noise, drift, seed
        self.calls: list[str] = []  # PDB texts run, so tests can count work

    def config(self) -> dict[str, Any]:
        return {"noise": self.noise, "drift": self.drift, "seed": self.seed}

    def run(self, pdb: str, settings: MDSettings) -> Trajectory:
        settings.validate()
        self.calls.append(pdb)
        base = parse_ca_positions(pdb)
        digest = hashlib.sha256(f"{self.seed}:{settings.seed}:{pdb}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))

        n_frames, n_res = settings.n_frames, len(base)
        directions = rng.normal(size=(n_res, 3))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        progress = (np.arange(n_frames) / max(n_frames - 1, 1))[:, None, None]
        frames = (
            base[None]
            + rng.normal(0.0, self.noise, size=(n_frames, n_res, 3))
            + self.drift * progress * directions[None]
        )
        times = settings.report_interval_ps * np.arange(1, n_frames + 1)
        return Trajectory(frames, times, meta={"fake": True})

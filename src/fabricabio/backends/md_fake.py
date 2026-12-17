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

    def __init__(
        self,
        noise: float = 0.5,
        drift: float = 0.0,
        seed: int = 0,
        nh_wobble: float | list[float] | np.ndarray | None = None,
        n_snapshots: int = 0,
    ) -> None:
        """noise: per-coordinate jitter in angstroms. drift: total per-residue
        wander over the run in angstroms (0 = a perfectly stable run).
        nh_wobble: None for no N-H data; otherwise the random wobble applied to
        each N-H direction (a number, or one per residue). Small wobble w gives
        S2 close to (1 - 3 w^2)^2."""
        self.noise, self.drift, self.seed, self.nh_wobble = noise, drift, seed, nh_wobble
        self.n_snapshots = n_snapshots
        self.calls: list[str] = []  # PDB texts run, so tests can count work

    def config(self) -> dict[str, Any]:
        wobble = self.nh_wobble
        if wobble is not None:
            wobble = np.asarray(wobble, dtype=float).round(4).tolist()
        config = {"noise": self.noise, "drift": self.drift, "seed": self.seed, "nh_wobble": wobble}
        if self.n_snapshots:
            config["n_snapshots"] = self.n_snapshots
        return config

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

        amide_n = amide_h = None
        if self.nh_wobble is not None:
            sigma = np.broadcast_to(np.asarray(self.nh_wobble, dtype=float), (n_res,))
            direction = rng.normal(size=(n_res, 3))
            direction /= np.linalg.norm(direction, axis=1, keepdims=True)
            vectors = direction[None] + sigma[None, :, None] * rng.normal(size=(n_frames, n_res, 3))
            vectors /= np.linalg.norm(vectors, axis=2, keepdims=True)
            amide_n = frames + np.array([1.2, 0.4, 0.0])[None, None, :]
            amide_h = amide_n + 1.01 * vectors
        snapshots = None
        if self.n_snapshots:
            # The input PDB with every ATOM line shifted by its frame's C-alpha jitter.
            picks = np.linspace(0, n_frames - 1, self.n_snapshots).round().astype(int)
            snapshots = tuple(_shift_pdb(pdb, frames[i] - base) for i in picks)
        return Trajectory(
            frames, times, meta={"fake": True}, amide_n=amide_n, amide_h=amide_h, snapshots=snapshots
        )


def _shift_pdb(pdb: str, ca_shift: np.ndarray) -> str:
    """Move each residue's atoms by that residue's C-alpha displacement."""
    out, residue_index, last = [], -1, None
    for line in pdb.splitlines():
        if line.startswith(("ATOM", "HETATM")):
            key = line[21:27]
            if key != last:
                residue_index, last = residue_index + 1, key
            dx, dy, dz = ca_shift[min(residue_index, len(ca_shift) - 1)]
            x, y, z = float(line[30:38]) + dx, float(line[38:46]) + dy, float(line[46:54]) + dz
            line = f"{line[:30]}{x:8.3f}{y:8.3f}{z:8.3f}{line[54:]}"
        out.append(line)
    return "\n".join(out) + "\n"


class FakeRegionMDBackend:
    """Stand-in region-only MD backend for tests: no physics.

    Keeps the region and the residues within buffer_angstrom of it (C-alpha distances,
    so no hydrogens or heavy-atom detail are needed), and jitters their C-alpha
    positions like FakeMDBackend, with the buffer residues damped by the damping factor.
    """

    name = "fake-md-region"
    version = "1"

    def __init__(self, noise: float = 0.5, buffer_angstrom: float = 6.0,
                 damping: float = 0.5, seed: int = 0) -> None:
        self.noise, self.buffer_angstrom, self.damping, self.seed = (
            noise, buffer_angstrom, damping, seed)
        self.calls: list[tuple[int, ...]] = []  # regions run, so tests can count work

    def config(self) -> dict[str, Any]:
        return {"noise": self.noise, "buffer_angstrom": self.buffer_angstrom,
                "damping": self.damping, "seed": self.seed}

    def run_region(self, pdb: str, residues, settings: MDSettings):
        import time

        from .md_region_base import RegionTrajectory, select_region

        settings.validate()
        t = time.perf_counter()
        ca = parse_ca_positions(pdb)
        sel = select_region([c[None] for c in ca], residues, self.buffer_angstrom)
        self.calls.append(sel.region)
        digest = hashlib.sha256(f"{self.seed}:{settings.seed}:{sel.region}:{pdb}".encode())
        rng = np.random.default_rng(int.from_bytes(digest.digest()[:8], "little"))
        kept = list(sel.kept)
        scale = np.array([1.0 if i in sel.region else self.damping for i in kept])
        jitter = rng.normal(0.0, self.noise, size=(settings.n_frames, len(kept), 3))
        frames = ca[kept][None] + jitter * scale[None, :, None]
        times = settings.report_interval_ps * np.arange(1, settings.n_frames + 1)
        wall = time.perf_counter() - t
        return RegionTrajectory(sel, frames, times, meta={
            "fake": True, "n_atoms": len(kept), "n_atoms_full": len(ca),
            "wall_seconds": wall, "total_seconds": wall})

"""Crash-safe progress for a long MD production run (no OpenMM needed here).

A run keeps one folder:

    system.pdb      the solvated system the run started from (solvation is
                    random, so a resumed run must reuse it, not rebuild it)
    frames.npz      the frames collected so far
    state_<n>.xml   the simulation state (positions, velocities, box) after n frames
    progress.json   which state is current, and a fingerprint of the run

Saving writes frames, then the new state file, and only then updates
progress.json, which is the single commit point. A crash at any moment leaves
progress.json pointing at a complete, consistent earlier save. Resuming checks
the fingerprint, so changing the structure, settings or backend starts fresh
instead of mixing two different runs.

A resumed run is statistically equivalent to an uninterrupted one, not
bit-for-bit identical: the random-number stream restarts at the resume point.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


def run_fingerprint(pdb: str, settings_params: dict[str, Any], backend_identity: dict[str, Any]) -> str:
    """Identity of a run: the input structure, every setting, and the backend."""
    payload = json.dumps(
        {"pdb": hashlib.sha256(pdb.encode()).hexdigest(), "settings": settings_params, "backend": backend_identity},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


@dataclass
class Resume:
    frames_done: int
    state_xml: str
    arrays: dict[str, np.ndarray]  # each truncated to exactly frames_done frames
    system_pdb: str
    extra: dict[str, Any] = field(default_factory=dict)


class RunCheckpoint:
    def __init__(self, folder: str | os.PathLike[str], fingerprint: str) -> None:
        self.folder = Path(folder)
        self.fingerprint = fingerprint

    # -- paths ------------------------------------------------------------------

    @property
    def _progress(self) -> Path:
        return self.folder / "progress.json"

    @property
    def _frames(self) -> Path:
        return self.folder / "frames.npz"

    @property
    def _system(self) -> Path:
        return self.folder / "system.pdb"

    # -- atomic writes ------------------------------------------------------------

    @staticmethod
    def _atomic_write(path: Path, data: bytes) -> None:
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_bytes(data)
        os.replace(temporary, path)

    def _write_frames(self, arrays: dict[str, np.ndarray]) -> None:
        temporary = self._frames.with_name("frames.npz.tmp")
        with temporary.open("wb") as handle:
            np.savez(handle, **arrays)
        os.replace(temporary, self._frames)

    def _write_state(self, frames_done: int, state_xml: str) -> str:
        name = f"state_{frames_done}.xml"
        self._atomic_write(self.folder / name, state_xml.encode("utf-8"))
        return name

    # -- public API ------------------------------------------------------------------

    def start_fresh(self, system_pdb: str) -> None:
        """Begin a new run: discard anything older and record the solvated system."""
        shutil.rmtree(self.folder, ignore_errors=True)
        self.folder.mkdir(parents=True, exist_ok=True)
        self._atomic_write(self._system, system_pdb.encode("utf-8"))

    def save(
        self,
        frames_done: int,
        state_xml: str,
        arrays: dict[str, np.ndarray],
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Record progress. `arrays` holds ALL frames collected so far."""
        self.folder.mkdir(parents=True, exist_ok=True)
        self._write_frames(arrays)
        state_name = self._write_state(frames_done, state_xml)
        progress = {
            "fingerprint": self.fingerprint,
            "frames_done": frames_done,
            "state_file": state_name,
            "extra": extra or {},
        }
        self._atomic_write(self._progress, json.dumps(progress).encode("utf-8"))  # commit point
        for old in self.folder.glob("state_*.xml"):
            if old.name != state_name:
                old.unlink(missing_ok=True)

    def resume(self) -> Resume | None:
        """The latest consistent save for THIS run, or None to start fresh."""
        try:
            progress = json.loads(self._progress.read_text(encoding="utf-8"))
            if progress.get("fingerprint") != self.fingerprint:
                return None
            frames_done = int(progress["frames_done"])
            state_xml = (self.folder / progress["state_file"]).read_text(encoding="utf-8")
            system_pdb = self._system.read_text(encoding="utf-8")
            with np.load(self._frames, allow_pickle=False) as data:
                arrays = {name: data[name][:frames_done] for name in data.files}
            if any(len(array) != frames_done for array in arrays.values()):
                return None  # fewer frames on disk than progress claims
            return Resume(frames_done, state_xml, arrays, system_pdb, dict(progress.get("extra", {})))
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def clear(self) -> None:
        shutil.rmtree(self.folder, ignore_errors=True)

"""Settings, trajectory type and backend interface for molecular dynamics.

Like the structure backends, MD backends are interchangeable: the graph only
sees run(pdb, settings) -> Trajectory. Version 1 ships a real OpenMM backend
(Amber, fixed charges) and a fake one for tests. An AMOEBA+ backend will be a
third implementation of the same interface.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

import numpy as np


@dataclass(frozen=True)
class MDSettings:
    """Everything that changes the physics or the sampling. All of it is part
    of the node's cache key."""

    forcefield: tuple[str, ...] = ("amber14-all.xml", "amber14/tip3p.xml")
    padding_nm: float = 1.0
    ionic_strength_molar: float = 0.15
    temperature_k: float = 300.0
    pressure_bar: float = 1.0
    timestep_fs: float = 2.0
    equilibration_ps: float = 100.0
    production_ps: float = 1000.0
    report_interval_ps: float = 10.0
    seed: int = 0
    # "explicit" (TIP3P box, PME, NPT) or "implicit" (GBn2 continuum, no box).
    # Implicit is ~10-50x cheaper on a CPU; use MDSettings.implicit_defaults().
    solvent: str = "explicit"

    @classmethod
    def implicit_defaults(cls, **overrides: Any) -> MDSettings:
        """Settings for GBn2 implicit-solvent MD (amber14 + implicit/gbn2.xml)."""
        base = {"forcefield": ("amber14-all.xml", "implicit/gbn2.xml"), "solvent": "implicit"}
        base.update(overrides)
        return cls(**base)

    @classmethod
    def amoeba_defaults(cls, **overrides: Any) -> MDSettings:
        """Settings for the AMOEBA backend (backends/md_amoeba.py): AMOEBA 2018 with
        Generalized Kirkwood implicit solvent, 1 fs steps (no constraints), and tiny
        run lengths, because polarizable MD on a CPU is very slow (see
        docs/amoeba-evaluation.md for measured speeds)."""
        base = {
            "forcefield": ("amoeba2018.xml", "amoeba2018_gk.xml"),
            "solvent": "implicit",
            "timestep_fs": 1.0,
            "equilibration_ps": 0.2,
            "production_ps": 1.0,
            "report_interval_ps": 0.1,
        }
        base.update(overrides)
        return cls(**base)

    @property
    def n_frames(self) -> int:
        return round(self.production_ps / self.report_interval_ps)

    @property
    def steps_per_frame(self) -> int:
        return round(self.report_interval_ps * 1000.0 / self.timestep_fs)

    def validate(self) -> None:
        if self.timestep_fs <= 0 or self.report_interval_ps <= 0 or self.production_ps <= 0:
            raise ValueError("timestep, report interval and production time must be positive")
        if self.equilibration_ps < 0 or self.padding_nm <= 0:
            raise ValueError("equilibration must be >= 0 and padding must be positive")
        exact = self.report_interval_ps * 1000.0 / self.timestep_fs
        if abs(exact - round(exact)) > 1e-6:
            raise ValueError("report_interval_ps must be a whole number of timesteps")
        if self.solvent not in ("explicit", "implicit"):
            raise ValueError(f"solvent must be 'explicit' or 'implicit', got {self.solvent!r}")
        if self.n_frames < 4:
            raise ValueError(
                f"need at least 4 frames (production/report interval), got {self.n_frames}"
            )

    def to_params(self) -> dict[str, Any]:
        """JSON-serializable form, for Feature params."""
        params = asdict(self)
        params["forcefield"] = list(self.forcefield)
        if self.solvent == "explicit":
            # Omitted at its default so cache keys from before this field existed stay valid.
            del params["solvent"]
        return params


@dataclass
class Trajectory:
    """Positions over the production run.

    ca_angstrom: C-alpha positions, shape (frames, residues, 3), in angstroms.
    time_ps: shape (frames,), time since the start of production.
    meta: run details (platform, speed, software versions, ...). Provenance only.
    snapshots: optional all-atom protein PDB snapshots from production.
    amide_n, amide_h: optional backbone amide nitrogen and hydrogen positions,
        same shape as ca_angstrom, NaN for residues with no amide hydrogen
        (proline, and the N-terminal residue). Needed for N-H order parameters.
    """

    ca_angstrom: np.ndarray
    time_ps: np.ndarray
    meta: dict[str, Any] = field(default_factory=dict)
    amide_n: np.ndarray | None = None
    amide_h: np.ndarray | None = None
    # Optional all-atom protein snapshots (PDB text, hydrogens included, no
    # solvent) evenly spaced over production. Needed by the stability node.
    snapshots: tuple[str, ...] | None = None


class MDBackend(Protocol):
    name: str
    version: str

    def config(self) -> dict[str, Any]:
        """JSON-serializable settings that affect results; part of the cache key."""
        ...

    def run(self, pdb: str, settings: MDSettings) -> Trajectory: ...

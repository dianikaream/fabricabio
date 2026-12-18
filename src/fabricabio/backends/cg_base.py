"""Settings, result types, and backend protocol for coarse-grained (CG) dynamics."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

import numpy as np

from ..features.assembly import AssemblyData, MembraneSpec


@dataclass(frozen=True)
class CGSettings:
    """Physics and sampling parameters for C-alpha coarse-grained dynamics.

    All fields participate in the Feature node's cache key.
    """

    temperature_k: float = 300.0
    ionic_strength_molar: float = 0.15
    timestep_fs: float = 10.0
    friction_per_ps: float = 0.5
    equilibration_ps: float = 50.0
    production_ps: float = 500.0
    report_interval_ps: float = 5.0
    native_cutoff_angstrom: float = 8.0
    interface_cutoff_angstrom: float = 8.0
    intra_contact_kj_mol: float = 6.0
    interface_contact_kj_mol: float = 4.0
    nonbonded_cutoff_nm: float = 2.0
    seed: int = 0

    @property
    def n_frames(self) -> int:
        return round(self.production_ps / self.report_interval_ps)

    @property
    def steps_per_frame(self) -> int:
        return round(self.report_interval_ps * 1000.0 / self.timestep_fs)

    def validate(self) -> None:
        if self.temperature_k <= 0:
            raise ValueError("temperature_k must be positive")
        if self.ionic_strength_molar <= 0:
            raise ValueError("ionic_strength_molar must be positive")
        if self.timestep_fs <= 0 or self.report_interval_ps <= 0 or self.production_ps <= 0:
            raise ValueError("timestep, report interval, and production time must be positive")
        if self.friction_per_ps <= 0:
            raise ValueError("friction_per_ps must be positive")
        if self.equilibration_ps < 0:
            raise ValueError("equilibration_ps must be non-negative")
        if self.native_cutoff_angstrom <= 0 or self.interface_cutoff_angstrom <= 0:
            raise ValueError("contact cutoffs must be positive")
        if self.nonbonded_cutoff_nm <= 0:
            raise ValueError("nonbonded_cutoff_nm must be positive")
        exact = self.report_interval_ps * 1000.0 / self.timestep_fs
        if abs(exact - round(exact)) > 1e-6:
            raise ValueError("report_interval_ps must be a whole number of timesteps")
        if self.n_frames < 4:
            raise ValueError(
                f"need at least 4 frames (production_ps / report_interval_ps), got {self.n_frames}"
            )

    def to_params(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CGSimulationResult:
    """Raw trajectory and timing output of one coarse-grained simulation."""

    ca_angstrom: np.ndarray
    times_ps: np.ndarray
    potential_energy_kj_mol: np.ndarray
    wall_seconds: float
    ns_per_day: float
    backend: str
    seed: int = 0
    meta: dict[str, Any] = field(default_factory=dict)


class CoarseGrainedBackend(Protocol):
    name: str

    def run(
        self,
        assembly: AssemblyData,
        settings: CGSettings,
        membrane: MembraneSpec | None = None,
    ) -> CGSimulationResult: ...

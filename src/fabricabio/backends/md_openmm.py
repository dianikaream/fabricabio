"""Real MD with OpenMM: fixed-charge Amber force field, explicit TIP3P water, NPT.

Pipeline: add missing atoms and hydrogens (PDBFixer) -> solvate and add ions
-> minimize -> equilibrate -> production, saving C-alpha positions every
report interval. Uses CUDA if present, else OpenCL, else CPU (very slow).

OpenMM and PDBFixer are imported inside run(), so the rest of the package
works without them. Needs: conda install -c conda-forge openmm pdbfixer
"""

from __future__ import annotations

import io
import time
from typing import Any

import numpy as np

from .md_base import MDSettings, Trajectory


class OpenMMBackend:
    name = "openmm-amber14"
    version = "1"

    def __init__(self, precision: str = "mixed") -> None:
        self.precision = precision  # "single", "mixed" or "double" (GPU platforms)

    def config(self) -> dict[str, Any]:
        return {"precision": self.precision}

    def run(self, pdb: str, settings: MDSettings) -> Trajectory:
        import openmm as mm
        from openmm import app, unit
        from pdbfixer import PDBFixer

        settings.validate()
        kelvin = settings.temperature_k * unit.kelvin

        # 1. Complete the structure: missing heavy atoms, then hydrogens at pH 7.
        fixer = PDBFixer(pdbfile=io.StringIO(pdb))
        fixer.findMissingResidues()
        fixer.findMissingAtoms()
        fixer.addMissingAtoms()
        fixer.addMissingHydrogens(7.0)
        n_protein_residues = fixer.topology.getNumResidues()

        # 2. Solvate and neutralize.
        forcefield = app.ForceField(*settings.forcefield)
        modeller = app.Modeller(fixer.topology, fixer.positions)
        modeller.addSolvent(
            forcefield,
            model="tip3p",
            padding=settings.padding_nm * unit.nanometer,
            ionicStrength=settings.ionic_strength_molar * unit.molar,
        )

        # 3. System: PME electrostatics, bonds to hydrogen constrained, NPT.
        system = forcefield.createSystem(
            modeller.topology,
            nonbondedMethod=app.PME,
            nonbondedCutoff=1.0 * unit.nanometer,
            constraints=app.HBonds,
        )
        system.addForce(mm.MonteCarloBarostat(settings.pressure_bar * unit.bar, kelvin, 25))
        integrator = mm.LangevinMiddleIntegrator(
            kelvin, 1.0 / unit.picosecond, settings.timestep_fs * unit.femtosecond
        )
        integrator.setRandomNumberSeed(settings.seed)

        platform_name = self._pick_platform(mm)
        properties = {"Precision": self.precision} if platform_name != "CPU" else {}
        simulation = app.Simulation(
            modeller.topology,
            system,
            integrator,
            mm.Platform.getPlatformByName(platform_name),
            properties,
        )

        # 4. Minimize, equilibrate.
        simulation.context.setPositions(modeller.positions)
        simulation.minimizeEnergy()
        simulation.context.setVelocitiesToTemperature(kelvin, settings.seed)
        simulation.step(round(settings.equilibration_ps * 1000.0 / settings.timestep_fs))

        # 5. Production, saving C-alpha positions only.
        ca_indices = [
            atom.index
            for atom in modeller.topology.atoms()
            if atom.name == "CA" and atom.residue.index < n_protein_residues
        ]
        if len(ca_indices) != n_protein_residues:
            raise ValueError(
                f"expected one C-alpha per residue, found {len(ca_indices)} for "
                f"{n_protein_residues} residues (non-standard residues?)"
            )

        frames = []
        started = time.perf_counter()
        for _ in range(settings.n_frames):
            simulation.step(settings.steps_per_frame)
            state = simulation.context.getState(getPositions=True)
            positions = state.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
            frames.append(np.asarray(positions)[ca_indices])
        wall = time.perf_counter() - started

        production_ns = settings.production_ps / 1000.0
        return Trajectory(
            ca_angstrom=np.stack(frames),
            time_ps=settings.report_interval_ps * np.arange(1, settings.n_frames + 1),
            meta={
                "platform": platform_name,
                "openmm_version": mm.__version__,
                "n_atoms": system.getNumParticles(),
                "wall_seconds": round(wall, 2),
                "ns_per_day": round(production_ns / wall * 86400.0, 1) if wall > 0 else None,
                "forcefield": list(settings.forcefield),
            },
        )

    @staticmethod
    def _pick_platform(mm) -> str:
        available = {mm.Platform.getPlatform(i).getName() for i in range(mm.Platform.getNumPlatforms())}
        for name in ("CUDA", "OpenCL", "CPU"):
            if name in available:
                return name
        raise RuntimeError(f"no usable OpenMM platform among {sorted(available)}")

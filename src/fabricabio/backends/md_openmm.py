"""Real MD with OpenMM: fixed-charge Amber force field, explicit TIP3P water, NPT.

Pipeline: add missing atoms and hydrogens (PDBFixer) -> solvate and add ions
-> minimize -> equilibrate -> production, saving C-alpha and backbone N-H
positions every report interval. Uses CUDA if present, else OpenCL, else CPU
(very slow).

Long runs can survive interruptions (a Colab disconnect, a power cut): give the
backend a checkpoint_dir and an identical call resumes from the last save. See
md_checkpoint.py for how that is made crash-safe.

OpenMM and PDBFixer are imported inside run(), so the rest of the package
works without them. Needs: conda install -c conda-forge openmm pdbfixer
"""

from __future__ import annotations

import io
import time
from pathlib import Path
from typing import Any

import numpy as np

from .md_base import MDSettings, Trajectory
from .md_checkpoint import RunCheckpoint, run_fingerprint


class OpenMMBackend:
    name = "openmm-amber14"
    version = "1"

    def __init__(
        self,
        precision: str = "mixed",
        checkpoint_dir: str | Path | None = None,
        checkpoint_every: int = 50,
    ) -> None:
        """precision: "single", "mixed" or "double" (GPU platforms).

        checkpoint_dir: if set, progress is saved there (one sub-folder per
        distinct run) every `checkpoint_every` frames, and an identical call
        after an interruption resumes instead of restarting. It does not affect
        results, so it is not part of the cache key.
        """
        if checkpoint_every < 1:
            raise ValueError("checkpoint_every must be at least 1")
        self.precision = precision
        self.checkpoint_dir = None if checkpoint_dir is None else Path(checkpoint_dir)
        self.checkpoint_every = checkpoint_every
        self._crash_after_frames: int | None = None  # test hook: simulate an interruption

    def config(self) -> dict[str, Any]:
        return {"precision": self.precision}

    def run(self, pdb: str, settings: MDSettings) -> Trajectory:
        import openmm as mm
        from openmm import app, unit
        from pdbfixer import PDBFixer

        settings.validate()
        kelvin = settings.temperature_k * unit.kelvin

        checkpoint = None
        if self.checkpoint_dir is not None:
            identity = {"name": self.name, "version": self.version, **self.config()}
            fingerprint = run_fingerprint(pdb, settings.to_params(), identity)
            checkpoint = RunCheckpoint(self.checkpoint_dir / fingerprint[:16], fingerprint)
        resumed = checkpoint.resume() if checkpoint is not None else None
        forcefield = app.ForceField(*settings.forcefield)

        if resumed is not None:
            # Reuse the exact solvated system this run started from (solvation is random).
            solvated = app.PDBFile(io.StringIO(resumed.system_pdb))
            topology, positions = solvated.topology, solvated.positions
            n_protein_residues = int(resumed.extra["n_protein_residues"])
        else:
            # 1. Complete the structure: missing heavy atoms, then hydrogens at pH 7.
            fixer = PDBFixer(pdbfile=io.StringIO(pdb))
            fixer.findMissingResidues()
            fixer.findMissingAtoms()
            fixer.addMissingAtoms()
            fixer.addMissingHydrogens(7.0)
            n_protein_residues = fixer.topology.getNumResidues()

            # 2. Solvate and neutralize.
            modeller = app.Modeller(fixer.topology, fixer.positions)
            modeller.addSolvent(
                forcefield,
                model="tip3p",
                padding=settings.padding_nm * unit.nanometer,
                ionicStrength=settings.ionic_strength_molar * unit.molar,
            )
            topology, positions = modeller.topology, modeller.positions
            if checkpoint is not None:
                buffer = io.StringIO()
                app.PDBFile.writeFile(topology, positions, buffer, keepIds=True)
                checkpoint.start_fresh(buffer.getvalue())

        # 3. System: PME electrostatics, bonds to hydrogen constrained, NPT.
        system = forcefield.createSystem(
            topology,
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
            topology,
            system,
            integrator,
            mm.Platform.getPlatformByName(platform_name),
            properties,
        )

        # Which atoms to record. Residues without an atom named "H" (proline, the
        # N-terminal residue) get NaN amide positions.
        ca_indices = [
            atom.index for atom in topology.atoms() if atom.name == "CA" and atom.residue.index < n_protein_residues
        ]
        if len(ca_indices) != n_protein_residues:
            raise ValueError(
                f"expected one C-alpha per residue, found {len(ca_indices)} for "
                f"{n_protein_residues} residues (non-standard residues?)"
            )
        residues = list(topology.residues())[:n_protein_residues]
        n_index = [next((a.index for a in r.atoms() if a.name == "N"), -1) for r in residues]
        h_index = [next((a.index for a in r.atoms() if a.name == "H"), -1) for r in residues]
        has_amide = np.array([n >= 0 and h >= 0 for n, h in zip(n_index, h_index)])
        n_index, h_index = np.array(n_index), np.array(h_index)

        def collected() -> dict[str, np.ndarray]:
            empty = np.zeros((0, n_protein_residues, 3))
            return {
                "ca": np.stack(frames) if frames else empty,
                "amide_n": np.stack(amide_n) if amide_n else empty,
                "amide_h": np.stack(amide_h) if amide_h else empty,
            }

        def save_progress(frames_done: int) -> None:
            if checkpoint is None:
                return
            state = simulation.context.getState(getPositions=True, getVelocities=True, getParameters=True)
            checkpoint.save(
                frames_done,
                mm.XmlSerializer.serialize(state),
                collected(),
                extra={"n_protein_residues": n_protein_residues},
            )

        frames: list[np.ndarray] = []
        amide_n: list[np.ndarray] = []
        amide_h: list[np.ndarray] = []

        if resumed is not None:
            # 4'. Restore the saved state; minimization and equilibration are already done.
            simulation.context.setState(mm.XmlSerializer.deserialize(resumed.state_xml))
            start = resumed.frames_done
            frames = list(resumed.arrays["ca"])
            amide_n = list(resumed.arrays["amide_n"])
            amide_h = list(resumed.arrays["amide_h"])
        else:
            # 4. Minimize, equilibrate.
            simulation.context.setPositions(positions)
            simulation.minimizeEnergy()
            simulation.context.setVelocitiesToTemperature(kelvin, settings.seed)
            simulation.step(round(settings.equilibration_ps * 1000.0 / settings.timestep_fs))
            start = 0
            save_progress(0)

        # 5. Production.
        started = time.perf_counter()
        for index in range(start, settings.n_frames):
            simulation.step(settings.steps_per_frame)
            state = simulation.context.getState(getPositions=True)
            all_positions = np.asarray(state.getPositions(asNumpy=True).value_in_unit(unit.angstrom))
            frames.append(all_positions[ca_indices])
            n_frame = np.full((n_protein_residues, 3), np.nan)
            h_frame = np.full((n_protein_residues, 3), np.nan)
            n_frame[has_amide] = all_positions[n_index[has_amide]]
            h_frame[has_amide] = all_positions[h_index[has_amide]]
            amide_n.append(n_frame)
            amide_h.append(h_frame)

            done = index + 1
            if done % self.checkpoint_every == 0 or done == settings.n_frames:
                save_progress(done)
            if self._crash_after_frames is not None and done >= self._crash_after_frames:
                raise RuntimeError("simulated interruption (test hook)")
        wall = time.perf_counter() - started

        session_ns = (settings.n_frames - start) * settings.report_interval_ps / 1000.0
        return Trajectory(
            ca_angstrom=np.stack(frames),
            amide_n=np.stack(amide_n),
            amide_h=np.stack(amide_h),
            time_ps=settings.report_interval_ps * np.arange(1, settings.n_frames + 1),
            meta={
                "platform": platform_name,
                "openmm_version": mm.__version__,
                "n_atoms": system.getNumParticles(),
                "wall_seconds": round(wall, 2),
                "ns_per_day": round(session_ns / wall * 86400.0, 1) if wall > 0 and session_ns > 0 else None,
                "forcefield": list(settings.forcefield),
                "resumed_from_frame": start,
            },
        )

    @staticmethod
    def _pick_platform(mm) -> str:
        available = {mm.Platform.getPlatform(i).getName() for i in range(mm.Platform.getNumPlatforms())}
        for name in ("CUDA", "OpenCL", "CPU"):
            if name in available:
                return name
        raise RuntimeError(f"no usable OpenMM platform among {sorted(available)}")

"""Region-only MD with OpenMM: the region plus a buffer shell, capped and restrained.

Physics, chosen to stay as close as possible to the full-structure run it replaces
(backends/md_openmm.py with MDSettings.implicit_defaults(): amber14 + GBn2, no cutoff,
HBonds constraints, Langevin 2 fs, 300 K):

  1. Complete the structure exactly as the full run does (PDBFixer: missing atoms,
     hydrogens at pH 7), so the region starts from the same coordinates.
  2. Keep the region, every residue with a heavy atom within buffer_angstrom of a region
     heavy atom, and gaps of <= fill_gap residues between kept stretches
     (md_region_base.select_region).
  3. Cap every cut instead of leaving charged artificial termini: the residue before
     a kept stretch becomes an acetyl cap (its CA, C, O -> ACE CH3, C, O) and the one
     after it an N-methylamide cap (its N, CA -> NME N, C). The cap heavy atoms sit
     exactly where the real backbone was; their hydrogens are added by OpenMM's
     Modeller. Real chain termini stay as they are.
  4. Everything else is deleted. Harmonic positional restraints,
     E = 0.5 k |r - r0|^2 with k in kcal/mol/A^2, hold the heavy atoms of the buffer
     and of the caps near their starting positions; they stand in for the removed
     protein, which no longer holds the buffer in place. The region itself is free.
  5. Minimize, equilibrate and run production with the settings of the full run; record
     the C-alpha positions of all kept residues.

GBn2 with no cutoff scales roughly with the square of the atom count, so the saving
comes from the atoms removed. What is lost: the removed protein's interactions with
the region beyond the buffer (electrostatics and the GB descreening it gave), and the
buffer's own freedom (restraints damp it, and through it the region's edges). Whether
that matters is measured, not assumed: validation/m2_region_md.md.

Timings are taken with time.perf_counter(): setup (fixing, cutting, system, context),
minimization + equilibration, production, total.
"""

from __future__ import annotations

import io
import time
from collections.abc import Sequence
from typing import Any

import numpy as np

from ..engine.control import checkpoint, step_chunks
from .md_base import MDSettings
from .md_region_base import RegionTrajectory, select_region

KCAL_PER_A2_TO_KJ_PER_NM2 = 418.4

ACE_KEEP = {"CA": "CH3", "C": "C", "O": "O"}
NME_KEEP = {"N": "N", "CA": "C"}


class OpenMMRegionBackend:
    name = "openmm-amber14-region"
    version = "1"

    def __init__(
        self,
        buffer_angstrom: float = 6.0,
        restraint_kcal_per_a2: float = 1.0,
        fill_gap: int = 2,
        precision: str = "mixed",
        threads: int | None = None,
    ) -> None:
        if buffer_angstrom < 0:
            raise ValueError("buffer_angstrom must be >= 0")
        if restraint_kcal_per_a2 < 0:
            raise ValueError("restraint_kcal_per_a2 must be >= 0")
        if fill_gap < 1:
            raise ValueError("fill_gap must be at least 1")
        self.buffer_angstrom = float(buffer_angstrom)
        self.restraint_kcal_per_a2 = float(restraint_kcal_per_a2)
        self.fill_gap = int(fill_gap)
        self.precision = precision
        self.threads = threads  # CPU threads; does not affect results

    def config(self) -> dict[str, Any]:
        return {"buffer_angstrom": self.buffer_angstrom,
                "restraint_kcal_per_a2": self.restraint_kcal_per_a2,
                "fill_gap": self.fill_gap, "precision": self.precision,
                "caps": "ACE/NME", "restrained": "buffer+cap heavy atoms"}

    def build_fragment(self, pdb: str, residues: Sequence[int], settings: MDSettings):
        """Cut, cap and protonate the fragment. Returns (topology, positions, selection,
        restrained atom indices, n_atoms_full, forcefield, kept C-alpha atom indices in
        kept-residue order). Needs OpenMM and PDBFixer."""
        from openmm import app, unit
        from pdbfixer import PDBFixer

        if settings.solvent != "implicit":
            raise ValueError("region-only MD supports implicit solvent (GBn2) only")
        fixer = PDBFixer(pdbfile=io.StringIO(pdb))
        fixer.findMissingResidues()
        fixer.findMissingAtoms()
        fixer.addMissingAtoms()
        fixer.addMissingHydrogens(7.0)
        top, pos = fixer.topology, fixer.positions
        xyz = np.asarray(pos.value_in_unit(unit.angstrom))
        res = list(top.residues())
        if len({r.chain.index for r in res}) != 1:
            raise ValueError("region-only MD handles single-chain proteins only")
        heavy = [xyz[[a.index for a in r.atoms() if a.element is not None
                      and a.element.symbol != "H"]] for r in res]
        sel = select_region(heavy, residues, self.buffer_angstrom, self.fill_gap)
        kept = set(sel.kept)
        caps = {i: kind for kind, i in sel.caps}

        delete = []
        for r in res:
            if r.index in kept:
                continue
            if r.index in caps:
                keep = ACE_KEEP if caps[r.index] == "ACE" else NME_KEEP
                delete += [a for a in r.atoms() if a.name not in keep]
            else:
                delete += list(r.atoms())
        modeller = app.Modeller(top, pos)
        modeller.delete(delete)
        orig_index = [r.index for r in res if r.index in kept or r.index in caps]
        for r, oi in zip(modeller.topology.residues(), orig_index, strict=True):
            if oi in caps:
                keep = ACE_KEEP if caps[oi] == "ACE" else NME_KEEP
                r.name = caps[oi]
                for a in r.atoms():
                    a.name = keep[a.name]
        forcefield = app.ForceField(*settings.forcefield)
        modeller.addHydrogens(forcefield, pH=7.0)
        ftop = modeller.topology
        restrained, ca = [], []
        for r, oi in zip(ftop.residues(), orig_index, strict=True):
            free = oi in sel.region
            for a in r.atoms():
                if oi in kept and a.name == "CA":
                    ca.append(a.index)
                if not free and a.element is not None and a.element.symbol != "H":
                    restrained.append(a.index)
        if len(ca) != len(sel.kept):
            raise ValueError("expected one C-alpha per kept residue")
        return ftop, modeller.positions, sel, restrained, top.getNumAtoms(), forcefield, ca

    def run_region(self, pdb: str, residues: Sequence[int],
                   settings: MDSettings) -> RegionTrajectory:
        import openmm as mm
        from openmm import app, unit

        settings.validate()
        t0 = time.perf_counter()
        top, pos, sel, restrained, n_full, forcefield, ca = self.build_fragment(
            pdb, residues, settings)
        kelvin = settings.temperature_k * unit.kelvin
        system = forcefield.createSystem(top, nonbondedMethod=app.NoCutoff,
                                         constraints=app.HBonds)
        if self.restraint_kcal_per_a2 > 0 and restrained:
            force = mm.CustomExternalForce("0.5*k*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
            force.addGlobalParameter("k", self.restraint_kcal_per_a2 * KCAL_PER_A2_TO_KJ_PER_NM2)
            for p in ("x0", "y0", "z0"):
                force.addPerParticleParameter(p)
            xyz_nm = np.asarray(pos.value_in_unit(unit.nanometer))
            for i in restrained:
                force.addParticle(i, [float(v) for v in xyz_nm[i]])
            system.addForce(force)
        integrator = mm.LangevinMiddleIntegrator(
            kelvin, 1.0 / unit.picosecond, settings.timestep_fs * unit.femtosecond)
        integrator.setRandomNumberSeed(settings.seed)
        platform = _pick_platform(mm)
        props = {"Precision": self.precision} if platform != "CPU" else {}
        if platform == "CPU" and self.threads:
            props = {"Threads": str(self.threads)}
        sim = app.Simulation(top, system, integrator, mm.Platform.getPlatformByName(platform),
                             props)
        sim.context.setPositions(pos)
        t1 = time.perf_counter()
        checkpoint("minimizing")
        sim.minimizeEnergy()
        sim.context.setVelocitiesToTemperature(kelvin, settings.seed)
        checkpoint("equilibrating")
        step_chunks(sim, round(settings.equilibration_ps * 1000.0 / settings.timestep_fs),
                    settings.steps_per_frame, "equilibrating")
        t2 = time.perf_counter()
        frames = []
        for index in range(settings.n_frames):
            checkpoint(f"region MD frame {index}/{settings.n_frames}", index, settings.n_frames)
            sim.step(settings.steps_per_frame)
            state = sim.context.getState(getPositions=True)
            frames.append(np.asarray(state.getPositions(asNumpy=True)
                                     .value_in_unit(unit.angstrom))[ca])
        t3 = time.perf_counter()
        prod_ns = settings.production_ps / 1000.0
        return RegionTrajectory(
            selection=sel,
            ca_angstrom=np.stack(frames),
            time_ps=settings.report_interval_ps * np.arange(1, settings.n_frames + 1),
            meta={
                "platform": platform, "openmm_version": mm.__version__,
                "n_atoms": top.getNumAtoms(), "n_atoms_full": n_full,
                "n_restrained": len(restrained),
                "n_kept_residues": len(sel.kept), "n_region_residues": len(sel.region),
                "caps": [list(c) for c in sel.caps],
                "setup_seconds": round(t1 - t0, 3),
                "equilibration_seconds": round(t2 - t1, 3),
                "wall_seconds": round(t3 - t2, 3),  # production, as in the full backend
                "total_seconds": round(t3 - t0, 3),
                "ns_per_day": round(prod_ns / (t3 - t2) * 86400.0, 1) if t3 > t2 else None,
                "forcefield": list(settings.forcefield), "solvent": settings.solvent,
            },
        )


def _pick_platform(mm) -> str:
    available = {mm.Platform.getPlatform(i).getName()
                 for i in range(mm.Platform.getNumPlatforms())}
    for name in ("CUDA", "OpenCL", "CPU"):
        if name in available:
            return name
    raise RuntimeError(f"no usable OpenMM platform among {sorted(available)}")

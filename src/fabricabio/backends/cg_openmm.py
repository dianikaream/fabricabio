"""OpenMM C-alpha coarse-grained dynamics backend with optional implicit membrane slab.

Physics summary (transparently reduced representation):
- One bead per amino acid residue at C-alpha positions, with per-residue mass.
- Backbone sequential harmonic bonds (k = 20,000 kJ/mol/nm^2) and harmonic angles
  (k = 40 kJ/mol/rad^2) around reference native geometry.
- Breakable Gaussian Go-like native contacts for intra-chain (|i-j| >= 3) and
  inter-chain interface pairs within the configured cutoffs, with inter-chain
  well depth modulated by Kyte-Doolittle (1982) hydropathy compatibility and
  like-charge repulsion.
- Nonbonded steric repulsion (r^-12, sigma = 0.38 nm), sequence-dependent
  hydrophobic attraction (normalized Kyte-Doolittle 1982 hydropathy), and
  screened Debye-Huckel electrostatics (pH 7 formal charges, eps_r = 80).
- Optional implicit lipid bilayer slab along z using a smooth sigmoidal profile
  parameterized by Wimley & White (1996, Nature Structural Biology 3:842-848)
  whole-residue water-to-octanol transfer free energies.

Limitations:
- This is a C-alpha Go-like coarse-grained model with an implicit continuum
  bilayer slab, NOT an explicit-lipid Martini or all-atom membrane simulation.
  Native contacts bias the fold toward the input structure, so it models local
  flexibility, interface stability/perturbation, and membrane insertion/tilt,
  not de novo folding or unbound protein-protein docking.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from ..engine.control import checkpoint as cancel_point
from ..engine.control import step_chunks
from ..features.assembly import (
    FORMAL_CHARGE_PH7,
    KYTE_DOOLITTLE,
    RESIDUE_MASS_DA,
    WIMLEY_WHITE_OCTANOL_KCAL_MOL,
    AssemblyData,
    MembraneSpec,
)
from .cg_base import CGSettings, CGSimulationResult

KCAL_TO_KJ = 4.184
_COULOMB_WATER_KJ_NM = 138.935458 / 80.0


def _normalized_hydropathy(aa: str) -> float:
    """Normalize Kyte-Doolittle hydropathy (-4.5 .. +4.5) into [0, 1]."""
    return (KYTE_DOOLITTLE.get(aa, 0.0) + 4.5) / 9.0


def _debye_kappa_per_nm(ionic_strength_molar: float, temperature_k: float) -> float:
    """Inverse Debye screening length kappa (nm^-1) in water (eps_r = 80)."""
    # At 300 K and I = 0.15 M, kappa^-1 ~= 0.785 nm -> kappa ~= 1.274 nm^-1.
    return 1.274 * math.sqrt((ionic_strength_molar / 0.15) * (300.0 / temperature_k))


def _angle_rad(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    v1 = a - b
    v2 = c - b
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-8 or n2 < 1e-8:
        return math.pi * 0.6
    cos_t = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return math.acos(cos_t)


class OpenMMCoarseGrainedBackend:
    """C-alpha coarse-grained Langevin dynamics in OpenMM."""

    name = "openmm_cg"

    def __init__(self, platform: str | None = None, threads: int | None = None) -> None:
        self.platform = platform
        self.threads = threads

    def _select_platform(self, openmm: Any) -> tuple[Any, dict[str, str]]:
        props: dict[str, str] = {}
        if self.platform:
            plat = openmm.Platform.getPlatformByName(self.platform)
            if self.platform == "CPU" and self.threads:
                props["Threads"] = str(self.threads)
            return plat, props
        # For small C-alpha systems (50-1000 beads), CPU is fastest and avoids GPU launch overhead.
        for candidate in ("CPU", "Reference"):
            try:
                plat = openmm.Platform.getPlatformByName(candidate)
                if candidate == "CPU" and self.threads:
                    props["Threads"] = str(self.threads)
                return plat, props
            except Exception:
                continue
        return openmm.Platform.getPlatform(0), props

    def _build_system(
        self,
        openmm: Any,
        unit: Any,
        assembly: AssemblyData,
        settings: CGSettings,
        membrane: MembraneSpec | None,
    ) -> tuple[Any, np.ndarray, dict[str, int]]:
        system = openmm.System()
        seq = assembly.sequence
        coords_nm = assembly.ca_angstrom / 10.0
        n_beads = assembly.n_residues

        for aa in seq:
            system.addParticle(RESIDUE_MASS_DA.get(aa, 110.0) * unit.dalton)

        # 1. Sequential backbone harmonic bonds and angles per chain.
        bond_force = openmm.HarmonicBondForce()
        angle_force = openmm.HarmonicAngleForce()
        bonded_exclusions: set[tuple[int, int]] = set()
        chain_slices = assembly.chain_slices

        for chain in assembly.chains:
            start, end = chain_slices[chain.chain_id]
            for idx in range(start, end - 1):
                r0 = float(np.linalg.norm(coords_nm[idx + 1] - coords_nm[idx]))
                r0 = float(np.clip(r0, 0.30, 0.45))
                bond_force.addBond(idx, idx + 1, r0, 20000.0)
                bonded_exclusions.add((idx, idx + 1))
            for idx in range(start, end - 2):
                theta0 = _angle_rad(coords_nm[idx], coords_nm[idx + 1], coords_nm[idx + 2])
                angle_force.addAngle(idx, idx + 1, idx + 2, theta0, 40.0)

        system.addForce(bond_force)
        system.addForce(angle_force)

        # 2. Breakable Gaussian Go-like native contacts (intra-chain + inter-chain).
        go_force = openmm.CustomBondForce("-eps * exp(-((r - r0)^2) / (2.0 * w^2))")
        go_force.addPerBondParameter("eps")
        go_force.addPerBondParameter("r0")
        go_force.addGlobalParameter("w", 0.15)  # 1.5 A well width

        intra_cutoff_nm = settings.native_cutoff_angstrom / 10.0
        inter_cutoff_nm = settings.interface_cutoff_angstrom / 10.0
        n_intra = 0
        n_inter = 0

        # Intra-chain native contacts (|i - j| >= 3).
        for chain in assembly.chains:
            start, end = chain_slices[chain.chain_id]
            sub = coords_nm[start:end]
            n_ch = end - start
            if n_ch >= 4 and settings.intra_contact_kj_mol > 0:
                dists = np.linalg.norm(sub[:, None, :] - sub[None, :, :], axis=-1)
                for i in range(n_ch):
                    for j in range(i + 3, n_ch):
                        d = float(dists[i, j])
                        if d <= intra_cutoff_nm:
                            go_force.addBond(
                                start + i, start + j, [settings.intra_contact_kj_mol, d]
                            )
                            n_intra += 1

        # Inter-chain interface contacts, modulated by sequence compatibility.
        if settings.interface_contact_kj_mol > 0 and assembly.n_chains >= 2:
            chain_list = assembly.chains
            for ci in range(len(chain_list)):
                si, ei = chain_slices[chain_list[ci].chain_id]
                sub_i = coords_nm[si:ei]
                for cj in range(ci + 1, len(chain_list)):
                    sj, ej = chain_slices[chain_list[cj].chain_id]
                    sub_j = coords_nm[sj:ej]
                    dists = np.linalg.norm(sub_i[:, None, :] - sub_j[None, :, :], axis=-1)
                    ia_arr, ib_arr = np.where(dists <= inter_cutoff_nm)
                    for ia, ib in zip(ia_arr.tolist(), ib_arr.tolist(), strict=True):
                        ga = si + ia
                        gb = sj + ib
                        aa_a = seq[ga]
                        aa_b = seq[gb]
                        lam_pair = 0.5 * (
                            _normalized_hydropathy(aa_a) + _normalized_hydropathy(aa_b)
                        )
                        qa = FORMAL_CHARGE_PH7.get(aa_a, 0.0)
                        qb = FORMAL_CHARGE_PH7.get(aa_b, 0.0)
                        compat = 0.5 + lam_pair
                        if qa * qb > 0.25:
                            compat *= 0.25
                        elif qa * qb < -0.25:
                            compat *= 1.15
                        eps_ij = settings.interface_contact_kj_mol * compat
                        go_force.addBond(ga, gb, [eps_ij, float(dists[ia, ib])])
                        n_inter += 1

        system.addForce(go_force)

        # 3. Nonbonded steric repulsion + hydrophobic attraction + screened Debye-Huckel.
        kappa = _debye_kappa_per_nm(settings.ionic_strength_molar, settings.temperature_k)
        nb_expr = (
            "eps_rep * ((sigma_rep / r)^12) "
            "- eps_hyd * 0.5 * (lam1 + lam2) * exp(-((r - r_hyd)^2) / (2.0 * w_hyd^2)) "
            "+ coulomb_k * q1 * q2 * exp(-kappa * r) / r"
        )
        nb_force = openmm.CustomNonbondedForce(nb_expr)
        nb_force.addGlobalParameter("eps_rep", 0.5)
        nb_force.addGlobalParameter("sigma_rep", 0.38)
        nb_force.addGlobalParameter("eps_hyd", 1.2)
        nb_force.addGlobalParameter("r_hyd", 0.60)
        nb_force.addGlobalParameter("w_hyd", 0.25)
        nb_force.addGlobalParameter("coulomb_k", _COULOMB_WATER_KJ_NM)
        nb_force.addGlobalParameter("kappa", kappa)
        nb_force.addPerParticleParameter("lam")
        nb_force.addPerParticleParameter("q")

        for aa in seq:
            nb_force.addParticle([_normalized_hydropathy(aa), FORMAL_CHARGE_PH7.get(aa, 0.0)])

        for i, j in sorted(bonded_exclusions):
            nb_force.addExclusion(i, j)

        nb_force.setNonbondedMethod(openmm.CustomNonbondedForce.CutoffNonPeriodic)
        nb_force.setCutoffDistance(settings.nonbonded_cutoff_nm * unit.nanometer)
        system.addForce(nb_force)

        # 4. Optional implicit membrane slab along z (Wimley-White transfer free energies).
        if membrane is not None:
            membrane.validate()
            mem_expr = (
                "dg_mem / (1.0 + exp((sqrt((z - z_center)^2 + 0.0001) - z_half) / z_width))"
            )
            mem_force = openmm.CustomExternalForce(mem_expr)
            mem_force.addGlobalParameter("z_center", membrane.z_center_angstrom / 10.0)
            mem_force.addGlobalParameter("z_half", membrane.half_thickness_angstrom / 10.0)
            mem_force.addGlobalParameter("z_width", membrane.transition_width_angstrom / 10.0)
            mem_force.addPerParticleParameter("dg_mem")
            for idx, aa in enumerate(seq):
                dg_kj = (
                    membrane.energy_scale
                    * WIMLEY_WHITE_OCTANOL_KCAL_MOL.get(aa, 0.0)
                    * KCAL_TO_KJ
                )
                mem_force.addParticle(idx, [dg_kj])
            system.addForce(mem_force)

        # Remove COM drift only in isotropic solvent (without an external membrane force).
        if membrane is None:
            system.addForce(openmm.CMMotionRemover(100))

        counts = {
            "n_beads": n_beads,
            "n_intra_contacts": n_intra,
            "n_interface_contacts": n_inter,
        }
        return system, coords_nm, counts

    def run(
        self,
        assembly: AssemblyData,
        settings: CGSettings,
        membrane: MembraneSpec | None = None,
    ) -> CGSimulationResult:
        import openmm
        from openmm import unit

        settings.validate()
        cancel_point("initializing CG OpenMM system")

        active_membrane = membrane if membrane is not None else assembly.membrane
        work_assembly = assembly
        if (
            active_membrane is not None
            and assembly.membrane != active_membrane
            and (active_membrane.auto_orient or active_membrane.auto_center)
        ):
            work_assembly = assembly.oriented_for_membrane(active_membrane)

        t_start = time.perf_counter()
        system, coords_nm, counts = self._build_system(
            openmm, unit, work_assembly, settings, active_membrane
        )

        integrator = openmm.LangevinMiddleIntegrator(
            settings.temperature_k * unit.kelvin,
            settings.friction_per_ps / unit.picosecond,
            settings.timestep_fs * unit.femtosecond,
        )
        integrator.setRandomNumberSeed(int(settings.seed))

        platform, props = self._select_platform(openmm)
        context = (
            openmm.Context(system, integrator, platform, props)
            if props
            else openmm.Context(system, integrator, platform)
        )
        positions = [
            openmm.Vec3(float(x), float(y), float(z)) * unit.nanometer for x, y, z in coords_nm
        ]
        context.setPositions(positions)

        cancel_point("minimizing CG assembly")
        openmm.LocalEnergyMinimizer.minimize(
            context, 10.0 * unit.kilojoule_per_mole / unit.nanometer, 500
        )
        context.setVelocitiesToTemperature(
            settings.temperature_k * unit.kelvin, int(settings.seed) + 1
        )

        # Equilibration with cooperative cancellation checks.
        eq_steps = round(settings.equilibration_ps * 1000.0 / settings.timestep_fs)
        n_frames = settings.n_frames
        steps_per_frame = settings.steps_per_frame
        total_steps = eq_steps + n_frames * steps_per_frame

        if eq_steps > 0:
            step_chunks(
                integrator,
                eq_steps,
                chunk=500,
                stage="equilibrating CG assembly",
                done_before=0,
                total=total_steps,
            )

        # Production sampling.
        n_beads = work_assembly.n_residues
        traj = np.empty((n_frames, n_beads, 3), dtype=np.float64)
        times_ps = np.empty(n_frames, dtype=np.float64)
        energies = np.empty(n_frames, dtype=np.float64)

        t_prod_start = time.perf_counter()
        for frame_idx in range(n_frames):
            done_before = eq_steps + frame_idx * steps_per_frame
            step_chunks(
                integrator,
                steps_per_frame,
                chunk=500,
                stage=f"CG production frame {frame_idx + 1}/{n_frames}",
                done_before=done_before,
                total=total_steps,
            )
            state = context.getState(getPositions=True, getEnergy=True)
            pos_nm = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
            traj[frame_idx] = np.asarray(pos_nm, dtype=np.float64) * 10.0
            times_ps[frame_idx] = (frame_idx + 1) * settings.report_interval_ps
            energies[frame_idx] = float(
                state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
            )

        t_end = time.perf_counter()
        prod_seconds = max(t_end - t_prod_start, 1e-6)
        total_seconds = max(t_end - t_start, 1e-6)
        ns_per_day = (settings.production_ps / 1000.0) / (prod_seconds / 86400.0)

        return CGSimulationResult(
            ca_angstrom=traj,
            times_ps=times_ps,
            potential_energy_kj_mol=energies,
            wall_seconds=total_seconds,
            ns_per_day=ns_per_day,
            backend=self.name,
            seed=settings.seed,
            meta={
                "platform": platform.getName(),
                "production_wall_seconds": prod_seconds,
                "has_membrane": active_membrane is not None,
                **counts,
            },
        )

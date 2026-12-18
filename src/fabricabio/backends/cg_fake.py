"""Fast deterministic coarse-grained backend for unit tests without OpenMM."""

from __future__ import annotations

import time

import numpy as np

from ..engine.control import checkpoint as cancel_point
from ..features.assembly import (
    FORMAL_CHARGE_PH7,
    WIMLEY_WHITE_OCTANOL_KCAL_MOL,
    AssemblyData,
    MembraneSpec,
)
from .cg_base import CGSettings, CGSimulationResult


class FakeCoarseGrainedBackend:
    """Analytical/stochastic C-alpha trajectory generator for tests.

    Produces reproducible thermal fluctuations around the reference assembly,
    with larger fluctuations at chain termini, sequence-dependent interface
    perturbation when like-charged mutations are present, and z-centering
    feedback when a MembraneSpec is active.
    """

    name = "fake_cg"

    def run(
        self,
        assembly: AssemblyData,
        settings: CGSettings,
        membrane: MembraneSpec | None = None,
    ) -> CGSimulationResult:
        settings.validate()
        t0 = time.perf_counter()

        active_membrane = membrane if membrane is not None else assembly.membrane
        work_assembly = assembly
        if (
            active_membrane is not None
            and assembly.membrane != active_membrane
            and (active_membrane.auto_orient or active_membrane.auto_center)
        ):
            work_assembly = assembly.oriented_for_membrane(active_membrane)

        rng = np.random.default_rng(int(settings.seed) + 17)
        base = work_assembly.ca_angstrom
        n_frames = settings.n_frames
        n_res = work_assembly.n_residues
        seq = work_assembly.sequence

        # Per-residue fluctuation amplitude: termini fluctuate more than core.
        amp = np.full(n_res, 0.85, dtype=np.float64)
        for chain in work_assembly.chains:
            start, end = work_assembly.chain_slices[chain.chain_id]
            length = end - start
            for local in range(length):
                edge = min(local, length - 1 - local)
                if edge < 3:
                    amp[start + local] += 0.35 * (3 - edge)

        # Modest inter-chain separation drift if interface contacts have like-charge clashes.
        clash_count = 0
        for c in work_assembly.interface_contacts:
            qa = FORMAL_CHARGE_PH7.get(seq[c.global_a], 0.0)
            qb = FORMAL_CHARGE_PH7.get(seq[c.global_b], 0.0)
            if qa * qb > 0.25:
                clash_count += 1

        traj = np.empty((n_frames, n_res, 3), dtype=np.float64)
        times_ps = np.empty(n_frames, dtype=np.float64)
        energies = np.empty(n_frames, dtype=np.float64)

        # Precompute chain separation direction for multi-chain assemblies.
        chain_offsets = np.zeros((n_res, 3), dtype=np.float64)
        if work_assembly.n_chains >= 2 and clash_count > 0:
            overall_com = base.mean(axis=0)
            for chain in work_assembly.chains:
                start, end = work_assembly.chain_slices[chain.chain_id]
                vec = base[start:end].mean(axis=0) - overall_com
                norm = float(np.linalg.norm(vec))
                if norm > 1e-6:
                    chain_offsets[start:end] = (vec / norm) * min(2.5, 0.35 * clash_count)

        # Optional hydrophobic z-shift bias if membrane is active.
        z_bias = 0.0
        if active_membrane is not None:
            mean_dg = float(
                np.mean([WIMLEY_WHITE_OCTANOL_KCAL_MOL.get(aa, 0.0) for aa in seq])
            )
            if mean_dg > 0.5:
                z_bias = min(8.0, 2.0 * mean_dg)

        for frame_idx in range(n_frames):
            cancel_point(f"fake CG frame {frame_idx + 1}/{n_frames}")
            frac = (frame_idx + 1) / n_frames
            noise = rng.normal(0.0, 1.0, size=(n_res, 3)) * amp[:, None]
            coords = base + noise + chain_offsets * frac
            coords[:, 2] += z_bias * frac
            traj[frame_idx] = coords
            times_ps[frame_idx] = (frame_idx + 1) * settings.report_interval_ps
            energies[frame_idx] = -2.5 * n_res + float(rng.normal(0.0, 4.0))

        wall = max(time.perf_counter() - t0, 1e-6)
        ns_per_day = (settings.production_ps / 1000.0) / (wall / 86400.0)
        return CGSimulationResult(
            ca_angstrom=traj,
            times_ps=times_ps,
            potential_energy_kj_mol=energies,
            wall_seconds=wall,
            ns_per_day=ns_per_day,
            backend=self.name,
            seed=settings.seed,
            meta={
                "has_membrane": active_membrane is not None,
                "n_beads": n_res,
                "clash_contacts": clash_count,
            },
        )

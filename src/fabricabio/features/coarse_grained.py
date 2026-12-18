"""Coarse-grained MD feature node, trajectory analysis, membrane metrics, and uncertainty.

Connects AssemblyData + CoarseGrainedBackend into the Feature DAG with full
DiskCache support, multi-seed replica ensembles, interface contact retention,
implicit-membrane metrics, and structured UncertaintySignals.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from ..backends.cg_base import CGSettings, CGSimulationResult, CoarseGrainedBackend
from ..engine import Feature, Result
from ..fidelity.signals import (
    SIGNALS_META_KEY,
    UncertaintySignal,
    ensemble_disagreement_signal,
    md_convergence_signal,
    signals_to_meta,
)
from .assembly import (
    WIMLEY_WHITE_OCTANOL_KCAL_MOL,
    AssemblyData,
    MembraneSpec,
)
from .md_analysis import align_all, convergence_uncertainty

# Retention cutoff multiplier relative to the reference interface contact cutoff.
INTERFACE_RETENTION_FACTOR = 1.25


@dataclass(frozen=True)
class MembraneMetrics:
    """Summary of transmembrane geometry and transfer energy in an implicit bilayer."""

    mean_tilt_deg: float
    std_tilt_deg: float
    mean_com_z_angstrom: float
    std_com_z_angstrom: float
    core_residue_fraction: float
    mean_transfer_energy_kcal_mol: float
    std_transfer_energy_kcal_mol: float


@dataclass(frozen=True)
class CGAnalysis:
    """Analyzed coarse-grained dynamics for a multi-protein or membrane assembly."""

    overall_rmsf_angstrom: np.ndarray
    per_chain_rmsf_angstrom: dict[str, np.ndarray]
    mean_rmsf_angstrom: float
    per_chain_mean_rmsf_angstrom: dict[str, float]
    rmsd_angstrom: np.ndarray
    interface_contact_retention: float
    interface_retention_trace: np.ndarray
    mean_interface_distance_angstrom: float
    split_half_rmsf_change: float
    split_half_interface_change: float
    membrane_metrics: MembraneMetrics | None
    n_replicas: int
    replica_mean_rmsf_angstrom: tuple[float, ...]
    replica_interface_retention: tuple[float, ...]
    mean_ns_per_day: float
    total_wall_seconds: float
    backend: str


def _compute_rmsf(aligned_frames: np.ndarray) -> np.ndarray:
    mean_pos = aligned_frames.mean(axis=0, keepdims=True)
    diff = aligned_frames - mean_pos
    return np.sqrt(np.mean(np.sum(diff * diff, axis=-1), axis=0))


def _relative_l2_change(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) + np.linalg.norm(b))
    if denom < 1e-12:
        return 0.0
    return float(np.linalg.norm(a - b) / (0.5 * denom))


def compute_membrane_metrics(
    frames_angstrom: np.ndarray,
    assembly: AssemblyData,
    membrane: MembraneSpec,
) -> MembraneMetrics:
    """Compute transmembrane tilt, COM z-offset, core fraction, and Wimley-White energy."""
    seq = assembly.sequence
    dg_kcal = np.array(
        [membrane.energy_scale * WIMLEY_WHITE_OCTANOL_KCAL_MOL.get(aa, 0.0) for aa in seq],
        dtype=np.float64,
    )
    hydrophobic_mask = np.array(
        [WIMLEY_WHITE_OCTANOL_KCAL_MOL.get(aa, 0.0) < 0.0 for aa in seq],
        dtype=bool,
    )
    axis_mask = (
        hydrophobic_mask
        if int(hydrophobic_mask.sum()) >= 6
        else np.ones(len(seq), dtype=bool)
    )

    n_frames = len(frames_angstrom)
    tilts = np.empty(n_frames, dtype=np.float64)
    com_z = np.empty(n_frames, dtype=np.float64)
    core_frac = np.empty(n_frames, dtype=np.float64)
    energies = np.empty(n_frames, dtype=np.float64)

    z_c = membrane.z_center_angstrom
    z_half = membrane.half_thickness_angstrom
    z_width = membrane.transition_width_angstrom

    for t in range(n_frames):
        coords = frames_angstrom[t]
        ref = coords[axis_mask]
        centered = ref - ref.mean(axis=0)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        cos_theta = min(1.0, abs(float(vt[0, 2])))
        tilts[t] = math.degrees(math.acos(cos_theta))

        dz = coords[:, 2] - z_c
        com_z[t] = float(np.mean(ref[:, 2] - z_c))
        core_frac[t] = float(np.mean(np.abs(dz) <= z_half))

        # Smooth sigmoidal Wimley-White transfer energy matching OpenMM CustomExternalForce.
        abs_dz = np.sqrt(dz * dz + 0.01)
        arg = np.clip((abs_dz - z_half) / z_width, -60.0, 60.0)
        slab = 1.0 / (1.0 + np.exp(arg))
        energies[t] = float(np.sum(dg_kcal * slab))

    return MembraneMetrics(
        mean_tilt_deg=float(np.mean(tilts)),
        std_tilt_deg=float(np.std(tilts)),
        mean_com_z_angstrom=float(np.mean(com_z)),
        std_com_z_angstrom=float(np.std(com_z)),
        core_residue_fraction=float(np.mean(core_frac)),
        mean_transfer_energy_kcal_mol=float(np.mean(energies)),
        std_transfer_energy_kcal_mol=float(np.std(energies)),
    )


def analyze_cg_ensemble(
    runs: Sequence[CGSimulationResult],
    assembly: AssemblyData,
    settings: CGSettings,
    membrane: MembraneSpec | None = None,
) -> tuple[CGAnalysis, float, dict[str, Any], list[UncertaintySignal]]:
    """Analyze one or more coarse-grained trajectory replicas."""
    if not runs:
        raise ValueError("analyze_cg_ensemble requires at least one CGSimulationResult")

    active_membrane = membrane if membrane is not None else assembly.membrane
    work_assembly = assembly
    if (
        active_membrane is not None
        and assembly.membrane != active_membrane
        and (active_membrane.auto_orient or active_membrane.auto_center)
    ):
        work_assembly = assembly.oriented_for_membrane(active_membrane)

    reference = work_assembly.ca_angstrom
    chain_slices = work_assembly.chain_slices
    contacts = work_assembly.interface_contacts
    retention_cutoff = settings.interface_cutoff_angstrom * INTERFACE_RETENTION_FACTOR

    all_rmsf: list[np.ndarray] = []
    all_rmsd: list[np.ndarray] = []
    all_ret_traces: list[np.ndarray] = []
    replica_mean_rmsfs: list[float] = []
    replica_retentions: list[float] = []
    mean_iface_dists: list[float] = []
    split_rmsf_changes: list[float] = []
    split_iface_changes: list[float] = []

    if contacts:
        idx_a = np.array([c.global_a for c in contacts], dtype=np.int64)
        idx_b = np.array([c.global_b for c in contacts], dtype=np.int64)
    else:
        idx_a = np.array([], dtype=np.int64)
        idx_b = np.array([], dtype=np.int64)

    for run in runs:
        aligned = align_all(run.ca_angstrom, reference)
        rmsf = _compute_rmsf(aligned)
        sq_disp = np.sum((aligned - reference[None, :, :]) ** 2, axis=-1)
        rmsd_trace = np.sqrt(np.mean(sq_disp, axis=1))

        half = len(aligned) // 2
        rmsf_first = _compute_rmsf(aligned[:half])
        rmsf_second = _compute_rmsf(aligned[half:])
        split_rmsf_changes.append(_relative_l2_change(rmsf_first, rmsf_second))

        if len(idx_a) > 0:
            vecs = run.ca_angstrom[:, idx_a, :] - run.ca_angstrom[:, idx_b, :]
            dists = np.linalg.norm(vecs, axis=-1)  # (frames, n_contacts)
            ret_trace = np.mean(dists <= retention_cutoff, axis=1)
            mean_dist = float(np.mean(dists))
            iface_change = abs(float(np.mean(ret_trace[:half]) - np.mean(ret_trace[half:])))
        else:
            ret_trace = np.ones(len(aligned), dtype=np.float64)
            mean_dist = float("nan")
            iface_change = 0.0

        all_rmsf.append(rmsf)
        all_rmsd.append(rmsd_trace)
        all_ret_traces.append(ret_trace)
        replica_mean_rmsfs.append(float(np.mean(rmsf)))
        replica_retentions.append(float(np.mean(ret_trace)))
        mean_iface_dists.append(mean_dist)
        split_iface_changes.append(iface_change)

    overall_rmsf = np.mean(np.stack(all_rmsf, axis=0), axis=0)
    mean_rmsd = np.mean(np.stack(all_rmsd, axis=0), axis=0)
    mean_ret_trace = np.mean(np.stack(all_ret_traces, axis=0), axis=0)

    per_chain_rmsf: dict[str, np.ndarray] = {}
    per_chain_mean_rmsf: dict[str, float] = {}
    for cid, (start, end) in chain_slices.items():
        ch_rmsf = overall_rmsf[start:end]
        per_chain_rmsf[cid] = ch_rmsf
        per_chain_mean_rmsf[cid] = float(np.mean(ch_rmsf))

    mem_metrics: MembraneMetrics | None = None
    if active_membrane is not None:
        concat_frames = np.concatenate([r.ca_angstrom for r in runs], axis=0)
        mem_metrics = compute_membrane_metrics(concat_frames, work_assembly, active_membrane)

    split_rmsf = float(np.mean(split_rmsf_changes))
    split_iface = float(np.mean(split_iface_changes))
    total_production_ps = settings.production_ps * len(runs)
    md_unc = convergence_uncertainty(
        split_rmsf, split_iface, total_production_ps
    )
    convergence: dict[str, Any] = {
        "split_half_rmsf": split_rmsf,
        "split_half_interface_retention": split_iface,
        "md_uncertainty": md_unc,
    }

    backend_name = runs[0].backend
    signals: list[UncertaintySignal] = [
        md_convergence_signal(convergence, total_production_ps, source=backend_name)
    ]

    overall_unc = md_unc
    if len(runs) >= 2:
        rmsf_ens_sig = ensemble_disagreement_signal(
            replica_mean_rmsfs, scale=0.5, units="angstrom", source=f"{backend_name}:rmsf"
        )
        signals.append(rmsf_ens_sig)
        overall_unc = max(overall_unc, rmsf_ens_sig.value)
        if contacts:
            iface_ens_sig = ensemble_disagreement_signal(
                replica_retentions,
                scale=0.1,
                units="contact_retention_fraction",
                source=f"{backend_name}:interface",
            )
            signals.append(iface_ens_sig)
            overall_unc = max(overall_unc, iface_ens_sig.value)

    finite_dists = [d for d in mean_iface_dists if math.isfinite(d)]
    mean_iface_dist = float(np.mean(finite_dists)) if finite_dists else float("nan")

    analysis = CGAnalysis(
        overall_rmsf_angstrom=overall_rmsf,
        per_chain_rmsf_angstrom=per_chain_rmsf,
        mean_rmsf_angstrom=float(np.mean(overall_rmsf)),
        per_chain_mean_rmsf_angstrom=per_chain_mean_rmsf,
        rmsd_angstrom=mean_rmsd,
        interface_contact_retention=float(np.mean(replica_retentions)),
        interface_retention_trace=mean_ret_trace,
        mean_interface_distance_angstrom=mean_iface_dist,
        split_half_rmsf_change=split_rmsf,
        split_half_interface_change=split_iface,
        membrane_metrics=mem_metrics,
        n_replicas=len(runs),
        replica_mean_rmsf_angstrom=tuple(replica_mean_rmsfs),
        replica_interface_retention=tuple(replica_retentions),
        mean_ns_per_day=float(np.mean([r.ns_per_day for r in runs])),
        total_wall_seconds=float(sum(r.wall_seconds for r in runs)),
        backend=backend_name,
    )
    return analysis, float(min(1.0, max(0.0, overall_unc))), convergence, signals


def coarse_grained_md_feature(
    assembly: Feature,
    backend: CoarseGrainedBackend,
    settings: CGSettings | None = None,
    *,
    membrane: MembraneSpec | None = None,
    n_replicas: int = 1,
    seeds: Sequence[int] | None = None,
    node_name: str = "cg_md",
) -> Feature:
    """Feature node running C-alpha coarse-grained dynamics on an AssemblyData node."""
    cfg = settings or CGSettings()
    cfg.validate()
    if n_replicas < 1:
        raise ValueError("n_replicas must be at least 1")
    if seeds is not None:
        seed_tuple = tuple(int(s) for s in seeds)
        if len(seed_tuple) != n_replicas:
            raise ValueError(f"len(seeds) ({len(seed_tuple)}) != n_replicas ({n_replicas})")
    else:
        seed_tuple = tuple(cfg.seed + i for i in range(n_replicas))

    if membrane is not None:
        membrane.validate()

    params: dict[str, Any] = {
        "backend": backend.name,
        "settings": cfg.to_params(),
        "membrane": membrane.to_params() if membrane is not None else None,
        "n_replicas": int(n_replicas),
        "seeds": list(seed_tuple),
    }

    def compute(_params: dict[str, Any], upstream: list[Result]) -> Result:
        asm_result = upstream[0]
        asm_data: AssemblyData = asm_result.value
        runs: list[CGSimulationResult] = []
        for s in seed_tuple:
            rep_cfg = replace(cfg, seed=s)
            runs.append(backend.run(asm_data, rep_cfg, membrane=membrane))

        analysis, uncertainty, convergence, signals = analyze_cg_ensemble(
            runs, asm_data, cfg, membrane=membrane
        )
        total_unc = min(1.0, max(asm_result.uncertainty, uncertainty))
        return Result(
            value=analysis,
            uncertainty=total_unc,
            fidelity="cg",
            meta={
                "backend": backend.name,
                "n_replicas": len(runs),
                "seeds": list(seed_tuple),
                "settings": cfg.to_params(),
                "membrane": (
                    membrane.to_params()
                    if membrane is not None
                    else (asm_data.membrane.to_params() if asm_data.membrane is not None else None)
                ),
                "mean_ns_per_day": analysis.mean_ns_per_day,
                "total_wall_seconds": analysis.total_wall_seconds,
                "convergence": convergence,
                SIGNALS_META_KEY: signals_to_meta(signals),
            },
        )

    return Feature(
        name=node_name,
        kind="coarse_grained_md",
        compute=compute,
        inputs=(assembly,),
        params=params,
    )

"""Pure-numpy analysis of an MD trajectory (no OpenMM needed).

Turns C-alpha positions into per-residue flexibility (RMSF), a drift trace
(RMSD) and a convergence-based uncertainty.

IMPORTANT: the uncertainty is a heuristic, not a calibrated error bar.
Agreement between the two halves of a run is necessary but not sufficient for
good sampling: a protein stuck in one basin looks "converged" over a short run.
So the result is never allowed below a floor that shrinks with simulated time.
Milestone 2 is where these numbers get calibrated against real errors.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Placeholder sampling target: a run this long gets no floor. Chosen as a round
# number for "a decent amount of sampling for a small protein"; to be calibrated.
TARGET_PRODUCTION_PS = 100_000.0
# Highest uncertainty the floor alone can impose (a zero-length run).
FLOOR_AT_ZERO_SAMPLING = 0.5


def kabsch_align(mobile: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Rotate and translate `mobile` (n, 3) onto `reference` (n, 3), minimizing
    RMSD. Proper rotations only, so a mirror image is not "fixed"."""
    mobile_center = mobile.mean(axis=0)
    reference_center = reference.mean(axis=0)
    covariance = (mobile - mobile_center).T @ (reference - reference_center)
    u, _, vt = np.linalg.svd(covariance)
    sign = np.sign(np.linalg.det(vt.T @ u.T))
    rotation = vt.T @ np.diag([1.0, 1.0, sign]) @ u.T
    return (mobile - mobile_center) @ rotation.T + reference_center


def align_all(frames: np.ndarray, reference: np.ndarray) -> np.ndarray:
    return np.stack([kabsch_align(frame, reference) for frame in frames])


def rmsd(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1))))


def convergence_uncertainty(d_rmsf: float, d_rmsd: float, production_ps: float) -> float:
    """Combine split-half disagreement with the sampling floor, in [0, 1]."""
    disagreement = min(1.0, max(d_rmsf, d_rmsd))
    floor = FLOOR_AT_ZERO_SAMPLING * max(0.0, 1.0 - production_ps / TARGET_PRODUCTION_PS)
    return max(disagreement, floor)


@dataclass(frozen=True)
class MDMetrics:
    rmsd: tuple[float, ...]  # angstroms, each frame against the first
    rmsf: tuple[float, ...]  # angstroms, per residue, around the mean structure
    mean_rmsd: float
    mean_rmsf: float
    d_rmsf: float  # relative change in per-residue flexibility between run halves
    d_rmsd: float  # relative change in mean drift between run halves
    uncertainty: float


def analyze(frames: np.ndarray, production_ps: float) -> MDMetrics:
    """frames: (T, n_residues, 3) C-alpha positions in angstroms."""
    if frames.ndim != 3 or frames.shape[2] != 3:
        raise ValueError(f"frames must have shape (T, n, 3), got {frames.shape}")
    n_frames = frames.shape[0]
    if n_frames < 4:
        raise ValueError(f"need at least 4 frames, got {n_frames}")

    # Drift: align everything on the first frame, measure distance from it.
    aligned = align_all(frames, frames[0])
    drift = np.array([rmsd(frame, aligned[0]) for frame in aligned])

    # Flexibility: realign on the average structure, then measure spread around it.
    mean_structure = aligned.mean(axis=0)
    aligned = align_all(frames, mean_structure)
    mean_structure = aligned.mean(axis=0)

    def per_residue_rmsf(block: np.ndarray) -> np.ndarray:
        return np.sqrt(np.mean(np.sum((block - mean_structure) ** 2, axis=2), axis=0))

    half = n_frames // 2
    rmsf_all = per_residue_rmsf(aligned)
    rmsf_a, rmsf_b = per_residue_rmsf(aligned[:half]), per_residue_rmsf(aligned[half:])

    tiny = 1e-9
    d_rmsf = float(np.mean(np.abs(rmsf_a - rmsf_b)) / max(float(rmsf_all.mean()), tiny))
    d_rmsd = float(
        abs(drift[half:].mean() - drift[:half].mean()) / max(float(drift.mean()), tiny)
    )
    return MDMetrics(
        rmsd=tuple(float(x) for x in drift),
        rmsf=tuple(float(x) for x in rmsf_all),
        mean_rmsd=float(drift.mean()),
        mean_rmsf=float(rmsf_all.mean()),
        d_rmsf=d_rmsf,
        d_rmsd=d_rmsd,
        uncertainty=convergence_uncertainty(d_rmsf, d_rmsd, production_ps),
    )

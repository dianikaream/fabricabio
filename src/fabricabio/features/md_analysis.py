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


def kabsch_rotation(mobile: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """The proper rotation R (3, 3) that best superposes `mobile` on `reference`
    after both are centered: aligned = (mobile - mobile.mean(0)) @ R.T + reference.mean(0).
    Proper rotations only, so a mirror image is not "fixed"."""
    mobile_center = mobile.mean(axis=0)
    reference_center = reference.mean(axis=0)
    covariance = (mobile - mobile_center).T @ (reference - reference_center)
    u, _, vt = np.linalg.svd(covariance)
    sign = np.sign(np.linalg.det(vt.T @ u.T))
    return vt.T @ np.diag([1.0, 1.0, sign]) @ u.T


def kabsch_align(mobile: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Rotate and translate `mobile` (n, 3) onto `reference` (n, 3), minimizing RMSD."""
    rotation = kabsch_rotation(mobile, reference)
    return (mobile - mobile.mean(axis=0)) @ rotation.T + reference.mean(axis=0)


def align_all(frames: np.ndarray, reference: np.ndarray) -> np.ndarray:
    return np.stack([kabsch_align(frame, reference) for frame in frames])


def rmsd(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1))))


def convergence_uncertainty(
    d_rmsf: float, d_rmsd: float, production_ps: float, d_s2: float | None = None
) -> float:
    """Combine split-half disagreement with the sampling floor, in [0, 1]."""
    disagreement = min(1.0, max(d_rmsf, d_rmsd, d_s2 if d_s2 is not None else 0.0))
    floor = FLOOR_AT_ZERO_SAMPLING * max(0.0, 1.0 - production_ps / TARGET_PRODUCTION_PS)
    return max(disagreement, floor)


# -- N-H order parameters ----------------------------------------------------------


def aligned_nh_unit_vectors(
    ca_frames: np.ndarray, amide_n: np.ndarray, amide_h: np.ndarray, reference: np.ndarray
) -> np.ndarray:
    """Unit N->H vectors (T, R, 3) with overall tumbling removed.

    Each frame is superposed on `reference` using its C-alpha atoms; only that
    frame's rotation is applied to the vectors. NaN rows (no amide H) stay NaN.
    """
    vectors = amide_h - amide_n
    with np.errstate(invalid="ignore", divide="ignore"):
        units = vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)
    rotated = np.empty_like(units)
    for t in range(len(units)):
        rotated[t] = units[t] @ kabsch_rotation(ca_frames[t], reference).T
    return rotated


def order_parameters(units: np.ndarray) -> np.ndarray:
    """Generalized order parameter S2 per residue from unit vectors (T, R, 3)
    in a common frame: S2 = 3/2 * sum_ab <u_a u_b>^2 - 1/2.

    1 means the bond never moves relative to the protein; lower means more
    motion. Only motions that occurred within the trajectory can show up, so a
    short run overestimates S2 (underestimates flexibility). NaN stays NaN.
    """
    second_moment = np.einsum("tra,trb->rab", units, units) / len(units)
    return np.clip(1.5 * np.sum(second_moment**2, axis=(1, 2)) - 0.5, 0.0, 1.0)


@dataclass(frozen=True)
class MDMetrics:
    rmsd: tuple[float, ...]  # angstroms, each frame against the first
    rmsf: tuple[float, ...]  # angstroms, per residue, around the mean structure
    mean_rmsd: float
    mean_rmsf: float
    d_rmsf: float  # relative change in per-residue flexibility between run halves
    d_rmsd: float  # relative change in mean drift between run halves
    uncertainty: float
    s2: tuple[float | None, ...] | None = None  # N-H order parameters; None = no data
    d_s2: float | None = None  # split-half change in (1 - S2), relative


def analyze(
    frames: np.ndarray,
    production_ps: float,
    amide_n: np.ndarray | None = None,
    amide_h: np.ndarray | None = None,
) -> MDMetrics:
    """frames: (T, n_residues, 3) C-alpha positions in angstroms.

    amide_n / amide_h (optional, same shape): backbone N and H positions, which
    add N-H order parameters to the result.
    """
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
    s2_values: tuple[float | None, ...] | None = None
    d_s2: float | None = None
    if (amide_n is None) != (amide_h is None):
        raise ValueError("amide_n and amide_h must be given together")
    if amide_n is not None:
        if amide_n.shape != frames.shape or amide_h.shape != frames.shape:
            raise ValueError("amide_n and amide_h must have the same shape as frames")
        units = aligned_nh_unit_vectors(frames, amide_n, amide_h, mean_structure)
        s2_all = order_parameters(units)
        s2_a, s2_b = order_parameters(units[:half]), order_parameters(units[half:])
        valid = np.isfinite(s2_all) & np.isfinite(s2_a) & np.isfinite(s2_b)
        if not valid.any():
            raise ValueError("no residue has a complete N-H vector")
        flexibility = max(float(np.mean(1.0 - s2_all[valid])), 1e-6)
        d_s2 = float(np.mean(np.abs(s2_a[valid] - s2_b[valid])) / flexibility)
        s2_values = tuple(float(x) if np.isfinite(x) else None for x in s2_all)

    return MDMetrics(
        rmsd=tuple(float(x) for x in drift),
        rmsf=tuple(float(x) for x in rmsf_all),
        mean_rmsd=float(drift.mean()),
        mean_rmsf=float(rmsf_all.mean()),
        d_rmsf=d_rmsf,
        d_rmsd=d_rmsd,
        uncertainty=convergence_uncertainty(d_rmsf, d_rmsd, production_ps, d_s2),
        s2=s2_values,
        d_s2=d_s2,
    )

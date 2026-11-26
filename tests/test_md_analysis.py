import numpy as np
import pytest

from fabricabio.features.md_analysis import (
    FLOOR_AT_ZERO_SAMPLING,
    TARGET_PRODUCTION_PS,
    analyze,
    convergence_uncertainty,
    kabsch_align,
    rmsd,
)


def helix(n=20):
    i = np.arange(n)
    angle = np.radians(100.0 * i)
    return np.stack([2.3 * np.cos(angle), 2.3 * np.sin(angle), 1.5 * i], axis=1)


def rotation_z(degrees):
    t = np.radians(degrees)
    return np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1.0]])


def noisy_frames(n_frames=200, noise=0.3, seed=0):
    rng = np.random.default_rng(seed)
    return helix()[None] + rng.normal(0.0, noise, size=(n_frames, 20, 3))


# -- alignment ----------------------------------------------------------------


def test_kabsch_removes_rotation_and_translation():
    base = helix()
    moved = base @ rotation_z(70).T + np.array([5.0, -3.0, 2.0])
    assert rmsd(kabsch_align(moved, base), base) == pytest.approx(0.0, abs=1e-8)


def test_kabsch_does_not_turn_a_mirror_image_into_a_match():
    base = helix()
    mirrored = base * np.array([1.0, 1.0, -1.0])
    assert rmsd(kabsch_align(mirrored, base), base) > 0.1


# -- RMSF and RMSD -----------------------------------------------------------------


def test_rmsf_matches_the_known_noise_level():
    # Independent noise of 0.4 A per coordinate -> about 0.4*sqrt(3) = 0.69 A per
    # residue, a little less because alignment absorbs some of it.
    metrics = analyze(noisy_frames(n_frames=1000, noise=0.4), production_ps=1000)
    assert 0.55 < metrics.mean_rmsf < 0.75
    assert len(metrics.rmsf) == 20
    assert len(metrics.rmsd) == 1000
    assert metrics.rmsd[0] == pytest.approx(0.0, abs=1e-9)


def test_rigid_motion_is_not_counted_as_flexibility_or_drift():
    base = helix()
    frames = np.stack([base @ rotation_z(3.0 * k).T + k * 0.2 for k in range(40)])
    metrics = analyze(frames, production_ps=1000)
    assert metrics.mean_rmsf == pytest.approx(0.0, abs=1e-6)
    assert max(metrics.rmsd) == pytest.approx(0.0, abs=1e-6)


# -- convergence ----------------------------------------------------------------------


def test_stable_run_shows_small_split_half_change():
    metrics = analyze(noisy_frames(), production_ps=1000)
    assert metrics.d_rmsf < 0.2
    assert metrics.d_rmsd < 0.1


def test_drifting_run_shows_large_split_half_change():
    rng = np.random.default_rng(1)
    directions = rng.normal(size=(20, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    progress = np.linspace(0.0, 1.0, 200)[:, None, None]
    frames = noisy_frames(noise=0.1) + 4.0 * progress * directions[None]

    drifting = analyze(frames, production_ps=1000)
    stable = analyze(noisy_frames(noise=0.1), production_ps=1000)
    assert drifting.d_rmsd > 0.5
    assert drifting.uncertainty > stable.uncertainty


def test_sampling_floor_shrinks_with_run_length():
    short = convergence_uncertainty(0.0, 0.0, production_ps=1000)
    assert short == pytest.approx(FLOOR_AT_ZERO_SAMPLING * (1 - 1000 / TARGET_PRODUCTION_PS))
    assert convergence_uncertainty(0.0, 0.0, production_ps=TARGET_PRODUCTION_PS) == 0.0
    assert convergence_uncertainty(0.0, 0.0, production_ps=10 * TARGET_PRODUCTION_PS) == 0.0


def test_disagreement_dominates_when_larger_than_the_floor():
    assert convergence_uncertainty(0.3, 0.1, production_ps=TARGET_PRODUCTION_PS) == pytest.approx(0.3)
    assert convergence_uncertainty(5.0, 0.0, production_ps=TARGET_PRODUCTION_PS) == 1.0


def test_analyze_rejects_bad_input():
    with pytest.raises(ValueError):
        analyze(noisy_frames(n_frames=3), production_ps=100)
    with pytest.raises(ValueError):
        analyze(np.zeros((10, 5)), production_ps=100)

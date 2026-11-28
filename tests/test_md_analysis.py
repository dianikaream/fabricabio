import numpy as np
import pytest

from fabricabio.features.md_analysis import (
    FLOOR_AT_ZERO_SAMPLING,
    TARGET_PRODUCTION_PS,
    analyze,
    convergence_uncertainty,
    kabsch_align,
    kabsch_rotation,
    order_parameters,
    rmsd,
)
from fabricabio.validation.metrics import spearman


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


# -- N-H order parameters ------------------------------------------------------------


def random_rotation(rng):
    q = rng.normal(size=4)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])  # fmt: skip


def static_ca(n_frames, jitter=0.01, seed=0):
    rng = np.random.default_rng(seed)
    return helix()[None] + rng.normal(0.0, jitter, size=(n_frames, 20, 3))


def amide_atoms(ca, sigma, seed=1):
    """N and H positions: N sits at a fixed offset from CA; the N-H direction
    wobbles randomly by `sigma` per residue (a number, or an array shaped to
    broadcast against (frames, residues, 1))."""
    rng = np.random.default_rng(seed)
    n_frames, n_res, _ = ca.shape
    direction = rng.normal(size=(n_res, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    vectors = direction[None] + sigma * rng.normal(size=(n_frames, n_res, 3))
    vectors /= np.linalg.norm(vectors, axis=2, keepdims=True)
    n = ca + np.array([1.2, 0.4, 0.0])
    return n, n + 1.01 * vectors


def test_kabsch_rotation_recovers_a_known_rotation():
    base = helix()
    moved = base @ rotation_z(70).T + np.array([4.0, 1.0, -2.0])
    assert np.allclose(kabsch_rotation(moved, base), rotation_z(70).T)


def test_order_parameter_of_a_fixed_direction_is_one():
    units = np.tile(np.array([0.0, 0.6, 0.8]), (50, 4, 1))
    assert np.allclose(order_parameters(units), 1.0)


def test_order_parameter_of_isotropic_motion_is_near_zero():
    rng = np.random.default_rng(0)
    units = rng.normal(size=(20000, 3, 3))
    units /= np.linalg.norm(units, axis=2, keepdims=True)
    assert np.all(order_parameters(units) < 0.05)


def test_order_parameter_matches_the_small_wobble_formula():
    # For a small isotropic wobble w, S2 is about (1 - 3 w^2)^2: 0.941 at w = 0.1.
    rng = np.random.default_rng(0)
    direction = np.array([0.3, -0.5, 0.8]) / np.linalg.norm([0.3, -0.5, 0.8])
    units = direction + 0.1 * rng.normal(size=(20000, 1, 3))
    units /= np.linalg.norm(units, axis=2, keepdims=True)
    assert order_parameters(units)[0] == pytest.approx(0.941, abs=0.01)


def test_nh_order_parameters_ignore_overall_tumbling():
    # Every frame is the same structure under a different random rotation and
    # shift. Nothing moves internally, so every S2 must be 1.
    rng = np.random.default_rng(5)
    ca = static_ca(300, jitter=0.0)
    n, h = amide_atoms(ca, sigma=0.0)
    for t in range(len(ca)):
        rotation, shift = random_rotation(rng), rng.normal(size=3) * 10
        ca[t], n[t], h[t] = ca[t] @ rotation.T + shift, n[t] @ rotation.T + shift, h[t] @ rotation.T + shift
    metrics = analyze(ca, production_ps=1000, amide_n=n, amide_h=h)
    assert min(metrics.s2) > 0.999


def test_analyze_reports_s2_that_tracks_the_wobble_profile():
    sigma = np.linspace(0.02, 0.4, 20)
    ca = static_ca(3000)
    n, h = amide_atoms(ca, sigma[None, :, None])
    metrics = analyze(ca, production_ps=1000, amide_n=n, amide_h=h)
    assert len(metrics.s2) == 20
    assert spearman(sigma, [-x for x in metrics.s2]) > 0.95
    assert metrics.s2[0] > 0.95 and metrics.s2[-1] < 0.6


def test_residues_without_an_amide_hydrogen_get_no_order_parameter():
    ca = static_ca(400)
    n, h = amide_atoms(ca, 0.1)
    n[:, 3], h[:, 3] = np.nan, np.nan
    metrics = analyze(ca, production_ps=1000, amide_n=n, amide_h=h)
    assert metrics.s2[3] is None
    assert all(v is not None for i, v in enumerate(metrics.s2) if i != 3)


def test_unconverged_order_parameters_raise_the_uncertainty():
    ca = static_ca(2000)
    steady_n, steady_h = amide_atoms(ca, 0.1)
    # Wobble that grows steadily through the run: first half stiffer than second.
    growing = (0.02 + 0.5 * np.arange(2000) / 2000)[:, None, None]
    drifting_n, drifting_h = amide_atoms(ca, growing)

    steady = analyze(ca, 1000, steady_n, steady_h)
    drifting = analyze(ca, 1000, drifting_n, drifting_h)
    assert drifting.d_s2 > 3 * steady.d_s2
    assert drifting.uncertainty >= min(1.0, drifting.d_s2)


def test_without_amide_data_there_is_no_s2():
    metrics = analyze(noisy_frames(), production_ps=1000)
    assert metrics.s2 is None and metrics.d_s2 is None


def test_analyze_rejects_inconsistent_amide_arrays():
    ca = static_ca(50)
    n, h = amide_atoms(ca, 0.1)
    with pytest.raises(ValueError):
        analyze(ca, 1000, amide_n=n, amide_h=None)
    with pytest.raises(ValueError):
        analyze(ca, 1000, amide_n=n[:10], amide_h=h[:10])

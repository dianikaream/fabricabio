import csv
import json

import numpy as np
import pytest

from fabricabio.backends.fake import FakeStructureBackend
from fabricabio.backends.md_base import MDSettings, Trajectory
from fabricabio.backends.md_fake import FakeMDBackend, parse_ca_positions
from fabricabio.engine import DiskCache
from fabricabio.features import sequence_feature
from fabricabio.features.structure import structure_feature
from fabricabio.validation.harness import (
    Condition,
    Criteria,
    evaluate_condition,
    judge,
    write_residue_csv,
    score_profile,
    write_summary_csv,
)
from fabricabio.validation.reference import Reference

SEQUENCE = "MKTAYIAKQRMKTAYIAKQR"  # 20 residues
SETTINGS = MDSettings(production_ps=1000, report_interval_ps=5)  # 200 frames
PROFILE = np.linspace(0.2, 2.0, 20)  # known flexibility, rising along the chain


class ProfileMD:
    """Stub MD: each residue jitters by a chosen amount, so its RMSF is known."""

    name = "profile-md"
    version = "1"

    def __init__(self, profile):
        self.profile = np.asarray(profile, dtype=float)
        self.calls = 0

    def config(self):
        return {"profile": [round(float(p), 3) for p in self.profile]}

    def run(self, pdb, settings):
        self.calls += 1
        base = parse_ca_positions(pdb)
        rng = np.random.default_rng(settings.seed + 1234)
        frames = base[None] + rng.normal(size=(settings.n_frames, len(base), 3)) * self.profile[None, :, None]
        return Trajectory(frames, settings.report_interval_ps * np.arange(1, settings.n_frames + 1))


def make_fold():
    return structure_feature("fold", sequence_feature("wt", SEQUENCE, "protein"), FakeStructureBackend())


def make_reference(profile=PROFILE, noise=0.05):
    rng = np.random.default_rng(7)
    values = 1.7 * profile + rng.normal(0, noise, size=len(profile))
    return Reference("synthetic", "bfactor_rmsf", tuple(range(1, 21)), tuple(float(v) for v in values))


def run(profile, label="cond", seeds=(0, 1, 2), cache=None):
    condition = Condition(label, ProfileMD(profile), SETTINGS)
    return condition, evaluate_condition(
        make_fold(), condition, make_reference(), list(seeds), cache=cache, progress=None
    )


# -- evaluation -----------------------------------------------------------------------


def test_matching_profile_correlates_strongly():
    _, result = run(PROFILE)
    assert result.n_compared == 20
    assert result.spearman_of_mean > 0.9
    assert result.ci_low <= result.spearman_of_mean <= result.ci_high
    assert result.profile_per_seed.shape == (3, 20)
    assert all(s > 0.8 for s in result.spearman_per_seed)


def test_reversed_profile_correlates_negatively():
    _, result = run(PROFILE[::-1])
    assert result.spearman_of_mean < -0.8


def test_replicate_seeds_give_different_runs():
    _, result = run(PROFILE)
    assert not np.allclose(result.profile_per_seed[0], result.profile_per_seed[1])


def test_results_are_cached_across_calls(tmp_path):
    cache = DiskCache(tmp_path)
    first_condition, first = run(PROFILE, cache=cache)
    assert first_condition.backend.calls == 3

    second_condition, second = run(PROFILE, cache=cache)
    assert second_condition.backend.calls == 0  # nothing re-simulated
    assert second.spearman_of_mean == pytest.approx(first.spearman_of_mean)


def test_no_seeds_is_an_error():
    with pytest.raises(ValueError):
        evaluate_condition(make_fold(), Condition("c", ProfileMD(PROFILE), SETTINGS),
                           make_reference(), [], progress=None)


# -- criteria and verdicts ---------------------------------------------------------------


CRITERIA = Criteria(min_spearman=0.5, min_improvement_over_baseline=0.05, min_seeds=3)


def test_good_candidate_passes_against_a_weaker_baseline():
    _, good = run(PROFILE, "good")
    _, weak = run(PROFILE[::-1], "weak")
    verdict = judge(good, weak, CRITERIA)
    assert verdict.passed and verdict.reasons == ()


def test_every_failed_requirement_is_reported():
    _, bad = run(PROFILE[::-1], "bad", seeds=(0, 1))
    _, good = run(PROFILE, "good")
    verdict = judge(bad, good, CRITERIA)
    assert not verdict.passed
    text = " ".join(verdict.reasons)
    assert "seeds" in text and "Spearman" in text and "baseline" in text


def test_without_a_baseline_only_absolute_requirements_apply():
    _, good = run(PROFILE)
    assert judge(good, None, CRITERIA).passed


def test_criteria_load_from_json(tmp_path):
    path = tmp_path / "criteria.json"
    path.write_text(json.dumps({"note": "x", "min_spearman": 0.6, "min_improvement_over_baseline": 0.1}))
    criteria = Criteria.from_json(path)
    assert (criteria.min_spearman, criteria.min_improvement_over_baseline, criteria.min_seeds) == (0.6, 0.1, 3)


# -- output files ------------------------------------------------------------------------


def test_csv_outputs(tmp_path):
    _, one = run(PROFILE, "one")
    _, two = run(PROFILE[::-1], "two")
    write_summary_csv([one, two], tmp_path / "out" / "summary.csv")
    write_residue_csv([one, two], make_reference(), tmp_path / "out" / "residues.csv")

    summary = list(csv.DictReader((tmp_path / "out" / "summary.csv").open()))
    assert [row["label"] for row in summary] == ["one", "two"]
    assert float(summary[0]["spearman_of_mean"]) > 0.9

    residues = list(csv.DictReader((tmp_path / "out" / "residues.csv").open()))
    assert len(residues) == 20
    assert set(residues[0]) == {"residue", "reference_flexibility", "one", "two"}


# -- the N-H order parameter observable ---------------------------------------------------


WOBBLE = np.linspace(0.05, 0.4, 20)  # N-H wobble rises along the chain


def s2_reference(noise=0.01):
    rng = np.random.default_rng(11)
    s2 = (1 - 3 * WOBBLE**2) ** 2 + rng.normal(0, noise, size=20)  # experimental-style S2
    return Reference("synthetic S2", "order_parameter_s2", tuple(range(1, 21)), tuple(float(v) for v in s2))


def run_s2(backend, seeds=(0, 1, 2)):
    condition = Condition("s2cond", backend, SETTINGS)
    return evaluate_condition(
        make_fold(), condition, s2_reference(), list(seeds), progress=None, observable="s2"
    )


def test_s2_observable_correlates_with_matching_reference():
    result = run_s2(FakeMDBackend(noise=0.05, nh_wobble=WOBBLE))
    assert result.observable == "s2"
    assert result.n_compared == 20
    assert result.spearman_of_mean > 0.9


def test_s2_observable_needs_a_backend_that_saves_nh_data():
    with pytest.raises(ValueError):
        run_s2(FakeMDBackend())  # no nh_wobble, so no amide positions


def test_residues_without_s2_are_dropped_from_the_comparison():
    class NoAmideOnFifth(FakeMDBackend):
        def run(self, pdb, settings):
            trajectory = super().run(pdb, settings)
            trajectory.amide_n[:, 4] = np.nan
            trajectory.amide_h[:, 4] = np.nan
            return trajectory

    result = run_s2(NoAmideOnFifth(noise=0.05, nh_wobble=WOBBLE))
    assert result.n_compared == 19


def test_unknown_observable_is_rejected():
    with pytest.raises(ValueError):
        evaluate_condition(make_fold(), Condition("c", ProfileMD(PROFILE), SETTINGS),
                           make_reference(), [0], progress=None, observable="vibes")


# -- scoring a precomputed profile (e.g. from the GNM) ---------------------------------


def test_score_profile_matches_a_monotonic_reference():
    score = score_profile("gnm", PROFILE, make_reference(noise=0.0))
    assert score.n_compared == 20
    assert score.spearman == pytest.approx(1.0)
    assert score.ci_low <= score.spearman <= score.ci_high


def test_score_profile_detects_an_inverted_profile():
    assert score_profile("gnm", PROFILE[::-1], make_reference(noise=0.0)).spearman == pytest.approx(-1.0)


def test_score_profile_drops_nan_residues():
    profile = PROFILE.copy()
    profile[[2, 7]] = np.nan
    assert score_profile("gnm", profile, make_reference()).n_compared == 18

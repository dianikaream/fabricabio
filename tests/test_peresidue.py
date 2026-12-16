"""Per-residue adaptive mode (fidelity/peresidue.py) and region MD (features/md_region.py).

Stubs only, like test_adaptive.py: the structure / GNM / MD nodes are counting stubs and
most tests use a stub surrogate whose per-residue std the test sets, so they check the
machinery (regions, ranking, budgets in residues, partial labels, the report), not how
good any model is. One test runs the real surrogate on synthetic profiles.
"""

import json
from dataclasses import dataclass

import numpy as np
import pytest

from fabricabio.engine import Feature, Result
from fabricabio.features.md_region import (
    MASKED_EXECUTOR,
    RegionMDData,
    normalize_residues,
    region_label,
    region_md_feature,
)
from fabricabio.features.surrogate import surrogate_feature
from fabricabio.fidelity import (
    SIGNALS_META_KEY,
    Candidate,
    Outcome,
    ThresholdPolicy,
    contiguous_regions,
    mean_std_scorer,
    predictive_spread_signal,
    run_adaptive,
    run_adaptive_residues,
    signals_to_meta,
)
from test_adaptive import Counter, N, make_candidate, synthetic_candidate

# -- regions ---------------------------------------------------------------------------------


def test_contiguous_regions_cover_every_residue_once():
    assert contiguous_regions(56, 8) == [tuple(range(i, i + 8)) for i in range(0, 56, 8)]
    r = contiguous_regions(30, 8)
    assert [len(x) for x in r] == [8, 8, 8, 6]  # tail 6 >= half a region: kept
    assert [len(x) for x in contiguous_regions(34, 8)] == [8, 8, 8, 10]  # tail 2 merged
    assert contiguous_regions(10, 8) == [tuple(range(10))]
    assert contiguous_regions(3, 1) == [(0,), (1,), (2,)]
    for n, size in ((57, 8), (30, 7), (5, 5), (100, 1)):
        flat = [i for reg in contiguous_regions(n, size) for i in reg]
        assert flat == list(range(n))
    with pytest.raises(ValueError):
        contiguous_regions(0, 8)
    with pytest.raises(ValueError):
        contiguous_regions(10, 0)


def test_mean_std_scorer():
    @dataclass
    class V:
        std: tuple

    assert mean_std_scorer("A", (0, 1), V((0.2, 0.4, 9.0))) == pytest.approx(0.3)
    with pytest.raises(ValueError):
        mean_std_scorer("A", (0,), V(()))


# -- region MD node --------------------------------------------------------------------------


def test_region_md_feature_keeps_only_its_residues():
    c = Counter()
    cand = make_candidate("A", c)
    node = region_md_feature("A/md[2-4]", cand.md, [4, 2, 3, 3])
    result = node.evaluate()
    v = result.value
    full = cand.md.evaluate().value
    assert isinstance(v, RegionMDData) and v.residues == (2, 3, 4)
    assert v.rmsf_angstrom == tuple(full.rmsf_angstrom[i] for i in (2, 3, 4))
    assert v.n_residues == N and v.executor == MASKED_EXECUTOR
    assert result.meta["executor"] == MASKED_EXECUTOR and result.fidelity == "stub-md"
    assert c.md == ["A"]  # the masked executor computed the full MD (once)
    # the region is part of the cache key
    assert node.key() != region_md_feature("x", cand.md, [2, 3]).key()
    assert node.key() == region_md_feature("y", cand.md, [2, 3, 4]).key()


def test_region_md_feature_validates():
    c = Counter()
    cand = make_candidate("A", c)
    with pytest.raises(ValueError):
        region_md_feature("r", cand.md, [])
    with pytest.raises(ValueError):
        normalize_residues([-1, 2])
    with pytest.raises(ValueError, match="outside the structure"):
        region_md_feature("r", cand.md, [N]).evaluate()
    assert region_label([3, 4, 5]) == "3-5" and region_label([7]) == "7"
    assert region_label([1, 4]) == "1,4"


def test_surrogate_trains_on_partial_labels():
    c = Counter()
    a, b = make_candidate("A", c), make_candidate("B", c)
    region = region_md_feature("B/md[0-11]", b.md, range(12))
    sf = surrogate_feature("s", [(a.gnm, a.md), (b.gnm, region)], b.gnm,
                           n_members=2, n_estimators=10)
    result = sf.evaluate()
    assert result.meta["n_train"] == N + 12  # full A + 12 region rows of B
    assert len(result.value.predicted) == N
    with pytest.raises(ValueError, match="residue count"):
        _mismatch(a, c)


def _mismatch(a, c):
    """A region whose structure has a different residue count than the gnm node."""
    def other_md(params, upstream):
        from fabricabio.features.md import MDData
        rmsf = tuple([0.5] * (N + 3))
        return Result(MDData("Z", N + 3, (0.0, 1.0), (0.0, 0.1), rmsf, 0.05, 0.5, 1000.0,
                             "stub"), 0.1, "stub")

    z = Feature("Z/md", "md", other_md, params={"z": 1})
    region = region_md_feature("Z/md[0-11]", z, range(12))
    surrogate_feature("s", [(a.gnm, a.md), (a.gnm, region)], a.gnm, n_members=2,
                      n_estimators=10).evaluate()


# -- stub surrogate with per-residue std -----------------------------------------------------


@dataclass(frozen=True)
class StubData:
    std: tuple
    predicted: tuple
    needs_refinement: tuple | None = None


class PerResidueStub:
    """Surrogate factory: per-residue std from profile(target, labels_seen) (a list of N)."""

    def __init__(self, profile, flags=None):
        self.profile = profile
        self.flags = flags
        self.calls = []  # (target, names of the md/md_region training nodes)

    def __call__(self, name, training, target):
        t = target.name.split("/")[0]
        trained = tuple(md.name for _, md in training)
        self.calls.append((t, trained))
        std = tuple(float(x) for x in self.profile(t, trained))
        flags = None if self.flags is None else tuple(self.flags(t, trained))

        def compute(params, upstream):
            sig = predictive_spread_signal(std, 1.0, 0.5, name)
            meta = {"n_flagged": 0, "n_out_of_domain": 0,
                    SIGNALS_META_KEY: signals_to_meta([sig])}
            return Result(StubData(std, tuple([0.6] * N), flags), float(np.mean(std)),
                          "surrogate", meta)

        inputs = [f for pair in training for f in pair] + [target]
        return Feature(name, "surrogate", compute, params={"t": t, "n": len(training)},
                       inputs=inputs)


def hot_first_region(t, trained):
    """std 0.9 on residues 0-9 until the target's own region was trained on, else 0.1."""
    std = [0.1] * N
    if f"{t}/md[0-9]" not in trained:
        std[:10] = [0.9] * 10
    return std


def test_residue_mode_spends_md_on_the_uncertain_region_only():
    c = Counter()
    cands = [make_candidate(n, c) for n in "ABC"]
    stub = PerResidueStub(hot_first_region)
    report = run_adaptive(cands, allocation="residue", region_size=10, residue_threshold=0.5,
                          md_per_round=5, surrogate_factory=stub)
    assert report.allocation == "residue"
    assert report.labels == {"A": list(range(N)), "B": list(range(10)), "C": list(range(10))}
    by = {r.name: r for r in report.candidates}
    assert by["A"].outcome is Outcome.MD_COMPUTED and "seed" in by["A"].reason
    assert by["B"].outcome is Outcome.PARTIAL_MD and by["B"].residues_md == 10
    assert by["C"].outcome is Outcome.PARTIAL_MD and by["C"].n_residues == N
    rc = report.residue_counts()
    assert rc["regions"] == 9 and rc["regions_md"] == 3 + 2  # A's 3 (seed) + B, C region 0
    assert rc["regions_surrogate"] == 4 and rc["regions_deferred"] == 0
    assert rc["md_residues_computed"] == N + 20 and rc["region_md_calls"] == 2
    # masked executor: each region computed its structure's full MD
    assert sorted(c.md) == ["A", "B", "C"] and report.masked_full_md == ["B", "C"]
    assert rc["full_md_runs_behind_regions"] == 2
    assert report.rounds == 1  # B and C settled in round 1: no retrain was needed
    region_status = {(r["candidate"], r["region"]): r["status"] for r in report.regions}
    assert region_status[("B", "0-9")] == "md" and region_status[("B", "10-19")] == "surrogate"
    assert all(r["score"] is not None for r in report.regions if r["candidate"] != "A")


def test_residue_budget_is_counted_in_residues_and_defers_the_rest():
    c = Counter()
    cands = [make_candidate(n, c) for n in "ABCD"]
    stub = PerResidueStub(lambda t, tr: [0.9] * N)  # everything always wants MD
    report = run_adaptive(cands, allocation="residue", region_size=10, residue_threshold=0.5,
                          max_md_residues=N + 20, md_per_round=1, surrogate_factory=stub)
    rc = report.residue_counts()
    assert rc["md_residues_computed"] == N + 20 and rc["region_md_calls"] == 2
    assert report.budget_exhausted
    assert rc["regions_deferred"] == 3 * 3 - 2  # B, C, D have 3 regions each; 2 ran
    assert all("budget" in r["reason"] for r in report.regions if r["status"] == "deferred")
    # ties go to the candidate with the fewest labelled residues: B then C, not B twice
    assert sorted(report.labels) == ["A", "B", "C"]
    assert report.counts()["deferred"] == 1  # D: no region ran
    assert report.retrains == 2 and report.rounds == 3  # round 3 finds no budget left


def test_regions_per_round_and_retrains():
    c = Counter()
    cands = [make_candidate(n, c) for n in "ABC"]
    stub = PerResidueStub(lambda t, tr: [0.9] * N)
    report = run_adaptive(cands, allocation="residue", region_size=10, residue_threshold=0.5,
                          md_per_round=2, surrogate_factory=stub)
    assert report.residue_counts()["regions_md"] == 9  # everything got MD eventually
    assert report.retrains == report.rounds - 1 and report.rounds == 3  # 6 regions, 2/round
    assert all(r.outcome is Outcome.MD_COMPUTED for r in report.candidates)
    # after round 1 the surrogate trains on the region results (partial labels)
    assert any("md[" in name for _, tr in stub.calls for name in tr)
    first = stub.calls[0][1]
    assert first == ("A/md",)  # round 1: only the seed


def test_placeholder_threshold_uses_the_surrogate_flags_and_policy_threshold_wins():
    c = Counter()
    flags = lambda t, tr: [i in (25, 26) for i in range(N)]  # noqa: E731
    stub = PerResidueStub(lambda t, tr: [0.3] * N, flags=flags)
    report = run_adaptive([make_candidate(n, c) for n in "AB"], allocation="residue",
                          region_size=10, md_per_round=5, max_rounds=1, surrogate_factory=stub)
    assert report.settings["residue_threshold_source"].startswith("placeholder")
    status = {r["region"]: r["status"] for r in report.regions if r["candidate"] == "B"}
    assert status == {"0-9": "surrogate", "10-19": "surrogate", "20-29": "md"}
    # a policy carrying a calibrated residue threshold is used when no argument is given
    c2 = Counter()
    pol = ThresholdPolicy(residue_std_angstrom=0.25)
    report = run_adaptive([make_candidate(n, c2) for n in "AB"], policy=pol,
                          allocation="residue", region_size=10, md_per_round=5, max_rounds=1,
                          surrogate_factory=PerResidueStub(lambda t, tr: [0.3] * N))
    assert report.settings["residue_threshold_angstrom"] == 0.25
    assert report.residue_counts()["regions_md"] == 3 + 3
    c3 = Counter()
    report = run_adaptive([make_candidate(n, c3) for n in "AB"], policy=pol,
                          allocation="residue", region_size=10, residue_threshold=0.35,
                          surrogate_factory=PerResidueStub(lambda t, tr: [0.3] * N))
    assert report.residue_counts()["regions_surrogate"] == 3
    assert report.candidates[1].outcome is Outcome.SURROGATE


def test_flagged_reused_and_failed_regions():
    c = Counter()
    good = make_candidate("A", c)
    bad = make_candidate("LOW", c, plddt=30.0)
    cached = make_candidate("CACHED", c)
    cached.md.evaluate()  # full MD already held
    c.md.clear()
    crash = make_candidate("CRASH", c)
    c.fail_md.add("CRASH")
    stub = PerResidueStub(lambda t, tr: [0.9] * N)
    report = run_adaptive([good, bad, cached, crash], allocation="residue", region_size=10,
                          residue_threshold=0.5, md_per_round=10, max_rounds=2,
                          surrogate_factory=stub)
    by = {r.name: r for r in report.candidates}
    assert by["LOW"].outcome is Outcome.FLAGGED
    assert by["CACHED"].outcome is Outcome.MD_REUSED and by["CACHED"].residues_md == N
    assert report.md_residues_reused == N
    assert by["CRASH"].outcome is Outcome.FAILED
    st = [r["status"] for r in report.regions if r["candidate"] == "CRASH"]
    assert set(st) == {"failed"}
    assert {r["status"] for r in report.regions if r["candidate"] == "LOW"} == {"flagged"}
    assert "CACHED" not in c.md and "LOW" not in c.md
    json.dumps(report.to_dict())  # serializable


def test_custom_region_executor_is_used_and_not_counted_as_masked():
    c = Counter()
    computed = []

    def region_factory(name):
        def make(residues):
            def compute(params, upstream):
                computed.append((name, tuple(params["r"])))
                res = tuple(params["r"])
                return Result(RegionMDData(name, N, res, tuple([0.5] * len(res)), 10.0,
                                           "stub", "region-stub"), 0.1, "stub")
            return Feature(f"{name}/region", "md_region", compute, params={"r": list(residues)})
        return make

    base = [make_candidate(n, c) for n in "AB"]
    cands = [base[0], Candidate("B", base[1].gnm, base[1].md, region_md=region_factory("B"))]
    report = run_adaptive(cands, allocation="residue", region_size=10, residue_threshold=0.5,
                          md_per_round=1, max_md_residues=N + 10,
                          surrogate_factory=PerResidueStub(lambda t, tr: [0.9] * N))
    assert computed == [("B", tuple(range(10)))]
    assert c.md == ["A"] and report.masked_full_md == []


def test_seed_runs_full_md_and_no_budget_for_seed_defers_everything():
    c = Counter()
    report = run_adaptive([make_candidate(n, c) for n in "AB"], allocation="residue",
                          region_size=10, max_md_residues=5,
                          surrogate_factory=PerResidueStub(lambda t, tr: [0.9] * N))
    assert c.md == [] and report.counts()["deferred"] == 2
    assert all("no MD data" in r["reason"] for r in report.regions)


def test_allocation_option_validation_and_default_unchanged():
    c = Counter()
    cands = [make_candidate(n, c) for n in "AB"]
    with pytest.raises(ValueError, match="allocation"):
        run_adaptive(cands, allocation="atom")
    with pytest.raises(ValueError, match="residue"):
        run_adaptive(cands, max_md_residues=10)
    with pytest.raises(ValueError):
        run_adaptive_residues(cands, region_size=0)
    with pytest.raises(ValueError):
        run_adaptive_residues(cands, max_md_residues=-1)
    with pytest.raises(ValueError):
        run_adaptive_residues(cands, residue_threshold=-0.1)
    with pytest.raises(ValueError, match="unique"):
        run_adaptive_residues([cands[0], cands[0]])
    report = run_adaptive(cands, surrogate_factory=PerResidueStub(lambda t, tr: [0.1] * N))
    assert report.allocation == "structure" and report.regions == []
    assert report.to_dict()["allocation"] == "structure" and "regions" not in report.to_dict()


def test_residue_report_summary_and_dict():
    c = Counter()
    report = run_adaptive([make_candidate(n, c) for n in "AB"], allocation="residue",
                          region_size=10, residue_threshold=0.5,
                          surrogate_factory=PerResidueStub(hot_first_region))
    d = json.loads(json.dumps(report.to_dict()))
    assert d["allocation"] == "residue" and d["residue_counts"]["regions_md"] == 4
    assert d["labels"]["B"] == list(range(10)) and d["masked_full_md"] == ["B"]
    assert "regions:" in report.summary() and "full MD runs behind masked" in report.summary()
    assert d["settings"]["md_per_round_unit"] == "regions"


def test_ml_tier_is_not_used_in_residue_mode():
    c = Counter()
    a, b = make_candidate("A", c), make_candidate("B", c)
    ml = Feature("B/ml", "ml_potential", lambda p, u: (_ for _ in ()).throw(AssertionError()))
    cands = [a, Candidate("B", b.gnm, b.md, ml=ml)]
    report = run_adaptive(cands, allocation="residue", region_size=10, residue_threshold=0.5,
                          surrogate_factory=PerResidueStub(hot_first_region))
    assert report.ml_unavailable and report.ml_evaluations == 0


def test_real_surrogate_with_partial_labels_end_to_end():
    c = Counter()
    cands = [synthetic_candidate(f"P{i}", 40, i + 1, c) for i in range(4)]

    def small(name, training, target):
        return surrogate_feature(name, training, target, n_members=3, n_estimators=20)

    report = run_adaptive(cands, allocation="residue", region_size=10, residue_threshold=0.0,
                          seed_count=1, max_md_residues=40 + 30, md_per_round=1,
                          surrogate_factory=small)
    rc = report.residue_counts()
    assert rc["md_residues_computed"] == 70 and rc["region_md_calls"] == 3
    assert report.retrains == 3
    assert sum(len(v) for v in report.labels.values()) == 70
    assert any(r.outcome is Outcome.PARTIAL_MD for r in report.candidates)

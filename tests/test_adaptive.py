"""Adaptive run (Milestone 2): Run acts on the fidelity controller's decisions.

Everything here is mocked or synthetic and runs in well under a second on CPU:
the structure / GNM / MD nodes are counting stubs, and most tests swap in a stub
surrogate whose uncertainty the test sets, so they check the machinery
(escalation, no escalation, flagging, the feedback loop, budgets, the report),
not how good any model is. One test uses the real surrogate on synthetic profiles.
"""

import json
from dataclasses import dataclass

import numpy as np
import pytest

from fabricabio.engine import Feature, Result
from fabricabio.features.gnm import GNMData
from fabricabio.features.md import MDData
from fabricabio.features.structure import StructureData
from fabricabio.features.surrogate import cheap_features
from fabricabio.fidelity import (
    SIGNALS_META_KEY,
    Candidate,
    Outcome,
    ThresholdPolicy,
    md_convergence_signal,
    predictive_spread_signal,
    run_adaptive,
    signals_to_meta,
)

N = 30


class Counter:
    """Counts expensive (MD) and cheap (structure, GNM) computations."""

    def __init__(self):
        self.md: list[str] = []
        self.cheap: list[str] = []
        self.fail_md: set[str] = set()


def make_candidate(name, counter, plddt=90.0, md_convergence=None):
    rng = np.random.default_rng(sum(map(ord, name)))
    contacts = tuple(int(c) for c in rng.integers(4, 12, size=N))
    profile = tuple(float(1.0 / c) for c in contacts)
    rmsf = tuple(float(v) for v in 0.5 + rng.random(N) * 0.5)

    def structure(params, upstream):
        counter.cheap.append(f"{name}/structure")
        data = StructureData(name, "", tuple([plddt] * N), "stub")
        return Result(data, 1.0 - plddt / 100.0, "stub")

    def gnm(params, upstream):
        counter.cheap.append(f"{name}/gnm")
        return Result(GNMData(name, N, 7.3, contacts, profile), 0.4, "gnm")

    def md(params, upstream):
        if name in counter.fail_md:
            raise RuntimeError("simulated MD crash")
        counter.md.append(name)
        data = MDData(name, N, (0.0, 1.0), (0.0, 0.1), rmsf, 0.05, float(np.mean(rmsf)),
                      1000.0, "stub-md")
        meta = {}
        if md_convergence is not None:
            conv = {"split_half_rmsf_change": md_convergence, "md_uncertainty": md_convergence}
            meta[SIGNALS_META_KEY] = signals_to_meta([md_convergence_signal(conv, 1000.0, name)])
        return Result(data, 0.1, "stub-md", meta)

    s = Feature(f"{name}/structure", "structure", structure, params={"n": name})
    g = Feature(f"{name}/gnm", "gnm", gnm, params={"n": name}, inputs=[s])
    m = Feature(f"{name}/md", "md", md, params={"n": name}, inputs=[s])
    return Candidate(name, g, m)


@dataclass(frozen=True)
class StubSurrogateData:
    std: tuple[float, ...]
    predicted: tuple[float, ...]


class StubSurrogates:
    """A surrogate factory whose uncertainty is set by the test.

    level(target_name, n_training_structures) -> predictive-spread signal value in [0, 1].
    Records what each surrogate was trained on.
    """

    def __init__(self, level):
        self.level = level
        self.calls: list[tuple[str, tuple[str, ...]]] = []  # (target, training md node names)

    def __call__(self, name, training, target):
        target_name = target.name.split("/")[0]
        trained_on = tuple(md.name for _, md in training)
        self.calls.append((target_name, trained_on))
        level = float(self.level(target_name, len(training)))

        def compute(params, upstream):
            std = tuple([level] * N)
            sig = predictive_spread_signal(std, 1.0, 0.5, name)
            data = StubSurrogateData(std, tuple([0.7] * N))
            meta = {"n_train_structures": len(training), "n_flagged": 0, "n_out_of_domain": 0,
                    SIGNALS_META_KEY: signals_to_meta([sig])}
            return Result(data, level, "surrogate", meta)

        inputs = [f for pair in training for f in pair] + [target]
        return Feature(name, "surrogate", compute, params={"level": level}, inputs=inputs)

    def trained_on(self, target):
        return [t for tgt, t in self.calls if tgt == target]


def cands(counter, *names, **kw):
    return [make_candidate(n, counter, **kw) for n in names]


# -- escalation / no escalation --------------------------------------------------------------


def test_escalates_to_md_only_where_the_policy_says_run_md():
    c = Counter()
    candidates = cands(c, "A", "B", "C")
    levels = {"A": 0.0, "B": 0.5, "C": 0.1}  # B: accept < 0.5 <= refine -> RUN_MD; C: accept
    report = run_adaptive(candidates, surrogate_factory=StubSurrogates(lambda t, n: levels[t]),
                          md_per_round=5)
    by = {r.name: r for r in report.candidates}
    assert c.md == ["A", "B"]  # A seeded, B escalated; C never ran MD
    assert by["A"].outcome is Outcome.MD_COMPUTED and "seed" in by["A"].reason
    assert by["B"].outcome is Outcome.MD_COMPUTED and by["B"].round == 1
    assert by["C"].outcome is Outcome.SURROGATE and by["C"].action == "use_surrogate"
    assert by["C"].driver == "predictive_spread" and by["C"].score == pytest.approx(0.1)
    assert report.counts()["md_calls"] == 2 and report.md_avoided == 1


def test_no_escalation_when_everything_is_certain_enough():
    c = Counter()
    candidates = cands(c, "A", "B", "C", "D")
    report = run_adaptive(candidates, surrogate_factory=StubSurrogates(lambda t, n: 0.05))
    assert c.md == ["A"]  # only the seed
    counts = report.counts()
    assert (counts["md_calls"], counts["surrogate"], counts["md_avoided"]) == (1, 3, 3)
    assert counts["retrains"] == 0 and counts["rounds"] == 1
    assert all(r.outcome is Outcome.SURROGATE for r in report.candidates[1:])
    assert not report.budget_exhausted


def test_highest_uncertainty_candidate_runs_first():
    c = Counter()
    candidates = cands(c, "A", "B", "C", "D")
    levels = {"B": 0.3, "C": 0.55, "D": 0.4}
    run_adaptive(candidates, surrogate_factory=StubSurrogates(lambda t, n: levels.get(t, 0)),
                 md_per_round=1, max_md_calls=2)
    assert c.md == ["A", "C"]  # seed, then the most uncertain


def test_surrogate_flags_do_not_escalate_a_candidate_the_policy_accepts():
    # per-residue flags are information only: MD runs on whole structures
    c = Counter()
    candidates = cands(c, "A", "B")

    def factory(name, training, target):
        feature = StubSurrogates(lambda t, n: 0.05)(name, training, target)
        return feature

    report = run_adaptive(candidates, surrogate_factory=factory)
    assert c.md == ["A"] and report.candidates[1].outcome is Outcome.SURROGATE


# -- flagging --------------------------------------------------------------------------------


def test_unreliable_structure_is_flagged_and_gets_neither_md_nor_surrogate():
    c = Counter()
    candidates = [make_candidate("A", c), make_candidate("BAD", c, plddt=30.0),
                  make_candidate("C", c)]
    stub = StubSurrogates(lambda t, n: 0.05)
    report = run_adaptive(candidates, surrogate_factory=stub)
    by = {r.name: r for r in report.candidates}
    assert by["BAD"].outcome is Outcome.FLAGGED and by["BAD"].action == "flag_unreliable"
    assert "pLDDT" in by["BAD"].reason and by["BAD"].driver == "structure_confidence"
    assert "BAD" not in c.md
    assert stub.trained_on("BAD") == []  # no surrogate was even built for it
    assert not any("BAD" in name for _, trained in stub.calls for name in trained)
    assert report.counts()["flagged"] == 1


def test_a_flagged_structure_never_trains_the_surrogate_even_with_md_available():
    c = Counter()
    bad = make_candidate("BAD", c, plddt=30.0)
    bad.md.evaluate()  # MD already exists for the unreliable structure
    candidates = [bad, make_candidate("A", c), make_candidate("B", c)]
    stub = StubSurrogates(lambda t, n: 0.05)
    report = run_adaptive(candidates, surrogate_factory=stub)
    assert report.candidates[0].outcome is Outcome.FLAGGED
    assert all("BAD/md" not in trained for _, trained in stub.calls)


def test_surrogate_decision_flags_when_the_policy_says_flag():
    c = Counter()
    candidates = cands(c, "A", "B")
    # structure_unreliable can't fire on the surrogate (upstream is fine) but a high
    # error-like signal could; use a policy that flags every surrogate it sees
    class FlagSurrogates:
        name = "flag-surrogates"

        def decide(self, node):
            from fabricabio.fidelity import Action, Decision

            action = Action.FLAG_UNRELIABLE if node.kind == "surrogate" else Action.KEEP
            return Decision(node.name, action, "test policy", self.name)

    report = run_adaptive(candidates, policy=FlagSurrogates(),
                          surrogate_factory=StubSurrogates(lambda t, n: 0.9))
    assert report.candidates[1].outcome is Outcome.FLAGGED and c.md == ["A"]


# -- the feedback loop -----------------------------------------------------------------------


def test_new_md_retrains_the_surrogate_and_the_extra_data_ends_the_escalation():
    c = Counter()
    candidates = cands(c, "A", "B", "C", "D")
    base = {"B": 0.9, "C": 0.8, "D": 0.7}
    # uncertainty falls as 1/n_training_structures: 0.9 (n=1) -> 0.45 (n=2) -> 0.3 (n=3) ...
    stub = StubSurrogates(lambda t, n: base.get(t, 0) / n)
    retrains = []
    report = run_adaptive(
        candidates, surrogate_factory=stub, md_per_round=1,
        policy=ThresholdPolicy(accept=0.25, refine=0.95),
        on_retrain=lambda rnd, n_train, new: retrains.append((rnd, n_train, tuple(new))),
    )
    # n=1: all want MD, B (0.9) runs. n=2: C 0.4, D 0.35 -> C runs. n=3: D 0.233 -> surrogate
    assert c.md == ["A", "B", "C"]
    assert retrains == [(2, 2, ("B",)), (3, 3, ("C",))]
    assert report.counts()["retrains"] == 2 and report.rounds == 3
    # the model D was finally judged by was trained on all three MD structures
    assert stub.trained_on("D")[-1] == ("A/md", "B/md", "C/md")
    assert stub.trained_on("D")[0] == ("A/md",)
    d = report.candidates[3]
    assert d.outcome is Outcome.SURROGATE and d.round == 3 and d.n_train_structures == 3
    assert report.counts()["md_avoided"] == 1


def test_budget_limits_new_md_calls_and_the_rest_are_deferred():
    c = Counter()
    candidates = cands(c, "A", "B", "C", "D")
    report = run_adaptive(candidates, surrogate_factory=StubSurrogates(lambda t, n: 0.5),
                          max_md_calls=2, md_per_round=1)
    assert len(c.md) == 2  # the seed counts against the budget
    assert report.budget_exhausted
    deferred = [r for r in report.candidates if r.outcome is Outcome.DEFERRED]
    assert len(deferred) == 2
    assert all("budget" in r.reason and r.action == "run_md" for r in deferred)
    assert report.counts()["deferred"] == 2


def test_zero_budget_with_no_md_available_defers_everything():
    c = Counter()
    candidates = cands(c, "A", "B")
    stub = StubSurrogates(lambda t, n: 0.0)
    report = run_adaptive(candidates, surrogate_factory=stub, max_md_calls=0)
    assert c.md == [] and stub.calls == []
    assert [r.outcome for r in report.candidates] == [Outcome.DEFERRED, Outcome.DEFERRED]


def test_reused_md_is_free_trains_the_surrogate_and_skips_the_seed():
    c = Counter()
    candidates = cands(c, "A", "B", "C")
    candidates[0].md.evaluate()  # A's MD is already available
    c.md.clear()
    stub = StubSurrogates(lambda t, n: 0.05)
    report = run_adaptive(candidates, surrogate_factory=stub, lookup=Feature.peek,
                          max_md_calls=0)
    assert c.md == []  # nothing new was run, yet B and C were judged
    assert report.candidates[0].outcome is Outcome.MD_REUSED
    assert report.counts()["md_reused"] == 1 and report.counts()["md_calls"] == 0
    assert stub.trained_on("B") == [("A/md",)]
    assert [r.outcome for r in report.candidates[1:]] == [Outcome.SURROGATE] * 2


def test_round_limit_defers_the_rest():
    c = Counter()
    candidates = cands(c, "A", "B", "C", "D")
    report = run_adaptive(candidates, surrogate_factory=StubSurrogates(lambda t, n: 0.5),
                          md_per_round=1, max_rounds=1)
    assert c.md == ["A", "B"]
    assert [r.outcome for r in report.candidates[2:]] == [Outcome.DEFERRED] * 2
    assert "round limit" in report.candidates[2].reason


def test_cancel_stops_before_more_md():
    c = Counter()
    candidates = cands(c, "A", "B", "C")
    report = run_adaptive(candidates, surrogate_factory=StubSurrogates(lambda t, n: 0.5),
                          should_cancel=lambda: len(c.md) >= 1, md_per_round=5)
    assert c.md == ["A"] and report.cancelled
    assert [r.outcome for r in report.candidates[1:]] == [Outcome.DEFERRED] * 2


def test_failures_are_recorded_per_candidate_and_do_not_stop_the_run():
    c = Counter()
    c.fail_md = {"B"}
    candidates = cands(c, "A", "B", "C")
    levels = {"B": 0.5, "C": 0.5}
    report = run_adaptive(candidates, surrogate_factory=StubSurrogates(lambda t, n: levels[t]),
                          md_per_round=1)
    by = {r.name: r for r in report.candidates}
    assert by["B"].outcome is Outcome.FAILED and "simulated MD crash" in by["B"].error
    assert by["C"].outcome is Outcome.MD_COMPUTED  # the run went on
    assert report.counts()["failed"] == 1


def test_a_failed_seed_moves_on_to_the_next_candidate():
    c = Counter()
    c.fail_md = {"A"}
    candidates = cands(c, "A", "B", "C")
    report = run_adaptive(candidates, surrogate_factory=StubSurrogates(lambda t, n: 0.05))
    assert report.candidates[0].outcome is Outcome.FAILED
    assert report.candidates[1].outcome is Outcome.MD_COMPUTED
    assert report.candidates[2].outcome is Outcome.SURROGATE


# -- controller interplay --------------------------------------------------------------------


def test_unconverged_training_md_does_not_force_md_on_every_target():
    # The policy sends a node with unconverged UPSTREAM MD back to MD. A surrogate's
    # upstream includes its training structures; the adaptive run must only look at the
    # target's own chain, or one poorly converged seed would escalate everything.
    c = Counter()
    candidates = [make_candidate("A", c, md_convergence=0.9), make_candidate("B", c),
                  make_candidate("C", c)]
    report = run_adaptive(candidates, surrogate_factory=StubSurrogates(lambda t, n: 0.05))
    assert c.md == ["A"]
    assert report.counts()["surrogate"] == 2
    # ...but the unconverged MD is reported, not hidden, and not acted on
    followup = report.md_followup
    assert len(followup) == 1 and followup[0]["candidate"] == "A"
    assert followup[0]["action"] == "run_md" and followup[0]["acted_on"] is False


def test_custom_policy_is_used_for_every_decision():
    c = Counter()
    candidates = cands(c, "A", "B")
    stub = StubSurrogates(lambda t, n: 0.3)  # default policy: RUN_MD (0.2 < 0.3 <= 0.6)
    lenient = ThresholdPolicy(accept=0.5, refine=0.9)
    report = run_adaptive(candidates, surrogate_factory=stub, policy=lenient)
    assert c.md == ["A"] and report.policy == "threshold-placeholder"
    assert report.candidates[1].outcome is Outcome.SURROGATE
    strict = run_adaptive(cands(Counter(), "A", "B"), surrogate_factory=stub)
    assert strict.candidates[1].outcome is Outcome.MD_COMPUTED


# -- the real surrogate, synthetic profiles ---------------------------------------------------


def synthetic(name, n, seed):
    """GNM profile, and the 'MD' RMSF a known formula assigns to it (no real physics)."""
    rng = np.random.default_rng(seed)
    contacts = rng.integers(4, 12, size=n)
    index = np.arange(n)
    terminal = np.minimum(np.minimum(index, n - 1 - index), 10)
    rel = 1.0 / np.sqrt(contacts) * (1 + 0.6 * np.exp(-terminal / 2.0))
    gnm = GNMData(name, n, 7.3, tuple(int(x) for x in contacts), tuple(float(p) for p in rel**2))
    f = cheap_features(gnm)
    rmsf = 0.3 + 0.8 * f[:, 0] + 0.4 * np.exp(-terminal / 2.0) + rng.normal(0, 0.02, n)
    return gnm, tuple(float(v) for v in rmsf)


def synthetic_candidate(name, n, seed, counter):
    gnm, rmsf = synthetic(name, n, seed)

    def structure(params, upstream):
        return Result(StructureData(name, "", tuple([90.0] * n), "stub"), 0.1, "stub")

    def gnm_compute(params, upstream):
        counter.cheap.append(name)
        return Result(gnm, 0.4, "gnm")

    def md(params, upstream):
        counter.md.append(name)
        data = MDData(name, n, (0.0, 1.0), (0.0, 0.1), rmsf, 0.05, float(np.mean(rmsf)),
                      1000.0, "stub-md")
        return Result(data, 0.1, "stub-md")

    s = Feature(f"{name}/structure", "structure", structure, params={"n": name})
    g = Feature(f"{name}/gnm", "gnm", gnm_compute, params={"seed": seed, "n": n}, inputs=[s])
    m = Feature(f"{name}/md", "md", md, params={"seed": seed, "n": n}, inputs=[s])
    return Candidate(name, g, m)


def small_surrogate(name, training, target):
    from fabricabio.features.surrogate import surrogate_feature

    return surrogate_feature(name, training, target, n_members=4, n_estimators=30)


def test_real_surrogate_end_to_end_on_synthetic_profiles():
    c = Counter()
    candidates = [synthetic_candidate(f"P{i}", 40 + 3 * i, i + 1, c) for i in range(6)]
    # a loose placeholder policy so some candidates are accepted; the numbers carry no meaning
    policy = ThresholdPolicy(accept=0.3, refine=0.8)
    report = run_adaptive(candidates, policy=policy, seed_count=3, md_per_round=1,
                          max_md_calls=4, surrogate_factory=small_surrogate)
    counts = report.counts()
    assert counts["md_calls"] <= 4 and len(c.md) == counts["md_calls"]
    assert counts["md_calls"] >= 3  # the three seeds
    assert counts["md_calls"] + counts["surrogate"] + counts["deferred"] == 6
    assert counts["surrogate_fits"] >= 3
    # accepted surrogate predictions carry the surrogate's own diagnostics
    for r in report.candidates:
        if r.outcome is Outcome.SURROGATE:
            assert r.n_train_structures >= 3 and r.surrogate_mean_rmsf > 0
            assert r.surrogate_mean_std > 0 and r.residues_flagged is not None


def test_real_surrogate_retrains_when_the_policy_asks_for_more_md():
    c = Counter()
    candidates = [synthetic_candidate(f"P{i}", 40 + 3 * i, i + 1, c) for i in range(6)]
    # strict placeholder thresholds: the surrogate's spread (about 0.2-0.3 here) is too high
    report = run_adaptive(candidates, policy=ThresholdPolicy(accept=0.05, refine=0.9),
                          seed_count=2, md_per_round=1, max_md_calls=4,
                          surrogate_factory=small_surrogate)
    counts = report.counts()
    assert counts["md_calls"] == 4 == len(c.md)
    assert counts["retrains"] >= 1 and counts["surrogate_fits"] > 4
    assert counts["deferred"] == 2 and report.budget_exhausted
    # the MD that was spent went to candidates the surrogate was least sure about
    spent = [r for r in report.candidates if r.outcome is Outcome.MD_COMPUTED and r.round]
    assert len(spent) == 2 and all(r.score is not None and r.score > 0.05 for r in spent)


# -- the report ------------------------------------------------------------------------------


def test_report_is_json_serializable_and_counts_only():
    c = Counter()
    candidates = [make_candidate("A", c), make_candidate("BAD", c, plddt=20.0),
                  make_candidate("B", c), make_candidate("C", c)]
    levels = {"B": 0.5, "C": 0.05}
    report = run_adaptive(candidates, surrogate_factory=StubSurrogates(lambda t, n: levels[t]))
    data = json.loads(json.dumps(report.to_dict()))
    counts = data["counts"]
    assert counts == {
        "candidates": 4, "md_calls": 2, "md_reused": 0, "md_avoided": 2, "surrogate": 1,
        "deferred": 0, "flagged": 1, "failed": 0, "rounds": 1, "surrogate_fits": 2,
        "retrains": 0, "ml_evaluations": 0,
    }
    assert {r["name"]: r["outcome"] for r in data["candidates"]} == {
        "A": "md_computed", "BAD": "flagged", "B": "md_computed", "C": "surrogate",
    }
    assert all(r["reason"] for r in data["candidates"])  # every outcome says why
    assert {e["what"] for e in data["events"]} >= {"run MD", "wants MD", "train surrogate"}
    assert "no accuracy or time saving is claimed" in data["note"]
    assert data["settings"]["md_per_round"] == 1
    assert "MD run" in report.summary() and "avoided" in report.summary()
    text = json.dumps(data).lower()
    assert "speedup" not in text and "saved" not in text  # no savings claims


def test_every_candidate_is_accounted_for_exactly_once():
    c = Counter()
    candidates = cands(c, "A", "B", "C", "D", "E")
    candidates.append(make_candidate("BAD", c, plddt=10.0))
    levels = {"B": 0.4, "C": 0.05, "D": 0.5, "E": 0.5}
    report = run_adaptive(candidates, surrogate_factory=StubSurrogates(lambda t, n: levels[t]),
                          max_md_calls=3)
    assert [r.name for r in report.candidates] == [x.name for x in candidates]
    assert all(r.outcome is not None for r in report.candidates)
    counts = report.counts()
    assert (counts["md_calls"] + counts["md_reused"] + counts["md_avoided"] + counts["failed"]
            == counts["candidates"])
    assert counts["md_calls"] == len(c.md)


def test_events_are_streamed_to_a_callback():
    c = Counter()
    lines: list[str] = []
    run_adaptive(cands(c, "A", "B"), surrogate_factory=StubSurrogates(lambda t, n: 0.05),
                 on_event=lines.append)
    assert any("run MD" in line and "seed" in line for line in lines)
    assert any("keep surrogate" in line for line in lines)


def test_argument_validation():
    c = Counter()
    one = cands(c, "A")
    for bad in ({"seed_count": 0}, {"md_per_round": 0}, {"max_rounds": 0}, {"max_md_calls": -1}):
        with pytest.raises(ValueError):
            run_adaptive(one, **bad)
    with pytest.raises(ValueError, match="unique"):
        run_adaptive(cands(c, "A", "A"))
    assert run_adaptive([]).counts()["candidates"] == 0

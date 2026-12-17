"""Adaptive run (Milestone 2): act on the fidelity controller's decisions.

Until now the controller only READ results (assess / DesignSession.fidelity_decisions)
and Run computed MD for everything. run_adaptive() closes the loop for a set of
candidate structures (a wild type and its variants, say):

    cheap tiers first    structure -> GNM profile, for every candidate (milliseconds)
    structure flag       a candidate whose structure the policy flags (e.g. low pLDDT)
                         gets no MD and no surrogate: more compute will not fix it
    seed                 a surrogate needs MD data to learn from, so the first
                         seed_count candidates run MD (or reuse MD already in a cache)
    score                a surrogate trained on the MD collected so far predicts every
                         remaining candidate's per-residue MD RMSF; the policy decides
    escalate             candidates with RUN_MD are ranked by the signal that drove the
                         decision, and the highest-uncertainty ones (at most md_per_round,
                         within the MD budget) run MD
    retrain              the new MD results join the training set; the surrogate is
                         rebuilt (a new Feature, so a new cache key) and everything that is
                         still without MD is scored again
    stop                 when nobody needs MD, or the budget / round limit is reached

Optional intermediate fidelity (ML potential): a Candidate may carry an ml node
(features/ml_potential.py, e.g. MACE-OFF). When candidates have one, every candidate
the policy sends to RUN_MD is first scored by it (seconds, once per candidate) and the
escalation queue is ordered by the policy score first and the ML focus_score (strain
or force around the mutated sites) second, so candidates the surrogate cannot tell
apart (identical scores) are no longer run in list order. The ML tier never replaces
MD and never changes a policy decision. If the ML backend is unavailable (MACE not
installed), the tier is switched off for the run with the reason in the report, and
the run behaves exactly as without it. The ordering is a heuristic: nothing shows yet
that ML strain predicts which candidate the surrogate gets wrong.

Candidates the policy accepts keep their surrogate prediction (USE_SURROGATE / KEEP),
candidates it flags are recorded as unreliable, and candidates that wanted MD but
could not get it (budget, round limit, cancel, no training data) are recorded as
deferred. Nothing is silently dropped.

The report holds COUNTS and reasons only: how many MD runs were made, reused from a
cache, and avoided. It makes no accuracy or time-saving claim; that needs the
calibration and held-out-MD work still listed under Milestone 2.

Per-residue mode (allocation="residue", fidelity/peresidue.py): the same loop, but
the unit MD is spent on is a residue region of a structure, ranked by the surrogate's
per-residue std, with the budget in residues; region MD results train the surrogate
as partial labels. The default (allocation="structure") is unchanged.

Honest limits: in the default mode MD runs on a whole structure, so the decision is
per candidate. In the residue mode the only region executor is masked full-structure
MD, so it saves no compute yet. ThresholdPolicy() defaults to the placeholder
thresholds; fidelity/thresholds.default_policy() uses calibrated ones where a
calibration produced them (DesignSession does).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from ..engine import Feature, Result
from .extract import signals_from_result
from .policy import Action, Decision, FidelityPolicy, ThresholdPolicy, node_view
from .signals import UncertaintySignal

Evaluate = Callable[[Feature], Result]
Lookup = Callable[[Feature], Result | None]
SurrogateFactory = Callable[[str, Sequence[tuple[Feature, Feature]], Feature], Feature]


class Outcome(StrEnum):
    MD_COMPUTED = "md_computed"  # MD ran in this adaptive run (an expensive call)
    MD_REUSED = "md_reused"  # MD result already in memory or the disk cache (no new cost)
    SURROGATE = "surrogate"  # policy accepted the surrogate prediction; MD skipped
    DEFERRED = "deferred"  # policy wanted MD, but none could be run; surrogate is provisional
    FLAGGED = "flagged"  # policy flagged it unreliable; no MD, no surrogate accepted
    FAILED = "failed"  # a step raised; see error
    # per-residue mode only: some residue regions got MD, the rest kept the surrogate
    PARTIAL_MD = "partial_md"


@dataclass(frozen=True)
class Candidate:
    """One structure the adaptive run may spend MD on.

    gnm: the cheap GNM node of this structure; md: the (expensive) MD node of the
    same structure. Both must descend from the same structure node.
    """

    name: str
    gnm: Feature
    md: Feature
    ml: Feature | None = None  # optional ML-potential node of the same structure
    # Per-residue mode: residues -> a node giving MD RMSF of those residues only. None:
    # features/md_region.region_md_feature on md (masked full MD, no compute saved).
    region_md: Callable[[tuple[int, ...]], Feature] | None = None


@dataclass
class CandidateReport:
    name: str
    outcome: Outcome | None = None
    action: str | None = None  # the last policy action for it
    reason: str = ""
    round: int | None = None  # round in which the final outcome was set (0 = before any scoring)
    driver: str | None = None  # signal kind behind the decision
    score: float | None = None  # that signal's normalized value
    n_train_structures: int | None = None  # MD structures the deciding surrogate was trained on
    surrogate_mean_rmsf: float | None = None  # surrogate prediction, angstroms (not validated)
    surrogate_mean_std: float | None = None
    residues_flagged: int | None = None  # surrogate's per-residue flags (information only)
    residues_out_of_domain: int | None = None
    ml_score: float | None = None  # ML-potential focus_score (only for RUN_MD candidates)
    ml_score_kind: str | None = None
    ml_fidelity: str | None = None
    ml_error: str | None = None
    residues_md: int | None = None  # per-residue mode: residues with MD labels at the end
    n_residues: int | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out = dict(self.__dict__)
        out["outcome"] = None if self.outcome is None else self.outcome.value
        return out


@dataclass
class AdaptiveReport:
    """What the adaptive run did, at which fidelity and why. Counts only."""

    policy: str
    settings: dict[str, Any]
    candidates: list[CandidateReport] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    rounds: int = 0
    surrogate_fits: int = 0  # surrogate nodes evaluated (cheap), incl. re-scoring after retrains
    retrains: int = 0  # times the training set grew and the surrogate was rebuilt
    budget_exhausted: bool = False
    cancelled: bool = False
    ml_evaluations: int = 0  # ML-potential nodes evaluated (intermediate fidelity)
    ml_unavailable: str | None = None  # why the ML tier was switched off, if it was
    # Policy decisions on the MD results of this run that this run did NOT act on
    # (e.g. "MD not converged"): longer MD runs are not part of the adaptive run yet.
    md_followup: list[dict[str, Any]] = field(default_factory=list)
    stability: dict[str, str] = field(default_factory=dict)  # filled in by DesignSession
    # "structure" (default: MD per whole structure) or "residue" (MD per residue region,
    # fidelity/peresidue.py). The fields below are used by the residue mode only.
    allocation: str = "structure"
    regions: list[dict[str, Any]] = field(default_factory=list)  # one entry per region
    labels: dict[str, list[int]] = field(default_factory=dict)  # residues with MD, per cand.
    md_residues_computed: int = 0  # residues that got MD in this run (seeds + regions)
    md_residues_reused: int = 0  # residues whose MD was already available
    region_md_calls: int = 0  # region MD nodes evaluated
    # MD wall time of the MD results this run obtained by evaluation (seconds, as the
    # backends report it): production only, and total (setup + equilibration +
    # production) where the backend reports it, else production. Includes results
    # served from a cache through evaluate (their recorded cost), not lookup reuse.
    md_seconds_production: float = 0.0
    md_seconds_total: float = 0.0
    # structures whose full MD was computed only to serve regions (masked executor):
    # the real compute behind the residue mode with that executor
    masked_full_md: list[str] = field(default_factory=list)
    node_decisions: list[dict[str, Any]] = field(default_factory=list)  # filled in by DesignSession

    def _count(self, outcome: Outcome) -> int:
        return sum(1 for c in self.candidates if c.outcome is outcome)

    @property
    def md_calls(self) -> int:
        return self._count(Outcome.MD_COMPUTED)

    @property
    def md_reused(self) -> int:
        return self._count(Outcome.MD_REUSED)

    @property
    def md_avoided(self) -> int:
        """Candidates a run-everything Run would have sent to MD that got none here:
        surrogate-accepted + deferred + flagged. Not a time or accuracy claim."""
        return sum(self._count(o) for o in (Outcome.SURROGATE, Outcome.DEFERRED, Outcome.FLAGGED))

    def counts(self) -> dict[str, int]:
        return {
            "candidates": len(self.candidates),
            "md_calls": self.md_calls,
            "md_reused": self.md_reused,
            "md_avoided": self.md_avoided,
            "surrogate": self._count(Outcome.SURROGATE),
            "deferred": self._count(Outcome.DEFERRED),
            "flagged": self._count(Outcome.FLAGGED),
            "failed": self._count(Outcome.FAILED),
            "rounds": self.rounds,
            "surrogate_fits": self.surrogate_fits,
            "retrains": self.retrains,
            "ml_evaluations": self.ml_evaluations,
        }

    def add_md_cost(self, result: Result) -> None:
        run = result.meta.get("run", {}) if isinstance(result.meta, dict) else {}
        prod = run.get("wall_seconds")
        if isinstance(prod, (int, float)):
            self.md_seconds_production += float(prod)
            total = run.get("total_seconds")
            self.md_seconds_total += float(total if isinstance(total, (int, float)) else prod)

    def residue_counts(self) -> dict[str, int]:
        """Per-residue mode: residue-level counts (all zero in structure mode)."""
        status = [r.get("status") for r in self.regions]
        return {
            "regions": len(self.regions),
            "regions_md": status.count("md"),
            "regions_reused": status.count("reused"),
            "regions_surrogate": status.count("surrogate"),
            "regions_deferred": status.count("deferred"),
            "regions_flagged": status.count("flagged"),
            "regions_failed": status.count("failed"),
            "md_residues_computed": self.md_residues_computed,
            "md_residues_reused": self.md_residues_reused,
            "region_md_calls": self.region_md_calls,
            "full_md_runs_behind_regions": len(self.masked_full_md),
        }

    def to_dict(self) -> dict[str, Any]:
        extra: dict[str, Any] = {}
        if self.allocation == "residue":
            extra = {"residue_counts": self.residue_counts(), "regions": self.regions,
                     "labels": self.labels, "masked_full_md": self.masked_full_md}
        return {
            "allocation": self.allocation,
            **extra,
            "policy": self.policy,
            "settings": self.settings,
            "md_seconds_production": round(self.md_seconds_production, 3),
            "md_seconds_total": round(self.md_seconds_total, 3),
            "counts": self.counts(),
            "budget_exhausted": self.budget_exhausted,
            "cancelled": self.cancelled,
            "ml_unavailable": self.ml_unavailable,
            "candidates": [c.to_dict() for c in self.candidates],
            "events": self.events,
            "md_followup": self.md_followup,
            "stability": self.stability,
            "node_decisions": self.node_decisions,
            "note": (
                "counts only: no accuracy or time saving is claimed; the surrogate does not "
                "beat a mean-profile baseline on real GB1 MD (validation/m2_ranking.md), and "
                "thresholds are placeholders unless the policy name says calibrated"
            ),
        }

    def summary(self) -> str:
        c = self.counts()
        if self.allocation == "residue":
            rc = self.residue_counts()
            return (
                f"{c['candidates']} candidates, {rc['regions']} regions: "
                f"{rc['regions_md']} region MD, {rc['regions_reused']} reused, "
                f"{rc['regions_surrogate']} on surrogate, {rc['regions_deferred']} deferred, "
                f"{rc['regions_flagged']} flagged, {rc['regions_failed']} failed; "
                f"{rc['md_residues_computed']} residues got MD "
                f"({c['md_calls']} whole-structure seed/complete MD, "
                f"{rc['full_md_runs_behind_regions']} full MD runs behind masked regions); "
                f"{c['rounds']} round(s), {c['retrains']} retrain(s)"
            )
        return (
            f"{c['candidates']} candidates: {c['md_calls']} MD run, {c['md_reused']} MD reused, "
            f"{c['surrogate']} on surrogate, {c['deferred']} deferred, {c['flagged']} flagged, "
            f"{c['failed']} failed; {c['md_avoided']} MD runs avoided; "
            f"{c['rounds']} round(s), {c['retrains']} retrain(s)"
        )


def _default_evaluate(feature: Feature) -> Result:
    return feature.evaluate()


def _default_surrogate_factory(
    name: str, training: Sequence[tuple[Feature, Feature]], target: Feature
) -> Feature:
    from ..features.surrogate import surrogate_feature  # lazy: features import fidelity

    return surrogate_feature(name, training, target)


def _ancestors(feature: Feature) -> list[Feature]:
    seen: dict[int, Feature] = {}
    stack = list(feature.inputs)
    while stack:
        f = stack.pop()
        if id(f) not in seen:
            seen[id(f)] = f
            stack.extend(f.inputs)
    return list(seen.values())


def run_adaptive(
    candidates: Sequence[Candidate],
    *,
    policy: FidelityPolicy | None = None,
    evaluate: Evaluate | None = None,
    lookup: Lookup | None = None,
    seed_count: int = 1,
    max_md_calls: int | None = None,
    md_per_round: int = 1,
    max_rounds: int = 20,
    surrogate_factory: SurrogateFactory | None = None,
    on_retrain: Callable[[int, int, list[str]], None] | None = None,
    on_event: Callable[[str], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
    allocation: str = "structure",
    region_size: int = 8,
    max_md_residues: int | None = None,
    residue_threshold: float | None = None,
    region_scorer: Callable[[str, tuple[int, ...], Any], float] | None = None,
) -> AdaptiveReport:
    """Run the adaptive loop described in the module docstring.

    allocation: "structure" (default, unchanged behaviour: MD per whole structure) or
        "residue" (MD per residue region; see fidelity/peresidue.py, which takes
        region_size, max_md_residues, residue_threshold and region_scorer, and reads
        md_per_round as regions per round).

    evaluate(feature) computes a node (default Feature.evaluate with no disk cache);
        a design session passes one backed by its caches. It may raise: the candidate
        is then recorded as FAILED and the run goes on with the others.
    lookup(feature) returns an already-held result without computing (default
        Feature.peek); the session passes memory + disk cache.
    seed_count: how many candidates must have MD before a surrogate is trained.
    max_md_calls: budget of NEW MD runs (reused results are free); None = unlimited.
    md_per_round: MD runs started per round, highest-uncertainty first. 1 retrains the
        surrogate after every expensive call.
    surrogate_factory(name, training_pairs, target_gnm) -> Feature: swap the surrogate.
    on_retrain(round, n_training_structures, new_md_candidate_names): called when new MD
        results have joined the training set, just before the surrogate is rebuilt.
    """
    if allocation == "residue":
        from .peresidue import run_adaptive_residues

        return run_adaptive_residues(
            candidates, policy=policy, evaluate=evaluate, lookup=lookup,
            seed_count=seed_count, max_md_calls=max_md_calls, max_md_residues=max_md_residues,
            md_per_round=md_per_round, max_rounds=max_rounds, region_size=region_size,
            residue_threshold=residue_threshold, region_scorer=region_scorer,
            surrogate_factory=surrogate_factory, on_retrain=on_retrain, on_event=on_event,
            should_cancel=should_cancel,
        )
    if allocation != "structure":
        raise ValueError(f"allocation must be 'structure' or 'residue', got {allocation!r}")
    if max_md_residues is not None or residue_threshold is not None or region_scorer is not None:
        raise ValueError("max_md_residues, residue_threshold and region_scorer apply only to "
                         "allocation='residue'")
    if seed_count < 1 or md_per_round < 1 or max_rounds < 1:
        raise ValueError("seed_count, md_per_round and max_rounds must be at least 1")
    if max_md_calls is not None and max_md_calls < 0:
        raise ValueError("max_md_calls must be >= 0 or None")
    names = [c.name for c in candidates]
    if len(set(names)) != len(names):
        raise ValueError("candidate names must be unique")

    policy = policy or ThresholdPolicy()
    evaluate = evaluate or _default_evaluate
    lookup = lookup or Feature.peek
    factory = surrogate_factory or _default_surrogate_factory
    report = AdaptiveReport(
        policy=getattr(policy, "name", type(policy).__name__),
        settings={
            "seed_count": seed_count, "max_md_calls": max_md_calls,
            "md_per_round": md_per_round, "max_rounds": max_rounds,
            "ml_tier": any(c.ml is not None for c in candidates),
        },
    )
    rep = {c.name: CandidateReport(c.name) for c in candidates}
    report.candidates = [rep[c.name] for c in candidates]
    md_result: dict[str, Result] = {}  # candidate -> its MD result (computed or reused)
    budget = {"left": max_md_calls}

    def log(round_: int, candidate: str | None, what: str, why: str) -> None:
        report.events.append({"round": round_, "candidate": candidate, "what": what, "why": why})
        if on_event is not None:
            on_event(f"[round {round_}] {candidate or 'run'}: {what} ({why})" if why else
                     f"[round {round_}] {candidate or 'run'}: {what}")

    def settle(c: Candidate, outcome: Outcome, round_: int, reason: str,
               decision: Decision | None = None, error: str | None = None) -> None:
        r = rep[c.name]
        r.outcome, r.round, r.reason, r.error = outcome, round_, reason, error
        if decision is not None:
            r.action = decision.action.value
            r.driver = None if decision.driver is None else decision.driver.value
            r.score = decision.score

    def decide(feature: Feature, result: Result, upstream: Sequence[Feature]) -> Decision:
        # Upstream signals come only from the candidate's OWN chain (its structure, GNM),
        # not from the other structures a surrogate was trained on.
        up: list[UncertaintySignal] = []
        for a in upstream:
            r = lookup(a)
            if r is not None:
                up.extend(signals_from_result(r))
        return policy.decide(node_view(feature, result, up))

    def run_md(c: Candidate, round_: int, why: str) -> bool:
        """Compute the candidate's MD. Returns True on success."""
        if budget["left"] is not None:
            budget["left"] -= 1
        log(round_, c.name, "run MD", why)
        try:
            result = evaluate(c.md)
        except Exception as error:  # keep going with the other candidates
            message = f"{type(error).__name__}: {error}"
            settle(c, Outcome.FAILED, round_, "MD failed", error=message)
            log(round_, c.name, "MD FAILED", message)
            return False
        md_result[c.name] = result
        report.add_md_cost(result)
        settle(c, Outcome.MD_COMPUTED, round_, why)
        return True

    ml_state = {"on": any(c.ml is not None for c in candidates)}

    def ml_score(c: Candidate, round_: int) -> float | None:
        """The candidate's ML focus_score, evaluated once (None if no ML node / failed)."""
        r = rep[c.name]
        if r.ml_score is not None or c.ml is None or not ml_state["on"] or r.ml_error:
            return r.ml_score
        from ..backends.mlpotential_base import MLPotentialUnavailable  # lazy

        try:
            result = evaluate(c.ml)
        except MLPotentialUnavailable as error:
            ml_state["on"] = False
            report.ml_unavailable = str(error)
            log(round_, None, "ML tier unavailable, continuing without it", str(error))
            return None
        except Exception as error:
            r.ml_error = f"{type(error).__name__}: {error}"
            log(round_, c.name, "ML potential FAILED", r.ml_error)
            return None
        report.ml_evaluations += 1
        r.ml_score = getattr(result.value, "focus_score", None)
        r.ml_score_kind = getattr(result.value, "focus_score_kind", None)
        r.ml_fidelity = result.fidelity
        log(round_, c.name, "ML potential scored",
            f"{r.ml_score_kind}={r.ml_score:.4g}" if r.ml_score is not None else "")
        return r.ml_score

    def can_run_md() -> bool:
        return budget["left"] is None or budget["left"] > 0

    # -- cheap tiers: GNM (and the structure under it) for every candidate ------------------
    live: list[Candidate] = []  # candidates still to be settled by scoring
    for c in candidates:
        try:
            gnm_result = evaluate(c.gnm)
        except Exception as error:
            message = f"{type(error).__name__}: {error}"
            settle(c, Outcome.FAILED, 0, "cheap tier (structure/GNM) failed", error=message)
            log(0, c.name, "cheap tier FAILED", message)
            continue
        d = decide(c.gnm, gnm_result, _ancestors(c.gnm))
        if d.action is Action.FLAG_UNRELIABLE:
            settle(c, Outcome.FLAGGED, 0, d.reason, d)
            log(0, c.name, "flagged, no MD and no surrogate", d.reason)
            continue
        existing = lookup(c.md)
        if existing is not None:
            md_result[c.name] = existing
            settle(c, Outcome.MD_REUSED, 0, "MD result already available (cache or memory)", d)
            log(0, c.name, "reuse existing MD", "no new expensive call")
            continue
        live.append(c)

    def training_pairs() -> list[Candidate]:
        return [c for c in candidates if c.name in md_result]

    # -- seed: a surrogate needs data -------------------------------------------------------
    new_since_fit: list[str] = []
    while live and len(training_pairs()) < seed_count and can_run_md():
        if should_cancel is not None and should_cancel():
            break
        c = live[0]
        if run_md(c, 0, f"seed: surrogate needs MD data ({len(training_pairs())} of {seed_count})"):
            new_since_fit.append(c.name)
        live.remove(c)

    # -- score / escalate / retrain ---------------------------------------------------------
    pending: dict[str, Decision] = {}  # latest RUN_MD decision of candidates still waiting
    fitted = False  # the first surrogate fit (on the seed data) is not a retrain
    for round_ in range(1, max_rounds + 1):
        if not live:
            break
        if should_cancel is not None and should_cancel():
            report.cancelled = True
            break
        pairs_c = training_pairs()
        if not pairs_c:
            break  # nothing to train on and no MD could be run: handled below
        report.rounds = round_
        if new_since_fit and fitted:
            report.retrains += 1
            log(round_, None, "retrain surrogate",
                f"{len(pairs_c)} MD structure(s); new: {', '.join(new_since_fit)}")
            if on_retrain is not None:
                on_retrain(round_, len(pairs_c), list(new_since_fit))
        elif not fitted:
            log(round_, None, "train surrogate",
                f"{len(pairs_c)} MD structure(s): {', '.join(p.name for p in pairs_c)}")
        new_since_fit = []
        fitted = True
        pairs = [(p.gnm, p.md) for p in pairs_c]
        escalate: list[tuple[Candidate, Decision]] = []
        for c in list(live):
            sf = factory(f"{c.name}/surrogate", pairs, c.gnm)
            try:
                result = evaluate(sf)
            except Exception as error:
                message = f"{type(error).__name__}: {error}"
                settle(c, Outcome.FAILED, round_, "surrogate failed", error=message)
                log(round_, c.name, "surrogate FAILED", message)
                live.remove(c)
                continue
            report.surrogate_fits += 1
            d = decide(sf, result, [c.gnm, *_ancestors(c.gnm)])
            r = rep[c.name]
            meta = result.meta
            r.n_train_structures = meta.get("n_train_structures", len(pairs))
            r.residues_flagged = meta.get("n_flagged")
            r.residues_out_of_domain = meta.get("n_out_of_domain")
            std = getattr(result.value, "std", None)
            predicted = getattr(result.value, "predicted", None)
            r.surrogate_mean_std = None if not std else float(sum(std) / len(std))
            r.surrogate_mean_rmsf = (
                None if not predicted else float(sum(predicted) / len(predicted))
            )
            if d.action is Action.RUN_MD:
                escalate.append((c, d))
                pending[c.name] = d
                log(round_, c.name, "wants MD", d.reason)
                continue
            pending.pop(c.name, None)
            live.remove(c)
            if d.action is Action.FLAG_UNRELIABLE:
                settle(c, Outcome.FLAGGED, round_, d.reason, d)
                log(round_, c.name, "flagged unreliable", d.reason)
            else:  # USE_SURROGATE or KEEP
                settle(c, Outcome.SURROGATE, round_, d.reason, d)
                log(round_, c.name, "keep surrogate, MD skipped", d.reason)
        if not escalate:
            break
        ml = {c.name: ml_score(c, round_) for c, _ in escalate} if ml_state["on"] else {}
        escalate.sort(key=lambda cd: (
            -round(cd[1].score if cd[1].score is not None else 0.0, 9),
            -(ml.get(cd[0].name) if ml.get(cd[0].name) is not None else float("-inf")),
        ))
        quota = md_per_round if budget["left"] is None else min(md_per_round, budget["left"])
        if quota <= 0:
            report.budget_exhausted = True
            break
        for c, d in escalate[:quota]:
            if should_cancel is not None and should_cancel():
                report.cancelled = True
                break
            if run_md(c, round_, d.reason):
                new_since_fit.append(c.name)
                rep[c.name].action, rep[c.name].driver, rep[c.name].score = (
                    d.action.value, None if d.driver is None else d.driver.value, d.score)
            live.remove(c)
            pending.pop(c.name, None)
        if report.cancelled:
            break

    # -- whatever still waits is deferred, with the reason ----------------------------------
    for c in live:
        r = rep[c.name]
        d = pending.get(c.name)
        if report.cancelled:
            why = "run cancelled before MD could run"
        elif not md_result:
            why = "no MD data to train a surrogate (budget or cancel)"
        elif budget["left"] is not None and budget["left"] <= 0:
            report.budget_exhausted = True
            why = "policy wants MD but the MD budget is used up; surrogate value is provisional"
        else:
            why = "policy wants MD but the round limit was reached; surrogate value is provisional"
        settle(c, Outcome.DEFERRED, report.rounds, f"{why}. {d.reason if d else ''}".strip(), d)
        log(report.rounds, c.name, "deferred", why)

    # -- decisions on the MD results of this run that the run does not act on ---------------
    for c in candidates:
        result = md_result.get(c.name)
        if result is None:
            continue
        d = decide(c.md, result, _ancestors(c.md))
        if d.action in (Action.RUN_MD, Action.FLAG_UNRELIABLE):
            report.md_followup.append({
                "candidate": c.name, "action": d.action.value, "reason": d.reason,
                "driver": None if d.driver is None else d.driver.value, "score": d.score,
                "acted_on": False,
            })
    return report

"""Per-residue adaptive run: spend MD on residue regions instead of whole structures.

run_adaptive(..., allocation="residue") lands here. The surrogate predicts MD RMSF per
residue, so the unit of MD effort can be a residue REGION of a structure rather than
the whole structure:

    regions     each candidate's residues are cut into contiguous regions of
                region_size residues (contiguous_regions; a short tail region is
                merged into the previous one). region_size=1 is pure per-residue.
    cheap tier  as in the structure mode: structure + GNM for every candidate; a
                structure the policy flags gets no MD; a full MD result already in
                a cache labels the whole structure for free; so does any region node
                already held (lookup).
    seed        the first seed_count candidates get FULL-structure MD (a surrogate
                needs data), costing n_residues each from the residue budget.
    score       a surrogate trained on every MD label so far (full structures AND
                regions, as partial labels) predicts each remaining candidate; the
                policy is asked about the candidate as a whole only to FLAG it (e.g.
                a low-confidence structure); each open region gets a score,
                region_scorer(candidate, residues, surrogate_value), by default the
                mean per-residue std (angstroms) over the region.
    decide      a region wants MD when its score exceeds the residue threshold:
                residue_threshold if given, else the policy's residue_std_angstrom
                (calibrated, see fidelity/thresholds.py), else the placeholder: the
                surrogate's own per-residue flags (any residue flagged). Regions that
                do not want MD keep the surrogate prediction (settled, as accepted
                candidates are in the structure mode).
    escalate    wanting regions are ranked by score (highest first); ties go to the
                candidate with the fewest MD-labelled residues, then list order, then
                region order. At most md_per_round REGIONS run per round, within
                max_md_residues (residues) and max_md_calls (MD node evaluations).
    retrain     new labels join the training set; repeat until nothing wants MD or
                the budget / round limit is reached. What still wants MD is deferred.

The report is the usual AdaptiveReport with allocation="residue", one entry per
region in report.regions, report.labels (residues with MD per candidate) and residue
counts. A candidate whose regions got MD only partly ends as Outcome.PARTIAL_MD.

Region executors: by default (masked, features/md_region.region_md_feature) asking for
a region computes (or reuses) the whole structure's MD and keeps the region; the report
counts those full runs (masked_full_md), so that executor SAVES NO COMPUTE. A Candidate
can carry a region_md factory instead; features/md_region.region_only_md_feature with
backends/md_region_openmm.OpenMMRegionBackend simulates only the region plus a buffer
shell (DesignSession: region_executor="region-only"). report.md_seconds_production /
md_seconds_total add up the MD wall time the run obtained. Accuracy and cost of the
region-only executor on GB1: validation/m2_region_md.md. The
ML-potential tier orders whole-structure MD and is not used here. Whether residue
allocation beats structure allocation is an empirical question answered (for GB1 on
cached MD) in validation/m2_peresidue.md; the default allocation stays "structure".
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from ..engine import Feature, Result
from . import adaptive as _adaptive
from .adaptive import (
    AdaptiveReport,
    Candidate,
    CandidateReport,
    Evaluate,
    Lookup,
    Outcome,
    SurrogateFactory,
    _ancestors,
    _default_evaluate,
)
from .extract import signals_from_result
from .policy import Action, Decision, FidelityPolicy, ThresholdPolicy, node_view
from .signals import UncertaintySignal

RegionScorer = Callable[[str, tuple[int, ...], Any], float]


def contiguous_regions(n_residues: int, region_size: int) -> list[tuple[int, ...]]:
    """Contiguous regions of region_size residues; a tail shorter than half a region
    joins the previous region."""
    if n_residues < 1:
        raise ValueError("n_residues must be at least 1")
    if region_size < 1:
        raise ValueError("region_size must be at least 1")
    regions = [tuple(range(i, min(i + region_size, n_residues)))
               for i in range(0, n_residues, region_size)]
    if len(regions) > 1 and len(regions[-1]) < (region_size + 1) // 2:
        tail = regions.pop()
        regions[-1] = regions[-1] + tail
    return regions


def mean_std_scorer(candidate: str, residues: tuple[int, ...], value: Any) -> float:
    """Default region score: mean surrogate std (angstroms) over the region."""
    std = getattr(value, "std", None)
    if not std:
        raise ValueError("the surrogate value has no per-residue std")
    return float(sum(float(std[i]) for i in residues) / len(residues))


def _label(residues: Sequence[int]) -> str:
    from ..features.md_region import region_label  # lazy: features import fidelity

    return region_label(residues)


def run_adaptive_residues(
    candidates: Sequence[Candidate],
    *,
    policy: FidelityPolicy | None = None,
    evaluate: Evaluate | None = None,
    lookup: Lookup | None = None,
    seed_count: int = 1,
    max_md_calls: int | None = None,
    max_md_residues: int | None = None,
    md_per_round: int = 1,
    max_rounds: int = 20,
    region_size: int = 8,
    residue_threshold: float | None = None,
    region_scorer: RegionScorer | None = None,
    surrogate_factory: SurrogateFactory | None = None,
    on_retrain: Callable[[int, int, list[str]], None] | None = None,
    on_event: Callable[[str], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> AdaptiveReport:
    """The per-residue loop described in the module docstring (see run_adaptive)."""
    if seed_count < 1 or md_per_round < 1 or max_rounds < 1 or region_size < 1:
        raise ValueError("seed_count, md_per_round, max_rounds and region_size must be "
                         "at least 1")
    for label, x in (("max_md_calls", max_md_calls), ("max_md_residues", max_md_residues)):
        if x is not None and x < 0:
            raise ValueError(f"{label} must be >= 0 or None")
    if residue_threshold is not None and residue_threshold < 0:
        raise ValueError("residue_threshold must be >= 0 or None")
    names = [c.name for c in candidates]
    if len(set(names)) != len(names):
        raise ValueError("candidate names must be unique")

    policy = policy or ThresholdPolicy()
    evaluate = evaluate or _default_evaluate
    lookup = lookup or Feature.peek
    factory = surrogate_factory or _adaptive._default_surrogate_factory
    scorer = region_scorer or mean_std_scorer
    if residue_threshold is not None:
        threshold, threshold_source = float(residue_threshold), "residue_threshold argument"
    elif getattr(policy, "residue_std_angstrom", None) is not None:
        threshold = float(policy.residue_std_angstrom)  # type: ignore[attr-defined]
        threshold_source = f"policy {getattr(policy, 'name', type(policy).__name__)}"
    else:
        threshold, threshold_source = None, "placeholder: surrogate per-residue flags"

    report = AdaptiveReport(
        policy=getattr(policy, "name", type(policy).__name__),
        settings={
            "allocation": "residue", "seed_count": seed_count, "max_md_calls": max_md_calls,
            "max_md_residues": max_md_residues, "md_per_round": md_per_round,
            "md_per_round_unit": "regions", "max_rounds": max_rounds,
            "region_size": region_size, "residue_threshold_angstrom": threshold,
            "residue_threshold_source": threshold_source,
            "region_scorer": getattr(scorer, "__name__", type(scorer).__name__),
            "ml_tier": False,
        },
        allocation="residue",
    )
    if any(c.ml is not None for c in candidates):
        report.ml_unavailable = ("the ML tier orders whole-structure MD and is not used in "
                                 "the per-residue mode")
    rep = {c.name: CandidateReport(c.name) for c in candidates}
    report.candidates = [rep[c.name] for c in candidates]
    order = {c.name: i for i, c in enumerate(candidates)}
    md_result: dict[str, Result] = {}  # full-structure MD results
    labeled: dict[str, set[int]] = {c.name: set() for c in candidates}
    regions: dict[str, list[tuple[int, ...]]] = {}
    region_rep: dict[tuple[str, int], dict[str, Any]] = {}
    pairs: list[tuple[Feature, Feature]] = []
    budget = {"calls": max_md_calls, "residues": max_md_residues}

    def log(round_: int, candidate: str | None, what: str, why: str) -> None:
        report.events.append({"round": round_, "candidate": candidate, "what": what, "why": why})
        if on_event is not None:
            on_event(f"[round {round_}] {candidate or 'run'}: {what} ({why})" if why else
                     f"[round {round_}] {candidate or 'run'}: {what}")

    def decide(feature: Feature, result: Result, upstream: Sequence[Feature]) -> Decision:
        up: list[UncertaintySignal] = []
        for a in upstream:
            r = lookup(a)
            if r is not None:
                up.extend(signals_from_result(r))
        return policy.decide(node_view(feature, result, up))

    def settle_region(c: Candidate, idx: int, status: str, round_: int, reason: str,
                      score: float | None = None) -> None:
        entry = region_rep[(c.name, idx)]
        entry.update(status=status, round=round_, reason=reason)
        if score is not None:
            entry["score"] = score

    def open_regions(c: Candidate) -> list[int]:
        return [i for i in range(len(regions.get(c.name, [])))
                if region_rep[(c.name, i)]["status"] is None]

    def settle_all(c: Candidate, status: str, round_: int, reason: str) -> None:
        for i in open_regions(c):
            settle_region(c, i, status, round_, reason)

    def can_spend(n_res: int) -> bool:
        return ((budget["calls"] is None or budget["calls"] > 0)
                and (budget["residues"] is None or budget["residues"] >= n_res))

    def spend(n_res: int) -> None:
        if budget["calls"] is not None:
            budget["calls"] -= 1
        if budget["residues"] is not None:
            budget["residues"] -= n_res

    def region_node(c: Candidate, residues: tuple[int, ...]) -> Feature:
        if c.region_md is not None:
            return c.region_md(residues)
        from ..features.md_region import region_md_feature  # lazy

        return region_md_feature(f"{c.name}/md[{_label(residues)}]", c.md, residues)

    def label_full(c: Candidate, result: Result, status: str, round_: int, why: str) -> None:
        md_result[c.name] = result
        pairs.append((c.gnm, c.md))
        labeled[c.name] |= set(range(rep[c.name].n_residues or 0))
        for i in open_regions(c):
            settle_region(c, i, status, round_, why)

    # -- cheap tier -------------------------------------------------------------------------
    live: list[Candidate] = []
    new_labels: list[str] = []
    for c in candidates:
        try:
            gnm_result = evaluate(c.gnm)
        except Exception as error:
            message = f"{type(error).__name__}: {error}"
            r = rep[c.name]
            r.outcome, r.round, r.reason, r.error = (Outcome.FAILED, 0,
                                                     "cheap tier (structure/GNM) failed", message)
            log(0, c.name, "cheap tier FAILED", message)
            continue
        n = int(gnm_result.value.n_residues)
        rep[c.name].n_residues = n
        regions[c.name] = contiguous_regions(n, region_size)
        for i, res in enumerate(regions[c.name]):
            region_rep[(c.name, i)] = {"candidate": c.name, "region": _label(res),
                                       "residues": list(res), "status": None, "round": None,
                                       "score": None, "reason": ""}
        d = decide(c.gnm, gnm_result, _ancestors(c.gnm))
        if d.action is Action.FLAG_UNRELIABLE:
            settle_all(c, "flagged", 0, d.reason)
            r = rep[c.name]
            r.outcome, r.round, r.reason = Outcome.FLAGGED, 0, d.reason
            r.action, r.driver, r.score = (d.action.value,
                                           None if d.driver is None else d.driver.value, d.score)
            log(0, c.name, "flagged, no MD and no surrogate", d.reason)
            continue
        existing = lookup(c.md)
        if existing is not None:
            label_full(c, existing, "reused", 0, "full MD already available (cache or memory)")
            report.md_residues_reused += n
            r = rep[c.name]
            r.outcome, r.round, r.reason = (Outcome.MD_REUSED, 0,
                                            "MD result already available (cache or memory)")
            log(0, c.name, "reuse existing MD", "no new expensive call")
            continue
        for i, res in enumerate(regions[c.name]):
            held = lookup(region_node(c, res))
            if held is not None:
                pairs.append((c.gnm, region_node(c, res)))
                labeled[c.name] |= set(res)
                report.md_residues_reused += len(res)
                settle_region(c, i, "reused", 0, "region MD already available")
        if open_regions(c):
            live.append(c)

    # -- seed: full-structure MD ------------------------------------------------------------
    def n_full() -> int:
        return len(md_result)

    while live and n_full() < seed_count:
        if should_cancel is not None and should_cancel():
            break
        c = live[0]
        n = rep[c.name].n_residues or 0
        if not can_spend(n):
            break
        spend(n)
        why = f"seed: surrogate needs MD data ({n_full()} of {seed_count})"
        log(0, c.name, "run MD", why)
        live.remove(c)
        try:
            result = evaluate(c.md)
        except Exception as error:
            message = f"{type(error).__name__}: {error}"
            settle_all(c, "failed", 0, "MD failed")
            r = rep[c.name]
            r.outcome, r.round, r.reason, r.error = Outcome.FAILED, 0, "MD failed", message
            log(0, c.name, "MD FAILED", message)
            continue
        fresh = n - len(labeled[c.name])
        report.add_md_cost(result)
        label_full(c, result, "md", 0, why)
        report.md_residues_computed += fresh
        r = rep[c.name]
        r.outcome, r.round, r.reason = Outcome.MD_COMPUTED, 0, why
        new_labels.append(c.name)

    # -- score / escalate / retrain ---------------------------------------------------------
    fitted = False
    for round_ in range(1, max_rounds + 1):
        if not live:
            break
        if should_cancel is not None and should_cancel():
            report.cancelled = True
            break
        if not pairs:
            break
        report.rounds = round_
        n_struct = sum(1 for c in candidates if labeled[c.name])
        if new_labels and fitted:
            report.retrains += 1
            log(round_, None, "retrain surrogate",
                f"{len(pairs)} MD label set(s) from {n_struct} structure(s); new: "
                f"{', '.join(new_labels)}")
            if on_retrain is not None:
                on_retrain(round_, n_struct, list(new_labels))
        elif not fitted:
            log(round_, None, "train surrogate",
                f"{len(pairs)} MD label set(s) from {n_struct} structure(s)")
        new_labels = []
        fitted = True
        training = list(pairs)
        wanting: list[tuple[tuple[Any, ...], Candidate, int, float]] = []
        for c in list(live):
            sf = factory(f"{c.name}/surrogate", training, c.gnm)
            try:
                result = evaluate(sf)
            except Exception as error:
                message = f"{type(error).__name__}: {error}"
                settle_all(c, "failed", round_, "surrogate failed")
                r = rep[c.name]
                r.outcome, r.round, r.reason, r.error = (Outcome.FAILED, round_,
                                                         "surrogate failed", message)
                log(round_, c.name, "surrogate FAILED", message)
                live.remove(c)
                continue
            report.surrogate_fits += 1
            d = decide(sf, result, [c.gnm, *_ancestors(c.gnm)])
            r = rep[c.name]
            r.action, r.driver, r.score = (d.action.value,
                                           None if d.driver is None else d.driver.value, d.score)
            meta = result.meta
            r.n_train_structures = n_struct
            r.residues_flagged = meta.get("n_flagged")
            r.residues_out_of_domain = meta.get("n_out_of_domain")
            value = result.value
            std = getattr(value, "std", None)
            predicted = getattr(value, "predicted", None)
            r.surrogate_mean_std = None if not std else float(sum(std) / len(std))
            r.surrogate_mean_rmsf = (
                None if not predicted else float(sum(predicted) / len(predicted)))
            if d.action is Action.FLAG_UNRELIABLE:
                settle_all(c, "flagged", round_, d.reason)
                live.remove(c)
                log(round_, c.name, "flagged unreliable", d.reason)
                continue
            flags = getattr(value, "needs_refinement", None)
            for i in open_regions(c):
                res = regions[c.name][i]
                score = float(scorer(c.name, res, value))
                if threshold is not None:
                    want = score > threshold
                    why = (f"region std {score:.3f} A > {threshold:.3f} A" if want else
                           f"region std {score:.3f} A <= {threshold:.3f} A")
                elif flags is not None:
                    n_flag = sum(1 for j in res if flags[j])
                    want = n_flag > 0
                    why = (f"{n_flag} residue(s) flagged by the surrogate" if want else
                           "no residue flagged by the surrogate")
                else:
                    want, why = True, "no per-residue flags or threshold: MD wanted"
                region_rep[(c.name, i)]["score"] = score
                if want:
                    key = (-round(score, 9), len(labeled[c.name]), order[c.name], i)
                    wanting.append((key, c, i, score))
                    region_rep[(c.name, i)]["reason"] = why
                else:
                    settle_region(c, i, "surrogate", round_, why, score)
            if not open_regions(c):
                live.remove(c)
            else:
                log(round_, c.name, "regions want MD",
                    f"{sum(1 for w in wanting if w[1] is c)} of {len(regions[c.name])}")
        if not wanting:
            break
        wanting.sort(key=lambda w: w[0])
        ran = 0
        for _, c, i, score in wanting:
            if ran >= md_per_round:
                break
            if should_cancel is not None and should_cancel():
                report.cancelled = True
                break
            res = regions[c.name][i]
            if not can_spend(len(res)):
                continue  # a smaller region may still fit the residue budget
            spend(len(res))
            ran += 1
            node = region_node(c, res)
            why = region_rep[(c.name, i)]["reason"]
            log(round_, c.name, f"run region MD {_label(res)}", why)
            try:
                result = evaluate(node)
            except Exception as error:
                message = f"{type(error).__name__}: {error}"
                settle_region(c, i, "failed", round_, f"region MD failed: {message}", score)
                log(round_, c.name, f"region MD {_label(res)} FAILED", message)
                continue
            report.region_md_calls += 1
            masked = result.meta.get("executor") == "masked-full-md"
            if not masked:
                report.add_md_cost(result)
            elif c.name not in report.masked_full_md:
                report.add_md_cost(result)  # the full run behind the first masked region
            if masked and c.name not in report.masked_full_md:
                report.masked_full_md.append(c.name)
            pairs.append((c.gnm, node))
            labeled[c.name] |= set(res)
            report.md_residues_computed += len(res)
            settle_region(c, i, "md", round_, why, score)
            if c.name not in new_labels:
                new_labels.append(c.name)
            if not open_regions(c):
                live.remove(c)
        if report.cancelled:
            break
        if ran == 0:
            report.budget_exhausted = True
            break

    # -- leftovers are deferred -------------------------------------------------------------
    for c in live:
        if report.cancelled:
            why = "run cancelled before MD could run"
        elif not pairs:
            why = "no MD data to train a surrogate (budget or cancel)"
        elif not can_spend(1):
            report.budget_exhausted = True
            why = "region wants MD but the MD budget is used up; surrogate value is provisional"
        elif report.budget_exhausted:
            why = "region wants MD but no wanted region fits the remaining residue budget"
        else:
            why = "region wants MD but the round limit was reached; surrogate value is provisional"
        settle_all(c, "deferred", report.rounds, why)
        log(report.rounds, c.name, "deferred", why)

    # -- final per-candidate outcome --------------------------------------------------------
    for c in candidates:
        r = rep[c.name]
        r.residues_md = len(labeled[c.name])
        if r.outcome is not None:  # failed / flagged / seeded / reused already set
            continue
        status = [region_rep[(c.name, i)]["status"] for i in range(len(regions[c.name]))]
        n = r.n_residues or 0
        if labeled[c.name] and len(labeled[c.name]) >= n:
            r.outcome, r.reason = Outcome.MD_COMPUTED, "every region got MD"
        elif labeled[c.name]:
            r.outcome = Outcome.PARTIAL_MD
            r.reason = (f"{len(labeled[c.name])} of {n} residues got MD; the rest keep the "
                        "surrogate prediction")
        elif "flagged" in status:
            r.outcome, r.reason = Outcome.FLAGGED, "flagged unreliable"
        elif "failed" in status:
            r.outcome, r.reason = Outcome.FAILED, "region MD failed"
        elif "deferred" in status:
            r.outcome, r.reason = Outcome.DEFERRED, "regions wanted MD but none ran"
        else:
            r.outcome, r.reason = Outcome.SURROGATE, "every region kept the surrogate"
        r.round = report.rounds

    report.regions = [region_rep[(c.name, i)] for c in candidates
                      for i in range(len(regions.get(c.name, [])))]
    report.labels = {c.name: sorted(labeled[c.name]) for c in candidates if labeled[c.name]}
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

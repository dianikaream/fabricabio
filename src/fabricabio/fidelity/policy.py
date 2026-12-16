"""Controller policy: per node, keep the result, use the surrogate, run MD, or flag it.

The controller only READS results that are already in memory; it never computes
anything (the design layer's rule: computation happens only on Run). It returns
a Decision per computed node, which a later Run step (or the active-learning
loop) can act on.

A policy is anything with a name and decide(NodeView) -> Decision
(FidelityPolicy). The only implementation so far, ThresholdPolicy, uses
PLACEHOLDER thresholds on the normalized signal values. They are not fitted to
anything: the "calibration checks" item of Milestone 2 has to set them from
observed errors before the decisions mean much.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from ..engine import Feature, Result
from .extract import signals_from_result
from .signals import SignalKind, UncertaintySignal


class Action(StrEnum):
    KEEP = "keep"  # good enough at the fidelity it was computed at
    USE_SURROGATE = "use_surrogate"  # trust the cheap prediction, skip MD
    RUN_MD = "run_md"  # spend MD here (first run, longer run, or more replicas)
    FLAG_UNRELIABLE = "flag_unreliable"  # more of the same compute will not fix it


@dataclass(frozen=True)
class NodeView:
    """What a policy sees of one computed node."""

    name: str
    kind: str
    fidelity: str
    uncertainty: float
    signals: tuple[UncertaintySignal, ...]
    # Signals of every computed upstream node (e.g. the structure an MD run started from).
    upstream_signals: tuple[UncertaintySignal, ...] = ()


@dataclass(frozen=True)
class Decision:
    node: str
    action: Action
    reason: str
    policy: str
    driver: SignalKind | None = None  # the signal that decided it, if any
    score: float | None = None  # that signal's normalized value


class FidelityPolicy(Protocol):
    name: str

    def decide(self, node: NodeView) -> Decision: ...


# Node kinds that ARE a surrogate prediction (accepting them means "use the surrogate").
SURROGATE_KINDS = frozenset({"multifidelity", "surrogate"})


class ThresholdPolicy:
    """Placeholder rule set on normalized signal values (0 = sure, 1 = no information).

    1. Any structure-confidence signal (own or upstream) above structure_unreliable
       (default 0.5, i.e. mean pLDDT below 50): FLAG_UNRELIABLE, because MD on a
       wrong structure does not make it right.
    2. No signals: KEEP (nothing to act on, e.g. a sequence node).
    3. score = the largest own signal value.
       score <= accept: USE_SURROGATE for a surrogate node, else KEEP, unless an
       upstream MD run is not converged (convergence signal > accept): then RUN_MD,
       since the node's small error bar only reflects the sampling it was given.
       accept < score <= refine: RUN_MD.
       score > refine: RUN_MD if the driving doubt is one more sampling reduces
       (MD convergence, surrogate spread, a sampling-only error bar), otherwise
       FLAG_UNRELIABLE.

    The default thresholds are uncalibrated placeholders. fidelity/thresholds.py builds
    a policy from calibration output instead (default_policy(), CalibratedThresholds),
    keeping these placeholders for every field the calibration could not set.
    """

    name = "threshold-placeholder"

    def __init__(
        self, accept: float = 0.2, refine: float = 0.6, structure_unreliable: float = 0.5,
        residue_std_angstrom: float | None = None,
    ) -> None:
        for label, x in (
            ("accept", accept),
            ("refine", refine),
            ("structure_unreliable", structure_unreliable),
        ):
            if not 0.0 <= x <= 1.0:
                raise ValueError(f"{label} must be in [0, 1], got {x!r}")
        if accept > refine:
            raise ValueError("accept must not exceed refine")
        if residue_std_angstrom is not None and residue_std_angstrom < 0:
            raise ValueError("residue_std_angstrom must be >= 0 or None")
        self.accept = accept
        self.refine = refine
        self.structure_unreliable = structure_unreliable
        # Per-residue adaptive mode only (fidelity/peresidue.py): a residue region wants MD
        # when the surrogate's mean per-residue std over it (angstroms) exceeds this.
        # None = placeholder: the surrogate's own per-residue flags decide.
        self.residue_std_angstrom = residue_std_angstrom
        self.thresholds = None  # CalibratedThresholds this policy was built from, if any

    def _decision(self, node: NodeView, action: Action, reason: str,
                  signal: UncertaintySignal | None = None) -> Decision:
        return Decision(
            node=node.name,
            action=action,
            reason=reason,
            policy=self.name,
            driver=None if signal is None else signal.kind,
            score=None if signal is None else signal.value,
        )

    def decide(self, node: NodeView) -> Decision:
        structural = [
            s for s in (*node.signals, *node.upstream_signals)
            if s.kind is SignalKind.STRUCTURE_CONFIDENCE and s.value > self.structure_unreliable
        ]
        if structural:
            worst = max(structural, key=lambda s: s.value)
            return self._decision(
                node, Action.FLAG_UNRELIABLE,
                f"structure confidence too low (mean pLDDT {worst.raw:.1f} from {worst.source}); "
                "refining downstream compute will not fix the structure",
                worst,
            )
        if not node.signals:
            return self._decision(node, Action.KEEP, "no uncertainty signals to act on")

        driver = max(node.signals, key=lambda s: s.value)
        if driver.value <= self.accept:
            unconverged = [
                s for s in node.upstream_signals
                if s.kind is SignalKind.MD_CONVERGENCE and s.value > self.accept
            ]
            if unconverged:
                worst = max(unconverged, key=lambda s: s.value)
                return self._decision(
                    node, Action.RUN_MD,
                    f"own {driver.kind.value} {driver.value:.2f} looks fine, but upstream MD "
                    f"({worst.source}) is not converged ({worst.value:.2f} > {self.accept})",
                    worst,
                )
            if node.kind in SURROGATE_KINDS:
                return self._decision(
                    node, Action.USE_SURROGATE,
                    f"surrogate {driver.kind.value} {driver.value:.2f} <= {self.accept}", driver,
                )
            return self._decision(
                node, Action.KEEP, f"{driver.kind.value} {driver.value:.2f} <= {self.accept}",
                driver,
            )
        if driver.value <= self.refine or _sampling_fixable(driver):
            return self._decision(
                node, Action.RUN_MD,
                f"{driver.kind.value} {driver.value:.2f} > {self.accept}; more MD sampling "
                "should reduce it",
                driver,
            )
        return self._decision(
            node, Action.FLAG_UNRELIABLE,
            f"{driver.kind.value} {driver.value:.2f} > {self.refine} and more sampling of the "
            "same model is not expected to reduce it",
            driver,
        )


def _sampling_fixable(signal: UncertaintySignal) -> bool:
    if signal.kind in (SignalKind.MD_CONVERGENCE, SignalKind.PREDICTIVE_SPREAD):
        return True
    # A calibrated error bar includes a model error that more sampling does not shrink.
    return signal.kind is SignalKind.ERROR_BAR and not signal.calibrated


def node_view(feature: Feature, result: Result,
              upstream_signals: Iterable[UncertaintySignal] = ()) -> NodeView:
    return NodeView(
        name=feature.name,
        kind=feature.kind,
        fidelity=result.fidelity,
        uncertainty=result.uncertainty,
        signals=tuple(signals_from_result(result)),
        upstream_signals=tuple(upstream_signals),
    )


def assess(
    features: Iterable[Feature],
    policy: FidelityPolicy | None = None,
    lookup: Callable[[Feature], Result | None] | None = None,
) -> list[Decision]:
    """One Decision per feature that already holds a result in memory.

    Never evaluates anything: features without a result are skipped.
    Upstream signals are collected from every computed ancestor.
    lookup: where results come from (default Feature.peek, the in-memory result);
    a design session passes its own memory/disk-cache lookup.
    """
    policy = policy or ThresholdPolicy()
    lookup = lookup or Feature.peek
    own: dict[int, tuple[UncertaintySignal, ...]] = {}

    def signals_of(feature: Feature) -> tuple[UncertaintySignal, ...]:
        if id(feature) not in own:
            result = lookup(feature)
            own[id(feature)] = () if result is None else tuple(signals_from_result(result))
        return own[id(feature)]

    def ancestors(feature: Feature) -> list[Feature]:
        seen: dict[int, Feature] = {}
        stack = list(feature.inputs)
        while stack:
            f = stack.pop()
            if id(f) not in seen:
                seen[id(f)] = f
                stack.extend(f.inputs)
        return list(seen.values())

    decisions = []
    for feature in features:
        result = lookup(feature)
        if result is None:
            continue
        upstream = [s for a in ancestors(feature) for s in signals_of(a)]
        view = NodeView(
            name=feature.name,
            kind=feature.kind,
            fidelity=result.fidelity,
            uncertainty=result.uncertainty,
            signals=signals_of(feature),
            upstream_signals=tuple(upstream),
        )
        decisions.append(policy.decide(view))
    return decisions

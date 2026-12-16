"""Adaptive fidelity controller (Milestone 2), first slice.

signals: typed uncertainty signals (structure confidence, ensemble disagreement,
    MD convergence, surrogate predictive spread, error bars), built only from
    data a node already produces.
extract: read the signals off any node Result (from Result.meta when the node
    attached them, otherwise derived from the value, for older cached results).
policy: the controller interface that decides per node whether to keep the
    result, use the surrogate, run MD, or flag the node as unreliable. Only a
    placeholder threshold policy exists so far; nothing is calibrated.
adaptive: run_adaptive() acts on those decisions for a set of candidate
    structures: cheap tiers first, MD only where the policy says RUN_MD, new MD
    results retrain the surrogate, and a report of counts says what ran and why.
calibration: do reported uncertainties match observed errors? Coverage, z-scores,
    reliability bins and data-driven thresholds from (predicted, std, observed);
    validation/m2_calibration.py applies it to the surrogate on real GB1 MD.

The optional intermediate fidelity (an ML potential, MACE-OFF by default) lives in
features/ml_potential.py and backends/mlpotential_mace.py; run_adaptive uses it, when
a Candidate carries an ml node, to order the MD queue among equally uncertain candidates.

The surrogate the policy can choose lives in features/surrogate.py (a
gradient-boosted ensemble on cheap GNM features predicting MD RMSF, node kind
"surrogate") next to the older two-fidelity GP (features/multifidelity.py).
"""

from .adaptive import (
    AdaptiveReport,
    Candidate,
    CandidateReport,
    Outcome,
    run_adaptive,
)
from .calibration import (
    CalibrationMetrics,
    ThresholdSuggestion,
    calibration_metrics,
    suggest_accept_threshold,
    suggest_std_threshold,
)
from .extract import signals_from_result
from .policy import (
    Action,
    Decision,
    FidelityPolicy,
    NodeView,
    ThresholdPolicy,
    assess,
    node_view,
)
from .signals import (
    SIGNALS_META_KEY,
    SignalKind,
    UncertaintySignal,
    ensemble_disagreement_signal,
    error_bar_signal,
    md_convergence_signal,
    plddt_signal,
    predictive_spread_signal,
    signals_to_meta,
)

__all__ = [
    "SIGNALS_META_KEY",
    "Action",
    "AdaptiveReport",
    "CalibrationMetrics",
    "Candidate",
    "CandidateReport",
    "Decision",
    "FidelityPolicy",
    "NodeView",
    "Outcome",
    "SignalKind",
    "ThresholdPolicy",
    "ThresholdSuggestion",
    "UncertaintySignal",
    "assess",
    "calibration_metrics",
    "ensemble_disagreement_signal",
    "error_bar_signal",
    "md_convergence_signal",
    "node_view",
    "plddt_signal",
    "predictive_spread_signal",
    "run_adaptive",
    "signals_from_result",
    "signals_to_meta",
    "suggest_accept_threshold",
    "suggest_std_threshold",
]

"""Adaptive fidelity controller (Milestone 2), first slice.

signals: typed uncertainty signals (structure confidence, ensemble disagreement,
    MD convergence, surrogate predictive spread, error bars), built only from
    data a node already produces.
extract: read the signals off any node Result (from Result.meta when the node
    attached them, otherwise derived from the value, for older cached results).
policy: the controller interface that decides per node whether to keep the
    result, use the surrogate, run MD, or flag the node as unreliable. Only a
    threshold policy exists; thresholds.py builds it from calibration output where
    a calibrated level exists and keeps the placeholders elsewhere.
peresidue: allocation="residue" of run_adaptive(): MD per residue region instead of per
    structure (region MD results train the surrogate as partial labels).
thresholds: calibrated thresholds from calibration output (saved as JSON, default
    validation/calibrated_thresholds.json) with the placeholders as fallback.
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
from .peresidue import contiguous_regions, mean_std_scorer, run_adaptive_residues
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
from .thresholds import (
    CalibratedThresholds,
    ThresholdField,
    default_policy,
    default_thresholds,
    load_thresholds,
    placeholder_thresholds,
    save_thresholds,
    thresholds_from_calibration,
)

__all__ = [
    "SIGNALS_META_KEY",
    "Action",
    "AdaptiveReport",
    "CalibratedThresholds",
    "CalibrationMetrics",
    "Candidate",
    "CandidateReport",
    "Decision",
    "FidelityPolicy",
    "NodeView",
    "Outcome",
    "SignalKind",
    "ThresholdField",
    "ThresholdPolicy",
    "ThresholdSuggestion",
    "UncertaintySignal",
    "assess",
    "calibration_metrics",
    "contiguous_regions",
    "default_policy",
    "default_thresholds",
    "ensemble_disagreement_signal",
    "error_bar_signal",
    "load_thresholds",
    "md_convergence_signal",
    "mean_std_scorer",
    "node_view",
    "placeholder_thresholds",
    "plddt_signal",
    "predictive_spread_signal",
    "run_adaptive",
    "run_adaptive_residues",
    "save_thresholds",
    "signals_from_result",
    "signals_to_meta",
    "suggest_accept_threshold",
    "suggest_std_threshold",
    "thresholds_from_calibration",
]

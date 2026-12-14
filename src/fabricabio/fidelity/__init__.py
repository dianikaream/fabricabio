"""Adaptive fidelity controller (Milestone 2), first slice.

signals: typed uncertainty signals (structure confidence, ensemble disagreement,
    MD convergence, surrogate predictive spread, error bars), built only from
    data a node already produces.
extract: read the signals off any node Result (from Result.meta when the node
    attached them, otherwise derived from the value, for older cached results).
policy: the controller interface that decides per node whether to keep the
    result, use the surrogate, run MD, or flag the node as unreliable. Only a
    placeholder threshold policy exists so far; nothing is calibrated.

The surrogate the policy can choose lives in features/surrogate.py (a
gradient-boosted ensemble on cheap GNM features predicting MD RMSF, node kind
"surrogate") next to the older two-fidelity GP (features/multifidelity.py).
"""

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
    "Decision",
    "FidelityPolicy",
    "NodeView",
    "SignalKind",
    "ThresholdPolicy",
    "UncertaintySignal",
    "assess",
    "ensemble_disagreement_signal",
    "error_bar_signal",
    "md_convergence_signal",
    "node_view",
    "plddt_signal",
    "predictive_spread_signal",
    "signals_from_result",
    "signals_to_meta",
]

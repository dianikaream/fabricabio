"""Read uncertainty signals off a node Result.

Nodes computed by this version attach their signals to
Result.meta[SIGNALS_META_KEY]. Results computed earlier (and loaded from the
disk cache) do not have them, so for known node values the signals are derived
from data the result already holds. Nothing is invented: if a quantity is not
in the result, its signal is simply absent.
"""

from __future__ import annotations

from ..engine import Result
from .signals import (
    SIGNALS_META_KEY,
    UncertaintySignal,
    error_bar_signal,
    md_convergence_signal,
    plddt_signal,
    predictive_spread_signal,
)


def signals_from_result(result: Result) -> list[UncertaintySignal]:
    stored = result.meta.get(SIGNALS_META_KEY)
    if stored is not None:
        return [UncertaintySignal.from_dict(d) for d in stored]
    return _derive(result)


def _derive(result: Result) -> list[UncertaintySignal]:
    # Imported here: feature modules import .signals, so a module-level import
    # of the features would be circular.
    from ..features.md import MDData
    from ..features.multifidelity import MultiFidelityData
    from ..features.sequence import parse_mutation
    from ..features.stability import SIGMA_SCALE_KCAL, StabilityData
    from ..features.structure import StructureData
    from ..features.surrogate import SurrogateData

    value, meta = result.value, result.meta
    if isinstance(value, StructureData):
        capped: list[int] = []
        if "template_backend" in meta:  # a mutant rebuilt on a template: pLDDT capped there
            capped = [parse_mutation(m)[1] - 1 for m in meta.get("mutations", [])]
        return [plddt_signal(value.plddt, value.backend, capped)]
    if isinstance(value, MDData):
        convergence = meta.get("convergence")
        if not convergence:
            return []
        return [md_convergence_signal(convergence, value.production_ps, value.backend)]
    if isinstance(value, (MultiFidelityData, SurrogateData)):
        spread = meta.get("reference_spread")
        if spread is None:  # older results did not store it; cannot normalize honestly
            return []
        source = "multifidelity" if isinstance(value, MultiFidelityData) else "surrogate"
        return [predictive_spread_signal(value.std, spread, value.threshold, source)]
    if isinstance(value, StabilityData):
        return [
            error_bar_signal(
                value.sigma_kcal,
                SIGMA_SCALE_KCAL,
                "kcal/mol",
                value.estimator,
                calibrated=value.calibrated,
                details={
                    "sampling_sigma_kcal": value.sampling_sigma_kcal,
                    "model_sigma_kcal": value.model_sigma_kcal,
                },
            )
        ]
    return []

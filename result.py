"""The value type every node in the feature graph returns."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Result:
    """A computed value together with how much to trust it.

    uncertainty: 0.0 means exact, 1.0 means no information. The adaptive
        controller (Milestone 2) will use this to decide where to spend compute.
    fidelity: which level produced the value, e.g. "surrogate", "cg", "md".
    meta: free-form extras (timings, backend name, convergence stats, ...).
    """

    value: Any
    uncertainty: float
    fidelity: str
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Written as a negated chain so NaN is rejected too.
        if not 0.0 <= self.uncertainty <= 1.0:
            raise ValueError(f"uncertainty must be in [0, 1], got {self.uncertainty!r}")
        if not self.fidelity:
            raise ValueError("fidelity must be a non-empty string")

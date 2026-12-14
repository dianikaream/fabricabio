"""Multi-fidelity prediction: a cheap layer plus a learned correction.

Autoregressive two-fidelity model (Kennedy and O'Hagan):

    f_high(x) = rho * f_low(x) + delta(x)

rho is a scale between the fidelities and delta(x) is a discrepancy, modeled
with a Gaussian process so it comes with an uncertainty. Fit on data where BOTH
fidelities exist (for example the GNM and the MD of a reference structure), then
predict the expensive quantity from the cheap one elsewhere. Wherever the
predictive uncertainty is large, the node flags "run the expensive layer here".

For per-residue flexibility the inputs of delta are the residue's position along
the chain and its low-fidelity value, so a residue whose cheap value is unlike
anything seen in training gets a wide uncertainty.

Honest limits: this is unvalidated machinery. The uncertainty reflects only the
discrepancy model, not errors that both fidelities share, and the flagging
threshold is a placeholder. Test it against held-out MD before trusting it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..engine import Feature, Result
from ..fidelity.signals import SIGNALS_META_KEY, predictive_spread_signal, signals_to_meta
from .gnm import GNMData
from .md import MDData


def _rbf(a: np.ndarray, b: np.ndarray, length_scale: float) -> np.ndarray:
    squared = np.sum((a[:, None, :] - b[None, :, :]) ** 2, axis=-1)
    return np.exp(-0.5 * squared / length_scale**2)


class TwoFidelityModel:
    """Fit rho and a Gaussian-process discrepancy, then predict with uncertainty."""

    def __init__(self, length_scale: float = 1.0, noise: float = 1e-3) -> None:
        if length_scale <= 0 or noise <= 0:
            raise ValueError("length_scale and noise must be positive")
        self.length_scale = length_scale
        self.noise = noise  # as a fraction of the discrepancy variance

    def fit(self, x: np.ndarray, f_low: np.ndarray, f_high: np.ndarray) -> TwoFidelityModel:
        x = np.asarray(x, dtype=float).reshape(len(f_low), -1)
        f_low, f_high = np.asarray(f_low, dtype=float), np.asarray(f_high, dtype=float)
        if not (len(x) == len(f_low) == len(f_high)) or len(f_low) < 5:
            raise ValueError("need at least 5 matching training points")

        # rho: least-squares slope of high on low (zero if the cheap layer is constant).
        low_centered = f_low - f_low.mean()
        denominator = float(low_centered @ low_centered)
        self.rho = float(low_centered @ (f_high - f_high.mean()) / denominator) if denominator > 1e-12 else 0.0

        residual = f_high - self.rho * f_low
        self.residual_mean = float(residual.mean())
        centered = residual - self.residual_mean
        self.scale = max(float(centered @ centered) / len(centered), 1e-12)
        self.spread = float(np.std(f_high))

        z = np.column_stack([x, f_low])
        self._z_mean = z.mean(axis=0)
        self._z_std = np.where(z.std(axis=0) > 1e-12, z.std(axis=0), 1.0)
        self._z = (z - self._z_mean) / self._z_std
        gram = _rbf(self._z, self._z, self.length_scale) + self.noise * np.eye(len(z))
        self._chol = np.linalg.cholesky(gram)
        self._alpha = np.linalg.solve(self._chol.T, np.linalg.solve(self._chol, centered))
        return self

    def predict(self, x: np.ndarray, f_low: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Predicted high-fidelity values and their standard deviations."""
        f_low = np.asarray(f_low, dtype=float)
        x = np.asarray(x, dtype=float).reshape(len(f_low), -1)
        z = (np.column_stack([x, f_low]) - self._z_mean) / self._z_std
        cross = _rbf(z, self._z, self.length_scale)
        mean = self.rho * f_low + self.residual_mean + cross @ self._alpha
        reduction = np.sum(np.linalg.solve(self._chol, cross.T) ** 2, axis=0)
        variance = self.scale * np.maximum(1.0 + self.noise - reduction, 0.0)
        return mean, np.sqrt(variance)


@dataclass(frozen=True)
class MultiFidelityData:
    """The value carried by a "multifidelity" node."""

    n_residues: int
    predicted: tuple[float, ...]  # predicted high-fidelity per-residue values
    std: tuple[float, ...]  # one-standard-deviation uncertainty of each
    needs_refinement: tuple[bool, ...]  # True: run the expensive layer here
    rho: float
    threshold: float
    n_flagged: int


def _low_profile(value: Any) -> np.ndarray:
    if not isinstance(value, GNMData):
        raise TypeError("low-fidelity inputs must be gnm nodes")
    return np.array(value.relative_rmsf())


def _high_profile(value: Any) -> np.ndarray:
    if not isinstance(value, MDData):
        raise TypeError("the high-fidelity training input must be an md node")
    return np.array(value.rmsf_angstrom)


def multifidelity_feature(
    name: str,
    low_train: Feature,
    high_train: Feature,
    low_target: Feature,
    threshold_fraction: float = 0.5,
    length_scale: float = 1.0,
    noise: float = 1e-3,
) -> Feature:
    """Predict the MD flexibility profile of `low_target` from its cheap GNM profile.

    low_train and high_train are the GNM and MD nodes of the same reference
    structure (they teach the model how the layers relate). low_target is the
    GNM node of the structure to predict, for example a mutant. All three must
    have the same number of residues.

    A residue is flagged for refinement when its predictive standard deviation
    exceeds threshold_fraction times the spread of the training MD profile.
    That threshold is a placeholder: set it from validation data.
    """
    if threshold_fraction <= 0:
        raise ValueError("threshold_fraction must be positive")

    def compute(params: dict[str, Any], upstream: list[Result]) -> Result:
        low_train_result, high_train_result, low_target_result = upstream
        f_low = _low_profile(low_train_result.value)
        f_high = _high_profile(high_train_result.value)
        g_low = _low_profile(low_target_result.value)
        if not (len(f_low) == len(f_high) == len(g_low)):
            raise ValueError("all three inputs must have the same number of residues")

        n = len(f_low)
        position = np.linspace(0.0, 1.0, n)
        model = TwoFidelityModel(params["length_scale"], params["noise"]).fit(position, f_low, f_high)
        mean, std = model.predict(position, g_low)

        threshold = params["threshold_fraction"] * model.spread
        flags = std > threshold
        data = MultiFidelityData(
            n_residues=n,
            predicted=tuple(float(v) for v in mean),
            std=tuple(float(v) for v in std),
            needs_refinement=tuple(bool(v) for v in flags),
            rho=model.rho,
            threshold=float(threshold),
            n_flagged=int(flags.sum()),
        )
        relative_spread = float(np.mean(std) / model.spread) if model.spread > 0 else 1.0
        uncertainty = max(
            low_train_result.uncertainty,
            high_train_result.uncertainty,
            low_target_result.uncertainty,
            min(1.0, relative_spread),
        )
        return Result(
            value=data,
            uncertainty=uncertainty,
            fidelity="multifidelity",
            meta={
                "rho": data.rho,
                "n_flagged": data.n_flagged,
                "threshold": data.threshold,
                "reference_spread": model.spread,
                SIGNALS_META_KEY: signals_to_meta(
                    [predictive_spread_signal(data.std, model.spread, data.threshold, name)]
                ),
            },
        )

    return Feature(
        name,
        "multifidelity",
        compute,
        params={
            "threshold_fraction": float(threshold_fraction),
            "length_scale": float(length_scale),
            "noise": float(noise),
        },
        inputs=[low_train, high_train, low_target],
    )

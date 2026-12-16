"""Calibrated thresholds for the fidelity policy, with the placeholders as fallback.

ThresholdPolicy started with placeholder thresholds (accept 0.2, refine 0.6, structure
flag at mean pLDDT < 50, and, for the per-residue mode, the surrogate's own per-residue
flags). The calibration work (fidelity/calibration.py, validation/m2_calibration.py)
derives data-driven levels from observed errors:

    per_structure_accept   suggest_accept_threshold on the per-structure policy scores
                           (predictive_spread) against held-out per-structure RMSE
    per_residue_std        suggest_std_threshold on the surrogate's per-residue std (A)
                           against the per-residue |error|

This module turns that calibration output into a CalibratedThresholds record, saves
and loads it as JSON (default file: validation/calibrated_thresholds.json in the repo),
and builds a ThresholdPolicy from it. Every field records whether it is calibrated or
the placeholder, and why. A field falls back to its placeholder when the calibration
found no qualifying level (threshold None), when the calibration does not produce
that field at all (refine and the structure flag: nothing has measured them yet), or
when the calibrated level would break the policy's ordering (accept <= refine).

Lookup order of default_policy(): an explicit path, then the FABRICABIO_THRESHOLDS
environment variable (empty string: do not load any file), then the repo default
file. No file: ThresholdPolicy() with its placeholders, exactly as before.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .policy import ThresholdPolicy

SCHEMA = "fabricabio.calibrated_thresholds/1"
ENV_VAR = "FABRICABIO_THRESHOLDS"
# src/fabricabio/fidelity/thresholds.py -> repo root
REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PATH = REPO_ROOT / "validation" / "calibrated_thresholds.json"

PLACEHOLDER_ACCEPT = 0.2
PLACEHOLDER_REFINE = 0.6
PLACEHOLDER_STRUCTURE_UNRELIABLE = 0.5


@dataclass(frozen=True)
class ThresholdField:
    """One threshold: its value, whether calibration set it, and the evidence."""

    value: float | None  # None only for residue_std_angstrom when uncalibrated
    calibrated: bool
    source: str  # where the value came from, in words
    evidence: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CalibratedThresholds:
    """Thresholds for ThresholdPolicy (normalized 0-1) and the per-residue mode (A)."""

    accept: ThresholdField
    refine: ThresholdField
    structure_unreliable: ThresholdField
    # Per-residue mode: a region wants MD when the surrogate's mean per-residue std (A)
    # over it exceeds this. None: use the surrogate's own per-residue flags (placeholder).
    residue_std_angstrom: ThresholdField
    provenance: dict[str, Any] = field(default_factory=dict)

    @property
    def any_calibrated(self) -> bool:
        return any(f.calibrated for f in (self.accept, self.refine, self.structure_unreliable,
                                         self.residue_std_angstrom))

    def policy(self) -> ThresholdPolicy:
        """A ThresholdPolicy with these values; named after whether any is calibrated."""
        p = ThresholdPolicy(
            accept=float(self.accept.value),
            refine=float(self.refine.value),
            structure_unreliable=float(self.structure_unreliable.value),
        )
        p.residue_std_angstrom = self.residue_std_angstrom.value
        p.thresholds = self
        if self.any_calibrated:
            parts = [n for n, f in self.fields().items() if f.calibrated]
            p.name = "threshold-calibrated(" + ",".join(parts) + ")"
        return p

    def fields(self) -> dict[str, ThresholdField]:
        return {"accept": self.accept, "refine": self.refine,
                "structure_unreliable": self.structure_unreliable,
                "residue_std_angstrom": self.residue_std_angstrom}

    def to_dict(self) -> dict[str, Any]:
        return {"schema": SCHEMA,
                **{k: asdict(v) for k, v in self.fields().items()},
                "provenance": self.provenance}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CalibratedThresholds:
        if d.get("schema") != SCHEMA:
            raise ValueError(f"not a calibrated-thresholds file (schema {d.get('schema')!r})")
        fields = {k: ThresholdField(**d[k]) for k in
                  ("accept", "refine", "structure_unreliable", "residue_std_angstrom")}
        out = cls(**fields, provenance=dict(d.get("provenance", {})))
        out.policy()  # validates the values (ranges, accept <= refine)
        return out


def placeholder_thresholds() -> CalibratedThresholds:
    """The documented fallback: every field is the uncalibrated placeholder."""
    why = "placeholder (uncalibrated default of ThresholdPolicy)"
    return CalibratedThresholds(
        accept=ThresholdField(PLACEHOLDER_ACCEPT, False, why),
        refine=ThresholdField(PLACEHOLDER_REFINE, False, why),
        structure_unreliable=ThresholdField(PLACEHOLDER_STRUCTURE_UNRELIABLE, False, why),
        residue_std_angstrom=ThresholdField(
            None, False, "placeholder: the surrogate's own per-residue flags "
            "(std > threshold_fraction x training spread)"),
        provenance={"source": "placeholders"},
    )


def thresholds_from_calibration(
    calibration: dict[str, Any], source: str = "calibration output"
) -> CalibratedThresholds:
    """CalibratedThresholds from calibration output.

    calibration: the "thresholds" section of validation/m2_calibration.json, or the
    whole file (its "thresholds" key is used), i.e. a dict with per_structure_accept and
    per_residue_std (ThresholdSuggestion.to_dict() each) and tolerance_angstrom.
    """
    t = calibration.get("thresholds", calibration)
    if "per_structure_accept" not in t and "per_residue_std" not in t:
        raise ValueError("calibration output has neither per_structure_accept nor "
                         "per_residue_std")
    base = placeholder_thresholds()
    tol = t.get("tolerance_angstrom")

    accept = base.accept
    psa = t.get("per_structure_accept")
    if psa is not None:
        ev = {k: psa.get(k) for k in ("threshold", "tolerance", "covered", "n",
                                      "observed_error_below", "rule")}
        if psa.get("threshold") is None:
            accept = ThresholdField(
                PLACEHOLDER_ACCEPT, False,
                "placeholder: calibration found no per-structure score level whose nodes "
                "all stayed within tolerance", ev)
        elif float(psa["threshold"]) > base.refine.value:
            accept = ThresholdField(
                PLACEHOLDER_ACCEPT, False,
                f"placeholder: calibrated accept {float(psa['threshold']):.3f} exceeds refine "
                f"{base.refine.value} (uncalibrated), so it was not applied", ev)
        else:
            accept = ThresholdField(float(psa["threshold"]), True,
                                    f"suggest_accept_threshold ({source})", ev)

    residue = base.residue_std_angstrom
    prs = t.get("per_residue_std")
    if prs is not None:
        ev = {k: prs.get(k) for k in ("threshold", "tolerance", "covered", "n",
                                      "observed_error_below", "rule")}
        if prs.get("threshold") is None:
            residue = ThresholdField(
                None, False, "placeholder: calibration found no per-residue std level "
                "within tolerance; the surrogate's own flags are used", ev)
        else:
            residue = ThresholdField(float(prs["threshold"]), True,
                                     f"suggest_std_threshold ({source})", ev)

    return CalibratedThresholds(
        accept=accept, refine=base.refine, structure_unreliable=base.structure_unreliable,
        residue_std_angstrom=residue,
        provenance={"source": source, "tolerance_angstrom": tol,
                    "tolerance_source": t.get("tolerance_source"),
                    "note": "refine and the structure flag have no calibration yet and keep "
                            "their placeholders"},
    )


def save_thresholds(thresholds: CalibratedThresholds, path: str | os.PathLike[str]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(thresholds.to_dict(), indent=2) + "\n")
    return p


def load_thresholds(path: str | os.PathLike[str]) -> CalibratedThresholds:
    return CalibratedThresholds.from_dict(json.loads(Path(path).read_text()))


def thresholds_path(path: str | os.PathLike[str] | None = None) -> Path | None:
    """The file default_policy() would read, or None (env var set to empty, no file)."""
    if path is not None:
        return Path(path)
    env = os.environ.get(ENV_VAR)
    if env is not None:
        return Path(env) if env.strip() else None
    return DEFAULT_PATH if DEFAULT_PATH.is_file() else None


def default_thresholds(path: str | os.PathLike[str] | None = None) -> CalibratedThresholds:
    """Calibrated thresholds when a file is available, else the placeholders.

    An explicit path (or FABRICABIO_THRESHOLDS) that does not exist or does not parse
    raises, so a typo is not silently replaced by placeholders; only the implicit repo
    default may be absent.
    """
    p = thresholds_path(path)
    if p is None:
        return placeholder_thresholds()
    return load_thresholds(p)


def default_policy(path: str | os.PathLike[str] | None = None) -> ThresholdPolicy:
    """ThresholdPolicy from default_thresholds(): calibrated where available."""
    return default_thresholds(path).policy()

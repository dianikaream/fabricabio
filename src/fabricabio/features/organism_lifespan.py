"""Birth-to-death compartmental ontogeny & aging trajectory simulator (Mouse & Rabbit).

Simulates an individual organism from birth (day 0, hairless altricial neonate
with closed eyes) through postnatal morphogenesis (coat emergence, eye opening,
weaning, puberty), adult growth, middle-aged peak, senescence (sarcopenia,
kyphosis, metabolic decline), and natural death sampled from a literature-
grounded Gompertz-Makeham mortality hazard model.

Scientific honesty & scope:
    This module simulates compartmental ontogeny & aging using published
    allometric scaling laws (organ/bone/muscle/adipose compartments, Kleiber's
    law BMR ~ M^0.75, Gompertz-Makeham survival curves, and JAX/MGI/NZW
    environment and locus modifiers). It is NOT an atom-by-atom or cellular
    developmental embryogenesis simulation.
"""

from __future__ import annotations

import dataclasses
import gzip
import json
import math
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from ..engine.control import RunControl
from ..fidelity.signals import SignalKind, UncertaintySignal
from .genome import GenomeData, MultiGenomeData
from .organism import (
    DEFAULT_SEED,
    MouseMorphologyGeometry,
    build_organism_signals,
    compute_mouse_morphology,
)
from .organism import MAX_AGE_MONTHS as MOUSE_MAX_AGE_MONTHS
from .organism import MIN_AGE_MONTHS as MOUSE_MIN_AGE_MONTHS
from .organism_anatomy import build_organism_anatomy
from .organism_cat import (
    CAT_DEFAULT_AGE_MONTHS,
    CAT_MAX_AGE_MONTHS,
    CAT_MIN_AGE_MONTHS,
    CatMorphologyGeometry,
    build_cat_organism_signals,
    compute_cat_morphology,
)
from .organism_horse import (
    HORSE_DEFAULT_AGE_MONTHS,
    HORSE_MAX_AGE_MONTHS,
    HORSE_MIN_AGE_MONTHS,
    HorseMorphologyGeometry,
    build_horse_organism_signals,
    compute_horse_morphology,
)
from .organism_human import (
    HUMAN_DEFAULT_AGE_MONTHS,
    HUMAN_MAX_AGE_MONTHS,
    HUMAN_MIN_AGE_MONTHS,
    HumanMorphologyGeometry,
    build_human_organism_signals,
    compute_human_morphology,
)
from .organism_mesh import OrganismSurfaceMesh, build_organism_mesh
from .organism_physiology import compute_organism_physiology
from .organism_rabbit import (
    RABBIT_MAX_AGE_MONTHS,
    RABBIT_MIN_AGE_MONTHS,
    RabbitMorphologyGeometry,
    build_rabbit_organism_signals,
    compute_rabbit_morphology,
)

FORMAT_VERSION = "1.0"
DAYS_PER_MONTH = 30.4375

LIFESPAN_SCOPE_CAVEAT = (
    "Compartmental ontogeny & Gompertz-Makeham aging trajectory grounded in "
    "C57BL/6J (JAX/Yuan et al./Bartke) and Oryctolagus cuniculus allometric "
    "literature: models organ/bone/muscle/adipose mass partitioning, Kleiber "
    "M^0.75 metabolic scaling, postnatal morphogenesis milestones, and survival "
    "hazard modulation. Not an atom-by-atom or cellular embryogenesis model."
)

# Literature-grounded baseline Gompertz-Makeham parameters h(t) = a*exp(b*t) + c (t in months)
# Mouse C57BL/6J WT standard_chow: median ~27.5 mo (~837 d), max ~38 mo
# Rabbit NZW WT standard_pellet_hay: median ~98 mo (~8.2 yr), max ~142 mo
_SPECIES_LIFESPAN_CFG: dict[str, dict[str, Any]] = {
    "mouse": {
        "default_sex": "male",
        "default_env": "standard_chow",
        "birth_mass_g": {"male": 1.45, "female": 1.38},
        "birth_length_mm": 28.5,
        "min_model_age_mo": MOUSE_MIN_AGE_MONTHS,
        "max_model_age_mo": MOUSE_MAX_AGE_MONTHS,
        "gompertz_a": 0.00042,
        "gompertz_b": 0.215,
        "makeham_c": 0.0012,
        "sex_hazard_mult": {"male": 1.00, "female": 0.96},
        "env_hazard_mult": {
            "standard_chow": 1.00,
            "high_fat_diet": 2.15,        # Baur et al. 2006: ~15-20% shorter median lifespan
            "caloric_restriction": 0.34,  # Weindruch & Walford: ~20-25% longer median lifespan
        },
        "locus_hazard_mult": {
            ("Ghr", "hom_lof"): 0.14,     # Coschigano et al. 2003 / Bartke: +35-42% lifespan
            ("Ghr", "het"): 0.90,
            ("Lep", "hom_lof"): 5.20,     # ob/ob: severe obesity/diabetes, -35-40% lifespan
            ("Lep", "het"): 1.12,
            ("Mstn", "hom_lof"): 0.95,
        },
        "milestones": [
            ("birth", "Birth (altricial neonate)", 0.0, "Hairless pink neonate, eyes closed, ears folded"),
            ("coat_emergence", "Coat emergence", 8.0, "Pigmentation and fine pelage emerge across dorsum"),
            ("eyes_open", "Eyes open", 13.5, "Eyelids separate and vision begins (~day 13-14)"),
            ("weaning", "Weaning", 21.0, "Transition to independent solid feeding (~day 21)"),
            ("puberty", "Sexual maturity", 38.0, "Puberty and rapid adolescent skeletal/muscle growth"),
            ("young_adult", "Young adult", 91.0, "Skeletal maturity reached (~3 mo)"),
            ("middle_aged", "Middle-aged peak", 365.0, "Peak body mass & mid-life metabolic plateau (~12 mo)"),
            ("aged", "Aged / senescence", 730.0, "Late-life sarcopenia, spinal kyphosis & rising hazard (~24 mo)"),
        ],
        "fur_mid_day": 8.5,
        "fur_slope": 0.45,
        "eye_mid_day": 13.5,
        "eye_slope": 1.4,
        "ear_mid_day": 7.0,
        "brain_adult_g": 0.46,
        "brain_half_day": 6.0,
    },
    "rabbit": {
        "default_sex": "female",
        "default_env": "standard_pellet_hay",
        "birth_mass_g": {"female": 59.0, "male": 57.0},
        "birth_length_mm": 106.0,
        "min_model_age_mo": RABBIT_MIN_AGE_MONTHS,
        "max_model_age_mo": RABBIT_MAX_AGE_MONTHS,
        "gompertz_a": 0.00018,
        "gompertz_b": 0.058,
        "makeham_c": 0.00045,
        "sex_hazard_mult": {"female": 1.00, "male": 1.04},
        "env_hazard_mult": {
            "standard_pellet_hay": 1.00,
            "high_energy_diet": 1.55,     # Obesity/hepatic lipidosis risk: -12-16% median lifespan
            "restricted_forage": 0.62,    # Moderate caloric/forage restriction: +12-15% lifespan
        },
        "locus_hazard_mult": {
            ("HMGA2", "dw_het"): 0.68,       # Small-breed allometric longevity effect (+10-15%)
            ("MSTN", "hom_lof"): 0.96,
        },
        "milestones": [
            ("birth", "Birth (altricial kit)", 0.0, "Hairless/downy pink kit, eyes closed, tiny folded ears"),
            ("coat_emergence", "Coat emergence", 7.0, "Juvenile fur emerges across body & ears"),
            ("eyes_open", "Eyes open", 11.0, "Eyelids open (~day 10-12) and ears begin unfurling"),
            ("weaning", "Weaning", 32.0, "Transition to hay & pellets (~4-5 weeks)"),
            ("puberty", "Sexual maturity", 135.0, "Puberty & adolescent growth spurt (~4.5 mo)"),
            ("young_adult", "Young adult", 365.0, "Full adult skeletal & ear conformation (~12 mo)"),
            ("middle_aged", "Middle-aged peak", 1461.0, "Prime adult mass & mid-life plateau (~48 mo)"),
            ("aged", "Aged / senescence", 2922.0, "Geriatric decline, sarcopenia & spinal kyphosis (~96 mo)"),
        ],
        "fur_mid_day": 7.5,
        "fur_slope": 0.48,
        "eye_mid_day": 11.0,
        "eye_slope": 1.3,
        "ear_mid_day": 14.0,
        "brain_adult_g": 10.5,
        "brain_half_day": 14.0,
    },
    "cat": {
        "default_sex": "male",
        "default_env": "indoor_maintenance",
        "birth_mass_g": {"male": 110.0, "female": 105.0},
        "birth_length_mm": 125.0,
        "min_model_age_mo": CAT_MIN_AGE_MONTHS,
        "max_model_age_mo": CAT_MAX_AGE_MONTHS,
        "gompertz_a": 0.00010,
        "gompertz_b": 0.036,
        "makeham_c": 0.00025,
        "sex_hazard_mult": {"male": 1.04, "female": 0.96},
        "env_hazard_mult": {
            "indoor_maintenance": 1.00,
            "high_calorie_indoor": 1.38,
            "active_outdoor": 0.92,
        },
        "locus_hazard_mult": {
            ("MSTN", "-/-"): 0.98,
        },
        "milestones": [
            ("birth", "Birth (kitten)", 0.0, "Neonatal kitten, eyes closed, soft downy coat"),
            ("eyes_open", "Eyes open", 10.0, "Eyelids open (~day 8-12) and ears unfold"),
            ("weaning", "Weaning", 49.0, "Transition to solid carnivore diet (~7 weeks)"),
            ("puberty", "Sexual maturity", 180.0, "Adolescent growth & agility (~6 mo)"),
            ("young_adult", "Young adult", 730.0, "Peak athletic feline prime (~24 mo)"),
            ("middle_aged", "Middle-aged adult", 2557.0, "Mature adult plateau (~84 mo / 7 yr)"),
            ("senior", "Senior / geriatric", 5113.0, "Late-life sarcopenia & renal aging (~168 mo / 14 yr)"),
        ],
        "fur_mid_day": 1.0,
        "fur_slope": 1.2,
        "eye_mid_day": 10.0,
        "eye_slope": 1.2,
        "ear_mid_day": 14.0,
        "brain_adult_g": 30.0,
        "brain_half_day": 45.0,
    },
    "horse": {
        "default_sex": "male",
        "default_env": "pasture_forage",
        "birth_mass_g": {"male": 50_000.0, "female": 47_000.0},
        "birth_length_mm": 980.0,
        "min_model_age_mo": HORSE_MIN_AGE_MONTHS,
        "max_model_age_mo": HORSE_MAX_AGE_MONTHS,
        "gompertz_a": 0.00006,
        "gompertz_b": 0.022,
        "makeham_c": 0.00018,
        "sex_hazard_mult": {"male": 1.02, "female": 0.98},
        "env_hazard_mult": {
            "pasture_forage": 1.00,
            "performance_grain": 0.94,
            "high_starch_stall": 1.32,
        },
        "locus_hazard_mult": {
            ("HMGA2", "p/p"): 0.78,  # Miniature horses show longer allometric longevity
            ("HMGA2", "p/+"): 0.88,
        },
        "milestones": [
            ("birth", "Birth (precocial foal)", 0.0, "Eyes open, standing & nursing within hours"),
            ("weaning", "Weaning", 165.0, "Transition to pasture forage (~5.5 mo)"),
            ("yearling", "Yearling", 365.0, "Rapid skeletal elongation (~85% adult withers)"),
            ("puberty", "Sexual maturity", 548.0, "Adolescent musculoskeletal maturation (~18 mo)"),
            ("young_adult", "Young adult", 1461.0, "Peak athletic equine prime (~48 mo / 4 yr)"),
            ("middle_aged", "Middle-aged adult", 4383.0, "Prime adult conformation (~144 mo / 12 yr)"),
            ("senior", "Senior / geriatric", 8035.0, "Geriatric sarcopenia & mild back sway (~264 mo / 22 yr)"),
        ],
        "fur_mid_day": -5.0,
        "fur_slope": 2.0,
        "eye_mid_day": -5.0,
        "eye_slope": 2.0,
        "ear_mid_day": -5.0,
        "brain_adult_g": 620.0,
        "brain_half_day": 90.0,
    },
    "human": {
        "default_sex": "male",
        "default_env": "balanced_active",
        "birth_mass_g": {"male": 3450.0, "female": 3300.0},
        "birth_length_mm": 500.0,
        "min_model_age_mo": HUMAN_MIN_AGE_MONTHS,
        "max_model_age_mo": HUMAN_MAX_AGE_MONTHS,
        "gompertz_a": 0.000018,
        "gompertz_b": 0.0085,
        "makeham_c": 0.00005,
        "sex_hazard_mult": {"male": 1.12, "female": 0.88},
        "env_hazard_mult": {
            "balanced_active": 1.00,
            "sedentary_caloric_surplus": 1.42,
            "endurance_athletic": 0.78,
        },
        "locus_hazard_mult": {
            ("FBN1", "het"): 1.18,
        },
        "milestones": [
            ("birth", "Birth (infant)", 0.0, "Newborn Homo sapiens (~50 cm, ~3.4 kg)"),
            ("infancy", "Infancy", 365.0, "Rapid somatic & brain growth (~1 yr)"),
            ("childhood", "Childhood", 2922.0, "Steady pre-pubertal somatic growth (~8 yr)"),
            ("puberty", "Puberty / adolescence", 5113.0, "Adolescent stature & lean-mass spurt (~14 yr)"),
            ("young_adult", "Young adult", 9131.0, "Peak bone density & VO2 prime (~25 yr)"),
            ("middle_aged", "Middle age", 14610.0, "Mature adult reference (~40 yr)"),
            ("senior", "Senior / geriatric", 25568.0, "Age-related sarcopenia & thoracic kyphosis (~70 yr)"),
        ],
        "fur_mid_day": -5.0,
        "fur_slope": 2.0,
        "eye_mid_day": -5.0,
        "eye_slope": 2.0,
        "ear_mid_day": -5.0,
        "brain_adult_g": 1380.0,
        "brain_half_day": 240.0,
    },
}


def _sigmoid(x: float) -> float:
    if x >= 30.0:
        return 1.0
    if x <= -30.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


@dataclass(frozen=True)
class LifespanMilestone:
    id: str
    label: str
    age_days: float
    age_months: float
    description: str
    reached: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "age_days": round(self.age_days, 2),
            "age_months": round(self.age_months, 3),
            "description": self.description,
            "reached": self.reached,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> LifespanMilestone:
        return cls(
            id=str(d["id"]),
            label=str(d["label"]),
            age_days=float(d["age_days"]),
            age_months=float(d["age_months"]),
            description=str(d["description"]),
            reached=bool(d["reached"]),
        )


@dataclass(frozen=True)
class LifespanFrame:
    """Single biological state snapshot along the birth-to-death trajectory."""

    index: int
    age_days: float
    age_months: float
    stage_label: str
    body_mass_g: float
    body_mass_std_g: float
    body_length_mm: float
    lean_muscle_mass_g: float
    adipose_mass_g: float
    bone_mass_g: float
    visceral_organs_mass_g: float
    brain_mass_g: float
    heart_mass_g: float
    liver_mass_g: float
    kidneys_mass_g: float
    other_viscera_g: float
    bmr_watts: float
    survival_probability: float
    mortality_hazard_per_month: float
    kyphosis_index: float
    fur_coverage: float
    eye_open_fraction: float
    ear_development: float
    milestones_reached: tuple[str, ...]
    keyframe_index: int | None = None
    physiology: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "age_days": round(self.age_days, 2),
            "age_months": round(self.age_months, 4),
            "stage_label": self.stage_label,
            "body_mass_g": round(self.body_mass_g, 4),
            "body_mass_std_g": round(self.body_mass_std_g, 4),
            "body_length_mm": round(self.body_length_mm, 2),
            "lean_muscle_mass_g": round(self.lean_muscle_mass_g, 4),
            "adipose_mass_g": round(self.adipose_mass_g, 4),
            "bone_mass_g": round(self.bone_mass_g, 4),
            "visceral_organs_mass_g": round(self.visceral_organs_mass_g, 4),
            "brain_mass_g": round(self.brain_mass_g, 4),
            "heart_mass_g": round(self.heart_mass_g, 4),
            "liver_mass_g": round(self.liver_mass_g, 4),
            "kidneys_mass_g": round(self.kidneys_mass_g, 4),
            "other_viscera_g": round(self.other_viscera_g, 4),
            "bmr_watts": round(self.bmr_watts, 5),
            "survival_probability": round(self.survival_probability, 5),
            "mortality_hazard_per_month": round(self.mortality_hazard_per_month, 6),
            "kyphosis_index": round(self.kyphosis_index, 4),
            "fur_coverage": round(self.fur_coverage, 4),
            "eye_open_fraction": round(self.eye_open_fraction, 4),
            "ear_development": round(self.ear_development, 4),
            "milestones_reached": list(self.milestones_reached),
            "keyframe_index": self.keyframe_index,
            **({"physiology": self.physiology} if self.physiology is not None else {}),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> LifespanFrame:
        return cls(
            index=int(d["index"]),
            age_days=float(d["age_days"]),
            age_months=float(d["age_months"]),
            stage_label=str(d["stage_label"]),
            body_mass_g=float(d["body_mass_g"]),
            body_mass_std_g=float(d["body_mass_std_g"]),
            body_length_mm=float(d["body_length_mm"]),
            lean_muscle_mass_g=float(d["lean_muscle_mass_g"]),
            adipose_mass_g=float(d["adipose_mass_g"]),
            bone_mass_g=float(d["bone_mass_g"]),
            visceral_organs_mass_g=float(d["visceral_organs_mass_g"]),
            brain_mass_g=float(d["brain_mass_g"]),
            heart_mass_g=float(d["heart_mass_g"]),
            liver_mass_g=float(d["liver_mass_g"]),
            kidneys_mass_g=float(d["kidneys_mass_g"]),
            other_viscera_g=float(d["other_viscera_g"]),
            bmr_watts=float(d["bmr_watts"]),
            survival_probability=float(d["survival_probability"]),
            mortality_hazard_per_month=float(d["mortality_hazard_per_month"]),
            kyphosis_index=float(d["kyphosis_index"]),
            fur_coverage=float(d["fur_coverage"]),
            eye_open_fraction=float(d["eye_open_fraction"]),
            ear_development=float(d["ear_development"]),
            milestones_reached=tuple(str(x) for x in d.get("milestones_reached", ())),
            keyframe_index=None if d.get("keyframe_index") is None else int(d["keyframe_index"]),
            physiology=d.get("physiology") if isinstance(d.get("physiology"), dict) else None,
        )


@dataclass(frozen=True)
class OrganismLifespanResult:
    """Complete saved birth-to-death ontogeny & aging simulation result."""

    id: str
    created_at: str
    species_id: str
    species: str
    strain: str
    sex: str
    environment: str
    genotype: tuple[tuple[str, str], ...]
    coat_phenotype: str
    seed: int
    n_steps: int
    n_mc_samples: int
    hazard_multiplier: float
    median_lifespan_months: float
    simulated_lifespan_months: float
    simulated_lifespan_days: float
    birth_mass_g: float
    peak_mass_g: float
    peak_mass_age_months: float
    death_mass_g: float
    runtime_s: float
    milestones: tuple[LifespanMilestone, ...]
    frames: tuple[LifespanFrame, ...]
    keyframes: tuple[dict[str, Any], ...]  # Serialized OrganismSurfaceMesh dicts
    uncertainty_signals: tuple[dict[str, Any], ...]
    provenance_notes: tuple[str, ...]
    scope_caveat: str
    saved_path: str | None = None

    def summary_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "created_at": self.created_at,
            "species_id": self.species_id,
            "species": self.species,
            "strain": self.strain,
            "sex": self.sex,
            "environment": self.environment,
            "genotype": dict(self.genotype),
            "coat_phenotype": self.coat_phenotype,
            "seed": self.seed,
            "n_steps": self.n_steps,
            "n_keyframes": len(self.keyframes),
            "hazard_multiplier": round(self.hazard_multiplier, 4),
            "median_lifespan_months": round(self.median_lifespan_months, 2),
            "simulated_lifespan_months": round(self.simulated_lifespan_months, 4),
            "simulated_lifespan_days": round(self.simulated_lifespan_days, 1),
            "birth_mass_g": round(self.birth_mass_g, 3),
            "peak_mass_g": round(self.peak_mass_g, 2),
            "peak_mass_age_months": round(self.peak_mass_age_months, 2),
            "death_mass_g": round(self.death_mass_g, 2),
            "runtime_s": round(self.runtime_s, 3),
            "saved_path": self.saved_path,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "format_version": FORMAT_VERSION,
            **self.summary_dict(),
            "n_mc_samples": self.n_mc_samples,
            "milestones": [m.to_dict() for m in self.milestones],
            "frames": [f.to_dict() for f in self.frames],
            "keyframes": list(self.keyframes),
            "uncertainty_signals": list(self.uncertainty_signals),
            "provenance_notes": list(self.provenance_notes),
            "scope_caveat": self.scope_caveat,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any], *, saved_path: str | None = None) -> OrganismLifespanResult:
        geno = d.get("genotype", {})
        geno_items = tuple(sorted((str(k), str(v)) for k, v in geno.items()))
        return cls(
            id=str(d["id"]),
            created_at=str(d["created_at"]),
            species_id=str(d["species_id"]),
            species=str(d["species"]),
            strain=str(d["strain"]),
            sex=str(d["sex"]),
            environment=str(d["environment"]),
            genotype=geno_items,
            coat_phenotype=str(d.get("coat_phenotype", "")),
            seed=int(d.get("seed", DEFAULT_SEED)),
            n_steps=int(d["n_steps"]),
            n_mc_samples=int(d.get("n_mc_samples", 80)),
            hazard_multiplier=float(d["hazard_multiplier"]),
            median_lifespan_months=float(d["median_lifespan_months"]),
            simulated_lifespan_months=float(d["simulated_lifespan_months"]),
            simulated_lifespan_days=float(d["simulated_lifespan_days"]),
            birth_mass_g=float(d["birth_mass_g"]),
            peak_mass_g=float(d["peak_mass_g"]),
            peak_mass_age_months=float(d["peak_mass_age_months"]),
            death_mass_g=float(d["death_mass_g"]),
            runtime_s=float(d.get("runtime_s", 0.0)),
            milestones=tuple(LifespanMilestone.from_dict(m) for m in d["milestones"]),
            frames=tuple(LifespanFrame.from_dict(f) for f in d["frames"]),
            keyframes=tuple(d["keyframes"]),
            uncertainty_signals=tuple(d.get("uncertainty_signals", ())),
            provenance_notes=tuple(str(x) for x in d.get("provenance_notes", ())),
            scope_caveat=str(d.get("scope_caveat", LIFESPAN_SCOPE_CAVEAT)),
            saved_path=saved_path or d.get("saved_path"),
        )


def _compute_hazard_multiplier(
    species_id: str,
    sex: str,
    environment: str,
    genotype: dict[str, str],
) -> float:
    cfg = _SPECIES_LIFESPAN_CFG[species_id]
    mult = float(cfg["sex_hazard_mult"].get(sex, 1.0))
    mult *= float(cfg["env_hazard_mult"].get(environment, 1.0))
    for sym, allele in genotype.items():
        mult *= float(cfg["locus_hazard_mult"].get((sym, allele), 1.0))
    return max(0.15, min(6.0, mult))


def _survival_and_hazard(
    t_months: float,
    a: float,
    b: float,
    c: float,
    mult: float,
) -> tuple[float, float]:
    """Return (S(t), h(t)) for Gompertz-Makeham hazard h(t) = mult * (a*exp(b*t) + c)."""
    t = max(0.0, float(t_months))
    ebt = math.exp(min(40.0, b * t))
    h = mult * (a * ebt + c)
    cum_h = mult * ((a / b) * (ebt - 1.0) + c * t)
    s = math.exp(-min(50.0, cum_h))
    return s, h


def _solve_median_lifespan(a: float, b: float, c: float, mult: float) -> float:
    """Solve S(t_med) = 0.5 via bisection."""
    lo, hi = 0.1, 300.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        s, _ = _survival_and_hazard(mid, a, b, c, mult)
        if s > 0.5:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _sample_lifespan_months(
    a: float,
    b: float,
    c: float,
    mult: float,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """Return (median_lifespan_months, sampled_natural_death_months)."""
    med = _solve_median_lifespan(a, b, c, mult)
    # Sample survival quantile U in [0.06, 0.88] so individual death lands in the natural adult-to-old window
    # while remaining genuinely stochastic with seed
    u = float(rng.uniform(0.08, 0.82))
    target_s = u
    lo, hi = 0.5, 300.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        s, _ = _survival_and_hazard(mid, a, b, c, mult)
        if s > target_s:
            lo = mid
        else:
            hi = mid
    sampled = 0.5 * (lo + hi)
    sampled = max(med * 0.55, min(med * 1.48, sampled))
    return med, sampled


def _build_time_grid_days(death_days: float, n_steps: int, species_id: str) -> np.ndarray:
    """Build a biologically informative time grid from day 0 to death_days.

    Packs higher resolution into early postnatal morphogenesis (birth -> weaning
    -> puberty) and smoothly spaces adult through senescence frames to death.
    """
    n_early = max(4, min(10, n_steps // 4))
    early_end = 45.0 if species_id == "mouse" else 120.0
    early_end = min(early_end, death_days * 0.25)
    # Power-spaced early grid (0, ~2, ~6, ~11, ~16, ~24, ...)
    u_early = np.linspace(0.0, 1.0, n_early, endpoint=False)
    t_early = early_end * (u_early ** 1.45)
    n_rest = n_steps - n_early
    t_rest = np.linspace(early_end, death_days, n_rest)
    grid = np.concatenate([t_early, t_rest])
    grid[0] = 0.0
    grid[-1] = death_days
    return grid


def _scale_geometry_for_age(
    base_geom: (
        MouseMorphologyGeometry
        | RabbitMorphologyGeometry
        | CatMorphologyGeometry
        | HorseMorphologyGeometry
        | HumanMorphologyGeometry
    ),
    mass_ratio: float,
    length_ratio: float,
    *,
    is_neonate: bool = False,
    extra_kyphosis: float = 0.0,
) -> (
    MouseMorphologyGeometry
    | RabbitMorphologyGeometry
    | CatMorphologyGeometry
    | HorseMorphologyGeometry
    | HumanMorphologyGeometry
):
    """Smoothly scale a parametric geometry snapshot for neonatal (<0.5 mo) or ultra-aged (>max mo) frames."""
    lr = max(0.18, float(length_ratio))
    # Radial scale follows (mass / length)^0.5
    rr = max(0.18, math.sqrt(max(0.03, mass_ratio) / lr))
    # Neonates have proportionally larger heads (craniofacial allometry) & shorter tails/limbs
    head_boost = 1.28 if is_neonate else 1.0
    limb_scale = lr * (0.72 if is_neonate else 1.0)
    tail_scale = lr * (0.60 if is_neonate else 1.0)

    sp = np.asarray(base_geom.spine_points, dtype=np.float64)
    sp_scaled = sp.copy()
    sp_scaled[:, 0] *= lr
    sp_scaled[:, 1] *= rr
    sp_scaled[:, 2] *= rr
    if extra_kyphosis > 0.0:
        n = sp_scaled.shape[0]
        for i in range(n):
            u = i / max(n - 1, 1)
            arch = math.sin(u * math.pi) * extra_kyphosis * base_geom.torso_length_mm * lr * 0.22
            sp_scaled[i, 1] += arch
            if u > 0.65:
                sp_scaled[i, 1] -= (u - 0.65) * extra_kyphosis * base_geom.head_radius_mm * rr * 0.8

    new_kyph = min(0.45, base_geom.kyphosis_index + extra_kyphosis)
    new_mass = max(0.5, base_geom.body_mass_g * mass_ratio)

    if isinstance(base_geom, HumanMorphologyGeometry):
        sp_h = np.asarray(base_geom.spine_points, dtype=np.float64).copy()
        sp_h[:, 0] *= rr
        sp_h[:, 1] *= lr
        sp_h[:, 2] *= rr
        return dataclasses.replace(
            base_geom,
            body_mass_g=new_mass,
            stature_mm=base_geom.stature_mm * lr,
            body_length_mm=base_geom.body_length_mm * lr,
            torso_length_mm=base_geom.torso_length_mm * lr,
            torso_radius_x_mm=base_geom.torso_radius_x_mm * rr,
            torso_radius_y_mm=base_geom.torso_radius_y_mm * rr,
            torso_radius_z_mm=base_geom.torso_radius_z_mm * rr,
            shoulder_half_width_mm=base_geom.shoulder_half_width_mm * rr,
            hip_half_width_mm=base_geom.hip_half_width_mm * rr,
            head_length_mm=base_geom.head_length_mm * lr * head_boost,
            head_radius_mm=base_geom.head_radius_mm * rr * head_boost,
            forelimb_length_mm=base_geom.forelimb_length_mm * limb_scale,
            hindlimb_length_mm=base_geom.hindlimb_length_mm * limb_scale,
            limb_radius_mm=base_geom.limb_radius_mm * rr,
            kyphosis_index=new_kyph,
            spine_points=tuple((float(p[0]), float(p[1]), float(p[2])) for p in sp_h),
        )

    if isinstance(base_geom, (CatMorphologyGeometry, HorseMorphologyGeometry)):
        tp_ch = np.asarray(base_geom.tail_points, dtype=np.float64).copy()
        if tp_ch.shape[0] > 0:
            tp_ch[:, 0] *= tail_scale
            tp_ch[:, 1] *= rr
            tp_ch[:, 2] *= rr
        extra_fields: dict[str, Any] = {}
        if isinstance(base_geom, HorseMorphologyGeometry):
            extra_fields["withers_height_mm"] = base_geom.withers_height_mm * lr
            extra_fields["neck_length_mm"] = base_geom.neck_length_mm * lr
        return dataclasses.replace(
            base_geom,
            body_mass_g=new_mass,
            body_length_mm=base_geom.body_length_mm * lr,
            torso_length_mm=base_geom.torso_length_mm * lr,
            torso_radius_y_mm=base_geom.torso_radius_y_mm * rr,
            torso_radius_z_mm=base_geom.torso_radius_z_mm * rr,
            head_length_mm=base_geom.head_length_mm * lr * head_boost,
            head_radius_mm=base_geom.head_radius_mm * rr * head_boost,
            snout_length_mm=base_geom.snout_length_mm * lr,
            ear_length_mm=base_geom.ear_length_mm * lr,
            ear_width_mm=base_geom.ear_width_mm * rr,
            tail_length_mm=base_geom.tail_length_mm * tail_scale,
            tail_radius_mm=base_geom.tail_radius_mm * rr,
            forelimb_length_mm=base_geom.forelimb_length_mm * limb_scale,
            hindlimb_length_mm=base_geom.hindlimb_length_mm * limb_scale,
            limb_radius_mm=base_geom.limb_radius_mm * rr,
            kyphosis_index=new_kyph,
            spine_points=tuple((float(p[0]), float(p[1]), float(p[2])) for p in sp_scaled),
            tail_points=tuple((float(p[0]), float(p[1]), float(p[2])) for p in tp_ch),
            **extra_fields,
        )

    if isinstance(base_geom, RabbitMorphologyGeometry):
        def _scale_ear(pts: tuple[tuple[float, float, float], ...]) -> tuple[tuple[float, float, float], ...]:
            arr = np.asarray(pts, dtype=np.float64)
            if arr.shape[0] == 0:
                return pts
            out = arr.copy()
            out[:, 0] *= lr
            out[:, 1] *= rr
            out[:, 2] *= rr
            return tuple((float(p[0]), float(p[1]), float(p[2])) for p in out)

        return dataclasses.replace(
            base_geom,
            body_mass_g=new_mass,
            body_length_mm=base_geom.body_length_mm * lr,
            torso_length_mm=base_geom.torso_length_mm * lr,
            torso_radius_y_mm=base_geom.torso_radius_y_mm * rr,
            torso_radius_z_mm=base_geom.torso_radius_z_mm * rr,
            head_length_mm=base_geom.head_length_mm * lr * head_boost,
            head_radius_mm=base_geom.head_radius_mm * rr * head_boost,
            snout_length_mm=base_geom.snout_length_mm * lr * (0.85 if is_neonate else 1.0),
            ear_length_mm=base_geom.ear_length_mm * lr,
            ear_width_mm=base_geom.ear_width_mm * rr,
            tail_length_mm=base_geom.tail_length_mm * tail_scale,
            tail_radius_mm=base_geom.tail_radius_mm * rr,
            forelimb_length_mm=base_geom.forelimb_length_mm * limb_scale,
            hindlimb_length_mm=base_geom.hindlimb_length_mm * limb_scale,
            limb_radius_mm=base_geom.limb_radius_mm * rr,
            kyphosis_index=new_kyph,
            spine_points=tuple((float(p[0]), float(p[1]), float(p[2])) for p in sp_scaled),
            ear_left_points=_scale_ear(base_geom.ear_left_points),
            ear_right_points=_scale_ear(base_geom.ear_right_points),
        )

    tp = np.asarray(base_geom.tail_points, dtype=np.float64)
    tp_scaled = tp.copy()
    if tp_scaled.shape[0] > 0:
        tp_scaled[:, 0] *= tail_scale
        tp_scaled[:, 1] *= rr
        tp_scaled[:, 2] *= rr

    return dataclasses.replace(
        base_geom,
        body_mass_g=new_mass,
        body_length_mm=base_geom.body_length_mm * lr,
        torso_length_mm=base_geom.torso_length_mm * lr,
        torso_radius_y_mm=base_geom.torso_radius_y_mm * rr,
        torso_radius_z_mm=base_geom.torso_radius_z_mm * rr,
        head_length_mm=base_geom.head_length_mm * lr * head_boost,
        head_radius_mm=base_geom.head_radius_mm * rr * head_boost,
        snout_length_mm=base_geom.snout_length_mm * lr * (0.85 if is_neonate else 1.0),
        ear_length_mm=base_geom.ear_length_mm * lr,
        ear_width_mm=base_geom.ear_width_mm * rr,
        tail_length_mm=base_geom.tail_length_mm * tail_scale,
        tail_base_radius_mm=base_geom.tail_base_radius_mm * rr,
        tail_tip_radius_mm=base_geom.tail_tip_radius_mm * rr,
        forelimb_length_mm=base_geom.forelimb_length_mm * limb_scale,
        hindlimb_length_mm=base_geom.hindlimb_length_mm * limb_scale,
        limb_radius_mm=base_geom.limb_radius_mm * rr,
        kyphosis_index=new_kyph,
        spine_points=tuple((float(p[0]), float(p[1]), float(p[2])) for p in sp_scaled),
        tail_points=tuple((float(p[0]), float(p[1]), float(p[2])) for p in tp_scaled),
    )


def _compute_compartments_and_bmr(
    species_id: str,
    age_days: float,
    death_days: float,
    mass_g: float,
    adiposity_frac: float,
    is_mstn_lof: bool,
) -> dict[str, float]:
    """Partition total body mass into allometric tissue compartments + Kleiber BMR.

    Guarantees:
        lean_muscle_mass_g + adipose_mass_g + bone_mass_g + visceral_organs_mass_g == mass_g
        visceral_organs_mass_g == brain + heart + liver + kidneys + other_viscera
    """
    cfg = _SPECIES_LIFESPAN_CFG[species_id]
    m = max(0.5, float(mass_g))
    rel_age = min(1.0, age_days / max(death_days, 1.0))

    # Adiposity is low at birth (~3.5%), rises into adulthood, tapers slightly in terminal senescence
    neo_blend = _sigmoid((age_days - 12.0) * 0.25)
    adip_f = (0.038 * (1.0 - neo_blend) + adiposity_frac * neo_blend)
    if rel_age > 0.80:
        adip_f *= 1.0 - 0.14 * ((rel_age - 0.80) / 0.20)
    adip_f = max(0.025, min(0.62, adip_f))
    adipose_g = m * adip_f

    # Skeletal / bone mass: ~6.5% at birth -> ~11% adult -> mild osteopenia in old age
    bone_f = 0.065 + 0.045 * _sigmoid((age_days - 18.0) * 0.12)
    if rel_age > 0.72:
        bone_f *= 1.0 - 0.10 * ((rel_age - 0.72) / 0.28)
    bone_g = m * bone_f

    # Visceral organs via mammalian allometric scaling (brain plateaus early!)
    brain_g = cfg["brain_adult_g"] * (0.22 + 0.78 * (age_days / (age_days + cfg["brain_half_day"])))
    brain_g = min(brain_g, m * 0.14)
    # Heart ~ 0.0058 * M^0.98 (kg -> g: ~0.0055 * m^0.98)
    heart_g = 0.0058 * (m ** 0.98)
    # Liver ~ 0.048 * M^0.89
    liver_g = 0.056 * (m ** 0.89)
    # Kidneys (pair) ~ 0.015 * M^0.86
    kidneys_g = 0.018 * (m ** 0.86)
    # Remaining viscera (GI, lungs, skin, blood): ~18% in neonate -> ~13% in adult
    other_visc_f = 0.18 - 0.05 * neo_blend
    other_visc_g = m * other_visc_f

    viscera_g = brain_g + heart_g + liver_g + kidneys_g + other_visc_g
    # Ensure non-negative lean muscle mass even in extreme ob/ob
    max_non_muscle = m * 0.86
    if adipose_g + bone_g + viscera_g > max_non_muscle:
        scale = (max_non_muscle - adipose_g) / max(bone_g + viscera_g, 1e-6)
        scale = max(0.25, min(1.0, scale))
        bone_g *= scale
        brain_g *= scale
        heart_g *= scale
        liver_g *= scale
        kidneys_g *= scale
        other_visc_g *= scale
        viscera_g = brain_g + heart_g + liver_g + kidneys_g + other_visc_g

    lean_muscle_g = max(0.05 * m, m - adipose_g - bone_g - viscera_g)
    # Apply Mstn-/- skeletal muscle boost cleanly by rebalancing other_viscera slightly
    if is_mstn_lof and neo_blend > 0.3:
        shift = min(other_visc_g * 0.20, lean_muscle_g * 0.08)
        lean_muscle_g += shift
        other_visc_g -= shift
        viscera_g -= shift

    # Exact closure to total mass_g
    residual = m - (lean_muscle_g + adipose_g + bone_g + viscera_g)
    lean_muscle_g += residual

    # Kleiber's law BMR (Watts): BMR_W = 3.4 * (M_kg)^0.75 * age_factor
    # Mild metabolic decline (~15%) in late senescence
    m_kg = m / 1000.0
    age_met_factor = 1.0 - 0.15 * max(0.0, (rel_age - 0.55) / 0.45)
    bmr_w = 3.4 * (m_kg ** 0.75) * age_met_factor

    return {
        "lean_muscle_mass_g": lean_muscle_g,
        "adipose_mass_g": adipose_g,
        "bone_mass_g": bone_g,
        "visceral_organs_mass_g": viscera_g,
        "brain_mass_g": brain_g,
        "heart_mass_g": heart_g,
        "liver_mass_g": liver_g,
        "kidneys_mass_g": kidneys_g,
        "other_viscera_g": other_visc_g,
        "bmr_watts": bmr_w,
    }


def _stage_label_for_day(species_id: str, age_days: float, death_days: float) -> str:
    if age_days <= 0.5:
        return "Birth (Neonate)"
    if age_days >= death_days - 1e-6:
        return "End of Lifespan"
    if species_id == "mouse":
        if age_days < 13.5:
            return "Neonatal (Eyes Closed)"
        if age_days < 21.0:
            return "Pre-weaning Pup"
        if age_days < 42.0:
            return "Juvenile"
        if age_days < 180.0:
            return "Young Adult"
        if age_days < 540.0:
            return "Middle-Aged"
        return "Aged / Senescent"
    if age_days < 11.0:
        return "Neonatal Kit (Eyes Closed)"
    if age_days < 32.0:
        return "Pre-weaning Kit"
    if age_days < 150.0:
        return "Juvenile"
    if age_days < 730.0:
        return "Young Adult"
    if age_days < 2190.0:
        return "Middle-Aged"
    return "Aged / Senescent"


def simulate_organism_lifespan(
    *,
    species: str = "mouse",
    sex: str | None = None,
    environment: str | None = None,
    genotype: dict[str, str] | None = None,
    genome: MultiGenomeData | GenomeData | None = None,
    upstream_cell_factor: float | None = None,
    n_steps: int = 48,
    n_mc_samples: int = 80,
    seed: int = DEFAULT_SEED,
    keyframe_stride: int = 1,
    mesh_detail: str = "medium",
    control: RunControl | None = None,
    progress_cb: Callable[[float, str, str], None] | None = None,
) -> OrganismLifespanResult:
    """Simulate an organism's entire biological formation & aging from birth to death."""
    t_start = time.perf_counter()
    sp = str(species or "mouse").strip().lower()
    if sp not in _SPECIES_LIFESPAN_CFG:
        raise ValueError(f"Unsupported species {species!r}; choose from {tuple(_SPECIES_LIFESPAN_CFG)}")
    if n_steps < 8 or n_steps > 240:
        raise ValueError(f"n_steps must be between 8 and 240 (got {n_steps})")
    if keyframe_stride < 1:
        raise ValueError(f"keyframe_stride must be >= 1 (got {keyframe_stride})")

    cfg = _SPECIES_LIFESPAN_CFG[sp]
    sex_val = str(sex or cfg["default_sex"]).strip().lower()
    env_val = str(environment or cfg["default_env"]).strip().lower()
    geno_in = dict(genotype or {})

    if control is not None:
        control.check()
    if progress_cb is not None:
        progress_cb(0.02, "initializing", f"Calibrating {sp} ontogeny & Gompertz-Makeham hazard")

    # Evaluate anchor at min_model_age (0.5 mo) and at middle-aged reference to validate inputs & genotype
    def _eval_morph(age_mo: float, n_mc: int) -> Any:
        clamped = max(cfg["min_model_age_mo"], min(cfg["max_model_age_mo"], age_mo))
        if sp == "rabbit":
            return compute_rabbit_morphology(
                sex=sex_val,
                age_months=clamped,
                environment=env_val,
                genotype=geno_in,
                genome=genome,
                upstream_cell_factor=upstream_cell_factor,
                n_samples=n_mc,
                seed=seed,
            )
        if sp == "cat":
            return compute_cat_morphology(
                sex=sex_val,
                age_months=clamped,
                environment=env_val,
                genotype=geno_in,
                genome=genome,
                upstream_cell_factor=upstream_cell_factor,
                n_samples=n_mc,
                seed=seed,
            )
        if sp == "horse":
            return compute_horse_morphology(
                sex=sex_val,
                age_months=clamped,
                environment=env_val,
                genotype=geno_in,
                genome=genome,
                upstream_cell_factor=upstream_cell_factor,
                n_samples=n_mc,
                seed=seed,
            )
        if sp == "human":
            return compute_human_morphology(
                sex=sex_val,
                age_months=clamped,
                environment=env_val,
                genotype=geno_in,
                genome=genome,
                upstream_cell_factor=upstream_cell_factor,
                n_samples=n_mc,
                seed=seed,
            )
        return compute_mouse_morphology(
            sex=sex_val,
            age_months=clamped,
            environment=env_val,
            genotype=geno_in,
            genome=genome,
            upstream_cell_factor=upstream_cell_factor,
            n_samples=n_mc,
            seed=seed,
        )

    anchor_05 = _eval_morph(cfg["min_model_age_mo"], max(25, n_mc_samples))
    anchor_max = _eval_morph(cfg["max_model_age_mo"], max(25, n_mc_samples))
    resolved_geno = anchor_05.genotype_dict()

    rng = np.random.default_rng(int(seed) + 7919)
    h_mult = _compute_hazard_multiplier(sp, sex_val, env_val, resolved_geno)
    median_mo, death_mo = _sample_lifespan_months(
        cfg["gompertz_a"], cfg["gompertz_b"], cfg["makeham_c"], h_mult, rng
    )
    death_days = death_mo * DAYS_PER_MONTH

    # Time grid from day 0 -> death_days
    grid_days = _build_time_grid_days(death_days, n_steps, sp)

    birth_mass_base = float(cfg["birth_mass_g"].get(sex_val, next(iter(cfg["birth_mass_g"].values()))))
    birth_len_base = float(cfg["birth_length_mm"])
    # Mild locus effect on neonatal birth size (e.g. Ghr-/- or HMGA2 dw/+ slightly smaller at birth)
    birth_scale = 1.0
    if sp == "mouse" and resolved_geno.get("Ghr") == "hom_lof":
        birth_scale = 0.88
    elif sp == "rabbit" and resolved_geno.get("HMGA2") == "het":
        birth_scale = 0.84
    birth_mass = birth_mass_base * birth_scale
    birth_len = birth_len_base * (birth_scale ** (1.0 / 3.0))

    is_mstn_lof = (
        (sp == "mouse" and resolved_geno.get("Mstn") == "hom_lof")
        or (sp == "rabbit" and resolved_geno.get("MSTN") == "hom_lof")
    )

    frames: list[LifespanFrame] = []
    keyframes: list[dict[str, Any]] = []
    peak_mass = 0.0
    peak_age_mo = 0.0

    for idx, day in enumerate(grid_days):
        if control is not None:
            control.check()
        age_mo = float(day) / DAYS_PER_MONTH

        # Morphological evaluation across 3 regimes: neonatal (<0.5 mo), core model, extended senescence (>max mo)
        if age_mo < cfg["min_model_age_mo"]:
            u = age_mo / cfg["min_model_age_mo"]
            # Smooth Gompertz-like neonatal growth from birth_mass to 0.5 mo anchor
            u_m = u ** 1.35
            u_l = u ** 0.90
            mass_g = birth_mass * (1.0 - u_m) + anchor_05.body_mass_g.mean * u_m
            mass_std = max(0.08 * mass_g, anchor_05.body_mass_g.std * (0.15 + 0.85 * u_m))
            len_mm = birth_len * (1.0 - u_l) + anchor_05.body_length_mm.mean * u_l
            adip_frac = anchor_05.adiposity_fraction.mean
            geom = _scale_geometry_for_age(
                anchor_05.geometry_mean,
                mass_ratio=mass_g / max(anchor_05.body_mass_g.mean, 1e-6),
                length_ratio=len_mm / max(anchor_05.body_length_mm.mean, 1e-6),
                is_neonate=True,
            )
            kyph = geom.kyphosis_index
        elif age_mo <= cfg["max_model_age_mo"]:
            snap = _eval_morph(age_mo, max(20, n_mc_samples // 2))
            mass_g = snap.body_mass_g.mean
            mass_std = snap.body_mass_g.std
            len_mm = snap.body_length_mm.mean
            adip_frac = snap.adiposity_fraction.mean
            geom = snap.geometry_mean
            kyph = snap.kyphosis_index.mean
        else:
            # Gentle late-life senescence extension beyond max_model_age_mo
            over_frac = (age_mo - cfg["max_model_age_mo"]) / max(cfg["max_model_age_mo"], 1.0)
            mass_decay = max(0.76, 1.0 - 0.32 * over_frac)
            len_decay = max(0.93, 1.0 - 0.08 * over_frac)
            extra_kyph = min(0.14, 0.22 * over_frac)
            mass_g = anchor_max.body_mass_g.mean * mass_decay
            mass_std = anchor_max.body_mass_g.std * (1.0 + 0.25 * over_frac)
            len_mm = anchor_max.body_length_mm.mean * len_decay
            adip_frac = anchor_max.adiposity_fraction.mean * max(0.78, 1.0 - 0.25 * over_frac)
            geom = _scale_geometry_for_age(
                anchor_max.geometry_mean,
                mass_ratio=mass_decay,
                length_ratio=len_decay,
                extra_kyphosis=extra_kyph,
            )
            kyph = geom.kyphosis_index

        if mass_g > peak_mass:
            peak_mass = mass_g
            peak_age_mo = age_mo

        # Morphogenesis milestones
        fur_cov = 0.0 if day <= 0.2 else _sigmoid((day - cfg["fur_mid_day"]) * cfg["fur_slope"])
        eye_open = 0.0 if day < cfg["eye_mid_day"] - 2.0 else _sigmoid((day - cfg["eye_mid_day"]) * cfg["eye_slope"])
        ear_dev = 0.24 + 0.76 * _sigmoid((day - cfg["ear_mid_day"]) * 0.28)

        # Survival & hazard
        s_prob, h_val = _survival_and_hazard(
            age_mo, cfg["gompertz_a"], cfg["gompertz_b"], cfg["makeham_c"], h_mult
        )

        # Compartments & BMR
        comp = _compute_compartments_and_bmr(
            sp, float(day), death_days, mass_g, adip_frac, is_mstn_lof
        )

        reached = tuple(
            m_id for (m_id, _lbl, m_day, _desc) in cfg["milestones"] if day >= m_day - 1e-6
        )
        if idx == len(grid_days) - 1:
            reached = reached + ("natural_death",)

        # Build 3D mesh keyframe on stride, always including birth (0) and death (last)
        kf_idx: int | None = None
        mesh_area_mm2: float | None = None
        if idx == 0 or idx == len(grid_days) - 1 or (idx % keyframe_stride == 0):
            mesh = build_organism_mesh(
                geom,
                detail=mesh_detail,
                fur_coverage=fur_cov,
                eye_open_fraction=eye_open,
                ear_development=ear_dev,
            )
            mesh_area_mm2 = mesh.surface_area_mm2()
            kf_idx = len(keyframes)
            keyframes.append(mesh.to_dict(precision=2))

        phys = compute_organism_physiology(
            geom,
            species_id=sp,
            age_months=age_mo,
            sex=sex_val,
            environment=env_val,
            genotype=resolved_geno,
            adiposity_fraction=adip_frac,
            body_mass_std_g=mass_std,
            compartments=comp,
            mesh_surface_area_mm2=mesh_area_mm2,
            fur_coverage=fur_cov,
            ear_development=ear_dev,
        )

        frames.append(
            LifespanFrame(
                index=idx,
                age_days=float(day),
                age_months=age_mo,
                stage_label=_stage_label_for_day(sp, float(day), death_days),
                body_mass_g=mass_g,
                body_mass_std_g=mass_std,
                body_length_mm=len_mm,
                lean_muscle_mass_g=comp["lean_muscle_mass_g"],
                adipose_mass_g=comp["adipose_mass_g"],
                bone_mass_g=comp["bone_mass_g"],
                visceral_organs_mass_g=comp["visceral_organs_mass_g"],
                brain_mass_g=comp["brain_mass_g"],
                heart_mass_g=comp["heart_mass_g"],
                liver_mass_g=comp["liver_mass_g"],
                kidneys_mass_g=comp["kidneys_mass_g"],
                other_viscera_g=comp["other_viscera_g"],
                bmr_watts=comp["bmr_watts"],
                survival_probability=s_prob,
                mortality_hazard_per_month=h_val,
                kyphosis_index=kyph,
                fur_coverage=fur_cov,
                eye_open_fraction=eye_open,
                ear_development=ear_dev,
                milestones_reached=reached,
                keyframe_index=kf_idx,
                physiology=phys.to_dict(),
            )
        )

        if progress_cb is not None:
            frac = 0.05 + 0.90 * ((idx + 1) / len(grid_days))
            progress_cb(frac, "simulating", f"Day {day:.0f} ({age_mo:.1f} mo) · {frames[-1].stage_label}")

    # Build milestone summary list including simulated death
    ms_list = [
        LifespanMilestone(
            id=m_id,
            label=m_lbl,
            age_days=m_day,
            age_months=m_day / DAYS_PER_MONTH,
            description=m_desc,
            reached=True,
        )
        for (m_id, m_lbl, m_day, m_desc) in cfg["milestones"]
        if death_days >= m_day
    ]
    ms_list.append(
        LifespanMilestone(
            id="natural_death",
            label="Natural lifespan endpoint",
            age_days=death_days,
            age_months=death_mo,
            description=f"Sampled from Gompertz-Makeham survival curve (median {median_mo:.1f} mo)",
            reached=True,
        )
    )

    # Uncertainty signals
    mid_age_map = {"mouse": 12.0, "rabbit": 48.0, "cat": CAT_DEFAULT_AGE_MONTHS, "horse": HORSE_DEFAULT_AGE_MONTHS, "human": HUMAN_DEFAULT_AGE_MONTHS}
    ref_mid = _eval_morph(mid_age_map.get(sp, 12.0), max(25, n_mc_samples // 2))
    if sp == "rabbit":
        base_signals = build_rabbit_organism_signals(ref_mid, source="scale/organism_lifespan")
    elif sp == "cat":
        base_signals = build_cat_organism_signals(ref_mid, source="scale/organism_lifespan")
    elif sp == "horse":
        base_signals = build_horse_organism_signals(ref_mid, source="scale/organism_lifespan")
    elif sp == "human":
        base_signals = build_human_organism_signals(ref_mid, source="scale/organism_lifespan")
    else:
        base_signals = build_organism_signals(ref_mid, source="scale/organism_lifespan")
    lifespan_sig = UncertaintySignal(
        kind=SignalKind.MODEL_SCOPE_CAVEAT,
        value=0.40,
        raw=round(death_mo, 2),
        units="months (simulated lifespan)",
        source="scale/organism_lifespan",
        calibrated=False,
        details={
            "median_lifespan_months": round(median_mo, 2),
            "hazard_multiplier": round(h_mult, 4),
            "scope_caveat": LIFESPAN_SCOPE_CAVEAT,
        },
    )
    all_signals = tuple(s.to_dict() for s in (*base_signals, lifespan_sig))

    sim_id = f"{sp}_{sex_val}_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    runtime_s = time.perf_counter() - t_start

    if progress_cb is not None:
        progress_cb(0.98, "finalizing", f"Completed {len(frames)} frames ({len(keyframes)} 3D keyframes)")

    return OrganismLifespanResult(
        id=sim_id,
        created_at=datetime.now(UTC).isoformat(),
        species_id=sp,
        species=anchor_05.species,
        strain=anchor_05.strain,
        sex=sex_val,
        environment=env_val,
        genotype=tuple(sorted(resolved_geno.items())),
        coat_phenotype=anchor_05.coat_phenotype,
        seed=int(seed),
        n_steps=len(frames),
        n_mc_samples=int(n_mc_samples),
        hazard_multiplier=h_mult,
        median_lifespan_months=median_mo,
        simulated_lifespan_months=death_mo,
        simulated_lifespan_days=death_days,
        birth_mass_g=frames[0].body_mass_g,
        peak_mass_g=peak_mass,
        peak_mass_age_months=peak_age_mo,
        death_mass_g=frames[-1].body_mass_g,
        runtime_s=runtime_s,
        milestones=tuple(ms_list),
        frames=tuple(frames),
        keyframes=tuple(keyframes),
        uncertainty_signals=all_signals,
        provenance_notes=anchor_05.provenance_notes
        + (
            "Gompertz-Makeham mortality hazard h(t)=mult*(a*exp(b*t)+c) calibrated to published strain survival.",
            "Organ/bone/muscle/adipose allometry & Kleiber's law BMR = 3.4 * M_kg^0.75 * age_factor.",
        ),
        scope_caveat=LIFESPAN_SCOPE_CAVEAT,
    )


def save_lifespan_simulation(
    result: OrganismLifespanResult,
    destination: str | Path,
) -> Path:
    """Save a lifespan trajectory + 3D mesh keyframes as a gzipped JSON archive."""
    dest = Path(destination)
    if dest.suffix == ".gz" or dest.name.endswith(".lifespan.json.gz"):
        out_path = dest
        out_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        dest.mkdir(parents=True, exist_ok=True)
        out_path = dest / f"{result.id}.lifespan.json.gz"

    payload = result.to_dict()
    payload["saved_path"] = str(out_path)
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    with gzip.open(out_path, "wb", compresslevel=6) as fh:
        fh.write(raw)
    return out_path


def load_lifespan_simulation(path: str | Path) -> OrganismLifespanResult:
    """Load a saved .lifespan.json.gz (or plain .json) archive from disk."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Lifespan simulation file not found: {p}")
    if p.suffix == ".gz":
        with gzip.open(p, "rb") as fh:
            data = json.loads(fh.read().decode("utf-8"))
    else:
        data = json.loads(p.read_text(encoding="utf-8"))
    return OrganismLifespanResult.from_dict(data, saved_path=str(p))


def list_lifespan_simulations(directory: str | Path) -> list[dict[str, Any]]:
    """List saved lifespan simulation summaries in a directory, newest first."""
    d = Path(directory)
    if not d.exists():
        return []
    entries: list[dict[str, Any]] = []
    for p in sorted(d.glob("*.lifespan.json.gz"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            res = load_lifespan_simulation(p)
            summary = res.summary_dict()
            summary["file_size_bytes"] = p.stat().st_size
            summary["filename"] = p.name
            entries.append(summary)
        except Exception:
            continue
    return entries


def export_lifespan_frame_obj(result: OrganismLifespanResult, frame_index: int) -> str:
    """Export a saved lifespan simulation frame's 3D surface mesh as Wavefront .obj."""
    if not result.frames:
        raise ValueError("Simulation has no frames")
    idx = max(0, min(len(result.frames) - 1, int(frame_index)))
    frame = result.frames[idx]
    kf_idx = frame.keyframe_index
    if kf_idx is None:
        # Pick nearest keyframe
        best = min(
            (f for f in result.frames if f.keyframe_index is not None),
            key=lambda f: abs(f.index - idx),
        )
        kf_idx = int(best.keyframe_index or 0)
    kf = result.keyframes[kf_idx]
    pos = np.asarray(kf["positions"], dtype=np.float32).reshape(-1, 3)
    nrm = np.asarray(kf["normals"], dtype=np.float32).reshape(-1, 3)
    col = np.asarray(kf["colors"], dtype=np.float32).reshape(-1, 3)
    faces = np.asarray(kf["indices"], dtype=np.int32).reshape(-1, 3)
    mesh = OrganismSurfaceMesh(
        species_id=result.species_id,
        label=f"frame_{idx}_day_{int(round(frame.age_days))}",
        vertices=pos,
        normals=nrm,
        faces=faces,
        vertex_colors=col,
        whiskers=(),
        spine_points=(),
    )
    return mesh.to_obj()

def build_lifespan_frame_anatomy(
    result: OrganismLifespanResult,
    frame_index: int,
    *,
    detail: str = "medium",
) -> dict[str, Any]:
    """Build 3D internal organs & skeleton on-demand for a specific lifespan frame."""
    if not result.frames:
        raise ValueError("Lifespan simulation contains no frames")
    idx = max(0, min(len(result.frames) - 1, int(frame_index)))
    fr = result.frames[idx]
    sp = result.species_id
    cfg = _SPECIES_LIFESPAN_CFG[sp]
    geno = dict(result.genotype)
    age_mo = fr.age_months

    def _eval(a: float) -> Any:
        clamped = max(cfg["min_model_age_mo"], min(cfg["max_model_age_mo"], a))
        if sp == "rabbit":
            return compute_rabbit_morphology(
                sex=result.sex,
                age_months=clamped,
                environment=result.environment,
                genotype=geno,
                n_samples=20,
                seed=result.seed,
            )
        if sp == "cat":
            return compute_cat_morphology(
                sex=result.sex,
                age_months=clamped,
                environment=result.environment,
                genotype=geno,
                n_samples=20,
                seed=result.seed,
            )
        if sp == "horse":
            return compute_horse_morphology(
                sex=result.sex,
                age_months=clamped,
                environment=result.environment,
                genotype=geno,
                n_samples=20,
                seed=result.seed,
            )
        if sp == "human":
            return compute_human_morphology(
                sex=result.sex,
                age_months=clamped,
                environment=result.environment,
                genotype=geno,
                n_samples=20,
                seed=result.seed,
            )
        return compute_mouse_morphology(
            sex=result.sex,
            age_months=clamped,
            environment=result.environment,
            genotype=geno,
            n_samples=20,
            seed=result.seed,
        )

    if age_mo < cfg["min_model_age_mo"]:
        anchor = _eval(cfg["min_model_age_mo"])
        geom = _scale_geometry_for_age(
            anchor.geometry_mean,
            mass_ratio=fr.body_mass_g / max(anchor.body_mass_g.mean, 1e-6),
            length_ratio=fr.body_length_mm / max(anchor.body_length_mm.mean, 1e-6),
            is_neonate=True,
        )
    elif age_mo <= cfg["max_model_age_mo"]:
        geom = _eval(age_mo).geometry_mean
    else:
        anchor = _eval(cfg["max_model_age_mo"])
        geom = _scale_geometry_for_age(
            anchor.geometry_mean,
            mass_ratio=fr.body_mass_g / max(anchor.body_mass_g.mean, 1e-6),
            length_ratio=fr.body_length_mm / max(anchor.body_length_mm.mean, 1e-6),
            extra_kyphosis=max(0.0, fr.kyphosis_index - anchor.geometry_mean.kyphosis_index),
        )

    comp = {
        "lean_muscle_mass_g": fr.lean_muscle_mass_g,
        "adipose_mass_g": fr.adipose_mass_g,
        "bone_mass_g": fr.bone_mass_g,
        "visceral_organs_mass_g": fr.visceral_organs_mass_g,
        "brain_mass_g": fr.brain_mass_g,
        "heart_mass_g": fr.heart_mass_g,
        "liver_mass_g": fr.liver_mass_g,
        "kidneys_mass_g": fr.kidneys_mass_g,
        "other_viscera_g": fr.other_viscera_g,
        "bmr_watts": fr.bmr_watts,
    }
    phys = compute_organism_physiology(
        geom,
        species_id=sp,
        age_months=age_mo,
        sex=result.sex,
        environment=result.environment,
        genotype=geno,
        body_mass_std_g=fr.body_mass_std_g,
        compartments=comp,
        fur_coverage=fr.fur_coverage,
        ear_development=fr.ear_development,
    )
    anat = build_organism_anatomy(geom, phys, detail=detail)
    return {
        "frame_index": idx,
        "anatomy": anat.to_dict(precision=2),
        "physiology": phys.to_dict(),
    }

"""Compartmental allometric physiology & rigid-body biomechanics for Mouse & Rabbit.

Computes resting cardiovascular, respiratory, thermoregulatory, organ-mass/volume,
and musculoskeletal/locomotion estimates from the parametric 3D organism geometry,
age, sex, environment, and genotype.

Scientific scope caveat:
    All outputs are compartmental allometric and rigid-body biomechanical estimates
    grounded in mammalian scaling laws (Stahl, Kleiber, Meeh, Biewener). They are
    NOT computational fluid dynamics (CFD), finite-element tissue mechanics, or
    cellular electrophysiology simulations. Every readout includes +/- 1 sigma
    uncertainty bounds and explicit scope caveats.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..fidelity.signals import SignalKind, UncertaintySignal
from .organism import MouseMorphologyGeometry
from .organism_cat import CatMorphologyGeometry
from .organism_horse import HorseMorphologyGeometry
from .organism_human import HumanMorphologyGeometry
from .organism_rabbit import RabbitMorphologyGeometry

PHYSIOLOGY_SCOPE_CAVEAT = (
    "Compartmental allometric & rigid-body biomechanical estimates (Stahl, Kleiber, Meeh, "
    "Biewener scaling). Not CFD, finite-element tissue mechanics, or cellular electrophysiology."
)

DAYS_PER_MONTH = 30.4375
GRAVITY_M_S2 = 9.80665
OXYCALORIC_J_PER_ML_O2 = 20.1
MUSCLE_DENSITY_G_PER_CM3 = 1.06
SPECIFIC_TENSION_N_PER_CM2 = 26.0  # Mammalian skeletal muscle specific tension (~25-30 N/cm^2)

# Tissue densities (g / cm^3) for converting organ mass to anatomical 3D volume
ORGAN_DENSITY_G_CM3: dict[str, float] = {
    "brain": 1.04,
    "heart": 1.06,
    "lungs": 0.42,  # physiological aerated lung density
    "liver": 1.06,
    "gi_tract": 1.02,
    "kidneys": 1.05,
    "skeleton": 1.55,  # hydrated composite bone
}

_SPECIES_PHYS_CFG: dict[str, dict[str, float]] = {
    "mouse": {
        "ref_mass_g": 29.0,
        "ref_hr_bpm": 565.0,  # Adult C57BL/6J resting HR (~500-620 bpm)
        "ref_rr_bpm": 162.0,  # Adult mouse resting RR (~140-180 breaths/min)
        "blood_ml_per_kg": 72.0,  # ~70-78 mL/kg
        "sv_ml_per_g_heart": 0.215,  # ~0.032 mL stroke volume at 0.15 g heart
        "vent_equiv": 32.0,  # V_E / V_O2 (~30-35)
        "meeh_k": 9.8,  # BSA_cm2 = k * M_g^(2/3)
        "brain_adult_g": 0.45,
        "brain_half_day": 14.0,
        "gi_share_of_other_visc": 0.42,
        "extensor_muscle_frac": 0.058,  # Active bilateral hindlimb extensor fraction of lean mass
        "femur_frac": 0.34,
        "tibia_frac": 0.40,
        "hindfoot_frac": 0.26,
        "fascicle_to_femur": 0.56,
        "ema": 0.10,  # Effective mechanical advantage (Biewener)
        "moment_arm_to_femur": 0.14,
        "ref_lifespan_mo": 28.0,
        "bone_sf_scale": 6.4,
    },
    "rabbit": {
        "ref_mass_g": 3500.0,
        "ref_hr_bpm": 215.0,  # Adult NZW rabbit resting HR (~180-250 bpm)
        "ref_rr_bpm": 46.0,  # Adult rabbit resting RR (~35-60 breaths/min)
        "blood_ml_per_kg": 60.0,  # ~55-65 mL/kg
        "sv_ml_per_g_heart": 0.205,  # ~1.9-2.2 mL stroke volume at ~10 g heart
        "vent_equiv": 31.0,  # V_E / V_O2
        "meeh_k": 10.5,
        "brain_adult_g": 10.5,
        "brain_half_day": 30.0,
        "gi_share_of_other_visc": 0.62,  # Prominent hindgut cecum & GI tract in lagomorphs
        "extensor_muscle_frac": 0.095,
        "femur_frac": 0.33,
        "tibia_frac": 0.39,
        "hindfoot_frac": 0.28,
        "fascicle_to_femur": 0.42,
        "ema": 0.125,
        "moment_arm_to_femur": 0.15,
        "ref_lifespan_mo": 96.0,
        "bone_sf_scale": 4.2,
    },
    "cat": {
        "ref_mass_g": 4500.0,
        "ref_hr_bpm": 165.0,  # Adult Felis catus resting HR (~140-190 bpm)
        "ref_rr_bpm": 27.0,  # Adult cat resting RR (~22-32 breaths/min)
        "blood_ml_per_kg": 55.0,  # ~50-60 mL/kg feline blood volume
        "sv_ml_per_g_heart": 0.25,  # ~5 mL stroke volume at ~20 g heart
        "vent_equiv": 28.0,
        "meeh_k": 10.0,
        "brain_adult_g": 30.0,
        "brain_half_day": 45.0,
        "gi_share_of_other_visc": 0.42,  # Compact obligate-carnivore GI tract
        "extensor_muscle_frac": 0.140,
        "femur_frac": 0.36,
        "tibia_frac": 0.38,
        "hindfoot_frac": 0.26,
        "fascicle_to_femur": 0.32,
        "ema": 0.21,
        "moment_arm_to_femur": 0.16,
        "leap_power_mult": 1.60,  # Explosive feline fast-twitch vertical leap (~130-180 cm)
        "ref_lifespan_mo": 180.0,
        "bone_sf_scale": 4.6,
        "ref_fur_mm": 22.0,
        "base_insul": 0.68,
        "hr_bounds": (110.0, 240.0),
        "rr_bounds": (16.0, 55.0),
    },
    "horse": {
        "ref_mass_g": 500_000.0,
        "ref_hr_bpm": 38.0,  # Adult Equus caballus resting HR (~32-44 bpm)
        "ref_rr_bpm": 13.0,  # Adult horse resting RR (~10-16 breaths/min)
        "blood_ml_per_kg": 76.0,  # ~36-42 L equine blood volume (~76 mL/kg)
        "sv_ml_per_g_heart": 0.29,  # ~850-1000 mL stroke volume at ~3.2 kg equine heart
        "vent_equiv": 26.0,
        "meeh_k": 9.8,
        "brain_adult_g": 620.0,
        "brain_half_day": 90.0,
        "gi_share_of_other_visc": 0.70,  # Massive hindgut cecum & large colon
        "extensor_muscle_frac": 0.132,
        "femur_frac": 0.34,
        "tibia_frac": 0.34,
        "hindfoot_frac": 0.32,
        "fascicle_to_femur": 0.36,
        "ema": 0.26,
        "moment_arm_to_femur": 0.17,
        "leap_power_mult": 0.85,
        "ref_lifespan_mo": 300.0,
        "bone_sf_scale": 4.8,
        "ref_fur_mm": 14.0,
        "base_insul": 0.56,
        "hr_bounds": (24.0, 75.0),
        "rr_bounds": (7.0, 32.0),
    },
    "human": {
        "ref_mass_g": 72_000.0,
        "ref_hr_bpm": 70.0,  # Adult Homo sapiens resting HR (~65-75 bpm)
        "ref_rr_bpm": 14.5,  # Adult human resting RR (~12-16 breaths/min)
        "blood_ml_per_kg": 70.0,  # ~5.0 L blood volume
        "sv_ml_per_g_heart": 0.195,  # ~70 mL stroke volume at ~360 g heart
        "vent_equiv": 29.0,  # ~7.0 L/min minute ventilation, ~500 mL tidal volume
        "meeh_k": 10.6,
        "brain_adult_g": 1380.0,
        "brain_half_day": 240.0,
        "gi_share_of_other_visc": 0.48,
        "extensor_muscle_frac": 0.155,
        "femur_frac": 0.46,
        "tibia_frac": 0.42,
        "hindfoot_frac": 0.12,
        "fascicle_to_femur": 0.22,
        "ema": 0.38,
        "moment_arm_to_femur": 0.16,
        "leap_power_mult": 0.42,  # Adult standing vertical jump ~35-55 cm
        "ref_lifespan_mo": 960.0,
        "bone_sf_scale": 4.4,
        "ref_fur_mm": 14.0,
        "base_insul": 0.14,  # Sparse cutaneous body hair
        "hr_bounds": (45.0, 125.0),
        "rr_bounds": (9.0, 34.0),
    },
}


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


@dataclass(frozen=True)
class ScalarEstimate:
    """Point estimate with +/- 1 sigma uncertainty and units."""

    value: float
    std: float
    units: str

    def to_dict(self, digits: int = 3) -> dict[str, Any]:
        return {
            "value": round(self.value, digits),
            "std": round(self.std, digits),
            "units": self.units,
        }


@dataclass(frozen=True)
class OrganEstimate:
    """Allometric mass and volume estimate for a single internal organ or skeleton."""

    id: str
    label: str
    category: str  # "organ" | "skeleton"
    mass_g: float
    mass_std_g: float
    volume_cm3: float
    fraction_body_mass: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "category": self.category,
            "mass_g": round(self.mass_g, 4),
            "mass_std_g": round(self.mass_std_g, 4),
            "volume_cm3": round(self.volume_cm3, 4),
            "fraction_body_mass": round(self.fraction_body_mass, 5),
        }


@dataclass(frozen=True)
class OrganismPhysiology:
    """Complete compartmental physiology, organ breakdown, and biomechanics snapshot."""

    species_id: str
    age_months: float
    sex: str
    environment: str
    body_mass_g: float

    # Compartments (g)
    lean_muscle_mass_g: float
    adipose_mass_g: float
    bone_mass_g: float
    visceral_organs_mass_g: float

    # Cardiovascular
    heart_rate_bpm: ScalarEstimate
    stroke_volume_ml: ScalarEstimate
    cardiac_output_ml_min: ScalarEstimate
    blood_volume_ml: ScalarEstimate

    # Respiratory
    respiratory_rate_bpm: ScalarEstimate
    tidal_volume_ml: ScalarEstimate
    minute_ventilation_ml_min: ScalarEstimate
    o2_consumption_ml_min: ScalarEstimate

    # Thermoregulation & Energy
    bmr_watts: ScalarEstimate
    active_metabolic_rate_watts: ScalarEstimate
    body_surface_area_cm2: ScalarEstimate
    surface_area_to_volume_per_cm: ScalarEstimate
    coat_insulation_index: ScalarEstimate
    ear_surface_area_cm2: ScalarEstimate
    ear_surface_area_fraction: float

    # Musculoskeletal & Locomotion Biomechanics
    spine_length_mm: float
    femur_length_mm: float
    tibia_length_mm: float
    hindfoot_length_mm: float
    forelimb_length_mm: float
    com_longitudinal_fraction: float
    hindlimb_pcsa_cm2: ScalarEstimate
    peak_isometric_force_n: ScalarEstimate
    peak_joint_torque_nm: ScalarEstimate
    peak_ground_reaction_force_n: ScalarEstimate
    peak_grf_body_weights: ScalarEstimate
    estimated_jump_height_cm: ScalarEstimate
    takeoff_velocity_m_s: ScalarEstimate
    skeletal_safety_factor: ScalarEstimate

    # Organ breakdown
    organs: tuple[OrganEstimate, ...]

    # Provenance & scope
    bsa_source: str
    scope_caveat: str = PHYSIOLOGY_SCOPE_CAVEAT

    def organ_map(self) -> dict[str, OrganEstimate]:
        return {o.id: o for o in self.organs}

    def to_dict(self) -> dict[str, Any]:
        return {
            "species_id": self.species_id,
            "age_months": round(self.age_months, 3),
            "sex": self.sex,
            "environment": self.environment,
            "body_mass_g": round(self.body_mass_g, 3),
            "compartments_g": {
                "lean_muscle": round(self.lean_muscle_mass_g, 4),
                "adipose": round(self.adipose_mass_g, 4),
                "bone": round(self.bone_mass_g, 4),
                "viscera": round(self.visceral_organs_mass_g, 4),
            },
            "cardiovascular": {
                "heart_rate_bpm": self.heart_rate_bpm.to_dict(1),
                "stroke_volume_ml": self.stroke_volume_ml.to_dict(4),
                "cardiac_output_ml_min": self.cardiac_output_ml_min.to_dict(2),
                "blood_volume_ml": self.blood_volume_ml.to_dict(2),
            },
            "respiratory": {
                "respiratory_rate_bpm": self.respiratory_rate_bpm.to_dict(1),
                "tidal_volume_ml": self.tidal_volume_ml.to_dict(4),
                "minute_ventilation_ml_min": self.minute_ventilation_ml_min.to_dict(2),
                "o2_consumption_ml_min": self.o2_consumption_ml_min.to_dict(3),
            },
            "thermoregulation": {
                "bmr_watts": self.bmr_watts.to_dict(4),
                "active_metabolic_rate_watts": self.active_metabolic_rate_watts.to_dict(3),
                "body_surface_area_cm2": self.body_surface_area_cm2.to_dict(2),
                "surface_area_to_volume_per_cm": self.surface_area_to_volume_per_cm.to_dict(3),
                "coat_insulation_index": self.coat_insulation_index.to_dict(3),
                "ear_surface_area_cm2": self.ear_surface_area_cm2.to_dict(2),
                "ear_surface_area_fraction": round(self.ear_surface_area_fraction, 4),
                "bsa_source": self.bsa_source,
            },
            "biomechanics": {
                "segments_mm": {
                    "spine": round(self.spine_length_mm, 2),
                    "femur": round(self.femur_length_mm, 2),
                    "tibia": round(self.tibia_length_mm, 2),
                    "hindfoot": round(self.hindfoot_length_mm, 2),
                    "forelimb": round(self.forelimb_length_mm, 2),
                },
                "com_longitudinal_fraction": round(self.com_longitudinal_fraction, 3),
                "hindlimb_pcsa_cm2": self.hindlimb_pcsa_cm2.to_dict(3),
                "peak_isometric_force_n": self.peak_isometric_force_n.to_dict(2),
                "peak_joint_torque_nm": self.peak_joint_torque_nm.to_dict(4),
                "peak_ground_reaction_force_n": self.peak_ground_reaction_force_n.to_dict(2),
                "peak_grf_body_weights": self.peak_grf_body_weights.to_dict(2),
                "estimated_jump_height_cm": self.estimated_jump_height_cm.to_dict(2),
                "takeoff_velocity_m_s": self.takeoff_velocity_m_s.to_dict(3),
                "skeletal_safety_factor": self.skeletal_safety_factor.to_dict(2),
            },
            "organs": [o.to_dict() for o in self.organs],
            "scope_caveat": self.scope_caveat,
        }


def _estimate_compartments(
    species_id: str,
    age_days: float,
    mass_g: float,
    adiposity_fraction: float,
    is_mstn_lof: bool,
) -> dict[str, float]:
    """Consistent allometric tissue partition when lifespan compartments are not supplied."""
    cfg = _SPECIES_PHYS_CFG[species_id]
    m = max(0.5, float(mass_g))
    rel_age = min(1.0, age_days / max(cfg["ref_lifespan_mo"] * DAYS_PER_MONTH, 1.0))

    neo_blend = _sigmoid((age_days - 12.0) * 0.25)
    adip_f = 0.038 * (1.0 - neo_blend) + float(adiposity_fraction) * neo_blend
    if rel_age > 0.80:
        adip_f *= 1.0 - 0.14 * ((rel_age - 0.80) / 0.20)
    adip_f = max(0.025, min(0.62, adip_f))
    adipose_g = m * adip_f

    bone_f = 0.065 + 0.045 * _sigmoid((age_days - 18.0) * 0.12)
    if rel_age > 0.72:
        bone_f *= 1.0 - 0.10 * ((rel_age - 0.72) / 0.28)
    bone_g = m * bone_f

    brain_g = cfg["brain_adult_g"] * (0.22 + 0.78 * (age_days / (age_days + cfg["brain_half_day"])))
    brain_g = min(brain_g, m * 0.14)
    heart_g = 0.0058 * (m**0.98)
    liver_g = 0.056 * (m**0.89)
    kidneys_g = 0.018 * (m**0.86)
    other_visc_f = 0.18 - 0.05 * neo_blend
    other_visc_g = m * other_visc_f

    viscera_g = brain_g + heart_g + liver_g + kidneys_g + other_visc_g
    max_non_muscle = m * 0.86
    if adipose_g + bone_g + viscera_g > max_non_muscle:
        scale = max(0.25, min(1.0, (max_non_muscle - adipose_g) / max(bone_g + viscera_g, 1e-6)))
        bone_g *= scale
        brain_g *= scale
        heart_g *= scale
        liver_g *= scale
        kidneys_g *= scale
        other_visc_g *= scale
        viscera_g = brain_g + heart_g + liver_g + kidneys_g + other_visc_g

    lean_muscle_g = max(0.05 * m, m - adipose_g - bone_g - viscera_g)
    if is_mstn_lof and neo_blend > 0.3:
        shift = min(other_visc_g * 0.20, lean_muscle_g * 0.08)
        lean_muscle_g += shift
        other_visc_g -= shift
        viscera_g -= shift

    lean_muscle_g += m - (lean_muscle_g + adipose_g + bone_g + viscera_g)

    m_kg = m / 1000.0
    age_met_factor = 1.0 - 0.15 * max(0.0, (rel_age - 0.55) / 0.45)
    bmr_w = 3.4 * (m_kg**0.75) * age_met_factor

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


def _spine_arc_length_mm(spine_points: tuple[tuple[float, float, float], ...]) -> float:
    if len(spine_points) < 2:
        return 0.0
    arr = np.asarray(spine_points, dtype=np.float64)
    diffs = np.diff(arr, axis=0)
    return float(np.sum(np.linalg.norm(diffs, axis=1)))


def compute_organism_physiology(
    geom: (
        MouseMorphologyGeometry
        | RabbitMorphologyGeometry
        | CatMorphologyGeometry
        | HorseMorphologyGeometry
        | HumanMorphologyGeometry
    ),
    *,
    species_id: str | None = None,
    age_months: float = 12.0,
    sex: str = "male",
    environment: str = "standard_chow",
    genotype: dict[str, str] | None = None,
    adiposity_fraction: float | None = None,
    body_mass_std_g: float | None = None,
    compartments: dict[str, float] | None = None,
    mesh_surface_area_mm2: float | None = None,
    fur_coverage: float = 1.0,
    ear_development: float = 1.0,
) -> OrganismPhysiology:
    """Compute compartmental physiology, organ masses/volumes, and rigid-body biomechanics."""
    if species_id:
        sp = str(species_id).strip().lower()
    elif isinstance(geom, RabbitMorphologyGeometry):
        sp = "rabbit"
    elif isinstance(geom, CatMorphologyGeometry):
        sp = "cat"
    elif isinstance(geom, HorseMorphologyGeometry):
        sp = "horse"
    elif isinstance(geom, HumanMorphologyGeometry):
        sp = "human"
    else:
        sp = "mouse"
    if sp not in _SPECIES_PHYS_CFG:
        raise ValueError(f"Unsupported species_id {sp!r}; choose from {tuple(_SPECIES_PHYS_CFG)}")

    cfg = _SPECIES_PHYS_CFG[sp]
    geno = dict(genotype or {})
    age_mo = max(0.0, float(age_months))
    age_days = age_mo * DAYS_PER_MONTH
    rel_age = min(1.0, age_mo / max(cfg["ref_lifespan_mo"], 1.0))
    mass_g = max(0.5, float(geom.body_mass_g))
    mass_cv = (
        max(0.04, float(body_mass_std_g) / mass_g)
        if body_mass_std_g is not None and body_mass_std_g > 0
        else 0.10
    )

    is_mstn_lof = (
        (sp == "mouse" and geno.get("Mstn") == "hom_lof")
        or (sp == "rabbit" and geno.get("MSTN") == "hom_lof")
        or (sp in ("cat", "human") and geno.get("MSTN") == "-/-")
        or (sp == "horse" and geno.get("MSTN") == "C/C")
    )
    is_mstn_het = (
        (sp == "mouse" and geno.get("Mstn") == "het")
        or (sp == "rabbit" and geno.get("MSTN") == "het")
        or (sp in ("cat", "human") and geno.get("MSTN") == "+/-")
    )

    if compartments is None:
        adip_est = 0.22 if adiposity_fraction is None else float(adiposity_fraction)
        comp = _estimate_compartments(sp, age_days, mass_g, adip_est, is_mstn_lof)
    else:
        comp = dict(compartments)

    lean_g = float(comp["lean_muscle_mass_g"])
    adip_g = float(comp["adipose_mass_g"])
    bone_g = float(comp["bone_mass_g"])
    visc_g = float(comp["visceral_organs_mass_g"])
    brain_g = float(comp["brain_mass_g"])
    heart_g = float(comp["heart_mass_g"])
    liver_g = float(comp["liver_mass_g"])
    kidneys_g = float(comp["kidneys_mass_g"])
    other_visc_g = max(0.01 * mass_g, float(comp.get("other_viscera_g", visc_g * 0.4)))
    bmr_w = max(1e-4, float(comp["bmr_watts"]))

    # Partition lungs and GI tract cleanly out of other_viscera
    lungs_raw = 0.0078 * (mass_g**0.98)
    lungs_g = min(other_visc_g * 0.30, max(0.003 * mass_g, lungs_raw))
    rem_visc = max(0.005 * mass_g, other_visc_g - lungs_g)
    gi_g = rem_visc * cfg["gi_share_of_other_visc"]

    # Build OrganEstimate list
    def _mk_org(oid: str, lbl: str, cat: str, mg: float, cv_extra: float = 0.08) -> OrganEstimate:
        dens = ORGAN_DENSITY_G_CM3.get(oid, 1.05)
        cv = math.hypot(mass_cv, cv_extra)
        return OrganEstimate(
            id=oid,
            label=lbl,
            category=cat,
            mass_g=mg,
            mass_std_g=mg * cv,
            volume_cm3=mg / dens,
            fraction_body_mass=mg / mass_g,
        )

    gi_label = (
        "GI Tract & Cecum"
        if sp == "rabbit"
        else ("GI Tract & Large Colon" if sp == "horse" else "GI Tract")
    )
    organs = (
        _mk_org("brain", "Brain", "organ", brain_g, 0.06),
        _mk_org("heart", "Heart", "organ", heart_g, 0.09),
        _mk_org("lungs", "Lungs", "organ", lungs_g, 0.11),
        _mk_org("liver", "Liver", "organ", liver_g, 0.10),
        _mk_org("gi_tract", gi_label, "organ", gi_g, 0.14),
        _mk_org("kidneys", "Kidneys (pair)", "organ", kidneys_g, 0.10),
        _mk_org("skeleton", "Skeleton (bone)", "skeleton", bone_g, 0.09),
    )

    # ---------------- Cardiovascular ----------------
    # Neonatal autonomic immaturity -> adult peak -> mild aged bradycardia
    neo_hr = 0.80 + 0.20 * _sigmoid((age_days - 10.0) * 0.25)
    aged_hr = 1.0 - 0.08 * max(0.0, (rel_age - 0.60) / 0.40)
    env_hr = (
        0.94
        if "caloric" in environment
        else (1.03 if "high_fat" in environment or "high_energy" in environment else 1.0)
    )
    hr_bpm = cfg["ref_hr_bpm"] * ((mass_g / cfg["ref_mass_g"]) ** -0.25) * neo_hr * aged_hr * env_hr
    # Clamp within physiological mammalian envelope for neonates/dwarfs
    hr_min, hr_max = cfg.get("hr_bounds", (280.0, 780.0) if sp == "mouse" else (120.0, 340.0))
    hr_bpm = max(hr_min, min(hr_max, hr_bpm))

    sv_ml = max(
        1e-4, heart_g * cfg["sv_ml_per_g_heart"] * (1.0 - 0.08 * max(0.0, (rel_age - 0.65) / 0.35))
    )
    co_ml_min = hr_bpm * sv_ml
    # Adipose is less vascularized than lean mass
    lean_ratio = max(0.35, min(1.0, (mass_g - adip_g) / mass_g))
    blood_ml = (mass_g / 1000.0) * cfg["blood_ml_per_kg"] * (0.72 + 0.36 * lean_ratio)

    # ---------------- Respiratory ----------------
    o2_ml_min = bmr_w * 60.0 / OXYCALORIC_J_PER_ML_O2
    neo_rr = 0.85 + 0.15 * _sigmoid((age_days - 8.0) * 0.28)
    aged_rr = 1.0 - 0.06 * max(0.0, (rel_age - 0.65) / 0.35)
    rr_bpm = cfg["ref_rr_bpm"] * ((mass_g / cfg["ref_mass_g"]) ** -0.26) * neo_rr * aged_rr
    rr_min, rr_max = cfg.get("rr_bounds", (80.0, 260.0) if sp == "mouse" else (22.0, 95.0))
    rr_bpm = max(rr_min, min(rr_max, rr_bpm))

    ve_ml_min = o2_ml_min * cfg["vent_equiv"]
    tv_ml = ve_ml_min / max(rr_bpm, 1.0)

    # ---------------- Thermoregulation & Energy ----------------
    act_mult = 2.35
    if "caloric" in environment:
        act_mult = 2.10
    elif "high_fat" in environment or "high_energy" in environment:
        act_mult = 2.05
    act_mult *= 1.0 - 0.18 * max(0.0, (rel_age - 0.55) / 0.45)
    amr_w = bmr_w * max(1.4, act_mult)

    if mesh_surface_area_mm2 is not None and mesh_surface_area_mm2 > 0.0:
        bsa_cm2 = float(mesh_surface_area_mm2) / 100.0
        bsa_source = "3d_mesh"
    else:
        bsa_cm2 = cfg["meeh_k"] * (mass_g ** (2.0 / 3.0))
        bsa_source = "meeh_allometry"

    body_vol_cm3 = mass_g / 1.02
    sa_to_vol = bsa_cm2 / max(body_vol_cm3, 1e-4)

    fur_cov = max(0.0, min(1.0, float(fur_coverage)))
    fur_len = max(0.0, float(geom.fur_length_mm))
    fur_style = getattr(geom, "fur_style", "normal")
    style_mult = (
        1.18
        if fur_style in ("angora", "longhair")
        else (0.12 if fur_style == "hairless" else (0.78 if fur_style == "rex" else 1.0))
    )
    ref_fur = float(cfg.get("ref_fur_mm", 8.0 if sp == "mouse" else 28.0))
    base_insul = float(cfg.get("base_insul", 0.55 if sp == "mouse" else 0.72))
    coat_insul = 0.06 + base_insul * fur_cov * ((fur_len / max(ref_fur, 1.0)) ** 0.55) * style_mult

    ear_dev = max(0.20, min(1.0, float(ear_development)))
    # Both ears, both surfaces (vascular radiator)
    ear_area_one_side_mm2 = (math.pi / 4.0) * geom.ear_length_mm * geom.ear_width_mm * (ear_dev**2)
    ear_sa_cm2 = (4.0 * ear_area_one_side_mm2) / 100.0
    ear_sa_frac = min(0.35, ear_sa_cm2 / max(bsa_cm2, 1e-4))

    # ---------------- Musculoskeletal & Locomotion Biomechanics ----------------
    spine_mm = _spine_arc_length_mm(geom.spine_points)
    if spine_mm <= 1e-3:
        spine_mm = float(geom.torso_length_mm + geom.head_length_mm * 0.5)
    hind_mm = max(1.0, float(geom.hindlimb_length_mm))
    femur_mm = hind_mm * cfg["femur_frac"]
    tibia_mm = hind_mm * cfg["tibia_frac"]
    hindfoot_mm = hind_mm * cfg["hindfoot_frac"]
    forelimb_mm = max(1.0, float(geom.forelimb_length_mm))

    # Center of mass longitudinal fraction (0 = rump, 1 = snout)
    neo_head_shift = 0.05 * (1.0 - _sigmoid((age_days - 15.0) * 0.20))
    com_frac = (0.47 if sp == "mouse" else 0.44) + neo_head_shift - (0.015 if is_mstn_lof else 0.0)
    com_frac = max(0.35, min(0.60, com_frac))

    # Bilateral hindlimb extensor PCSA (cm^2)
    ext_mass_g = lean_g * cfg["extensor_muscle_frac"]
    mstn_pack = 1.22 if is_mstn_lof else (1.08 if is_mstn_het else 1.0)
    aged_muscle_qual = 1.0 - 0.16 * max(0.0, (rel_age - 0.60) / 0.40)
    fascicle_cm = max(0.12, (femur_mm / 10.0) * cfg["fascicle_to_femur"])
    pcsa_cm2 = (ext_mass_g / (MUSCLE_DENSITY_G_PER_CM3 * fascicle_cm)) * mstn_pack

    peak_iso_force_n = pcsa_cm2 * SPECIFIC_TENSION_N_PER_CM2 * aged_muscle_qual
    moment_arm_m = (femur_mm / 1000.0) * cfg["moment_arm_to_femur"]
    peak_torque_nm = peak_iso_force_n * moment_arm_m

    # Dynamic ground-reaction force during push-off (force-velocity ~0.58 * isometric * EMA)
    neo_motor = 0.25 + 0.75 * _sigmoid((age_days - 14.0) * 0.24)
    peak_grf_n = peak_iso_force_n * cfg["ema"] * 0.58 * neo_motor
    body_weight_n = (mass_g / 1000.0) * GRAVITY_M_S2
    peak_grf_bw = peak_grf_n / max(body_weight_n, 1e-6)

    # Work-energy vertical jump / hop estimate over hindlimb + spine extension stroke
    stroke_m = (0.62 * hind_mm + 0.28 * geom.torso_length_mm) / 1000.0
    avg_grf_n = peak_grf_n * 0.58
    net_force_n = max(0.0, avg_grf_n - body_weight_n)
    actn3_mult = (
        1.10 if (sp == "human" and geno.get("ACTN3") == "R/R") else (0.90 if (sp == "human" and geno.get("ACTN3") == "X/X") else 1.0)
    )
    transfer_eff = 0.82 * neo_motor * float(cfg.get("leap_power_mult", 1.0)) * actn3_mult
    jump_h_m = (net_force_n * stroke_m * transfer_eff) / max(body_weight_n, 1e-6)
    jump_h_cm = max(0.0, jump_h_m * 100.0)
    takeoff_v_ms = math.sqrt(2.0 * GRAVITY_M_S2 * max(0.0, jump_h_m))

    # Skeletal load-to-strength safety factor (declines with kyphosis & osteopenia)
    bone_frac = bone_g / mass_g
    kyph_penalty = max(0.65, 1.0 - max(0.0, geom.kyphosis_index - 0.14) * 1.15)
    aged_bone_qual = 1.0 - 0.18 * max(0.0, (rel_age - 0.60) / 0.40)
    # Yield capacity scales with bone mass fraction relative to peak dynamic load (in BW)
    safety_factor = (
        cfg["bone_sf_scale"]
        * (bone_frac / 0.105)
        * (4.5 / max(1.5, peak_grf_bw))
        * kyph_penalty
        * aged_bone_qual
    )
    safety_factor = max(1.1, min(9.5, safety_factor))

    def _est(val: float, rel_unc: float, units: str) -> ScalarEstimate:
        return ScalarEstimate(
            value=val, std=abs(val) * math.hypot(rel_unc, mass_cv * 0.6), units=units
        )

    return OrganismPhysiology(
        species_id=sp,
        age_months=age_mo,
        sex=sex,
        environment=environment,
        body_mass_g=mass_g,
        lean_muscle_mass_g=lean_g,
        adipose_mass_g=adip_g,
        bone_mass_g=bone_g,
        visceral_organs_mass_g=visc_g,
        heart_rate_bpm=_est(hr_bpm, 0.08, "bpm"),
        stroke_volume_ml=_est(sv_ml, 0.12, "mL"),
        cardiac_output_ml_min=_est(co_ml_min, 0.14, "mL/min"),
        blood_volume_ml=_est(blood_ml, 0.09, "mL"),
        respiratory_rate_bpm=_est(rr_bpm, 0.10, "breaths/min"),
        tidal_volume_ml=_est(tv_ml, 0.13, "mL"),
        minute_ventilation_ml_min=_est(ve_ml_min, 0.14, "mL/min"),
        o2_consumption_ml_min=_est(o2_ml_min, 0.11, "mL O2/min"),
        bmr_watts=_est(bmr_w, 0.10, "W"),
        active_metabolic_rate_watts=_est(amr_w, 0.16, "W"),
        body_surface_area_cm2=_est(bsa_cm2, 0.07, "cm^2"),
        surface_area_to_volume_per_cm=_est(sa_to_vol, 0.07, "cm^-1"),
        coat_insulation_index=_est(coat_insul, 0.12, "index"),
        ear_surface_area_cm2=_est(ear_sa_cm2, 0.09, "cm^2"),
        ear_surface_area_fraction=ear_sa_frac,
        spine_length_mm=spine_mm,
        femur_length_mm=femur_mm,
        tibia_length_mm=tibia_mm,
        hindfoot_length_mm=hindfoot_mm,
        forelimb_length_mm=forelimb_mm,
        com_longitudinal_fraction=com_frac,
        hindlimb_pcsa_cm2=_est(pcsa_cm2, 0.15, "cm^2"),
        peak_isometric_force_n=_est(peak_iso_force_n, 0.18, "N"),
        peak_joint_torque_nm=_est(peak_torque_nm, 0.18, "N*m"),
        peak_ground_reaction_force_n=_est(peak_grf_n, 0.19, "N"),
        peak_grf_body_weights=_est(peak_grf_bw, 0.19, "x BW"),
        estimated_jump_height_cm=_est(jump_h_cm, 0.22, "cm"),
        takeoff_velocity_m_s=_est(takeoff_v_ms, 0.13, "m/s"),
        skeletal_safety_factor=_est(safety_factor, 0.20, "x yield"),
        organs=organs,
        bsa_source=bsa_source,
        scope_caveat=PHYSIOLOGY_SCOPE_CAVEAT,
    )


def build_physiology_signals(
    phys: OrganismPhysiology,
    *,
    source: str = "scale/organism/physiology",
) -> list[UncertaintySignal]:
    """Emit structured UncertaintySignal for compartmental allometry & biomechanics scope."""
    return [
        UncertaintySignal(
            kind=SignalKind.MODEL_SCOPE_CAVEAT,
            value=0.40,
            raw=0.40,
            units="compartmental allometry & rigid-body approximation",
            source=source,
            calibrated=False,
            details={
                "species_id": phys.species_id,
                "bsa_source": phys.bsa_source,
                "scope_caveat": phys.scope_caveat,
            },
        ),
    ]

"""Educational in-silico computational oncology & PK/PD simulation for the Organism scale.

Strictly computational: coupled ordinary differential equations (ODEs) for a
two-subclone (drug-sensitive + drug-resistant) tumor, a normalized immune
effector compartment, and an allometrically scaled one-compartment oral
pharmacokinetic (PK) model driving a Hill-type pharmacodynamic (PD) kill term.

Nothing in this module describes, simulates, or guides wet-lab work, viral
vector preparation, or biological payload assembly. Drug presets carry only
illustrative computational PK/PD parameters. Outputs are educational model
behavior, NOT clinical predictions, NOT medical advice, and NOT dosing guidance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

SUPPORTED_SPECIES = ("mouse", "rabbit", "cat", "horse", "human")

ONCOLOGY_SCOPE_CAVEAT = (
    "Educational in-silico ODE + PK/PD model: Gompertz two-subclone tumor growth, a normalized "
    "immune effector compartment, and textbook allometric plasma pharmacokinetics "
    "(CL ∝ M^0.75, Vd ∝ M^1.0, t½ ∝ M^0.25) with illustrative drug parameters. Not a clinical "
    "prediction, not medical advice, not dosing guidance, and not a wet-lab protocol."
)

# Reference adult body masses (kg) used only as a fallback; simulations use the
# species morphology model's actual body mass.
REFERENCE_BODY_MASS_KG: dict[str, float] = {
    "mouse": 0.025,
    "rabbit": 4.0,
    "cat": 4.5,
    "horse": 500.0,
    "human": 70.0,
}
HUMAN_REF_MASS_KG = 70.0

# Anatomy group ids that exist in organism_anatomy.py for all five species.
ANATOMY_ORGAN_IDS = (
    "skeleton",
    "ribcage",
    "brain",
    "heart",
    "lungs",
    "liver",
    "gi_tract",
    "kidneys",
)


# ---------------------------------------------------------------------------
# Presets
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CancerPreset:
    id: str
    label: str
    category: str  # "solid" | "hematologic"
    target_organ: str  # anatomy group id (present in all 5 species)
    genome_region: str  # genome-tree organ/region tag
    drivers: tuple[str, ...]
    growth_rate_per_day: float
    immune_susceptibility: float
    default_initial_volume_mm3: float
    description: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "category": self.category,
            "target_organ": self.target_organ,
            "genome_region": self.genome_region,
            "drivers": list(self.drivers),
            "growth_rate_per_day": self.growth_rate_per_day,
            "immune_susceptibility": self.immune_susceptibility,
            "default_initial_volume_mm3": self.default_initial_volume_mm3,
            "description": self.description,
        }


CANCER_PRESETS: dict[str, CancerPreset] = {
    c.id: c
    for c in (
        CancerPreset(
            "nsclc_egfr",
            "Non-Small Cell Lung Carcinoma (EGFR)",
            "solid",
            "lungs",
            "lungs",
            ("EGFR",),
            0.034,
            0.8,
            500.0,
            "Solid lung adenocarcinoma preset with an activating EGFR driver.",
        ),
        CancerPreset(
            "melanoma_braf",
            "Cutaneous / Visceral Melanoma (BRAF V600E)",
            "solid",
            "liver",
            "coat",
            ("BRAF",),
            0.042,
            1.3,
            400.0,
            "Melanoma preset (BRAF V600E). Cutaneous origin is linked to the coat/skin region in "
            "the genome tree; the 3D lesion is anchored in the liver anatomy group as a visceral "
            "melanoma site.",
        ),
        CancerPreset(
            "gi_kras_g12c",
            "Pancreatic / GI Carcinoma (KRAS G12C)",
            "solid",
            "gi_tract",
            "gi_tract",
            ("KRAS",),
            0.036,
            0.6,
            450.0,
            "Solid gastrointestinal / pancreatic carcinoma preset with a KRAS G12C driver.",
        ),
        CancerPreset(
            "hcc_liver",
            "Hepatocellular Carcinoma (TP53 / CTNNB1)",
            "solid",
            "liver",
            "liver",
            ("TP53", "CTNNB1"),
            0.032,
            0.7,
            600.0,
            "Primary liver carcinoma preset with TP53 and CTNNB1 drivers.",
        ),
        CancerPreset(
            "dlbcl_ezh2_bcl2",
            "Diffuse Large B-Cell Lymphoma (EZH2 / BCL2)",
            "hematologic",
            "heart",
            "heart",
            ("EZH2", "BCL2"),
            0.050,
            1.0,
            800.0,
            "Systemic hematologic lymphoma preset (EZH2, BCL2). Modeled as circulating tumor "
            "burden anchored to the heart / cardiovascular anatomy group (no spleen mesh exists).",
        ),
    )
}


@dataclass(frozen=True)
class DrugPreset:
    id: str
    label: str
    drug_class: str
    targets: tuple[str, ...]
    molecular_weight: float
    cl_human_l_h: float
    vd_human_l: float
    ka_per_h: float
    bioavailability: float
    ec50_matched_uM: float
    off_target_ec50_multiplier: float
    emax_per_day: float
    hill: float
    resistant_ic50_fold: float
    mtd_mg_kg: float
    default_dose_mg_kg: float
    default_interval_h: float
    immune_suppression: float
    broad_spectrum: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "drug_class": self.drug_class,
            "targets": list(self.targets),
            "molecular_weight": self.molecular_weight,
            "cl_human_l_h": self.cl_human_l_h,
            "vd_human_l": self.vd_human_l,
            "ka_per_h": self.ka_per_h,
            "bioavailability": self.bioavailability,
            "ec50_uM": self.ec50_matched_uM,
            "off_target_ec50_multiplier": self.off_target_ec50_multiplier,
            "emax_per_day": self.emax_per_day,
            "hill": self.hill,
            "resistant_ic50_fold": self.resistant_ic50_fold,
            "mtd_mg_kg": self.mtd_mg_kg,
            "default_dose_mg_kg": self.default_dose_mg_kg,
            "default_interval_h": self.default_interval_h,
            "immune_suppression": self.immune_suppression,
            "broad_spectrum": self.broad_spectrum,
        }


DRUG_PRESETS: dict[str, DrugPreset] = {
    d.id: d
    for d in (
        DrugPreset(
            "none", "Untreated control (no drug)", "control", (), 1.0, 1.0, 1.0, 1.0, 0.0,
            1.0, 1.0, 0.0, 1.0, 1.0, 1e9, 0.0, 24.0, 0.0,
        ),
        DrugPreset(
            "egfr_tki", "EGFR TKI (osimertinib-class)", "targeted_tki", ("EGFR",),
            499.6, 14.2, 986.0, 0.5, 0.70, 0.015, 5000.0, 0.75, 1.6, 40.0, 6.0, 1.1, 24.0, 0.05,
        ),
        DrugPreset(
            "braf_inhibitor", "BRAF V600E inhibitor (vemurafenib/dabrafenib-class)",
            "targeted_kinase", ("BRAF",),
            489.9, 31.0, 106.0, 0.6, 0.64, 0.030, 5000.0, 0.80, 1.5, 30.0, 30.0, 15.0, 12.0, 0.05,
        ),
        DrugPreset(
            "kras_g12c_inhibitor", "KRAS G12C inhibitor (sotorasib-class)", "targeted_ras",
            ("KRAS",),
            560.6, 26.0, 211.0, 0.8, 0.50, 0.020, 5000.0, 0.75, 1.4, 35.0, 30.0, 15.0, 24.0, 0.05,
        ),
        DrugPreset(
            "bcl2_inhibitor", "BCL-2 inhibitor (venetoclax-class)", "targeted_bh3", ("BCL2",),
            868.4, 15.0, 256.0, 0.4, 0.50, 0.010, 5000.0, 0.85, 1.3, 25.0, 12.0, 6.0, 24.0, 0.10,
        ),
        DrugPreset(
            "ezh2_inhibitor", "EZH2 inhibitor (tazemetostat-class)", "targeted_epigenetic",
            ("EZH2",),
            572.7, 60.0, 1230.0, 0.9, 0.33, 0.050, 5000.0, 0.60, 1.2, 20.0, 40.0, 20.0, 12.0, 0.05,
        ),
        DrugPreset(
            "cytotoxic_chemo", "Broad-spectrum cytotoxic comparator", "cytotoxic", (),
            543.5, 40.0, 700.0, 1.2, 0.60, 0.030, 1.0, 0.55, 1.1, 6.0, 2.5, 1.5, 168.0, 0.55,
            broad_spectrum=True,
        ),
    )
}

MATCHED_DRUG_FOR_CANCER: dict[str, str] = {
    "nsclc_egfr": "egfr_tki",
    "melanoma_braf": "braf_inhibitor",
    "gi_kras_g12c": "kras_g12c_inhibitor",
    "hcc_liver": "cytotoxic_chemo",
    "dlbcl_ezh2_bcl2": "bcl2_inhibitor",
}


# ---------------------------------------------------------------------------
# Species context (body mass + anatomy) from the existing organism models
# ---------------------------------------------------------------------------


def _species_morphology(
    species: str,
    *,
    genotype: dict[str, str] | None,
    sex: str | None,
    age_months: float | None,
    environment: str | None,
) -> Any:
    from .organism import compute_mouse_morphology
    from .organism_cat import compute_cat_morphology
    from .organism_horse import compute_horse_morphology
    from .organism_human import compute_human_morphology
    from .organism_rabbit import compute_rabbit_morphology

    fn = {
        "mouse": (compute_mouse_morphology, "male", None, None),
        "rabbit": (compute_rabbit_morphology, "female", None, None),
        "cat": (compute_cat_morphology, "male", None, None),
        "horse": (compute_horse_morphology, "male", None, None),
        "human": (compute_human_morphology, "male", None, None),
    }[species]
    kwargs: dict[str, Any] = {"genotype": genotype, "n_samples": 16}
    if sex:
        kwargs["sex"] = sex
    if age_months is not None:
        kwargs["age_months"] = float(age_months)
    if environment:
        kwargs["environment"] = environment
    return fn[0](**kwargs)


@dataclass
class SpeciesContext:
    species: str
    body_mass_g: float
    sex: str
    age_months: float
    organs: dict[str, dict[str, Any]]


def build_species_context(
    species: str,
    *,
    genotype: dict[str, str] | None = None,
    sex: str | None = None,
    age_months: float | None = None,
    environment: str | None = None,
) -> SpeciesContext:
    """Resolve body mass and 3D anatomy organ groups for a species from the organism models."""
    from .organism_anatomy import build_organism_anatomy
    from .organism_physiology import compute_organism_physiology

    sp = str(species or "mouse").strip().lower()
    if sp not in SUPPORTED_SPECIES:
        raise ValueError(f"Unsupported organism species {species!r}; choose from {SUPPORTED_SPECIES}")
    data = _species_morphology(
        sp, genotype=genotype, sex=sex, age_months=age_months, environment=environment
    )
    geom = data.geometry_mean
    phys = compute_organism_physiology(
        geom,
        species_id=sp,
        age_months=data.age_months,
        sex=data.sex,
        environment=data.environment,
        genotype=data.genotype_dict(),
    )
    anat = build_organism_anatomy(geom, phys, detail="medium")
    organs: dict[str, dict[str, Any]] = {}
    for g in anat.groups:
        v = np.asarray(g.verts, dtype=float).reshape(-1, 3)
        organs[g.id] = {
            "id": g.id,
            "label": g.label,
            "mass_g": float(g.mass_g),
            "volume_cm3": float(g.volume_cm3),
            "pivot": [float(x) for x in g.pivot],
            "bbox_min": [float(x) for x in v.min(axis=0)],
            "bbox_max": [float(x) for x in v.max(axis=0)],
        }
    return SpeciesContext(
        species=sp,
        body_mass_g=float(phys.body_mass_g),
        sex=str(data.sex),
        age_months=float(data.age_months),
        organs=organs,
    )


# ---------------------------------------------------------------------------
# Allometric PK
# ---------------------------------------------------------------------------


def scale_pk(drug: DrugPreset, body_mass_kg: float) -> dict[str, float]:
    """Scale human reference PK to a species body mass with standard allometric exponents."""
    m = max(1e-4, float(body_mass_kg))
    ratio = m / HUMAN_REF_MASS_KG
    cl = drug.cl_human_l_h * ratio**0.75
    vd = drug.vd_human_l * ratio**1.0
    ke = cl / vd if vd > 0 else 0.0
    # Absorption rate scales weakly with the inverse physiological time (∝ M^-0.25)
    ka = drug.ka_per_h * ratio**-0.25
    thalf = math.log(2.0) / ke if ke > 0 else float("inf")
    return {
        "body_mass_kg": m,
        "mass_ratio_to_human": ratio,
        "cl_l_h": cl,
        "vd_l": vd,
        "ke_per_h": ke,
        "ka_per_h": ka,
        "half_life_h": thalf,
        "cl_ml_h_per_kg": cl * 1000.0 / m,
    }


def _oral_unit_conc_uM(
    t_h: np.ndarray, dose_mg: float, pk: dict[str, float], drug: DrugPreset
) -> np.ndarray:
    """Plasma concentration (µM) from a single oral dose given at t=0."""
    ka = pk["ka_per_h"]
    ke = pk["ke_per_h"]
    vd = pk["vd_l"]
    t = np.maximum(t_h, 0.0)
    f_dose = drug.bioavailability * dose_mg
    if abs(ka - ke) < 1e-9:
        c_mg_l = f_dose / vd * ke * t * np.exp(-ke * t)
    else:
        c_mg_l = f_dose / vd * ka / (ka - ke) * (np.exp(-ke * t) - np.exp(-ka * t))
    c_mg_l = np.where(t_h >= 0.0, c_mg_l, 0.0)
    return np.maximum(c_mg_l, 0.0) * 1000.0 / drug.molecular_weight


def dose_times_h(
    start_day: float, duration_days: float, interval_h: float, horizon_days: float
) -> list[float]:
    if duration_days <= 0 or interval_h <= 0:
        return []
    t0 = start_day * 24.0
    t_end = min(horizon_days, start_day + duration_days) * 24.0
    out: list[float] = []
    k = 0
    while True:
        t = t0 + k * interval_h
        if t >= t_end - 1e-9:
            break
        out.append(t)
        k += 1
        if k > 20000:
            break
    return out


def plasma_concentration_uM(
    t_h: np.ndarray,
    doses_h: list[float],
    dose_mg: float,
    pk: dict[str, float],
    drug: DrugPreset,
) -> np.ndarray:
    c = np.zeros_like(t_h, dtype=float)
    for td in doses_h:
        c += _oral_unit_conc_uM(t_h - td, dose_mg, pk, drug)
    return c


# ---------------------------------------------------------------------------
# Coupled tumor + immune ODE (RK4)
# ---------------------------------------------------------------------------


def _hill(c: float, ec50: float, h: float) -> float:
    if c <= 0.0 or ec50 <= 0.0:
        return 0.0
    ch = c**h
    return ch / (ec50**h + ch)


def _sphere_diameter_mm(volume_mm3: float) -> float:
    v = max(float(volume_mm3), 0.0)
    return (6.0 * v / math.pi) ** (1.0 / 3.0)


def _recist_like(baseline_d: float, best_d: float, final_d: float) -> str:
    if baseline_d <= 0:
        return "SD"
    best_change = (best_d - baseline_d) / baseline_d
    final_change = (final_d - baseline_d) / baseline_d
    if final_change >= 0.20 and best_change > -0.30:
        return "PD"
    if best_d < 0.05 * baseline_d or best_d < 0.5:
        return "CR"
    if best_change <= -0.30:
        # Regrowth after response counts as progression at the end
        if final_d >= 1.2 * best_d and final_change >= 0.20:
            return "PD"
        return "PR"
    if final_change >= 0.20:
        return "PD"
    return "SD"


# ---------------------------------------------------------------------------
# Lesion placement
# ---------------------------------------------------------------------------


def place_lesion_3d(
    organ: dict[str, Any],
    *,
    baseline_volume_mm3: float,
    nadir_volume_mm3: float,
    final_volume_mm3: float,
    cancer: CancerPreset,
) -> dict[str, Any]:
    bmin = np.asarray(organ["bbox_min"], dtype=float)
    bmax = np.asarray(organ["bbox_max"], dtype=float)
    center = np.asarray(organ["pivot"], dtype=float)
    center = np.minimum(np.maximum(center, bmin), bmax)
    # Keep the lesion inside the organ bounding envelope
    margin = np.minimum(center - bmin, bmax - center)
    max_r = float(max(0.05, 0.85 * np.min(np.maximum(margin, 0.0))))
    if max_r <= 0.05:
        center = (bmin + bmax) / 2.0
        margin = (bmax - bmin) / 2.0
        max_r = float(max(0.05, 0.85 * np.min(margin)))

    def r_of(v: float) -> float:
        return (3.0 * max(v, 0.0) / (4.0 * math.pi)) ** (1.0 / 3.0)

    rb, rn, rf = r_of(baseline_volume_mm3), r_of(nadir_volume_mm3), r_of(final_volume_mm3)
    # Scale radii so the largest displayed lesion fits inside the organ envelope,
    # preserving relative sizes.
    r_big = max(rb, rn, rf, 1e-9)
    fit = min(1.0, max_r / r_big) if r_big > max_r else 1.0
    # Also keep tiny lesions visible: enforce a minimum display radius for baseline
    disp_scale = fit
    if rb * disp_scale < 0.18 * max_r and rb > 0:
        disp_scale = min(1.0, 0.18 * max_r / rb) if rb * fit < 0.18 * max_r else fit
        if max(rb, rf, rn) * disp_scale > max_r:
            disp_scale = max_r / max(rb, rf, rn)
    axes_ratio = [1.0, 0.85, 0.9]
    return {
        "target_organ": organ["id"],
        "organ_label": organ["label"],
        "center_mm": [round(float(x), 3) for x in center],
        "axes_ratio": axes_ratio,
        "baseline_radius_mm": round(rb * disp_scale, 4),
        "nadir_radius_mm": round(rn * disp_scale, 4),
        "final_radius_mm": round(rf * disp_scale, 4),
        "physical_baseline_radius_mm": round(rb, 4),
        "physical_nadir_radius_mm": round(rn, 4),
        "physical_final_radius_mm": round(rf, 4),
        "display_scale": round(disp_scale, 6),
        "max_radius_mm": round(max_r, 4),
        "organ_bbox_min_mm": [round(float(x), 3) for x in bmin],
        "organ_bbox_max_mm": [round(float(x), 3) for x in bmax],
        "color": [0.98, 0.25, 0.55],
        "note": (
            "Lesion ellipsoid placed at the organ pivot in the organism anatomy frame "
            "(+X anterior, +Y dorsal, +Z right; mm). Display radii are clamped to the organ "
            "envelope; physical radii are the equivalent-sphere radii of the simulated volume."
        ),
        "cancer_id": cancer.id,
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


DRIVER_SYMBOLS: dict[str, dict[str, str]] = {
    "mouse": {"EGFR": "Egfr", "BRAF": "Braf", "KRAS": "Kras", "TP53": "Trp53", "CTNNB1": "Ctnnb1", "EZH2": "Ezh2", "BCL2": "Bcl2"},
}


def driver_symbols_for(species: str, drivers: tuple[str, ...] | list[str]) -> list[str]:
    m = DRIVER_SYMBOLS.get(species, {})
    return [m.get(d, d) for d in drivers]


def oncology_presets(species: str = "mouse", context: SpeciesContext | None = None) -> dict[str, Any]:
    sp = str(species or "mouse").strip().lower()
    if sp not in SUPPORTED_SPECIES:
        raise ValueError(f"Unsupported organism species {species!r}; choose from {SUPPORTED_SPECIES}")
    ctx = context or build_species_context(sp)
    mass_kg = ctx.body_mass_g / 1000.0
    scaling = []
    for d in DRUG_PRESETS.values():
        if d.id == "none":
            continue
        pk = scale_pk(d, mass_kg)
        scaling.append(
            {
                "drug_id": d.id,
                "label": d.label,
                "cl_l_h": round(pk["cl_l_h"], 6),
                "vd_l": round(pk["vd_l"], 6),
                "half_life_h": round(pk["half_life_h"], 3),
                "human_half_life_h": round(math.log(2.0) * d.vd_human_l / d.cl_human_l_h, 3),
                "default_dose_mg_kg": d.default_dose_mg_kg,
                "default_interval_h": d.default_interval_h,
                "mtd_mg_kg": d.mtd_mg_kg,
            }
        )
    return {
        "species": sp,
        "body_mass_g": round(ctx.body_mass_g, 3),
        "body_mass_kg": round(mass_kg, 5),
        "sex": ctx.sex,
        "age_months": round(ctx.age_months, 3),
        "cancer_presets": [
            {**c.to_dict(), "driver_symbols": driver_symbols_for(sp, c.drivers)}
            for c in CANCER_PRESETS.values()
        ],
        "drug_presets": [d.to_dict() for d in DRUG_PRESETS.values()],
        "matched_drug_for_cancer": dict(MATCHED_DRUG_FOR_CANCER),
        "species_pk_scaling": scaling,
        "anatomy_organs": {
            k: {"label": v["label"], "volume_cm3": round(v["volume_cm3"], 4)}
            for k, v in ctx.organs.items()
        },
        "allometric_exponents": {"clearance": 0.75, "volume_of_distribution": 1.0, "half_life": 0.25},
        "scope_caveat": ONCOLOGY_SCOPE_CAVEAT,
    }


def _num(params: dict[str, Any], key: str, default: float, lo: float, hi: float) -> float:
    raw = params.get(key, default)
    if raw is None or raw == "":
        raw = default
    try:
        val = float(raw)
    except (TypeError, ValueError):
        raise ValueError(f"{key} must be a number") from None
    if not math.isfinite(val):
        raise ValueError(f"{key} must be finite")
    if val < lo or val > hi:
        raise ValueError(f"{key} must be between {lo} and {hi}, got {val}")
    return val


def _simulate_one(
    ctx: SpeciesContext,
    cancer: CancerPreset,
    drugs: list[tuple[DrugPreset, float, float]],
    *,
    start_day: float,
    duration_days: float,
    horizon_days: float,
    initial_volume: float,
    resistant_fraction: float,
) -> dict[str, Any]:
    mass_kg = ctx.body_mass_g / 1000.0
    organ = ctx.organs[cancer.target_organ]
    organ_vol_mm3 = max(organ["volume_cm3"] * 1000.0, 1.0)
    carrying = max(0.60 * organ_vol_mm3, initial_volume * 3.0)

    # PK curves on a fine grid (0.25 h) for Cmax / AUC, interpolated for the ODE.
    grid_h = np.arange(0.0, horizon_days * 24.0 + 0.25, 0.25)
    conc_total = np.zeros_like(grid_h)
    drug_pk: list[dict[str, Any]] = []
    kill_terms: list[dict[str, Any]] = []
    driver_match = False
    tox_ratio = 0.0
    tox_flags: list[str] = []
    imm_supp = 0.0
    for drug, dose, interval in drugs:
        if drug.id == "none" or dose <= 0:
            continue
        pk = scale_pk(drug, mass_kg)
        doses = dose_times_h(start_day, duration_days, interval, horizon_days)
        dose_mg = dose * mass_kg
        c = plasma_concentration_uM(grid_h, doses, dose_mg, pk, drug)
        conc_total += c
        matched = drug.broad_spectrum or bool(set(drug.targets) & set(cancer.drivers))
        driver_match = driver_match or (matched and not drug.broad_spectrum)
        ec50_s = drug.ec50_matched_uM * (1.0 if matched else drug.off_target_ec50_multiplier)
        ec50_r = ec50_s * drug.resistant_ic50_fold
        # First-dose 24h AUC and per-drug Cmax
        first = doses[0] if doses else 0.0
        mask = (grid_h >= first) & (grid_h <= first + 24.0)
        auc24 = float(np.trapezoid(c[mask], grid_h[mask])) if mask.sum() > 1 else 0.0
        ratio = dose / drug.mtd_mg_kg
        tox_ratio = max(tox_ratio, ratio)
        if ratio > 1.0:
            tox_flags.append(
                f"{drug.label}: dose {dose:g} mg/kg exceeds illustrative MTD proxy "
                f"{drug.mtd_mg_kg:g} mg/kg"
            )
        imm_supp = max(imm_supp, drug.immune_suppression)
        drug_pk.append(
            {
                "drug_id": drug.id,
                "label": drug.label,
                "dose_mg_kg": dose,
                "dosing_interval_h": interval,
                "n_doses": len(doses),
                "driver_match": matched,
                "broad_spectrum": drug.broad_spectrum,
                "ec50_effective_uM": ec50_s,
                "cmax_uM": float(c.max()),
                "auc_24h_uM_h": auc24,
                "half_life_h": pk["half_life_h"],
                "cl_l_h": pk["cl_l_h"],
                "vd_l": pk["vd_l"],
                "toxicity_ratio": ratio,
                "_conc": c,
                "_emax": drug.emax_per_day,
                "_hill": drug.hill,
                "_ec50_s": ec50_s,
                "_ec50_r": ec50_r,
            }
        )
        kill_terms.append(drug_pk[-1])

    def conc_at_day(t_day: float) -> float:
        return float(np.interp(t_day * 24.0, grid_h, conc_total))

    # Combined PD: evaluate each drug's kill on its own concentration curve.
    def make_kill(key: str) -> Any:
        curves = [
            (d["_conc"], d["_emax"], d["_hill"], d[key])
            for d in kill_terms
        ]

        def f(t_day: float) -> float:
            th = t_day * 24.0
            total = 0.0
            for c_arr, emax, hill, ec50 in curves:
                c = float(np.interp(th, grid_h, c_arr))
                total += emax * _hill(c, ec50, hill)
            return total

        return f

    kill_s_fn = make_kill("_ec50_s")
    kill_r_fn = make_kill("_ec50_r")

    v_r0 = initial_volume * resistant_fraction
    v_s0 = initial_volume - v_r0
    dt = 0.02 if horizon_days <= 200 else 0.05

    sol = _solve_multi(
        horizon_days=horizon_days,
        v_s0=v_s0,
        v_r0=v_r0,
        carrying_capacity=carrying,
        growth_rate=cancer.growth_rate_per_day,
        mutation_rate=1.0e-5,
        kill_s_fn=kill_s_fn,
        kill_r_fn=kill_r_fn,
        immune_susceptibility=cancer.immune_susceptibility,
        immune_suppression=imm_supp,
        conc_fn=conc_at_day,
        dt_days=dt,
    )
    return {
        "sol": sol,
        "grid_h": grid_h,
        "conc": conc_total,
        "drug_pk": drug_pk,
        "driver_match": driver_match,
        "toxicity_ratio": tox_ratio,
        "toxicity_flags": tox_flags,
        "carrying_capacity_mm3": carrying,
        "organ": organ,
        "organ_volume_mm3": organ_vol_mm3,
    }


def _solve_multi(
    *,
    horizon_days: float,
    v_s0: float,
    v_r0: float,
    carrying_capacity: float,
    growth_rate: float,
    mutation_rate: float,
    kill_s_fn: Any,
    kill_r_fn: Any,
    immune_susceptibility: float,
    immune_suppression: float,
    conc_fn: Any,
    dt_days: float,
) -> dict[str, np.ndarray]:
    k_cap = max(carrying_capacity, 1e-9)
    stim, decay = 0.35, 0.12
    k_kill = 0.030 * immune_susceptibility
    v_half = 0.05 * k_cap

    def deriv(t: float, y: np.ndarray) -> np.ndarray:
        vs = max(float(y[0]), 0.0)
        vr = max(float(y[1]), 0.0)
        e = float(y[2])
        v = vs + vr
        g = math.log(k_cap / v) if v > 1e-12 else math.log(k_cap / 1e-12)
        c = conc_fn(t)
        imm = k_kill * max(e, 0.0) * v / (v + v_half) if v > 0 else 0.0
        switch = mutation_rate * growth_rate * max(g, 0.0)
        dvs = vs * (growth_rate * g - switch - kill_s_fn(t) - imm)
        dvr = vr * (growth_rate * 0.95 * g - kill_r_fn(t) - 0.9 * imm) + vs * switch
        supp = (c / (c + 0.05)) if c > 0 else 0.0
        de = stim * (v / (v + 0.02 * k_cap)) * (1.0 - e) - decay * e - immune_suppression * supp * e
        if vs <= 0.0 and dvs < 0:
            dvs = 0.0
        if vr <= 0.0 and dvr < 0:
            dvr = 0.0
        return np.array([dvs, dvr, de])

    n = max(1, int(math.ceil(horizon_days / dt_days)))
    dt = horizon_days / n
    ts = np.linspace(0.0, horizon_days, n + 1)
    ys = np.zeros((n + 1, 3))
    ys[0] = [max(v_s0, 0.0), max(v_r0, 0.0), 0.05]
    y = ys[0].copy()
    for i in range(n):
        t = ts[i]
        k1 = deriv(t, y)
        k2 = deriv(t + dt / 2, y + dt / 2 * k1)
        k3 = deriv(t + dt / 2, y + dt / 2 * k2)
        k4 = deriv(t + dt, y + dt * k3)
        y = y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        y[0] = max(y[0], 0.0)
        y[1] = max(y[1], 0.0)
        y[2] = min(max(y[2], 0.0), 1.5)
        ys[i + 1] = y
    return {"t_days": ts, "vs": ys[:, 0], "vr": ys[:, 1], "immune": ys[:, 2]}


def _series_and_summary(run: dict[str, Any], horizon_days: float, initial_volume: float) -> dict[str, Any]:
    sol = run["sol"]
    ts = sol["t_days"]
    vs = sol["vs"]
    vr = sol["vr"]
    imm = sol["immune"]
    total = vs + vr
    days = np.arange(0.0, math.floor(horizon_days) + 1e-9, 1.0)
    if days[-1] < horizon_days - 1e-9:
        days = np.append(days, horizon_days)
    s_vs = np.interp(days, ts, vs)
    s_vr = np.interp(days, ts, vr)
    s_im = np.interp(days, ts, imm)
    s_tot = s_vs + s_vr
    # Daily plasma value = peak concentration within that day (captures oral Cmax)
    gh = run["grid_h"]
    gc = run["conc"]
    s_c = np.zeros_like(days)
    for i, d in enumerate(days):
        m = (gh >= d * 24.0) & (gh < (d + 1.0) * 24.0)
        s_c[i] = float(gc[m].max()) if m.any() else float(np.interp(d * 24.0, gh, gc))
    k_cap = run["carrying_capacity_mm3"]
    series = []
    for i, d in enumerate(days):
        series.append(
            {
                "day": round(float(d), 3),
                "total_volume_mm3": round(float(s_tot[i]), 4),
                "sensitive_volume_mm3": round(float(s_vs[i]), 4),
                "resistant_volume_mm3": round(float(s_vr[i]), 4),
                "plasma_conc_uM": round(float(s_c[i]), 6),
                "immune_activity": round(float(s_im[i]), 5),
                "tumor_diameter_mm": round(_sphere_diameter_mm(s_tot[i]), 4),
                "burden_fraction": round(float(s_tot[i] / k_cap), 6),
            }
        )
    # Sub-daily PK curve (downsampled to <= 800 points)
    gh = run["grid_h"]
    step = max(1, int(math.ceil(len(gh) / 800)))
    pk_series = [
        {"time_h": round(float(gh[i]), 3), "plasma_conc_uM": round(float(run["conc"][i]), 6)}
        for i in range(0, len(gh), step)
    ]

    baseline = float(total[0])
    nadir_idx = int(np.argmin(total))
    nadir = float(total[nadir_idx])
    nadir_day = float(ts[nadir_idx])
    final = float(total[-1])
    d0 = _sphere_diameter_mm(baseline)
    # Best response measured from treatment start onward; use global nadir after day 0
    best_d = _sphere_diameter_mm(nadir)
    final_d = _sphere_diameter_mm(final)
    recist = _recist_like(d0, best_d, final_d)

    # PFS: first day (after baseline) where diameter >= 120% of baseline diameter
    pfs = float(horizon_days)
    progressed = np.where(np.array([_sphere_diameter_mm(x) for x in total]) >= 1.2 * d0)[0]
    progressed = progressed[progressed > 0]
    if progressed.size:
        pfs = float(ts[progressed[0]])

    res_frac_final = float(vr[-1] / total[-1]) if total[-1] > 0 else 0.0
    summary = {
        "baseline_volume_mm3": round(baseline, 4),
        "nadir_volume_mm3": round(nadir, 4),
        "nadir_day": round(nadir_day, 3),
        "final_volume_mm3": round(final, 4),
        "percent_change_nadir": round((nadir - baseline) / baseline * 100.0, 3) if baseline > 0 else 0.0,
        "percent_change_final": round((final - baseline) / baseline * 100.0, 3) if baseline > 0 else 0.0,
        "baseline_diameter_mm": round(d0, 4),
        "nadir_diameter_mm": round(best_d, 4),
        "final_diameter_mm": round(final_d, 4),
        "progression_free_days": round(pfs, 3),
        "recist_category": recist,
        "recist_note": "Computational RECIST-like approximation from simulated equivalent-sphere diameters (CR <5% baseline diameter, PR ≥30% diameter decrease, PD ≥20% diameter increase, else SD).",
        "resistant_fraction_final": round(res_frac_final, 5),
        "carrying_capacity_mm3": round(k_cap, 3),
        "target_organ_volume_mm3": round(run["organ_volume_mm3"], 3),
    }
    return {"series": series, "pk_series": pk_series, "summary": summary,
            "nadir": nadir, "final": final, "baseline": baseline}


def _parse_drugs(params: dict[str, Any]) -> list[tuple[DrugPreset, float, float]]:
    raw_ids = params.get("drug_ids")
    if raw_ids is None:
        raw_ids = [params.get("drug_id", "none")]
    if isinstance(raw_ids, str):
        raw_ids = [raw_ids]
    if not isinstance(raw_ids, (list, tuple)) or not raw_ids:
        raise ValueError("drug_ids must be a non-empty list of drug preset ids")
    if len(raw_ids) > 3:
        raise ValueError("at most 3 drugs can be combined")
    dose = _num(params, "dose_mg_kg", -1.0, -1.0, 10000.0)
    interval = _num(params, "dosing_interval_h", -1.0, -1.0, 24.0 * 60)
    out = []
    for rid in raw_ids:
        did = str(rid or "none").strip().lower()
        if did not in DRUG_PRESETS:
            raise ValueError(f"Unknown drug_id {rid!r}; choose from {tuple(DRUG_PRESETS)}")
        d = DRUG_PRESETS[did]
        dd = d.default_dose_mg_kg if dose < 0 else dose
        di = d.default_interval_h if interval < 0 else interval
        if di <= 0 and d.id != "none":
            raise ValueError("dosing_interval_h must be > 0")
        out.append((d, dd, di if di > 0 else 24.0))
    return out


def simulate_oncology(
    params: dict[str, Any], *, context: SpeciesContext | None = None
) -> dict[str, Any]:
    """Run the educational in-silico oncology + PK/PD simulation for one request."""
    sp = str(params.get("species", "mouse") or "mouse").strip().lower()
    if sp not in SUPPORTED_SPECIES:
        raise ValueError(f"Unsupported organism species {sp!r}; choose from {SUPPORTED_SPECIES}")
    cancer_id = str(params.get("cancer_id", "nsclc_egfr") or "nsclc_egfr").strip().lower()
    if cancer_id not in CANCER_PRESETS:
        raise ValueError(f"Unknown cancer_id {cancer_id!r}; choose from {tuple(CANCER_PRESETS)}")
    cancer = CANCER_PRESETS[cancer_id]

    geno = params.get("genotype_overrides", params.get("genotype"))
    if geno is not None and not isinstance(geno, dict):
        raise ValueError("genotype_overrides must be an object mapping locus symbol to allele")
    sex = params.get("sex")
    env = params.get("environment")
    age = params.get("age_months")
    if age is not None and age != "":
        try:
            age = float(age)
        except (TypeError, ValueError):
            raise ValueError("age_months must be a number") from None
    else:
        age = None

    horizon = _num(params, "horizon_days", 90.0, 5.0, 365.0)
    start = _num(params, "treatment_start_day", 7.0, 0.0, 365.0)
    if start >= horizon:
        raise ValueError("treatment_start_day must be before horizon_days")
    duration = _num(params, "treatment_duration_days", max(1.0, horizon - start), 0.0, 365.0)
    raw_init = params.get("initial_volume_mm3")
    init_v = None if raw_init in (None, "", "auto") else _num(
        params, "initial_volume_mm3", cancer.default_initial_volume_mm3, 0.1, 1.0e7
    )
    res_frac = _num(params, "resistant_fraction", 0.01, 0.0, 1.0)
    if res_frac > 1.0:  # pragma: no cover
        raise ValueError("resistant_fraction must be within [0, 1]")
    compare = bool(params.get("compare_untreated", True))

    drugs = _parse_drugs(params)
    ctx = context or build_species_context(
        sp,
        genotype=geno,
        sex=str(sex) if sex else None,
        age_months=age,
        environment=str(env) if env else None,
    )
    if cancer.target_organ not in ctx.organs:
        raise ValueError(f"Target organ {cancer.target_organ!r} missing from {sp} anatomy")
    initial_volume_mode = "user"
    if init_v is None:
        # Species/organ-scaled seeding burden: ~3.6% of the Gompertz carrying capacity
        organ_vol = max(ctx.organs[cancer.target_organ]["volume_cm3"] * 1000.0, 1.0)
        init_v = max(0.5, 0.036 * 0.60 * organ_vol)
        initial_volume_mode = "auto_organ_scaled"

    run = _simulate_one(
        ctx, cancer, drugs,
        start_day=start, duration_days=duration, horizon_days=horizon,
        initial_volume=init_v, resistant_fraction=res_frac,
    )
    agg = _series_and_summary(run, horizon, init_v)

    untreated = None
    if compare:
        none = DRUG_PRESETS["none"]
        urun = _simulate_one(
            ctx, cancer, [(none, 0.0, 24.0)],
            start_day=start, duration_days=duration, horizon_days=horizon,
            initial_volume=init_v, resistant_fraction=res_frac,
        )
        uagg = _series_and_summary(urun, horizon, init_v)
        untreated = {"series": uagg["series"], "summary": uagg["summary"]}

    pk_list = run["drug_pk"]
    primary = pk_list[0] if pk_list else None
    mass_kg = ctx.body_mass_g / 1000.0
    summary = dict(agg["summary"])
    summary.update(
        {
            "cmax_uM": round(primary["cmax_uM"], 6) if primary else 0.0,
            "auc_24h_uM_h": round(primary["auc_24h_uM_h"], 6) if primary else 0.0,
            "half_life_h": round(primary["half_life_h"], 3) if primary else None,
            "driver_match": bool(run["driver_match"]),
            "toxicity_ratio": round(run["toxicity_ratio"], 4),
            "toxicity_warning": bool(run["toxicity_ratio"] > 1.0),
            "toxicity_flags": run["toxicity_flags"],
        }
    )
    if untreated is not None:
        uf = untreated["summary"]["final_volume_mm3"]
        summary["final_volume_vs_untreated_pct"] = (
            round((summary["final_volume_mm3"] - uf) / uf * 100.0, 3) if uf > 0 else 0.0
        )

    lesion = place_lesion_3d(
        run["organ"],
        baseline_volume_mm3=agg["baseline"],
        nadir_volume_mm3=agg["nadir"],
        final_volume_mm3=agg["final"],
        cancer=cancer,
    )

    scaling = {
        "species": sp,
        "body_mass_g": round(ctx.body_mass_g, 3),
        "body_mass_kg": round(mass_kg, 5),
        "mass_ratio_to_human_70kg": round(mass_kg / HUMAN_REF_MASS_KG, 6),
        "exponents": {"clearance": 0.75, "volume_of_distribution": 1.0, "half_life": 0.25},
        "drugs": [
            {
                "drug_id": p["drug_id"],
                "cl_l_h": round(p["cl_l_h"], 6),
                "vd_l": round(p["vd_l"], 6),
                "half_life_h": round(p["half_life_h"], 3),
                "n_doses": p["n_doses"],
                "dose_mg_kg": p["dose_mg_kg"],
                "dosing_interval_h": p["dosing_interval_h"],
                "driver_match": p["driver_match"],
                "ec50_effective_uM": p["ec50_effective_uM"],
                "cmax_uM": round(p["cmax_uM"], 6),
                "auc_24h_uM_h": round(p["auc_24h_uM_h"], 6),
            }
            for p in pk_list
        ],
        "note": (
            "Human reference CL and Vd scaled by body mass from the species morphology model: "
            "CL = CL_h·(M/70kg)^0.75, Vd = Vd_h·(M/70kg)^1.0, t½ = ln2·Vd/CL ∝ M^0.25."
        ),
    }

    return {
        "species": sp,
        "sex": ctx.sex,
        "age_months": round(ctx.age_months, 3),
        "cancer": cancer.to_dict(),
        "drugs": [
            {k: v for k, v in p.items() if not k.startswith("_")} for p in pk_list
        ] or [{"drug_id": "none", "label": DRUG_PRESETS["none"].label}],
        "drug_ids": [d.id for d, _, _ in drugs],
        "inputs": {
            "treatment_start_day": start,
            "treatment_duration_days": duration,
            "horizon_days": horizon,
            "initial_volume_mm3": round(init_v, 4),
            "initial_volume_mode": initial_volume_mode,
            "resistant_fraction": res_frac,
            "genotype_overrides": geno or {},
        },
        "series": agg["series"],
        "pk_series": agg["pk_series"],
        "summary": summary,
        "untreated": untreated,
        "lesion_3d": lesion,
        "driver_genes": list(cancer.drivers),
        "species_scaling_summary": scaling,
        "model": "educational_in_silico_ode_pkpd",
        "scope_caveat": ONCOLOGY_SCOPE_CAVEAT,
    }

"""Parametric Organism-level model for Homo sapiens (Human reference).

This module implements a scientifically honest, literature-grounded parametric
3D allometric morphology model for an anatomically neutral adult/ontogenetic
Homo sapiens wired into FabricaBio's Feature DAG, MultiGenomeData, and
UncertaintySignal architecture.

Scientific scope & honesty:
- This is NOT a first-principles DNA-to-3D developmental morphogenesis simulator.
- Baseline growth and aging trajectories (1.0 to 1080 months / 1 mo infant to
  90 yr senior) follow published WHO / CDC Homo sapiens somatic growth curves
  (reference adult male ~78 kg / 176 cm, female ~65 kg / 163 cm) plus late-life
  sarcopenia and age-related thoracic kyphosis.
- Single-gene trait effects use published human genetics effect sizes for 8
  well-characterized loci (FGFR3, MSTN, ACTN3, MC1R, TYR, SLC24A5, EDAR, FBN1),
  including neonatal lethality enforcement for homozygous FGFR3 G380R/G380R.
- Unmodeled polygenic background, nutrition/lifestyle, and individual biological
  variation are represented explicitly via an irreducible environmental variance
  floor (~10-14% CV in adult body mass, higher on sedentary caloric surplus and
  in older adults) propagated through a seeded Monte Carlo ensemble.

All returned data objects are frozen dataclasses composed of primitives and
tuples so they round-trip cleanly through DiskCache without pickle.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..engine import Feature, Result
from ..fidelity.signals import (
    SIGNALS_META_KEY,
    SignalKind,
    UncertaintySignal,
    signals_to_meta,
)
from .genome import GenomeData, MultiGenomeData, as_multi_genome
from .organism import (
    BodySegment,
    GrowthCurvePoint,
    LocusSpec,
    MeasurementStats,
)

# ---------------------------------------------------------------------------
# Constants, reference metadata, and literature-grounded human trait loci
# ---------------------------------------------------------------------------

HUMAN_SPECIES = "Homo sapiens"
HUMAN_STRAIN = "Anatomical educational reference (WHO/CDC allometry)"
HUMAN_MIN_AGE_MONTHS = 1.0
HUMAN_MAX_AGE_MONTHS = 1080.0
HUMAN_DEFAULT_AGE_MONTHS = 480.0  # Middle-aged (40 yr) adult reference
HUMAN_DEFAULT_MC_SAMPLES = 200
HUMAN_DEFAULT_SEED = 42

HUMAN_SEXES = ("male", "female")

HUMAN_ENVIRONMENTS: dict[str, dict[str, Any]] = {
    "balanced_active": {
        "label": "Balanced Active",
        "description": "Balanced nutrition & moderate daily activity (reference adult ~78 kg male / ~65 kg female).",
        "mass_mult": 1.00,
        "adiposity_delta": 0.00,
        "muscle_mult": 1.00,
        "env_cv_floor": 0.110,
    },
    "sedentary_caloric_surplus": {
        "label": "Sedentary Caloric Surplus",
        "description": "Low activity & caloric surplus driving higher adiposity and broader mass variance.",
        "mass_mult": 1.22,
        "adiposity_delta": 0.11,
        "muscle_mult": 0.94,
        "env_cv_floor": 0.145,
    },
    "endurance_athletic": {
        "label": "Endurance / Athletic",
        "description": "Regular athletic training producing leaner adiposity and higher skeletal muscle mass.",
        "mass_mult": 0.96,
        "adiposity_delta": -0.07,
        "muscle_mult": 1.12,
        "env_cv_floor": 0.095,
    },
}

HUMAN_LIFE_STAGE_PRESETS: tuple[dict[str, Any], ...] = (
    {"id": "infant", "label": "Infant", "age_months": 6.0, "note": "Rapid early somatic & brain growth"},
    {"id": "child", "label": "Child", "age_months": 96.0, "note": "8 yr pre-pubertal steady growth"},
    {"id": "adolescent", "label": "Adolescent", "age_months": 180.0, "note": "15 yr pubertal stature & lean-mass spurt"},
    {"id": "young_adult", "label": "Young Adult", "age_months": 300.0, "note": "25 yr peak musculoskeletal & VO2 prime"},
    {"id": "middle_aged", "label": "Middle-Aged", "age_months": 480.0, "note": "40 yr mature adult reference"},
    {"id": "senior", "label": "Senior", "age_months": 840.0, "note": "70 yr sarcopenia & mild thoracic kyphosis"},
)

HUMAN_SCOPE_CAVEAT = (
    "Parametric allometric template for Homo sapiens grounded in WHO/CDC somatic "
    "growth curves and 8 published single-gene loci (FGFR3, MSTN, ACTN3, MC1R, "
    "TYR, SLC24A5, EDAR, FBN1) with an explicit irreducible environmental variance "
    "floor. Anatomically neutral educational model; not a clinical or DNA-to-3D "
    "morphogenesis simulation."
)

HUMAN_LOCI: dict[str, LocusSpec] = {
    "FGFR3": LocusSpec(
        symbol="FGFR3",
        name="Fibroblast Growth Factor Receptor 3 (Stature / Achondroplasia)",
        alleles=("+/+", "G380R/+"),
        default_allele="+/+",
        phenotype_summary="+/+ standard stature; G380R/+ achondroplasia (~130 cm, shorter limbs; G380R/G380R neonatal-lethal).",
        citation="Shiang et al. 1994 (Cell 78:335-342); Rousseau et al. 1994",
        category="morphology",
        notes="Gain-of-function inhibits endochondral ossification; homozygous G380R/G380R is neonatal-lethal and rejected.",
    ),
    "MSTN": LocusSpec(
        symbol="MSTN",
        name="Myostatin (Skeletal Muscle Hypertrophy)",
        alleles=("+/+", "+/-", "-/-"),
        default_allele="+/+",
        phenotype_summary="+/+ wild-type; +/- athletic muscle hypertrophy (+10% lean); -/- pronounced hypertrophy (+25% lean).",
        citation="Schuelke et al. 2004 (N Engl J Med 350:2682-2688)",
        category="morphology",
        notes="Loss-of-function increases skeletal muscle PCSA and explosive lower-limb power.",
    ),
    "ACTN3": LocusSpec(
        symbol="ACTN3",
        name="Alpha-Actinin-3 (Fast-Twitch Muscle Fiber R577X)",
        alleles=("R/R", "R/X", "X/X"),
        default_allele="R/X",
        phenotype_summary="R/R power/sprint fast-twitch bias; R/X mixed; X/X endurance slow-twitch bias.",
        citation="Yang et al. 2003 (Am J Hum Genet 73:627-631)",
        category="morphology",
        notes="Modulates fast-twitch type IIx muscle fiber power output and vertical leap impulse.",
    ),
    "MC1R": LocusSpec(
        symbol="MC1R",
        name="Melanocortin 1 Receptor (Hair & Skin Pheomelanin)",
        alleles=("+/+", "R/R"),
        default_allele="+/+",
        phenotype_summary="+/+ typical brown/dark hair; R/R red/auburn hair and fair freckle-prone skin.",
        citation="Valverde et al. 1995 (Nat Genet 11:328-330)",
        category="pigmentation",
        notes="Loss-of-function RHC alleles shift melanogenesis from eumelanin to pheomelanin.",
    ),
    "TYR": LocusSpec(
        symbol="TYR",
        name="Tyrosinase (OCA1 Oculocutaneous Albinism)",
        alleles=("+/+", "c/c"),
        default_allele="+/+",
        phenotype_summary="+/+ typical pigmentation; c/c OCA1 albinism (very fair skin, white hair, pale irises).",
        citation="Tomita et al. 1989 (Biochem Biophys Res Commun 164:990-996)",
        category="pigmentation",
        notes="Recessive loss of tyrosinase catalytic activity overrides downstream melanin loci.",
    ),
    "SLC24A5": LocusSpec(
        symbol="SLC24A5",
        name="Solute Carrier Family 24 Member 5 (Skin Melanin Tone)",
        alleles=("A/A", "A/G", "G/G"),
        default_allele="A/G",
        phenotype_summary="A/A lighter melanin tone; A/G intermediate tone; G/G deeper melanin-rich tone.",
        citation="Lamason et al. 2005 (Science 310:1782-1786)",
        category="pigmentation",
        notes="A111T variant modulates melanosome maturation and baseline cutaneous melanin density.",
    ),
    "EDAR": LocusSpec(
        symbol="EDAR",
        name="Ectodysplasin A Receptor (Hair Shaft Thickness 370A/V)",
        alleles=("370V/V", "370A/A"),
        default_allele="370A/A",
        phenotype_summary="370A/A finer hair shaft; 370V/V thicker straight scalp hair shaft.",
        citation="Fujimoto et al. 2008 (Hum Mol Genet 17:835-843)",
        category="coat",
        notes="V370A missense variant increases scalp hair shaft cross-sectional area.",
    ),
    "FBN1": LocusSpec(
        symbol="FBN1",
        name="Fibrillin-1 (Marfanoid Tall Slender Frame)",
        alleles=("+/+", "het"),
        default_allele="+/+",
        phenotype_summary="+/+ standard proportions; het tall slender frame (+9% stature, elongated limbs).",
        citation="Dietz et al. 1991 (Nature 352:337-339)",
        category="morphology",
        notes="Connective-tissue microfibril variant associated with tall stature and slender limb proportions.",
    ),
}

_HUMAN_LOCUS_ALIASES: dict[str, str] = {sym.lower(): sym for sym in HUMAN_LOCI}
_HUMAN_LOCUS_ALIASES.update(
    {
        "achondroplasia": "FGFR3",
        "myostatin": "MSTN",
        "sprint": "ACTN3",
        "redhead": "MC1R",
        "albinism": "TYR",
        "melanin": "SLC24A5",
        "hair": "EDAR",
        "marfan": "FBN1",
    }
)

_HUMAN_ALLELE_ALIASES: dict[str, dict[str, str]] = {
    "FGFR3": {
        "+/+": "+/+",
        "wt": "+/+",
        "standard": "+/+",
        "g380r/+": "G380R/+",
        "G380R/+": "G380R/+",
        "het": "G380R/+",
        "achondroplasia": "G380R/+",
    },
    "MSTN": {
        "+/+": "+/+",
        "wt": "+/+",
        "+/-": "+/-",
        "het": "+/-",
        "-/-": "-/-",
        "hom_lof": "-/-",
        "ko": "-/-",
    },
    "ACTN3": {
        "r/r": "R/R",
        "R/R": "R/R",
        "power": "R/R",
        "sprint": "R/R",
        "r/x": "R/X",
        "R/X": "R/X",
        "wt": "R/X",
        "mixed": "R/X",
        "x/x": "X/X",
        "X/X": "X/X",
        "endurance": "X/X",
    },
    "MC1R": {
        "+/+": "+/+",
        "wt": "+/+",
        "r/r": "R/R",
        "R/R": "R/R",
        "red": "R/R",
        "hom_lof": "R/R",
    },
    "TYR": {
        "+/+": "+/+",
        "wt": "+/+",
        "c/c": "c/c",
        "albino": "c/c",
        "oca1": "c/c",
        "hom_lof": "c/c",
    },
    "SLC24A5": {
        "a/a": "A/A",
        "A/A": "A/A",
        "light": "A/A",
        "a/g": "A/G",
        "A/G": "A/G",
        "wt": "A/G",
        "medium": "A/G",
        "g/g": "G/G",
        "G/G": "G/G",
        "deep": "G/G",
    },
    "EDAR": {
        "370v/v": "370V/V",
        "370V/V": "370V/V",
        "thick": "370V/V",
        "370a/a": "370A/A",
        "370A/A": "370A/A",
        "wt": "370A/A",
        "fine": "370A/A",
    },
    "FBN1": {
        "+/+": "+/+",
        "wt": "+/+",
        "het": "het",
        "marfan": "het",
    },
}

_LETHAL_FGFR3_ALIASES = frozenset({"g380r/g380r", "hom", "hom_gof", "lethal"})


# ---------------------------------------------------------------------------
# Frozen, pickle-free data containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HumanMorphologyGeometry:
    """Parametric 3D anatomical geometry of an upright bipedal Homo sapiens (mm).

    Coordinate convention (right-handed, mm, upright bipedal):
        +X: anterior (facing forward)
        +Y: superior / upward (0 at soles of feet / ground plane)
        +Z: right lateral (+Z right, -Z left)
    """

    label: str
    body_mass_g: float
    stature_mm: float
    body_length_mm: float  # alias of stature_mm for shared UI/telemetry compatibility
    torso_length_mm: float
    torso_radius_x_mm: float  # anteroposterior chest depth radius
    torso_radius_y_mm: float  # kept for shared interface (= torso_radius_x_mm)
    torso_radius_z_mm: float  # mediolateral shoulder/ribcage half-width
    shoulder_half_width_mm: float
    hip_half_width_mm: float
    head_length_mm: float
    head_radius_mm: float
    snout_length_mm: float
    ear_length_mm: float
    ear_width_mm: float
    tail_length_mm: float  # 0.0 for humans
    tail_radius_mm: float  # 0.0 for humans
    forelimb_length_mm: float  # arm length (shoulder to fingertips)
    hindlimb_length_mm: float  # leg length (hip to sole)
    limb_radius_mm: float
    kyphosis_index: float
    fur_length_mm: float  # scalp hair shaft length/thickness proxy
    fur_style: str  # "fine" | "thick"
    skin_rgb: tuple[int, int, int]
    coat_rgb: tuple[int, int, int]  # alias of skin_rgb
    belly_rgb: tuple[int, int, int]
    hair_rgb: tuple[int, int, int]
    eye_rgb: tuple[int, int, int]
    ear_inner_rgb: tuple[int, int, int]
    spine_points: tuple[tuple[float, float, float], ...]  # pelvis -> lumbar -> thoracic -> cervical -> cranium
    segments: tuple[BodySegment, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "body_mass_g": round(self.body_mass_g, 2),
            "stature_mm": round(self.stature_mm, 2),
            "body_length_mm": round(self.body_length_mm, 2),
            "torso_length_mm": round(self.torso_length_mm, 2),
            "torso_radius_x_mm": round(self.torso_radius_x_mm, 2),
            "torso_radius_y_mm": round(self.torso_radius_y_mm, 2),
            "torso_radius_z_mm": round(self.torso_radius_z_mm, 2),
            "shoulder_half_width_mm": round(self.shoulder_half_width_mm, 2),
            "hip_half_width_mm": round(self.hip_half_width_mm, 2),
            "head_length_mm": round(self.head_length_mm, 2),
            "head_radius_mm": round(self.head_radius_mm, 2),
            "snout_length_mm": round(self.snout_length_mm, 2),
            "ear_length_mm": round(self.ear_length_mm, 2),
            "ear_width_mm": round(self.ear_width_mm, 2),
            "tail_length_mm": 0.0,
            "tail_radius_mm": 0.0,
            "forelimb_length_mm": round(self.forelimb_length_mm, 2),
            "hindlimb_length_mm": round(self.hindlimb_length_mm, 2),
            "limb_radius_mm": round(self.limb_radius_mm, 2),
            "kyphosis_index": round(self.kyphosis_index, 4),
            "fur_length_mm": round(self.fur_length_mm, 2),
            "fur_style": self.fur_style,
            "skin_rgb": list(self.skin_rgb),
            "coat_rgb": list(self.coat_rgb),
            "belly_rgb": list(self.belly_rgb),
            "hair_rgb": list(self.hair_rgb),
            "eye_rgb": list(self.eye_rgb),
            "ear_inner_rgb": list(self.ear_inner_rgb),
            "spine_points": [[round(c, 3) for c in pt] for pt in self.spine_points],
            "segments": [s.to_dict() for s in self.segments],
        }


@dataclass(frozen=True)
class HumanOrganismData:
    """Complete output of the parametric Homo sapiens organism model."""

    species: str
    strain: str
    sex: str
    age_months: float
    life_stage: str
    environment: str
    genotype: tuple[tuple[str, str], ...]
    genome_derived_loci: tuple[tuple[str, str, str], ...]
    body_mass_g: MeasurementStats
    body_length_mm: MeasurementStats  # standing stature (mm)
    ear_length_mm: MeasurementStats
    hindlimb_length_mm: MeasurementStats  # leg length (mm)
    forelimb_length_mm: MeasurementStats  # arm length (mm)
    trunk_girth_mm: MeasurementStats  # chest circumference (mm)
    adiposity_fraction: MeasurementStats
    lean_mass_g: MeasurementStats
    kyphosis_index: MeasurementStats
    fur_length_mm: MeasurementStats
    coat_phenotype: str  # pigmentation & hair phenotype summary
    geometry_mean: HumanMorphologyGeometry
    geometry_minus_1sigma: HumanMorphologyGeometry
    geometry_plus_1sigma: HumanMorphologyGeometry
    growth_curve: tuple[GrowthCurvePoint, ...]
    n_mc_samples: int
    environmental_cv_floor: float
    genetic_uncertainty_fraction: float
    upstream_cell_factor: float | None
    provenance_notes: tuple[str, ...]
    scope_caveat: str

    def genotype_dict(self) -> dict[str, str]:
        return dict(self.genotype)

    def to_dict(self) -> dict[str, Any]:
        return {
            "species_id": "human",
            "species": self.species,
            "strain": self.strain,
            "sex": self.sex,
            "age_months": round(self.age_months, 2),
            "life_stage": self.life_stage,
            "environment": self.environment,
            "genotype": dict(self.genotype),
            "genome_derived_loci": [
                {"locus": loc, "allele": al, "source": src}
                for loc, al, src in self.genome_derived_loci
            ],
            "measurements": {
                "body_mass_g": self.body_mass_g.to_dict(),
                "body_length_mm": self.body_length_mm.to_dict(),
                "ear_length_mm": self.ear_length_mm.to_dict(),
                "hindlimb_length_mm": self.hindlimb_length_mm.to_dict(),
                "forelimb_length_mm": self.forelimb_length_mm.to_dict(),
                "trunk_girth_mm": self.trunk_girth_mm.to_dict(),
                "adiposity_fraction": self.adiposity_fraction.to_dict(),
                "lean_mass_g": self.lean_mass_g.to_dict(),
                "kyphosis_index": self.kyphosis_index.to_dict(),
                "fur_length_mm": self.fur_length_mm.to_dict(),
            },
            "coat_phenotype": self.coat_phenotype,
            "geometry": {
                "mean": self.geometry_mean.to_dict(),
                "minus_1sigma": self.geometry_minus_1sigma.to_dict(),
                "plus_1sigma": self.geometry_plus_1sigma.to_dict(),
            },
            "growth_curve": [pt.to_dict() for pt in self.growth_curve],
            "n_mc_samples": self.n_mc_samples,
            "environmental_cv_floor": round(self.environmental_cv_floor, 4),
            "genetic_uncertainty_fraction": round(self.genetic_uncertainty_fraction, 4),
            "upstream_cell_factor": (
                None if self.upstream_cell_factor is None else round(self.upstream_cell_factor, 4)
            ),
            "provenance_notes": list(self.provenance_notes),
            "scope_caveat": self.scope_caveat,
        }


# ---------------------------------------------------------------------------
# Validation & normalization helpers
# ---------------------------------------------------------------------------


def _human_life_stage(age_months: float) -> str:
    if age_months < 24.0:
        return "infant"
    if age_months < 144.0:
        return "child"
    if age_months < 228.0:
        return "adolescent"
    if age_months < 420.0:
        return "young_adult"
    if age_months < 780.0:
        return "middle_aged"
    return "senior"


def normalize_human_genotype(genotype: Mapping[str, str] | None) -> dict[str, str]:
    """Validate and canonicalize a human genotype mapping, enforcing FGFR3 G380R/G380R lethality."""
    resolved = {sym: spec.default_allele for sym, spec in HUMAN_LOCI.items()}
    if not genotype:
        return resolved

    for raw_k, raw_v in genotype.items():
        k_clean = str(raw_k).strip().lower()
        sym = _HUMAN_LOCUS_ALIASES.get(k_clean)
        if sym is None:
            raise ValueError(
                f"Unknown human locus {raw_k!r}; supported loci: {sorted(HUMAN_LOCI.keys())}"
            )
        v_raw = str(raw_v).strip()
        v_low = v_raw.lower()

        if sym == "FGFR3" and v_low in _LETHAL_FGFR3_ALIASES:
            raise ValueError(
                f"FGFR3={v_raw!r} (homozygous achondroplasia G380R/G380R) is neonatal-lethal in Homo sapiens "
                "and cannot produce a viable adult organism. Use '+/+' or 'G380R/+'."
            )

        spec = HUMAN_LOCI[sym]
        if v_raw in spec.alleles:
            resolved[sym] = v_raw
            continue
        alias_map = _HUMAN_ALLELE_ALIASES.get(sym, {})
        mapped = alias_map.get(v_raw) or alias_map.get(v_low)
        if mapped is not None and mapped in spec.alleles:
            resolved[sym] = mapped
            continue
        raise ValueError(
            f"Invalid allele {raw_v!r} for human locus {sym}; valid alleles: {spec.alleles}"
        )
    return resolved


def extract_human_genotype_from_genome(
    genome: MultiGenomeData | GenomeData | None,
) -> tuple[dict[str, str], tuple[tuple[str, str, str], ...]]:
    """Derive human locus alleles from annotated MultiGenomeData features if present."""
    if genome is None:
        return {}, ()
    mg = as_multi_genome(genome)
    derived: dict[str, str] = {}
    provenance: list[tuple[str, str, str]] = []
    for chrom in mg.chromosomes:
        for feat in chrom.features:
            name_low = feat.name.strip().lower()
            sym = _HUMAN_LOCUS_ALIASES.get(name_low)
            if sym is None:
                continue
            notes_low = " ".join(f"{k}={v}" for k, v in feat.qualifiers).lower() + " " + feat.kind.lower()
            allele = None
            if sym == "FGFR3" and ("g380r" in notes_low or "achondroplasia" in notes_low):
                allele = "G380R/+"
            elif sym == "MSTN":
                if "-/-" in notes_low or "hom" in notes_low or "ko" in notes_low:
                    allele = "-/-"
                elif "+/-" in notes_low or "het" in notes_low:
                    allele = "+/-"
            elif sym == "ACTN3":
                if "r/r" in notes_low or "sprint" in notes_low:
                    allele = "R/R"
                elif "x/x" in notes_low or "endurance" in notes_low:
                    allele = "X/X"
            elif sym == "MC1R" and ("r/r" in notes_low or "red" in notes_low):
                allele = "R/R"
            elif sym == "TYR" and ("c/c" in notes_low or "albino" in notes_low or "oca1" in notes_low):
                allele = "c/c"
            elif sym == "SLC24A5":
                if "a/a" in notes_low:
                    allele = "A/A"
                elif "g/g" in notes_low:
                    allele = "G/G"
            elif sym == "EDAR" and ("370v" in notes_low or "thick" in notes_low):
                allele = "370V/V"
            elif sym == "FBN1" and ("het" in notes_low or "marfan" in notes_low):
                allele = "het"
            if allele is not None:
                derived[sym] = allele
                provenance.append((sym, allele, f"{chrom.name}:{feat.name}"))
    return derived, tuple(provenance)


# ---------------------------------------------------------------------------
# Pigmentation & hair phenotype resolution
# ---------------------------------------------------------------------------


def _resolve_human_pigmentation(
    genotype: Mapping[str, str],
) -> tuple[
    str,
    str,
    tuple[int, int, int],
    tuple[int, int, int],
    tuple[int, int, int],
    tuple[int, int, int],
]:
    """Resolve skin tone, hair color, eye color, and hair style."""
    tyr = genotype["TYR"]
    mc1r = genotype["MC1R"]
    slc = genotype["SLC24A5"]
    edar = genotype["EDAR"]

    fur_style = "thick" if edar == "370V/V" else "fine"
    hair_note = "thick straight hair (EDAR 370V/V)" if fur_style == "thick" else "fine hair (EDAR 370A/A)"

    if tyr == "c/c":
        skin_rgb = (242, 224, 218)
        hair_rgb = (244, 240, 234)
        eye_rgb = (168, 184, 214)
        ear_in_rgb = (234, 198, 194)
        return (
            f"OCA1 Albinism (TYR c/c) · {hair_note}",
            fur_style,
            skin_rgb,
            hair_rgb,
            eye_rgb,
            ear_in_rgb,
        )

    if slc == "A/A":
        skin_rgb = (228, 192, 168)
        hair_rgb = (102, 74, 52)
        eye_rgb = (86, 126, 152)
        tone_lbl = "Fair melanin tone (SLC24A5 A/A)"
    elif slc == "G/G":
        skin_rgb = (128, 86, 62)
        hair_rgb = (30, 26, 26)
        eye_rgb = (54, 38, 28)
        tone_lbl = "Deep melanin tone (SLC24A5 G/G)"
    else:
        skin_rgb = (194, 148, 118)
        hair_rgb = (56, 42, 34)
        eye_rgb = (78, 56, 38)
        tone_lbl = "Intermediate melanin tone (SLC24A5 A/G)"

    if mc1r == "R/R":
        hair_rgb = (176, 74, 36)
        skin_rgb = (
            min(240, int(skin_rgb[0] * 0.85 + 36)),
            min(212, int(skin_rgb[1] * 0.85 + 28)),
            min(194, int(skin_rgb[2] * 0.85 + 24)),
        )
        tone_lbl = "Red/auburn hair & fair pheomelanin skin (MC1R R/R)"

    ear_in_rgb = (
        max(0, skin_rgb[0] - 18),
        max(0, skin_rgb[1] - 20),
        max(0, skin_rgb[2] - 16),
    )
    return (
        f"{tone_lbl} · {hair_note}",
        fur_style,
        skin_rgb,
        hair_rgb,
        eye_rgb,
        ear_in_rgb,
    )


# ---------------------------------------------------------------------------
# Baseline WHO/CDC growth + Monte Carlo ensemble
# ---------------------------------------------------------------------------


def _summarize_samples(arr: np.ndarray, units: str) -> MeasurementStats:
    return MeasurementStats(
        mean=float(np.mean(arr)),
        std=float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        p05=float(np.percentile(arr, 5)),
        p95=float(np.percentile(arr, 95)),
        units=units,
    )


def _simulate_human_at_age(
    *,
    age_months: float,
    sex: str,
    environment: str,
    genotype: Mapping[str, str],
    rng: np.random.Generator,
    n_samples: int,
    upstream_cell_factor: float | None = None,
    upstream_cell_std: float = 0.0,
) -> dict[str, Any]:
    env_cfg = HUMAN_ENVIRONMENTS[environment]

    # Reference adult stature & mass: male 1760 mm / 78 kg; female 1630 mm / 65 kg
    adult_h_ref = 1760.0 if sex == "male" else 1630.0
    adult_m_ref = 78_000.0 if sex == "male" else 65_000.0

    # Genetic modifiers
    fgfr3 = genotype["FGFR3"]
    fbn1 = genotype["FBN1"]
    mstn = genotype["MSTN"]
    actn3 = genotype["ACTN3"]

    h_mult = 1.0
    limb_ratio_mult = 1.0
    m_gen_mult = 1.0
    if fgfr3 == "G380R/+":
        h_mult *= 0.74
        limb_ratio_mult *= 0.68
        m_gen_mult *= 0.70
    if fbn1 == "het":
        h_mult *= 1.09
        limb_ratio_mult *= 1.08
        m_gen_mult *= 0.96

    if mstn == "-/-":
        m_gen_mult *= 1.16
        muscle_factor = 1.25 * env_cfg["muscle_mult"]
    elif mstn == "+/-":
        m_gen_mult *= 1.07
        muscle_factor = 1.10 * env_cfg["muscle_mult"]
    else:
        muscle_factor = 1.00 * env_cfg["muscle_mult"]

    if actn3 == "R/R":
        muscle_factor *= 1.04
    elif actn3 == "X/X":
        muscle_factor *= 0.97

    # WHO/CDC-aligned somatic growth curve (birth ~500 mm / 3.4 kg -> adult by ~216 mo / 18 yr)
    k_h = 0.0175
    t_h = 58.0
    g_h = math.exp(-math.exp(-k_h * (age_months - t_h)))
    g_h0 = math.exp(-math.exp(-k_h * (0.0 - t_h)))
    h_frac = max(0.0, min(1.0, (g_h - g_h0) / max(1e-6, 1.0 - g_h0)))

    birth_h = 500.0 * (0.94 if fgfr3 == "G380R/+" else 1.0)
    target_h = adult_h_ref * h_mult
    # Mild late-life stature compression (-3.5% by 90 yr)
    age_h_loss = 1.0 - 0.035 * max(0.0, (age_months - 600.0) / 480.0)
    stature_mean = (birth_h + (target_h - birth_h) * h_frac) * age_h_loss

    k_m = 0.022
    t_m = 118.0
    g_m = math.exp(-math.exp(-k_m * (age_months - t_m)))
    g_m0 = math.exp(-math.exp(-k_m * (0.0 - t_m)))
    m_frac = max(0.0, min(1.0, (g_m - g_m0) / max(1e-6, 1.0 - g_m0)))

    birth_m = 3400.0
    # Mild middle-age weight gain + late-life sarcopenia (>720 mo / 60 yr)
    mid_gain = 1.0 + 0.05 * math.exp(-((age_months - 540.0) / 180.0) ** 2)
    senior_loss = 1.0 - 0.11 * max(0.0, (age_months - 720.0) / 360.0)
    base_mass = (birth_m + (adult_m_ref - birth_m) * m_frac) * mid_gain * max(0.84, senior_loss)

    gen_cv = 0.025 if (fgfr3 != "+/+" or fbn1 != "+/+" or mstn != "+/+") else 0.015
    cell_mult = 1.0 if upstream_cell_factor is None else max(0.70, min(1.35, float(upstream_cell_factor)))
    env_cv = env_cfg["env_cv_floor"] * (1.0 + 0.20 * max(0.0, (age_months - 720.0) / 360.0))
    tot_cv = math.hypot(env_cv, math.hypot(gen_cv, upstream_cell_std))

    mass_mean = base_mass * env_cfg["mass_mult"] * m_gen_mult * cell_mult
    mass_samples = np.clip(
        rng.normal(mass_mean, mass_mean * tot_cv, size=n_samples),
        3200.0,
        180_000.0,
    )
    stature_samples = np.clip(
        rng.normal(stature_mean, stature_mean * 0.032, size=n_samples),
        460.0,
        2200.0,
    )

    # Limb lengths: leg ~48% stature in adults (~38% in infants), arm ~43% stature
    leg_frac = (0.37 + 0.11 * h_frac) * limb_ratio_mult
    arm_frac = (0.35 + 0.08 * h_frac) * limb_ratio_mult
    hind_samples = np.clip(stature_samples * leg_frac * rng.normal(1.0, 0.025, size=n_samples), 160.0, 1180.0)
    fore_samples = np.clip(stature_samples * arm_frac * rng.normal(1.0, 0.025, size=n_samples), 150.0, 1020.0)
    ear_samples = np.clip(62.0 * (stature_samples / 1720.0) ** 0.55 * rng.normal(1.0, 0.04, size=n_samples), 30.0, 82.0)

    # Adiposity: adult male ~0.18, female ~0.26 on balanced_active
    base_adip = (0.18 if sex == "male" else 0.26) + env_cfg["adiposity_delta"]
    if age_months < 24.0:
        base_adip = 0.20
    if mstn == "-/-":
        base_adip -= 0.06
    elif mstn == "+/-":
        base_adip -= 0.03
    adip_samples = np.clip(rng.normal(base_adip, 0.030, size=n_samples), 0.06, 0.48)
    lean_samples = mass_samples * (1.0 - adip_samples) * 0.62 * (muscle_factor ** 0.18)

    # Chest circumference (mm)
    girth_samples = np.clip(
        960.0 * (mass_samples / 75_000.0) ** 0.36 * (1.0 + 0.30 * (adip_samples - 0.20)),
        340.0,
        1450.0,
    )

    # Age-related thoracic kyphosis index
    kyph_base = 0.08 + 0.13 * max(0.0, (age_months - 600.0) / 480.0)
    kyph_samples = np.clip(rng.normal(kyph_base, 0.015, size=n_samples), 0.03, 0.32)

    # Scalp hair proxy (mm)
    fur_base = 18.0 if genotype["EDAR"] == "370V/V" else 14.0
    fur_samples = np.clip(rng.normal(fur_base, 1.5, size=n_samples), 6.0, 26.0)

    gen_frac = (gen_cv**2) / max(1e-9, tot_cv**2)
    return {
        "mass": mass_samples,
        "stature": stature_samples,
        "ear_length": ear_samples,
        "hindlimb_length": hind_samples,
        "forelimb_length": fore_samples,
        "trunk_girth": girth_samples,
        "adiposity": adip_samples,
        "lean_mass": lean_samples,
        "kyphosis": kyph_samples,
        "fur_length": fur_samples,
        "muscle_factor": muscle_factor,
        "env_cv_floor": env_cv,
        "genetic_uncertainty_fraction": gen_frac,
    }


def build_human_geometry(
    *,
    label: str,
    sex: str,
    body_mass_g: float,
    stature_mm: float,
    ear_length_mm: float,
    forelimb_length_mm: float,
    hindlimb_length_mm: float,
    adiposity: float,
    muscle_factor: float,
    kyphosis_index: float,
    fur_length_mm: float,
    fur_style: str,
    skin_rgb: tuple[int, int, int],
    hair_rgb: tuple[int, int, int],
    eye_rgb: tuple[int, int, int],
    ear_inner_rgb: tuple[int, int, int],
) -> HumanMorphologyGeometry:
    """Construct parametric upright bipedal 3D human geometry (mm, y=0 at feet, +Y up, +X anterior)."""
    head_r = max(55.0, stature_mm * 0.056)
    head_len = head_r * 2.15
    neck_h = stature_mm * 0.055
    pelvis_y = max(hindlimb_length_mm * 0.96, stature_mm * 0.36)
    shoulder_y = max(pelvis_y + stature_mm * 0.24, stature_mm - head_len - neck_h)
    torso_len = shoulder_y - pelvis_y
    head_center_y = min(stature_mm - head_r * 0.95, shoulder_y + neck_h + head_r * 0.85)

    fat_scale = 1.0 + 0.50 * (adiposity - 0.20)
    musc_scale = muscle_factor ** 0.22
    torso_rx = max(52.0, stature_mm * 0.068 * fat_scale * musc_scale)
    shoulder_hw = max(85.0, stature_mm * (0.128 if sex == "male" else 0.114) * (muscle_factor ** 0.18))
    hip_hw = max(72.0, stature_mm * (0.098 if sex == "male" else 0.106) * fat_scale)
    torso_rz = shoulder_hw * 0.86
    limb_r = max(24.0, stature_mm * 0.036 * musc_scale * (1.0 + 0.25 * (adiposity - 0.20)))

    kyph_shift = kyphosis_index * torso_len * 0.22
    spine_pts = (
        (0.0, pelvis_y, 0.0),
        (torso_rx * 0.08, pelvis_y + torso_len * 0.28, 0.0),
        (-kyph_shift * 0.45, pelvis_y + torso_len * 0.62, 0.0),
        (-kyph_shift * 0.20, shoulder_y, 0.0),
        (kyph_shift * 0.35, shoulder_y + neck_h * 0.65, 0.0),
        (kyph_shift * 0.48, head_center_y, 0.0),
        (kyph_shift * 0.48, stature_mm, 0.0),
    )

    belly_rgb = (
        min(255, int(skin_rgb[0] * 1.03)),
        min(255, int(skin_rgb[1] * 1.03)),
        min(255, int(skin_rgb[2] * 1.03)),
    )
    segments = (
        BodySegment("torso", "ellipsoid", (0.0, pelvis_y + torso_len * 0.5, 0.0), (torso_rx, torso_len * 0.5, torso_rz), (0.0, 0.0, 0.0), skin_rgb),
        BodySegment("head", "ellipsoid", spine_pts[5], (head_r * 1.05, head_r * 1.12, head_r * 0.88), (0.0, 0.0, 0.0), skin_rgb),
    )

    return HumanMorphologyGeometry(
        label=label,
        body_mass_g=float(body_mass_g),
        stature_mm=float(stature_mm),
        body_length_mm=float(stature_mm),
        torso_length_mm=float(torso_len),
        torso_radius_x_mm=float(torso_rx),
        torso_radius_y_mm=float(torso_rx),
        torso_radius_z_mm=float(torso_rz),
        shoulder_half_width_mm=float(shoulder_hw),
        hip_half_width_mm=float(hip_hw),
        head_length_mm=float(head_len),
        head_radius_mm=float(head_r),
        snout_length_mm=float(head_r * 0.28),
        ear_length_mm=float(ear_length_mm),
        ear_width_mm=float(ear_length_mm * 0.52),
        tail_length_mm=0.0,
        tail_radius_mm=0.0,
        forelimb_length_mm=float(forelimb_length_mm),
        hindlimb_length_mm=float(hindlimb_length_mm),
        limb_radius_mm=float(limb_r),
        kyphosis_index=float(kyphosis_index),
        fur_length_mm=float(fur_length_mm),
        fur_style=fur_style,
        skin_rgb=skin_rgb,
        coat_rgb=skin_rgb,
        belly_rgb=belly_rgb,
        hair_rgb=hair_rgb,
        eye_rgb=eye_rgb,
        ear_inner_rgb=ear_inner_rgb,
        spine_points=spine_pts,
        segments=segments,
    )


def compute_human_morphology(
    *,
    sex: str = "male",
    age_months: float = HUMAN_DEFAULT_AGE_MONTHS,
    environment: str = "balanced_active",
    genotype: Mapping[str, str] | None = None,
    genome: MultiGenomeData | GenomeData | None = None,
    upstream_cell_factor: float | None = None,
    upstream_cell_std: float = 0.0,
    n_samples: int = HUMAN_DEFAULT_MC_SAMPLES,
    seed: int = HUMAN_DEFAULT_SEED,
) -> HumanOrganismData:
    """Compute parametric Homo sapiens morphology with Monte Carlo uncertainty."""
    sex_clean = str(sex).strip().lower()
    if sex_clean not in HUMAN_SEXES:
        raise ValueError(f"Unsupported sex {sex!r}; choose from {HUMAN_SEXES}")
    env_clean = str(environment).strip().lower()
    if env_clean not in HUMAN_ENVIRONMENTS:
        raise ValueError(
            f"Unsupported human environment {environment!r}; choose from {tuple(HUMAN_ENVIRONMENTS)}"
        )
    age_clamped = max(HUMAN_MIN_AGE_MONTHS, min(HUMAN_MAX_AGE_MONTHS, float(age_months)))

    genome_geno, genome_prov = extract_human_genotype_from_genome(genome)
    merged: dict[str, str] = dict(genome_geno)
    if genotype:
        merged.update({str(k): str(v) for k, v in genotype.items()})
    norm_geno = normalize_human_genotype(merged)

    rng = np.random.default_rng(int(seed))
    ens = _simulate_human_at_age(
        age_months=age_clamped,
        sex=sex_clean,
        environment=env_clean,
        genotype=norm_geno,
        rng=rng,
        n_samples=max(20, int(n_samples)),
        upstream_cell_factor=upstream_cell_factor,
        upstream_cell_std=upstream_cell_std,
    )

    mass_stats = _summarize_samples(ens["mass"], "g")
    stature_stats = _summarize_samples(ens["stature"], "mm")
    ear_stats = _summarize_samples(ens["ear_length"], "mm")
    hind_stats = _summarize_samples(ens["hindlimb_length"], "mm")
    fore_stats = _summarize_samples(ens["forelimb_length"], "mm")
    girth_stats = _summarize_samples(ens["trunk_girth"], "mm")
    adip_stats = _summarize_samples(ens["adiposity"], "fraction")
    lean_stats = _summarize_samples(ens["lean_mass"], "g")
    kyph_stats = _summarize_samples(ens["kyphosis"], "index")
    fur_stats = _summarize_samples(ens["fur_length"], "mm")

    pig_desc, fur_style, skin_rgb, hair_rgb, eye_rgb, ear_in_rgb = _resolve_human_pigmentation(norm_geno)

    geom_mean = build_human_geometry(
        label="mean",
        sex=sex_clean,
        body_mass_g=mass_stats.mean,
        stature_mm=stature_stats.mean,
        ear_length_mm=ear_stats.mean,
        forelimb_length_mm=fore_stats.mean,
        hindlimb_length_mm=hind_stats.mean,
        adiposity=adip_stats.mean,
        muscle_factor=ens["muscle_factor"],
        kyphosis_index=kyph_stats.mean,
        fur_length_mm=fur_stats.mean,
        fur_style=fur_style,
        skin_rgb=skin_rgb,
        hair_rgb=hair_rgb,
        eye_rgb=eye_rgb,
        ear_inner_rgb=ear_in_rgb,
    )
    geom_minus = build_human_geometry(
        label="minus_1sigma",
        sex=sex_clean,
        body_mass_g=max(3200.0, mass_stats.mean - mass_stats.std),
        stature_mm=max(460.0, stature_stats.mean - stature_stats.std),
        ear_length_mm=max(30.0, ear_stats.mean - ear_stats.std),
        forelimb_length_mm=max(150.0, fore_stats.mean - fore_stats.std),
        hindlimb_length_mm=max(160.0, hind_stats.mean - hind_stats.std),
        adiposity=max(0.06, adip_stats.mean - adip_stats.std),
        muscle_factor=ens["muscle_factor"],
        kyphosis_index=max(0.03, kyph_stats.mean - kyph_stats.std),
        fur_length_mm=max(6.0, fur_stats.mean - fur_stats.std),
        fur_style=fur_style,
        skin_rgb=skin_rgb,
        hair_rgb=hair_rgb,
        eye_rgb=eye_rgb,
        ear_inner_rgb=ear_in_rgb,
    )
    geom_plus = build_human_geometry(
        label="plus_1sigma",
        sex=sex_clean,
        body_mass_g=mass_stats.mean + mass_stats.std,
        stature_mm=stature_stats.mean + stature_stats.std,
        ear_length_mm=ear_stats.mean + ear_stats.std,
        forelimb_length_mm=fore_stats.mean + fore_stats.std,
        hindlimb_length_mm=hind_stats.mean + hind_stats.std,
        adiposity=min(0.48, adip_stats.mean + adip_stats.std),
        muscle_factor=ens["muscle_factor"],
        kyphosis_index=min(0.32, kyph_stats.mean + kyph_stats.std),
        fur_length_mm=fur_stats.mean + fur_stats.std,
        fur_style=fur_style,
        skin_rgb=skin_rgb,
        hair_rgb=hair_rgb,
        eye_rgb=eye_rgb,
        ear_inner_rgb=ear_in_rgb,
    )

    curve_ages = (1.0, 12.0, 36.0, 72.0, 120.0, 168.0, 216.0, 300.0, 420.0, 480.0, 600.0, 720.0, 840.0, 960.0, 1080.0)
    curve_pts: list[GrowthCurvePoint] = []
    curve_rng = np.random.default_rng(int(seed) + 5051)
    for ca in curve_ages:
        c_ens = _simulate_human_at_age(
            age_months=ca,
            sex=sex_clean,
            environment=env_clean,
            genotype=norm_geno,
            rng=curve_rng,
            n_samples=min(int(n_samples), 120),
            upstream_cell_factor=upstream_cell_factor,
            upstream_cell_std=upstream_cell_std,
        )
        m_s = _summarize_samples(c_ens["mass"], "g")
        l_s = _summarize_samples(c_ens["stature"], "mm")
        curve_pts.append(
            GrowthCurvePoint(
                age_months=ca,
                mass_mean_g=m_s.mean,
                mass_std_g=m_s.std,
                mass_p05_g=m_s.p05,
                mass_p95_g=m_s.p95,
                body_length_mean_mm=l_s.mean,
                body_length_std_mm=l_s.std,
            )
        )

    prov_notes: list[str] = [
        "Baseline growth: Homo sapiens WHO/CDC somatic allometry (reference adult male ~78 kg / 176 cm, female ~65 kg / 163 cm).",
        f"Environment: {HUMAN_ENVIRONMENTS[env_clean]['label']}.",
    ]
    active_muts = [
        f"{sym}={al}" for sym, al in norm_geno.items() if al != HUMAN_LOCI[sym].default_allele
    ]
    if active_muts:
        prov_notes.append("Active non-default human loci: " + ", ".join(active_muts) + ".")
    else:
        prov_notes.append("Genotype: reference Homo sapiens baseline alleles.")
    if genome_prov:
        prov_notes.append(
            "Genome-derived alleles: " + ", ".join(f"{loc}={a} ({s})" for loc, a, s in genome_prov)
        )

    return HumanOrganismData(
        species=HUMAN_SPECIES,
        strain=HUMAN_STRAIN,
        sex=sex_clean,
        age_months=age_clamped,
        life_stage=_human_life_stage(age_clamped),
        environment=env_clean,
        genotype=tuple(sorted(norm_geno.items())),
        genome_derived_loci=genome_prov,
        body_mass_g=mass_stats,
        body_length_mm=stature_stats,
        ear_length_mm=ear_stats,
        hindlimb_length_mm=hind_stats,
        forelimb_length_mm=fore_stats,
        trunk_girth_mm=girth_stats,
        adiposity_fraction=adip_stats,
        lean_mass_g=lean_stats,
        kyphosis_index=kyph_stats,
        fur_length_mm=fur_stats,
        coat_phenotype=pig_desc,
        geometry_mean=geom_mean,
        geometry_minus_1sigma=geom_minus,
        geometry_plus_1sigma=geom_plus,
        growth_curve=tuple(curve_pts),
        n_mc_samples=max(20, int(n_samples)),
        environmental_cv_floor=float(ens["env_cv_floor"]),
        genetic_uncertainty_fraction=float(ens["genetic_uncertainty_fraction"]),
        upstream_cell_factor=upstream_cell_factor,
        provenance_notes=tuple(prov_notes),
        scope_caveat=HUMAN_SCOPE_CAVEAT,
    )


def build_human_organism_signals(
    data: HumanOrganismData, *, source: str = "scale/organism"
) -> list[UncertaintySignal]:
    """Build UncertaintySignal diagnostics for the Human organism model."""
    mass_cv = data.body_mass_g.std / max(1e-6, data.body_mass_g.mean)
    ens_val = min(1.0, max(0.05, mass_cv / 0.35))
    gen_cv = mass_cv * math.sqrt(max(0.0, data.genetic_uncertainty_fraction))
    gen_val = min(1.0, max(0.02, gen_cv / 0.25))
    return [
        UncertaintySignal(
            kind=SignalKind.GENETIC_EFFECT_UNCERTAINTY,
            value=round(gen_val, 4),
            raw=round(gen_cv * 100.0, 3),
            units="% CV (genetic effect SE)",
            source=source,
            calibrated=False,
            details={
                "genetic_variance_fraction": round(data.genetic_uncertainty_fraction, 4),
                "genotype": data.genotype_dict(),
            },
        ),
        UncertaintySignal(
            kind=SignalKind.ENSEMBLE_DISAGREEMENT,
            value=round(ens_val, 4),
            raw=round(data.body_mass_g.std / 1000.0, 4),
            units="kg (body mass std)",
            source=source,
            calibrated=False,
            details={
                "n_mc_samples": data.n_mc_samples,
                "mass_mean_kg": round(data.body_mass_g.mean / 1000.0, 3),
                "mass_cv": round(mass_cv, 4),
                "environmental_cv_floor": round(data.environmental_cv_floor, 4),
            },
        ),
        UncertaintySignal(
            kind=SignalKind.MODEL_SCOPE_CAVEAT,
            value=0.35,
            raw=0.35,
            units="template approximation index",
            source=source,
            calibrated=False,
            details={"scope_caveat": data.scope_caveat},
        ),
    ]


def human_organism_feature(
    name: str = "scale/organism",
    *,
    sex: str = "male",
    age_months: float = HUMAN_DEFAULT_AGE_MONTHS,
    environment: str = "balanced_active",
    genotype: Mapping[str, str] | None = None,
    genome_feature: Feature | None = None,
    cell_feature: Feature | None = None,
    n_samples: int = HUMAN_DEFAULT_MC_SAMPLES,
    seed: int = HUMAN_DEFAULT_SEED,
) -> Feature:
    """Wrap the Homo sapiens organism model as a cacheable FabricaBio Feature."""
    norm_override = normalize_human_genotype(genotype)
    inputs: list[Feature] = []
    if genome_feature is not None:
        inputs.append(genome_feature)
    if cell_feature is not None:
        inputs.append(cell_feature)

    params: dict[str, Any] = {
        "species": HUMAN_SPECIES,
        "strain": HUMAN_STRAIN,
        "sex": str(sex).strip().lower(),
        "age_months": round(float(age_months), 4),
        "environment": str(environment).strip().lower(),
        "genotype": sorted(norm_override.items()),
        "n_samples": int(n_samples),
        "seed": int(seed),
    }

    def compute(p: dict[str, Any], upstream: list[Result]) -> Result:
        up_map = {feat.name: res for feat, res in zip(inputs, upstream, strict=False)}
        genome_val: MultiGenomeData | GenomeData | None = None
        if genome_feature is not None and genome_feature.name in up_map:
            gv = up_map[genome_feature.name].value
            if isinstance(gv, (MultiGenomeData, GenomeData)):
                genome_val = gv

        cell_factor: float | None = None
        cell_std = 0.0
        if cell_feature is not None and cell_feature.name in up_map:
            cv = up_map[cell_feature.name].value
            if hasattr(cv, "relative_objective_mean"):
                cell_factor = float(cv.relative_objective_mean)
                cell_std = float(getattr(cv, "objective_std", 0.0)) / max(
                    1e-6, float(getattr(cv, "objective_mean", 1.0))
                )

        data = compute_human_morphology(
            sex=str(p["sex"]),
            age_months=float(p["age_months"]),
            environment=str(p["environment"]),
            genotype=dict(p["genotype"]),
            genome=genome_val,
            upstream_cell_factor=cell_factor,
            upstream_cell_std=cell_std,
            n_samples=int(p["n_samples"]),
            seed=int(p["seed"]),
        )
        signals = build_human_organism_signals(data, source=name)
        mass_cv = data.body_mass_g.std / max(1e-6, data.body_mass_g.mean)
        overall_u = min(1.0, max(0.15, mass_cv / 0.35))
        return Result(
            value=data,
            uncertainty=overall_u,
            fidelity="parametric-allometric",
            meta={
                "species": HUMAN_SPECIES,
                "strain": HUMAN_STRAIN,
                "sex": data.sex,
                "age_months": data.age_months,
                "environment": data.environment,
                SIGNALS_META_KEY: signals_to_meta(signals),
            },
        )

    return Feature(name=name, kind="organism", compute=compute, inputs=inputs, params=params)


def parse_human_organism_context(context: str) -> dict[str, Any]:
    """Parse ScaleLevelSpec.context for the Homo sapiens organism model."""
    out: dict[str, Any] = {
        "sex": "male",
        "age_months": HUMAN_DEFAULT_AGE_MONTHS,
        "environment": "balanced_active",
        "genotype": {},
    }
    raw = (context or "").strip()
    if not raw:
        return out
    tokens = [t.strip() for t in re.split(r"[,;\n]+", raw) if t.strip()]
    for tok in tokens:
        low = tok.lower()
        if "=" in tok:
            k, v = [p.strip() for p in tok.split("=", 1)]
            kl = k.lower()
            if kl == "sex" and v.lower() in HUMAN_SEXES:
                out["sex"] = v.lower()
            elif kl in ("age", "age_months"):
                m = re.search(r"([0-9]+(?:\.[0-9]+)?)", v)
                if m:
                    out["age_months"] = max(
                        HUMAN_MIN_AGE_MONTHS, min(HUMAN_MAX_AGE_MONTHS, float(m.group(1)))
                    )
            elif kl in ("env", "environment", "diet") and v.lower() in HUMAN_ENVIRONMENTS:
                out["environment"] = v.lower()
            elif kl in _HUMAN_LOCUS_ALIASES:
                out["genotype"][_HUMAN_LOCUS_ALIASES[kl]] = v
        elif low in HUMAN_SEXES:
            out["sex"] = low
        elif low in HUMAN_ENVIRONMENTS:
            out["environment"] = low
        elif re.match(r"^[0-9]+(?:\.[0-9]+)?\s*(?:mo|months?)$", low):
            m = re.match(r"^([0-9]+(?:\.[0-9]+)?)", low)
            if m:
                out["age_months"] = max(
                    HUMAN_MIN_AGE_MONTHS, min(HUMAN_MAX_AGE_MONTHS, float(m.group(1)))
                )
    return out

"""Parametric Organism-level model for Oryctolagus cuniculus (Rabbit reference).

This module implements a scientifically honest, literature-grounded parametric
3D allometric morphology model for the European / New Zealand White laboratory
rabbit (Oryctolagus cuniculus) wired into FabricaBio's Feature DAG,
MultiGenomeData, and UncertaintySignal architecture.

Scientific scope & honesty:
- This is NOT a first-principles DNA-to-3D developmental morphogenesis simulator.
- Baseline growth and aging trajectories (0.5 to 120 months / 0.5 mo kit to 10 yr
  aged) follow published New Zealand White / laboratory O. cuniculus Gompertz
  growth curves (adult body mass ~3.8-4.5 kg, with does slightly heavier than
  bucks at maturity) plus late-life lean-mass drift and spinal osteoarthritis /
  kyphosis scaling.
- Single-gene trait effects use published rabbit genetics effect sizes and
  standard errors for 7 well-characterized loci (HMGA2, MSTN, TYR, MC1R, ASIP,
  FGF5, LIPH), plus 1 explicitly labeled polygenic breed-selected trait
  (EAR_CARRIAGE: erect / half-lop / full-lop crown-cartilage phenotype).
- Unmodeled polygenic background, husbandry/microbiome, and individual biological
  variation are represented explicitly via an irreducible environmental variance
  floor (~9.5-13% CV in adult body mass on standard pellet + hay, higher on
  high-energy diets and in geriatric rabbits) propagated through a seeded Monte
  Carlo ensemble.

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
# Constants, reference metadata, and literature-grounded rabbit trait loci
# ---------------------------------------------------------------------------

RABBIT_SPECIES = "Oryctolagus cuniculus"
RABBIT_STRAIN = "New Zealand White / wild-type European rabbit reference"
RABBIT_MIN_AGE_MONTHS = 0.5
RABBIT_MAX_AGE_MONTHS = 120.0
RABBIT_DEFAULT_AGE_MONTHS = 48.0  # Middle-aged (4 yr) adult reference
RABBIT_DEFAULT_MC_SAMPLES = 200
RABBIT_DEFAULT_SEED = 42

RABBIT_SEXES = ("female", "male")

RABBIT_ENVIRONMENTS: dict[str, dict[str, Any]] = {
    "standard_pellet_hay": {
        "label": "Standard Pellet + Hay (reference)",
        "description": "Balanced laboratory rabbit diet (ad libitum timothy hay + measured pelleted ration).",
        "mass_adult_mult": 1.0,
        "mass_adult_se": 0.025,
        "adiposity_delta": 0.0,
        "kyphosis_mult": 1.0,
        "cv_mult": 1.0,
    },
    "high_energy_diet": {
        "label": "High-Energy Diet (ad lib concentrate)",
        "description": "Calorie-dense ad libitum pelleted/concentrate diet: increases adult mass "
        "(+20-28%), abdominal adiposity, spinal loading, and inter-individual variance.",
        "mass_adult_mult": 1.24,
        "mass_adult_se": 0.07,
        "adiposity_delta": 0.14,
        "kyphosis_mult": 1.15,
        "cv_mult": 1.40,
    },
    "restricted_forage": {
        "label": "Restricted Forage (high-fiber)",
        "description": "High-fiber hay-dominant ration with restricted pellets: leaner body "
        "condition (-14-18% adult mass) and slower age-related lean-mass & postural drift.",
        "mass_adult_mult": 0.84,
        "mass_adult_se": 0.035,
        "adiposity_delta": -0.07,
        "kyphosis_mult": 0.72,
        "cv_mult": 0.88,
    },
}

RABBIT_LIFE_STAGE_PRESETS: tuple[dict[str, Any], ...] = (
    {"id": "kit", "label": "Kit", "age_months": 1.0, "note": "~4 weeks, weaning"},
    {"id": "juvenile", "label": "Juvenile", "age_months": 3.0, "note": "~13 weeks, rapid growth"},
    {"id": "young_adult", "label": "Young Adult", "age_months": 8.0, "note": "~8 mo, skeletal maturity"},
    {"id": "middle_aged", "label": "Middle-Aged", "age_months": 48.0, "note": "~4 yr, prime adult"},
    {"id": "aged", "label": "Aged", "age_months": 96.0, "note": "~8 yr, geriatric & osteoarthritis"},
)

RABBIT_SCOPE_CAVEAT = (
    "Parametric allometric template grounded in New Zealand White / Oryctolagus cuniculus "
    "Gompertz growth curves and published rabbit genetic loci (HMGA2, MSTN, TYR, MC1R, ASIP, "
    "FGF5, LIPH) plus a polygenic breed-selected ear-carriage trait, with an explicit "
    "irreducible environmental variance floor. Not a first-principles DNA-to-3D "
    "developmental morphogenesis simulation."
)

RABBIT_LOCI: dict[str, LocusSpec] = {
    "HMGA2": LocusSpec(
        symbol="HMGA2",
        name="High mobility group AT-hook 2 (Dwarf locus Dw)",
        alleles=("wt", "dw_het"),
        default_allele="wt",
        phenotype_summary="dw/+ (true dwarf, e.g. Netherland Dwarf): ~46% reduced adult body mass & ~42% shorter ears (dw/dw 'peanut' is neonatal lethal)",
        citation="Carneiro et al. (2017) PNAS 114:12525 (12.1 kb HMGA2 deletion)",
        category="size",
        notes="Homozygous dw/dw ('peanut') is neonatal lethal within days of birth; only wt (+/+) and dw_het (dw/+) are viable postnatal states.",
    ),
    "MSTN": LocusSpec(
        symbol="MSTN",
        name="Myostatin (GDF8)",
        alleles=("wt", "het", "hom_lof"),
        default_allele="wt",
        phenotype_summary="Mstn-/-: double-muscled lagomorph (~25% higher lean/body mass, muscular hindquarters & wider trunk girth)",
        citation="Lv et al. (2016) Sci Rep 6:25029 (CRISPR MSTN knockout in O. cuniculus)",
        category="muscle",
    ),
    "TYR": LocusSpec(
        symbol="TYR",
        name="Tyrosinase (Albino series C locus)",
        alleles=("wt", "het", "himalayan", "albino"),
        default_allele="wt",
        phenotype_summary="c/c (albino, New Zealand White): white coat & pink eyes (epistatic); c^h/c^h (Himalayan): temperature-sensitive white body with dark ears, nose, paws & tail",
        citation="Aigner et al. (2000) Mamm Genome 11:881 (TYR T373K albino, H420R Himalayan)",
        category="pigmentation",
    ),
    "MC1R": LocusSpec(
        symbol="MC1R",
        name="Melanocortin 1 receptor (Extension locus E)",
        alleles=("wt", "dominant_black", "recessive_red"),
        default_allele="wt",
        phenotype_summary="e/e (non-extension): fawn/red-orange pheomelanin coat; E^D/-: dominant self-black (masked by TYR c/c)",
        citation="Fontanesi et al. (2006, 2010) Anim Genet 37:565 / 41:478",
        category="pigmentation",
    ),
    "ASIP": LocusSpec(
        symbol="ASIP",
        name="Agouti signaling protein (Agouti locus A)",
        alleles=("wt", "het", "self_nonagouti"),
        default_allele="wt",
        phenotype_summary="A/- (wt): wild-type agouti brown-grey ticked coat with pale belly; a/a: self/solid dark coat",
        citation="Fontanesi et al. (2010) Genomics 95:166 (ASIP insertion in non-agouti rabbits)",
        category="pigmentation",
    ),
    "FGF5": LocusSpec(
        symbol="FGF5",
        name="Fibroblast growth factor 5 (Angora locus l)",
        alleles=("wt", "het", "hom_lof"),
        default_allele="wt",
        phenotype_summary="l/l (Angora): prolonged anagen phase producing ~3.0x longer wool pelage (~75-85 mm)",
        citation="Mulsant et al. (2004); Xu et al. (2020) Front Genet 11:573",
        category="coat",
    ),
    "LIPH": LocusSpec(
        symbol="LIPH",
        name="Lipase H (Rex locus r)",
        alleles=("wt", "het", "hom_lof"),
        default_allele="wt",
        phenotype_summary="r/r (Rex): ~50% shorter plush velvet coat (~13 mm) with shortened, curled vibrissae",
        citation="Diribarne et al. (2011) PLoS ONE 6:e19281 (LIPH 1362delA)",
        category="coat",
    ),
    "EAR_CARRIAGE": LocusSpec(
        symbol="EAR_CARRIAGE",
        name="Ear carriage (polygenic crown-cartilage trait)",
        alleles=("erect", "half_lop", "full_lop"),
        default_allele="erect",
        phenotype_summary="Polygenic breed-selected crown-cartilage & cranial width trait (NOT a single Mendelian gene): erect (~15 deg), half-lop (~55 deg), or full-lop (~110 deg)",
        citation="Breed selection (Holland/French Lop); Carneiro et al. (2014) Science 345:1074",
        category="polygenic",
        notes="Explicitly modeled as a polygenic breed-selected morphological trait rather than a single-gene Mendelian locus.",
    ),
}

_RABBIT_LOCUS_ALIASES: dict[str, str] = {
    "hmga2": "HMGA2",
    "dw": "HMGA2",
    "dwarf": "HMGA2",
    "mstn": "MSTN",
    "gdf8": "MSTN",
    "myostatin": "MSTN",
    "tyr": "TYR",
    "tyrosinase": "TYR",
    "albino": "TYR",
    "himalayan": "TYR",
    "c_locus": "TYR",
    "mc1r": "MC1R",
    "extension": "MC1R",
    "e_locus": "MC1R",
    "asip": "ASIP",
    "agouti": "ASIP",
    "a_locus": "ASIP",
    "fgf5": "FGF5",
    "angora": "FGF5",
    "liph": "LIPH",
    "rex": "LIPH",
    "ear_carriage": "EAR_CARRIAGE",
    "ear": "EAR_CARRIAGE",
    "lop": "EAR_CARRIAGE",
}

_RABBIT_ALLELE_ALIASES: dict[str, dict[str, str]] = {
    "HMGA2": {
        "+/+": "wt",
        "wt": "wt",
        "wildtype": "wt",
        "dw/+": "dw_het",
        "+/dw": "dw_het",
        "het": "dw_het",
        "dw_het": "dw_het",
        "dwarf": "dw_het",
    },
    "MSTN": {
        "+/+": "wt",
        "wt": "wt",
        "+/-": "het",
        "het": "het",
        "-/-": "hom_lof",
        "ko": "hom_lof",
        "lof": "hom_lof",
        "hom_lof": "hom_lof",
    },
    "TYR": {
        "+/+": "wt",
        "c/+": "het",
        "C/C": "wt",
        "wt": "wt",
        "het": "het",
        "+/-": "het",
        "c^h/c^h": "himalayan",
        "ch/ch": "himalayan",
        "himalayan": "himalayan",
        "c/c": "albino",
        "albino": "albino",
        "-/-": "albino",
        "hom_lof": "albino",
        "ko": "albino",
    },
    "MC1R": {
        "+/+": "wt",
        "E/E": "wt",
        "wt": "wt",
        "E^D/-": "dominant_black",
        "e^d": "dominant_black",
        "ed": "dominant_black",
        "dominant_black": "dominant_black",
        "gof": "dominant_black",
        "black": "dominant_black",
        "e/e": "recessive_red",
        "recessive_red": "recessive_red",
        "fawn": "recessive_red",
        "red": "recessive_red",
        "-/-": "recessive_red",
        "hom_lof": "recessive_red",
    },
    "ASIP": {
        "+/+": "wt",
        "A/A": "wt",
        "wt": "wt",
        "A/a": "het",
        "het": "het",
        "+/-": "het",
        "a/a": "self_nonagouti",
        "self_nonagouti": "self_nonagouti",
        "self": "self_nonagouti",
        "nonagouti": "self_nonagouti",
        "-/-": "self_nonagouti",
        "hom_lof": "self_nonagouti",
    },
    "FGF5": {
        "+/+": "wt",
        "L/L": "wt",
        "wt": "wt",
        "L/l": "het",
        "+/-": "het",
        "het": "het",
        "l/l": "hom_lof",
        "angora": "hom_lof",
        "-/-": "hom_lof",
        "hom_lof": "hom_lof",
    },
    "LIPH": {
        "+/+": "wt",
        "R/R": "wt",
        "wt": "wt",
        "R/r": "het",
        "+/-": "het",
        "het": "het",
        "r/r": "hom_lof",
        "rex": "hom_lof",
        "-/-": "hom_lof",
        "hom_lof": "hom_lof",
    },
    "EAR_CARRIAGE": {
        "erect": "erect",
        "wt": "erect",
        "up": "erect",
        "half_lop": "half_lop",
        "half-lop": "half_lop",
        "airplane": "half_lop",
        "full_lop": "full_lop",
        "full-lop": "full_lop",
        "lop": "full_lop",
    },
}

_LETHAL_HMGA2_ALIASES = frozenset({"dw/dw", "dw_hom", "hom_lof", "hom", "-/-", "ko", "peanut"})


# ---------------------------------------------------------------------------
# Frozen, pickle-free data containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RabbitMorphologyGeometry:
    """Parametric 3D anatomical geometry of a rabbit (mean or +/- 1sigma envelope).

    Coordinate convention (right-handed, mm):
        +X: anterior (towards snout), 0 at rump/pelvis base
        +Y: dorsal (upward, 0 at ground plane)
        +Z: right lateral (+Z right, -Z left)
    """

    label: str
    body_mass_g: float
    body_length_mm: float
    torso_length_mm: float
    torso_radius_y_mm: float
    torso_radius_z_mm: float
    head_length_mm: float
    head_radius_mm: float
    snout_length_mm: float
    ear_length_mm: float
    ear_width_mm: float
    ear_lop_angle_deg: float
    tail_length_mm: float
    tail_radius_mm: float
    forelimb_length_mm: float
    hindlimb_length_mm: float
    limb_radius_mm: float
    kyphosis_index: float
    fur_length_mm: float
    fur_style: str  # "normal" | "angora" | "rex"
    coat_rgb: tuple[int, int, int]
    belly_rgb: tuple[int, int, int]
    point_rgb: tuple[int, int, int]
    eye_rgb: tuple[int, int, int]
    ear_inner_rgb: tuple[int, int, int]
    tail_rgb: tuple[int, int, int]
    spine_points: tuple[tuple[float, float, float], ...]
    ear_left_points: tuple[tuple[float, float, float], ...]
    ear_right_points: tuple[tuple[float, float, float], ...]
    segments: tuple[BodySegment, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "body_mass_g": round(self.body_mass_g, 2),
            "body_length_mm": round(self.body_length_mm, 2),
            "torso_length_mm": round(self.torso_length_mm, 2),
            "torso_radius_y_mm": round(self.torso_radius_y_mm, 2),
            "torso_radius_z_mm": round(self.torso_radius_z_mm, 2),
            "head_length_mm": round(self.head_length_mm, 2),
            "head_radius_mm": round(self.head_radius_mm, 2),
            "snout_length_mm": round(self.snout_length_mm, 2),
            "ear_length_mm": round(self.ear_length_mm, 2),
            "ear_width_mm": round(self.ear_width_mm, 2),
            "ear_lop_angle_deg": round(self.ear_lop_angle_deg, 1),
            "tail_length_mm": round(self.tail_length_mm, 2),
            "tail_radius_mm": round(self.tail_radius_mm, 2),
            "forelimb_length_mm": round(self.forelimb_length_mm, 2),
            "hindlimb_length_mm": round(self.hindlimb_length_mm, 2),
            "limb_radius_mm": round(self.limb_radius_mm, 2),
            "kyphosis_index": round(self.kyphosis_index, 4),
            "fur_length_mm": round(self.fur_length_mm, 2),
            "fur_style": self.fur_style,
            "coat_rgb": list(self.coat_rgb),
            "belly_rgb": list(self.belly_rgb),
            "point_rgb": list(self.point_rgb),
            "eye_rgb": list(self.eye_rgb),
            "ear_inner_rgb": list(self.ear_inner_rgb),
            "tail_rgb": list(self.tail_rgb),
            "spine_points": [[round(c, 3) for c in pt] for pt in self.spine_points],
            "ear_left_points": [[round(c, 3) for c in pt] for pt in self.ear_left_points],
            "ear_right_points": [[round(c, 3) for c in pt] for pt in self.ear_right_points],
            "segments": [s.to_dict() for s in self.segments],
        }


@dataclass(frozen=True)
class RabbitOrganismData:
    """Complete output of the parametric Oryctolagus cuniculus organism model."""

    species: str
    strain: str
    sex: str
    age_months: float
    life_stage: str
    environment: str
    genotype: tuple[tuple[str, str], ...]
    genome_derived_loci: tuple[tuple[str, str, str], ...]
    body_mass_g: MeasurementStats
    body_length_mm: MeasurementStats
    ear_length_mm: MeasurementStats
    ear_lop_angle_deg: MeasurementStats
    hindlimb_length_mm: MeasurementStats
    tail_length_mm: MeasurementStats
    trunk_girth_mm: MeasurementStats
    adiposity_fraction: MeasurementStats
    lean_mass_g: MeasurementStats
    kyphosis_index: MeasurementStats
    fur_length_mm: MeasurementStats
    coat_phenotype: str
    geometry_mean: RabbitMorphologyGeometry
    geometry_minus_1sigma: RabbitMorphologyGeometry
    geometry_plus_1sigma: RabbitMorphologyGeometry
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
            "species_id": "rabbit",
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
                "ear_lop_angle_deg": self.ear_lop_angle_deg.to_dict(),
                "hindlimb_length_mm": self.hindlimb_length_mm.to_dict(),
                "tail_length_mm": self.tail_length_mm.to_dict(),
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


def _rabbit_life_stage(age_months: float) -> str:
    if age_months < 2.0:
        return "kit"
    if age_months < 6.0:
        return "juvenile"
    if age_months < 24.0:
        return "young_adult"
    if age_months < 72.0:
        return "middle_aged"
    return "aged"


def normalize_rabbit_genotype(genotype: Mapping[str, str] | None) -> dict[str, str]:
    """Validate and normalize a rabbit locus->allele mapping onto RABBIT_LOCI defaults."""
    resolved = {sym: spec.default_allele for sym, spec in RABBIT_LOCI.items()}
    if not genotype:
        return resolved

    for raw_k, raw_v in genotype.items():
        key = _RABBIT_LOCUS_ALIASES.get(str(raw_k).strip().lower())
        if key is None:
            raise ValueError(
                f"Unknown rabbit locus {raw_k!r}; supported loci: {tuple(RABBIT_LOCI)}"
            )
        spec = RABBIT_LOCI[key]
        raw_val = str(raw_v).strip()
        low_val = raw_val.lower()

        if key == "HMGA2" and low_val in _LETHAL_HMGA2_ALIASES:
            raise ValueError(
                f"HMGA2 homozygous dwarf ({raw_v!r}, dw/dw 'peanut') is neonatal lethal "
                "and not a viable postnatal state; use 'wt' (+/+) or 'dw_het' (dw/+)."
            )

        alias_map = _RABBIT_ALLELE_ALIASES.get(key, {})
        val = alias_map.get(raw_val) or alias_map.get(low_val) or low_val
        if val not in spec.alleles:
            raise ValueError(
                f"Invalid allele {raw_v!r} for rabbit locus {key}; allowed: {spec.alleles}"
            )
        resolved[key] = val
    return resolved


def extract_rabbit_loci_from_genome(
    genome: MultiGenomeData | GenomeData | None,
) -> tuple[dict[str, str], tuple[tuple[str, str, str], ...]]:
    """Infer rabbit trait locus states from MultiGenomeData / GenomeData annotations & edits."""
    if genome is None:
        return {}, ()
    mg = as_multi_genome(genome)
    inferred: dict[str, str] = {}
    provenance: list[tuple[str, str, str]] = []

    ko_symbols: set[str] = set()
    for entry in mg.edit_history:
        low = entry.lower()
        if any(tok in low for tok in ("knockout", "delete", "remove", "disrupt", "lof")):
            for alias, sym in _RABBIT_LOCUS_ALIASES.items():
                if len(alias) >= 3 and re.search(rf"\b{re.escape(alias)}\b", low):
                    ko_symbols.add(sym)

    for contig in mg.contigs:
        for ann in contig.annotations:
            quals = {k.lower(): " ".join(vals) for k, vals in ann.qualifiers}
            candidates = [ann.name.strip().lower()]
            for k in ("gene", "locus", "symbol"):
                v = quals.get(k)
                if v:
                    candidates.append(v.strip().lower())
            matched_sym: str | None = None
            for cand in candidates:
                if cand in _RABBIT_LOCUS_ALIASES:
                    matched_sym = _RABBIT_LOCUS_ALIASES[cand]
                    break
            if matched_sym is None:
                continue

            spec = RABBIT_LOCI[matched_sym]
            note_blob = " ".join(
                [
                    ann.name,
                    quals.get("allele", ""),
                    quals.get("genotype", ""),
                    quals.get("phenotype", ""),
                    quals.get("note", ""),
                ]
            ).lower()

            explicit_al = quals.get("allele", "").strip()
            allele: str | None = None
            reason = f"contig '{contig.name}' annotation '{ann.name}'"

            if explicit_al:
                low_ex = explicit_al.lower()
                if matched_sym == "HMGA2" and low_ex in _LETHAL_HMGA2_ALIASES:
                    raise ValueError(
                        f"Genome annotation '{ann.name}' specifies neonatal-lethal HMGA2 dw/dw ('{explicit_al}')"
                    )
                amap = _RABBIT_ALLELE_ALIASES.get(matched_sym, {})
                cand_al = amap.get(explicit_al) or amap.get(low_ex) or low_ex
                if cand_al in spec.alleles:
                    allele = cand_al
                    reason += f" (allele={explicit_al})"

            if allele is None:
                if matched_sym == "HMGA2":
                    if any(w in note_blob for w in ("dw/dw", "peanut", "hom_lof")):
                        raise ValueError(
                            f"Genome annotation '{ann.name}' specifies neonatal-lethal HMGA2 dw/dw"
                        )
                    if any(w in note_blob for w in ("dw/+", "dwarf", "het", "knockout", "del", "lof")):
                        allele = "dw_het"
                        reason += " (HMGA2 dw/+ dwarf deletion)"
                    else:
                        allele = "wt"
                elif matched_sym == "TYR":
                    if any(w in note_blob for w in ("himalayan", "c^h", "ch/ch", "h420r")):
                        allele = "himalayan"
                        reason += " (TYR Himalayan acromelanism)"
                    elif any(w in note_blob for w in ("albino", "c/c", "hom_lof", "knockout", "null", "lof", "t373k")):
                        allele = "albino"
                        reason += " (TYR c/c albino)"
                    elif any(w in note_blob for w in ("het", "+/-")):
                        allele = "het"
                        reason += " (TYR heterozygous)"
                    else:
                        allele = "wt"
                elif matched_sym == "MC1R":
                    if any(w in note_blob for w in ("dominant_black", "e^d", "black", "gof")):
                        allele = "dominant_black"
                        reason += " (MC1R E^D dominant black)"
                    elif any(w in note_blob for w in ("e/e", "recessive_red", "fawn", "red", "hom_lof", "knockout", "lof")):
                        allele = "recessive_red"
                        reason += " (MC1R e/e non-extension)"
                    else:
                        allele = "wt"
                elif matched_sym == "ASIP":
                    if any(w in note_blob for w in ("a/a", "self", "nonagouti", "non-agouti", "hom_lof", "knockout", "lof")):
                        allele = "self_nonagouti"
                        reason += " (ASIP a/a self non-agouti)"
                    elif any(w in note_blob for w in ("het", "a/a" not in note_blob and "+/-")):
                        allele = "het"
                        reason += " (ASIP A/a heterozygous)"
                    else:
                        allele = "wt"
                elif matched_sym == "EAR_CARRIAGE":
                    if "full_lop" in note_blob or "full-lop" in note_blob or "lop" in note_blob:
                        allele = "half_lop" if "half" in note_blob else "full_lop"
                        reason += f" (ear carriage {allele})"
                    else:
                        allele = "erect"
                else:
                    if any(w in note_blob for w in ("hom_lof", "knockout", "_ko", " ko", "null", "lof", "frameshift", "disrupt", "l/l", "r/r", "angora", "rex")):
                        allele = "hom_lof"
                        reason += " (LOF/knockout annotation)"
                    elif any(w in note_blob for w in ("het", "+/-", "heterozyg")):
                        allele = "het"
                        reason += " (heterozygous annotation)"
                    else:
                        allele = "wt"

            if allele == "wt" and ann.role == "cds" and not contig.circular and ann.end > ann.start:
                cds_len = ann.end - ann.start
                if cds_len % 3 != 0:
                    if matched_sym == "HMGA2":
                        allele = "dw_het"
                    elif matched_sym == "TYR":
                        allele = "albino"
                    elif matched_sym == "MC1R":
                        allele = "recessive_red"
                    elif matched_sym == "ASIP":
                        allele = "self_nonagouti"
                    elif "hom_lof" in spec.alleles:
                        allele = "hom_lof"
                    reason += f" (CDS frameshift len={cds_len})"

            if allele in spec.alleles:
                inferred[matched_sym] = allele
                provenance.append((matched_sym, allele, reason))

    for sym in sorted(ko_symbols):
        if sym not in inferred:
            if sym == "HMGA2":
                al = "dw_het"
            elif sym == "TYR":
                al = "albino"
            elif sym == "MC1R":
                al = "recessive_red"
            elif sym == "ASIP":
                al = "self_nonagouti"
            elif "hom_lof" in RABBIT_LOCI[sym].alleles:
                al = "hom_lof"
            else:
                continue
            inferred[sym] = al
            provenance.append((sym, al, f"genome edit history knockout ({sym})"))

    return inferred, tuple(provenance)


# ---------------------------------------------------------------------------
# Baseline Oryctolagus cuniculus growth, aging, and allometric curves
# ---------------------------------------------------------------------------


def _baseline_rabbit_traits(age_months: float, sex: str) -> dict[str, float]:
    """New Zealand White / laboratory O. cuniculus baseline mean traits at a given age.

    Sexual dimorphism note: unlike mice, adult female rabbits (does) are slightly
    heavier and longer than males (bucks) at maturity (~4.30 kg vs ~4.05 kg at 48 mo).
    """
    is_female = sex == "female"
    # Gompertz body mass curve (g): asymptotic mature mass ~4300 g (F) / ~4050 g (M)
    a_mass = 4300.0 if is_female else 4050.0
    b_mass = 3.15
    k_mass = 0.58  # /month
    mass_gomp = a_mass * math.exp(-b_mass * math.exp(-k_mass * age_months))

    # Gentle prime-adult plateau (+2-3% between 18 and 60 mo) and geriatric sarcopenia (>66 mo)
    mid_bump = 1.0 + 0.025 * math.exp(-((age_months - 44.0) / 22.0) ** 2)
    senescence = 1.0 - 0.14 / (1.0 + math.exp(-(age_months - 88.0) / 10.0))
    mass_g = max(180.0, mass_gomp * mid_bump * senescence)

    # Nose-to-rump body length (mm): ~450 mm adult female, ~435 mm adult male
    a_len = 450.0 if is_female else 435.0
    body_len_mm = a_len * (1.0 - 0.66 * math.exp(-0.56 * age_months))
    # Slight age-related spinal compression (>72 mo)
    body_len_mm *= 1.0 - 0.025 / (1.0 + math.exp(-(age_months - 84.0) / 10.0))

    # Ear length (mm): iconic lagomorph pinnae (~114 mm F / ~110 mm M adult)
    a_ear = 114.0 if is_female else 110.0
    ear_len_mm = a_ear * (1.0 - 0.62 * math.exp(-0.68 * age_months))

    # Hindlimb length (mm): ~158 mm F / ~152 mm M adult
    a_hind = 158.0 if is_female else 152.0
    hind_len_mm = a_hind * (1.0 - 0.64 * math.exp(-0.60 * age_months))

    # Cotton tail length (mm): ~64 mm F / ~62 mm M adult
    a_tail = 64.0 if is_female else 62.0
    tail_len_mm = a_tail * (1.0 - 0.58 * math.exp(-0.65 * age_months))

    # Adiposity fraction: ~0.09 in kits, ~0.16 in prime adults, slightly higher in does
    base_adip = 0.09 + 0.075 / (1.0 + math.exp(-(age_months - 8.0) / 3.5))
    if is_female:
        base_adip += 0.015
    # Slight late-life fat-mass retention with lean sarcopenia
    base_adip += 0.02 / (1.0 + math.exp(-(age_months - 76.0) / 10.0))

    # Spinal curvature / osteoarthritis kyphosis index: ~0.045 prime adult -> ~0.165 aged (96 mo)
    kyphosis = 0.042 + 0.145 / (1.0 + math.exp(-(age_months - 80.0) / 9.5))

    # Developmental ramp for adult-onset genetic/environmental effects (0 -> 1 by ~6 mo)
    dev_ramp = 1.0 / (1.0 + math.exp(-(age_months - 2.2) / 0.9))

    return {
        "mass_g": mass_g,
        "body_length_mm": body_len_mm,
        "ear_length_mm": ear_len_mm,
        "hindlimb_length_mm": hind_len_mm,
        "tail_length_mm": tail_len_mm,
        "adiposity": base_adip,
        "kyphosis": kyphosis,
        "dev_ramp": dev_ramp,
    }


def _rabbit_coat_and_eye_colors(
    genotype: Mapping[str, str],
) -> tuple[
    tuple[int, int, int],
    tuple[int, int, int],
    tuple[int, int, int],
    tuple[int, int, int],
    tuple[int, int, int],
    tuple[int, int, int],
    str,
]:
    """Resolve coat, belly, acromelanic point, eye, ear-inner, and tail RGB + description.

    Epistasis:
      1. TYR albino (c/c): complete melanin loss -> pure white coat, pink eyes.
      2. TYR himalayan (c^h/c^h): temperature-sensitive tyrosinase -> white body,
         dark sepia-charcoal ears, nose, paws, and tail, ruby-pink eyes.
      3. MC1R recessive_red (e/e): warm fawn/red-orange pheomelanin coat.
      4. MC1R dominant_black (E^D/-): self-black coat.
      5. ASIP self_nonagouti (a/a): solid dark brown/black coat.
      6. Wild-type (A/-, C/-, E/-): agouti brown-grey ticked European rabbit coat
         with pale cream belly and bright white cotton-tail puff.
    """
    tyr = genotype["TYR"]
    mc1r = genotype["MC1R"]
    asip = genotype["ASIP"]
    fgf5 = genotype["FGF5"]
    liph = genotype["LIPH"]
    ear_c = genotype["EAR_CARRIAGE"]

    if tyr == "albino":
        coat = (244, 243, 240)
        belly = (250, 249, 247)
        point = (244, 243, 240)
        eye = (218, 92, 108)
        ear_in = (232, 182, 186)
        tail = (250, 249, 247)
        desc = "New Zealand White albino (TYR c/c, pink eyes)"
    elif tyr == "himalayan":
        coat = (244, 242, 238)
        belly = (248, 247, 244)
        point = (54, 46, 44)  # Dark acromelanic ears, nose, paws, tail!
        eye = (206, 86, 104)
        ear_in = (96, 78, 76)
        tail = (64, 55, 52)
        desc = "Himalayan acromelanic (TYR c^h/c^h, white body with dark ears/nose/paws/tail)"
    elif mc1r == "recessive_red":
        coat = (196, 134, 76)
        belly = (236, 214, 184)
        point = (176, 116, 62)
        eye = (48, 34, 26)
        ear_in = (212, 166, 152)
        tail = (238, 224, 204)
        desc = "Fawn / Red-orange non-extension (MC1R e/e)"
    elif mc1r == "dominant_black":
        coat = (44, 44, 48)
        belly = (58, 58, 64)
        point = (34, 34, 38)
        eye = (28, 26, 30)
        ear_in = (132, 108, 112)
        tail = (56, 56, 62)
        desc = "Dominant self-black (MC1R E^D/-)"
    elif asip == "self_nonagouti":
        coat = (66, 56, 50)
        belly = (84, 72, 64)
        point = (52, 44, 38)
        eye = (34, 26, 22)
        ear_in = (148, 122, 120)
        tail = (82, 72, 64)
        desc = "Self dark brown / non-agouti (ASIP a/a)"
    else:
        coat = (146, 124, 100)  # Wild-type European agouti brown-grey
        belly = (224, 214, 198)
        point = (118, 98, 78)
        eye = (42, 32, 24)
        ear_in = (206, 168, 160)
        tail = (242, 240, 236)  # Classic bright white cotton tail
        desc = "Wild-type agouti (A/-, C/-, E/-)"

    tags: list[str] = []
    if fgf5 == "hom_lof":
        tags.append("Angora wool (FGF5 l/l)")
    if liph == "hom_lof":
        tags.append("Rex velvet (LIPH r/r)")
    if ear_c == "half_lop":
        tags.append("half-lop ears")
    elif ear_c == "full_lop":
        tags.append("full-lop ears")
    if tags:
        desc += " · " + ", ".join(tags)

    return coat, belly, point, eye, ear_in, tail, desc


def _summarize_samples(arr: np.ndarray, units: str) -> MeasurementStats:
    return MeasurementStats(
        mean=float(np.mean(arr)),
        std=float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        p05=float(np.percentile(arr, 5)),
        p95=float(np.percentile(arr, 95)),
        units=units,
    )


# ---------------------------------------------------------------------------
# 3D Parametric Rabbit Geometry Builder
# ---------------------------------------------------------------------------


def build_rabbit_geometry(
    *,
    label: str,
    body_mass_g: float,
    body_length_mm: float,
    ear_length_mm: float,
    ear_lop_angle_deg: float,
    hindlimb_length_mm: float,
    tail_length_mm: float,
    adiposity: float,
    muscle_factor: float,
    kyphosis_index: float,
    fur_length_mm: float,
    fur_style: str,
    coat_rgb: tuple[int, int, int],
    belly_rgb: tuple[int, int, int],
    point_rgb: tuple[int, int, int],
    eye_rgb: tuple[int, int, int],
    ear_inner_rgb: tuple[int, int, int],
    tail_rgb: tuple[int, int, int],
) -> RabbitMorphologyGeometry:
    """Construct a 3D parametric lagomorph geometry (ellipsoid segments + spine + ear curves).

    Coordinate convention (right-handed, mm):
        +X: anterior (0 at rump/pelvis base, ~body_length_mm at snout tip)
        +Y: dorsal (0 at ground plane)
        +Z: right lateral (+Z right, -Z left)
    """
    body_len = max(160.0, float(body_length_mm))
    mass = max(150.0, float(body_mass_g))
    ear_len = max(25.0, float(ear_length_mm))
    lop_deg = max(5.0, min(125.0, float(ear_lop_angle_deg)))
    hind_len = max(60.0, float(hindlimb_length_mm))
    tail_len = max(22.0, float(tail_length_mm))

    # Torso & head proportions
    torso_len = body_len * 0.74
    head_len = body_len * 0.24
    snout_len = head_len * 0.42

    # Allometric torso volume from mass (density ~1.03 g/cm^3, ~74% in trunk+haunches)
    vol_mm3 = (mass / 1.03) * 1000.0 * 0.74
    r_eq = math.sqrt(max(400.0, vol_mm3 / ((4.0 / 3.0) * math.pi * (torso_len * 0.5))))
    # Adiposity broadens trunk laterally; muscle broadens haunches & shoulders
    r_z = r_eq * (0.94 + 0.50 * max(0.0, adiposity - 0.14) + 0.14 * (muscle_factor - 1.0))
    r_y = r_eq * (1.03 + 0.28 * max(0.0, adiposity - 0.14) + 0.10 * (muscle_factor - 1.0))

    # Angora wool adds visible loft to silhouette; Rex is sleek
    coat_loft = max(0.0, (fur_length_mm - 25.0) * 0.18)
    r_z_vis = r_z + coat_loft
    r_y_vis = r_y + coat_loft

    head_r = max(26.0, min(head_len * 0.52, r_y * 0.56))
    ear_w = max(14.0, ear_len * 0.24)
    tail_r = max(14.0, tail_len * 0.40 + coat_loft * 0.35)
    fore_len = hind_len * 0.68
    limb_r = max(12.0, r_eq * 0.20 * (0.95 + 0.18 * (muscle_factor - 1.0)))

    # Ground clearance: rabbits crouch/sit with rounded haunches low to the ground
    ground_y = max(18.0, fore_len * 0.22)
    base_y = ground_y + r_y * 0.88

    # Spine centerline (10 points from rump x=0 to head crown): characteristic lagomorph arch + aging kyphosis
    arch_amp = (0.13 + kyphosis_index * 1.15) * r_y
    spine_pts: list[tuple[float, float, float]] = []
    for i in range(10):
        u = i / 9.0
        x = u * (torso_len + head_len * 0.58)
        # Lagomorph back rises strongly over lumbar/haunches (u~0.35), dips slightly at neck (u~0.8), rises to head
        if u <= 0.78:
            t = u / 0.78
            arch = math.sin(math.pi * (t ** 0.85)) * arch_amp
            slope = (0.06 - 0.14 * t) * r_y
            y = base_y + arch + slope
        else:
            t = (u - 0.78) / 0.22
            # Head held slightly elevated above shoulder line
            y = base_y - 0.06 * r_y + t * (head_r * 0.46)
        spine_pts.append((x, y, 0.0))

    # Key anatomical anchor points along spine
    pelvis_x, pelvis_y = torso_len * 0.18, base_y + 0.06 * r_y
    abd_x, abd_y = torso_len * 0.45, base_y + arch_amp * 0.92
    thorax_x, thorax_y = torso_len * 0.73, base_y + arch_amp * 0.35 - 0.04 * r_y
    neck_x, neck_y = torso_len * 0.90, base_y + 0.04 * r_y
    head_x, head_y = torso_len + head_len * 0.36, base_y + head_r * 0.42
    snout_x, snout_y = head_x + head_r * 0.86, head_y - head_r * 0.14

    segments: list[BodySegment] = [
        # Rounded hindquarters & lumbar arch
        BodySegment(
            name="pelvis",
            kind="ellipsoid",
            center=(pelvis_x, pelvis_y, 0.0),
            radii=(torso_len * 0.28, r_y_vis * 0.96, r_z_vis * 0.98),
            rotation=(0.0, 0.0, 0.0),
            color_rgb=coat_rgb,
        ),
        BodySegment(
            name="abdomen",
            kind="ellipsoid",
            center=(abd_x, abd_y, 0.0),
            radii=(torso_len * 0.33, r_y_vis * 1.05, r_z_vis * 1.04),
            rotation=(0.0, 0.0, 0.0),
            color_rgb=coat_rgb,
        ),
        BodySegment(
            name="belly",
            kind="ellipsoid",
            center=(abd_x + torso_len * 0.04, abd_y - r_y_vis * 0.48, 0.0),
            radii=(torso_len * 0.28, r_y_vis * 0.50, r_z_vis * 0.80),
            rotation=(0.0, 0.0, 0.0),
            color_rgb=belly_rgb,
        ),
        BodySegment(
            name="thorax",
            kind="ellipsoid",
            center=(thorax_x, thorax_y, 0.0),
            radii=(torso_len * 0.26, r_y_vis * 0.86, r_z_vis * 0.86),
            rotation=(0.0, 0.0, 0.0),
            color_rgb=coat_rgb,
        ),
        BodySegment(
            name="neck",
            kind="ellipsoid",
            center=(neck_x, neck_y, 0.0),
            radii=(head_len * 0.32, head_r * 0.78, head_r * 0.76),
            rotation=(0.0, 0.0, 0.0),
            color_rgb=coat_rgb,
        ),
        # Rounded lagomorph head, cheeks, muzzle & nose
        BodySegment(
            name="head",
            kind="ellipsoid",
            center=(head_x, head_y, 0.0),
            radii=(head_len * 0.56, head_r * 0.96, head_r * 0.94),
            rotation=(0.0, 0.0, 0.0),
            color_rgb=coat_rgb,
        ),
        BodySegment(
            name="cheek_l",
            kind="ellipsoid",
            center=(head_x + head_r * 0.28, head_y - head_r * 0.22, -head_r * 0.52),
            radii=(head_r * 0.54, head_r * 0.48, head_r * 0.44),
            rotation=(0.0, 0.0, 0.0),
            color_rgb=coat_rgb,
        ),
        BodySegment(
            name="cheek_r",
            kind="ellipsoid",
            center=(head_x + head_r * 0.28, head_y - head_r * 0.22, head_r * 0.52),
            radii=(head_r * 0.54, head_r * 0.48, head_r * 0.44),
            rotation=(0.0, 0.0, 0.0),
            color_rgb=coat_rgb,
        ),
        BodySegment(
            name="snout",
            kind="ellipsoid",
            center=(snout_x, snout_y, 0.0),
            radii=(snout_len * 0.68, head_r * 0.54, head_r * 0.56),
            rotation=(0.0, 0.0, 0.0),
            color_rgb=point_rgb,
        ),
        BodySegment(
            name="nose",
            kind="ellipsoid",
            center=(snout_x + snout_len * 0.58, snout_y + head_r * 0.06, 0.0),
            radii=(head_r * 0.16, head_r * 0.14, head_r * 0.18),
            rotation=(0.0, 0.0, 0.0),
            color_rgb=(214, 134, 144) if point_rgb[0] > 200 else point_rgb,
        ),
        # Lateral eyes
        BodySegment(
            name="eye_l",
            kind="ellipsoid",
            center=(head_x + head_r * 0.34, head_y + head_r * 0.16, -head_r * 0.78),
            radii=(head_r * 0.20, head_r * 0.22, head_r * 0.14),
            rotation=(0.0, 0.0, 0.0),
            color_rgb=eye_rgb,
        ),
        BodySegment(
            name="eye_r",
            kind="ellipsoid",
            center=(head_x + head_r * 0.34, head_y + head_r * 0.16, head_r * 0.78),
            radii=(head_r * 0.20, head_r * 0.22, head_r * 0.14),
            rotation=(0.0, 0.0, 0.0),
            color_rgb=eye_rgb,
        ),
    ]

    # Iconic long lagomorph ears: 4 overlapping tapered segments per ear along 3D ear curve
    # lop_deg = 15 (erect), ~55 (half-lop / airplane), ~110 (full-lop drooping along cheeks)
    lop_rad = math.radians(lop_deg)
    ear_left_pts: list[tuple[float, float, float]] = []
    ear_right_pts: list[tuple[float, float, float]] = []

    for side_lbl, sgn, pts_out in (("l", -1.0, ear_left_pts), ("r", 1.0, ear_right_pts)):
        ex0 = head_x - head_r * 0.30
        ey0 = head_y + head_r * 0.80
        ez0 = sgn * head_r * 0.42
        pts_out.append((ex0, ey0, ez0))

        # Direction unit vector:
        # When erect (lop_deg ~15): mostly +Y, slight -X cant, slight +/-Z splay
        # When half-lop (~55): mostly +/-Z outward & slightly upward/downward
        # When full-lop (~110): bends laterally out past cheek then drops straight down (-Y)
        for seg_idx, frac in enumerate((0.20, 0.48, 0.74, 0.94)):
            # Progressive droop curvature (lop ears arch over crown then hang down)
            local_ang = lop_rad * (0.55 + 0.65 * frac)
            local_ang = min(math.radians(168.0), local_ang)
            dy = math.cos(local_ang)
            dz_mag = math.sin(local_ang) * (0.82 if lop_deg < 75 else (0.95 - 0.55 * frac))
            dx = -0.24 * math.cos(min(math.pi * 0.5, local_ang)) + (0.06 if lop_deg > 80 else 0.0)
            norm = math.sqrt(dx * dx + dy * dy + dz_mag * dz_mag) or 1.0
            ux, uy, uz = dx / norm, dy / norm, (sgn * dz_mag) / norm

            dist = ear_len * frac
            cx = ex0 + ux * dist
            cy = ey0 + uy * dist
            cz = ez0 + uz * dist
            pts_out.append((cx, cy, cz))

            # Tapered pinna profile (widest at mid-ear, rounded tip)
            taper = math.sin(math.pi * (0.18 + 0.76 * frac))
            seg_len = ear_len * 0.22
            seg_w = ear_w * (0.44 + 0.56 * taper)
            seg_thick = ear_w * 0.24

            # Project ellipsoid radii along dominant ear orientation for crisp Canvas 2D projection
            rx = max(seg_thick, abs(ux) * seg_len + (1.0 - abs(ux)) * seg_w * 0.45)
            ry = max(seg_thick, abs(uy) * seg_len + (1.0 - abs(uy)) * seg_w * 0.42)
            rz = max(seg_thick, abs(uz) * seg_len + (1.0 - abs(uz)) * seg_w * 0.45)

            segments.append(
                BodySegment(
                    name=f"ear_{side_lbl}_{seg_idx}",
                    kind="ellipsoid",
                    center=(cx, cy, cz),
                    radii=(rx, ry, rz),
                    rotation=(0.0, 0.0, local_ang * sgn),
                    color_rgb=point_rgb,
                )
            )
            # Inner pinna accent on mid segments when erect or half-lop
            if seg_idx in (1, 2) and lop_deg < 85.0:
                segments.append(
                    BodySegment(
                        name=f"ear_inner_{side_lbl}_{seg_idx}",
                        kind="ellipsoid",
                        center=(cx + rx * 0.28, cy, cz - sgn * rz * 0.12),
                        radii=(rx * 0.45, ry * 0.72, rz * 0.55),
                        rotation=(0.0, 0.0, local_ang * sgn),
                        color_rgb=ear_inner_rgb,
                    )
                )

    # Muscular hindquarters (haunches) + long lagomorph hind feet & front paws
    for side_lbl, sgn in (("l", -1.0), ("r", 1.0)):
        # Rounded folded haunch / thigh
        segments.append(
            BodySegment(
                name=f"haunch_{side_lbl}",
                kind="ellipsoid",
                center=(pelvis_x + torso_len * 0.05, pelvis_y - r_y * 0.26, sgn * (r_z_vis * 0.78)),
                radii=(torso_len * 0.19, r_y_vis * 0.68, limb_r * 1.45),
                rotation=(0.0, 0.0, 0.0),
                color_rgb=coat_rgb,
            )
        )
        # Long lagomorph hind foot resting flat on ground plane
        segments.append(
            BodySegment(
                name=f"hindfoot_{side_lbl}",
                kind="ellipsoid",
                center=(pelvis_x + hind_len * 0.34, limb_r * 0.65, sgn * (r_z_vis * 0.76)),
                radii=(hind_len * 0.42, limb_r * 0.62, limb_r * 0.78),
                rotation=(0.0, 0.0, 0.0),
                color_rgb=point_rgb,
            )
        )
        # Front leg + paw
        segments.append(
            BodySegment(
                name=f"forelimb_{side_lbl}",
                kind="ellipsoid",
                center=(thorax_x + torso_len * 0.08, ground_y + fore_len * 0.26, sgn * (r_z_vis * 0.62)),
                radii=(limb_r * 0.92, fore_len * 0.38, limb_r * 0.85),
                rotation=(0.0, 0.0, 0.0),
                color_rgb=coat_rgb,
            )
        )
        segments.append(
            BodySegment(
                name=f"forefoot_{side_lbl}",
                kind="ellipsoid",
                center=(thorax_x + torso_len * 0.14, limb_r * 0.56, sgn * (r_z_vis * 0.58)),
                radii=(limb_r * 1.35, limb_r * 0.54, limb_r * 0.72),
                rotation=(0.0, 0.0, 0.0),
                color_rgb=point_rgb,
            )
        )

    # Short, fluffy upturned cotton tail!
    segments.append(
        BodySegment(
            name="tail_base",
            kind="ellipsoid",
            center=(-tail_len * 0.18, pelvis_y + r_y * 0.08, 0.0),
            radii=(tail_r * 0.95, tail_r * 0.90, tail_r * 0.88),
            rotation=(0.0, 0.0, 0.0),
            color_rgb=tail_rgb,
        )
    )
    segments.append(
        BodySegment(
            name="tail_puff",
            kind="ellipsoid",
            center=(-tail_len * 0.44, pelvis_y + r_y * 0.20, 0.0),
            radii=(tail_r * 1.05, tail_r * 1.08, tail_r * 0.98),
            rotation=(0.0, 0.0, 0.0),
            color_rgb=tail_rgb,
        )
    )

    return RabbitMorphologyGeometry(
        label=label,
        body_mass_g=mass,
        body_length_mm=body_len,
        torso_length_mm=torso_len,
        torso_radius_y_mm=r_y_vis,
        torso_radius_z_mm=r_z_vis,
        head_length_mm=head_len,
        head_radius_mm=head_r,
        snout_length_mm=snout_len,
        ear_length_mm=ear_len,
        ear_width_mm=ear_w,
        ear_lop_angle_deg=lop_deg,
        tail_length_mm=tail_len,
        tail_radius_mm=tail_r,
        forelimb_length_mm=fore_len,
        hindlimb_length_mm=hind_len,
        limb_radius_mm=limb_r,
        kyphosis_index=kyphosis_index,
        fur_length_mm=fur_length_mm,
        fur_style=fur_style,
        coat_rgb=coat_rgb,
        belly_rgb=belly_rgb,
        point_rgb=point_rgb,
        eye_rgb=eye_rgb,
        ear_inner_rgb=ear_inner_rgb,
        tail_rgb=tail_rgb,
        spine_points=tuple(spine_pts),
        ear_left_points=tuple(ear_left_pts),
        ear_right_points=tuple(ear_right_pts),
        segments=tuple(segments),
    )


# ---------------------------------------------------------------------------
# Monte Carlo simulation with genetic + irreducible environmental variance
# ---------------------------------------------------------------------------


def _simulate_rabbit_at_age(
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
    base = _baseline_rabbit_traits(age_months, sex)
    env_cfg = RABBIT_ENVIRONMENTS[environment]
    ramp = base["dev_ramp"]

    # Irreducible biological/environmental CV floor (~10% prime adult, higher in kits & aged)
    age_cv_boost = 1.0 + 0.22 * math.exp(-age_months / 1.8) + 0.28 / (1.0 + math.exp(-(age_months - 78.0) / 10.0))
    env_cv = 0.10 * env_cfg["cv_mult"] * age_cv_boost

    mass_mult = np.ones(n_samples, dtype=float)
    len_mult = np.ones(n_samples, dtype=float)
    ear_mult = np.ones(n_samples, dtype=float)
    hind_mult = np.ones(n_samples, dtype=float)
    tail_mult = np.ones(n_samples, dtype=float)
    adip_delta = np.zeros(n_samples, dtype=float)
    muscle_mult = np.ones(n_samples, dtype=float)
    fur_mult = np.ones(n_samples, dtype=float)
    gen_var_contrib = 0.0

    # Environment effect
    env_eff = 1.0 + (env_cfg["mass_adult_mult"] - 1.0) * ramp
    env_se = env_cfg["mass_adult_se"] * ramp
    mass_mult *= np.clip(rng.normal(env_eff, max(1e-6, env_se), size=n_samples), 0.50, 1.80)
    adip_delta += env_cfg["adiposity_delta"] * ramp

    # HMGA2 (Dw dwarf locus): dw/+ reduces adult mass ~46%, length ~22%, ears ~42%
    if genotype["HMGA2"] == "dw_het":
        m_fac = np.clip(rng.normal(1.0 - 0.46 * ramp, 0.045 * ramp, size=n_samples), 0.40, 0.85)
        l_fac = np.clip(rng.normal(1.0 - 0.22 * ramp, 0.025 * ramp, size=n_samples), 0.65, 0.95)
        e_fac = np.clip(rng.normal(1.0 - 0.42 * ramp, 0.040 * ramp, size=n_samples), 0.45, 0.85)
        mass_mult *= m_fac
        len_mult *= l_fac
        ear_mult *= e_fac
        hind_mult *= l_fac * 0.96
        tail_mult *= l_fac
        gen_var_contrib += (0.045 * ramp) ** 2

    # MSTN (Myostatin): Mstn-/- increases lean/body mass ~25% and muscle bulk
    if genotype["MSTN"] == "hom_lof":
        m_fac = np.clip(rng.normal(1.0 + 0.25 * ramp, 0.045 * ramp, size=n_samples), 1.05, 1.48)
        mass_mult *= m_fac
        len_mult *= np.clip(rng.normal(1.0 + 0.03 * ramp, 0.012, size=n_samples), 0.98, 1.08)
        muscle_mult *= np.clip(rng.normal(1.32, 0.05, size=n_samples), 1.15, 1.50)
        adip_delta -= 0.04 * ramp
        gen_var_contrib += (0.045 * ramp) ** 2
    elif genotype["MSTN"] == "het":
        m_fac = np.clip(rng.normal(1.0 + 0.09 * ramp, 0.025 * ramp, size=n_samples), 0.98, 1.22)
        mass_mult *= m_fac
        muscle_mult *= np.clip(rng.normal(1.10, 0.03, size=n_samples), 1.02, 1.22)
        gen_var_contrib += (0.025 * ramp) ** 2

    # FGF5 (Angora locus l): l/l ~3.0x wool length
    if genotype["FGF5"] == "hom_lof":
        fur_mult *= np.clip(rng.normal(3.0, 0.24, size=n_samples), 2.3, 3.8)
        gen_var_contrib += 0.018**2

    # LIPH (Rex locus r): r/r ~0.50x velvet fur length
    if genotype["LIPH"] == "hom_lof":
        fur_mult *= np.clip(rng.normal(0.50, 0.04, size=n_samples), 0.38, 0.65)
        gen_var_contrib += 0.012**2

    # Polygenic ear carriage (degrees from vertical)
    ear_c = genotype["EAR_CARRIAGE"]
    if ear_c == "full_lop":
        lop_mean, lop_sd = 110.0, 9.0
        # Lop breeds typically have slightly longer, heavier pinnae
        ear_mult *= np.clip(rng.normal(1.08, 0.03, size=n_samples), 0.98, 1.20)
    elif ear_c == "half_lop":
        lop_mean, lop_sd = 56.0, 10.0
    else:
        lop_mean, lop_sd = 15.0, 4.0
    lop_samples = np.clip(rng.normal(lop_mean, lop_sd, size=n_samples), 5.0, 125.0)

    # Optional upstream Cell-scale coupling
    if upstream_cell_factor is not None:
        cf = max(0.5, min(1.5, float(upstream_cell_factor)))
        c_sd = max(0.0, float(upstream_cell_std))
        c_draw = np.clip(rng.normal(cf, max(1e-6, c_sd), size=n_samples), 0.5, 1.5)
        mass_mult *= 1.0 + (c_draw - 1.0) * 0.35 * ramp
        gen_var_contrib += (c_sd * 0.35 * ramp) ** 2

    # Irreducible biological/environmental noise
    env_noise = rng.normal(1.0, env_cv, size=n_samples)
    len_noise = rng.normal(1.0, env_cv * 0.34, size=n_samples)
    ear_noise = rng.normal(1.0, env_cv * 0.42, size=n_samples)

    mass_samples = np.clip(base["mass_g"] * mass_mult * env_noise, 150.0, 9500.0)
    len_samples = np.clip(base["body_length_mm"] * len_mult * len_noise, 160.0, 620.0)
    ear_samples = np.clip(base["ear_length_mm"] * ear_mult * ear_noise, 28.0, 210.0)
    hind_samples = np.clip(base["hindlimb_length_mm"] * hind_mult * len_noise, 60.0, 230.0)
    tail_samples = np.clip(
        base["tail_length_mm"] * tail_mult * rng.normal(1.0, 0.06, size=n_samples),
        22.0,
        110.0,
    )
    adip_samples = np.clip(
        base["adiposity"] + adip_delta + rng.normal(0.0, 0.024, size=n_samples),
        0.04,
        0.52,
    )
    lean_samples = mass_samples * (1.0 - adip_samples)
    kyph_samples = np.clip(
        base["kyphosis"] * env_cfg["kyphosis_mult"] * (1.0 + rng.normal(0.0, 0.14, size=n_samples)),
        0.01,
        0.38,
    )
    fur_samples = np.clip(
        26.0 * (0.72 + 0.28 * ramp) * fur_mult * (1.0 + rng.normal(0.0, 0.06, size=n_samples)),
        8.0,
        105.0,
    )

    torso_len = len_samples * 0.74
    vol_mm3 = (mass_samples / 1.03) * 1000.0 * 0.74
    r_eq = np.sqrt(np.maximum(400.0, vol_mm3 / ((4.0 / 3.0) * math.pi * (torso_len * 0.5))))
    girth_samples = 2.0 * math.pi * r_eq

    total_rel_var = env_cv**2 + gen_var_contrib
    gen_frac = float(gen_var_contrib / total_rel_var) if total_rel_var > 0 else 0.0

    return {
        "mass": mass_samples,
        "body_length": len_samples,
        "ear_length": ear_samples,
        "ear_lop_angle": lop_samples,
        "hindlimb_length": hind_samples,
        "tail_length": tail_samples,
        "trunk_girth": girth_samples,
        "adiposity": adip_samples,
        "lean_mass": lean_samples,
        "kyphosis": kyph_samples,
        "fur_length": fur_samples,
        "muscle_factor": float(np.mean(muscle_mult)),
        "env_cv": float(env_cv),
        "gen_frac": gen_frac,
    }


def compute_rabbit_morphology(
    *,
    sex: str = "female",
    age_months: float = RABBIT_DEFAULT_AGE_MONTHS,
    environment: str = "standard_pellet_hay",
    genotype: Mapping[str, str] | None = None,
    genome: MultiGenomeData | GenomeData | None = None,
    upstream_cell_factor: float | None = None,
    upstream_cell_std: float = 0.0,
    n_samples: int = RABBIT_DEFAULT_MC_SAMPLES,
    seed: int = RABBIT_DEFAULT_SEED,
) -> RabbitOrganismData:
    """Compute parametric Oryctolagus cuniculus morphology, growth curve, and 3D geometry."""
    sex_clean = str(sex).strip().lower()
    if sex_clean not in RABBIT_SEXES:
        raise ValueError(f"sex must be one of {RABBIT_SEXES}, got {sex!r}")
    age = float(age_months)
    if not (RABBIT_MIN_AGE_MONTHS <= age <= RABBIT_MAX_AGE_MONTHS):
        raise ValueError(
            f"age_months must be in [{RABBIT_MIN_AGE_MONTHS}, {RABBIT_MAX_AGE_MONTHS}], got {age_months!r}"
        )
    env_clean = str(environment).strip().lower()
    if env_clean not in RABBIT_ENVIRONMENTS:
        raise ValueError(
            f"environment must be one of {tuple(RABBIT_ENVIRONMENTS)}, got {environment!r}"
        )
    if n_samples < 10:
        raise ValueError(f"n_samples must be >= 10, got {n_samples}")

    genome_loci, genome_prov = extract_rabbit_loci_from_genome(genome)
    merged: dict[str, str] = dict(genome_loci)
    if genotype:
        merged.update(genotype)
    norm_geno = normalize_rabbit_genotype(merged)

    rng = np.random.default_rng(int(seed))
    ens = _simulate_rabbit_at_age(
        age_months=age,
        sex=sex_clean,
        environment=env_clean,
        genotype=norm_geno,
        rng=rng,
        n_samples=int(n_samples),
        upstream_cell_factor=upstream_cell_factor,
        upstream_cell_std=upstream_cell_std,
    )

    mass_stats = _summarize_samples(ens["mass"], "g")
    len_stats = _summarize_samples(ens["body_length"], "mm")
    ear_stats = _summarize_samples(ens["ear_length"], "mm")
    lop_stats = _summarize_samples(ens["ear_lop_angle"], "deg")
    hind_stats = _summarize_samples(ens["hindlimb_length"], "mm")
    tail_stats = _summarize_samples(ens["tail_length"], "mm")
    girth_stats = _summarize_samples(ens["trunk_girth"], "mm")
    adip_stats = _summarize_samples(ens["adiposity"], "fraction")
    lean_stats = _summarize_samples(ens["lean_mass"], "g")
    kyph_stats = _summarize_samples(ens["kyphosis"], "index")
    fur_stats = _summarize_samples(ens["fur_length"], "mm")

    coat_rgb, belly_rgb, point_rgb, eye_rgb, ear_in_rgb, tail_rgb, coat_desc = (
        _rabbit_coat_and_eye_colors(norm_geno)
    )
    if norm_geno["FGF5"] == "hom_lof":
        fur_style = "angora"
    elif norm_geno["LIPH"] == "hom_lof":
        fur_style = "rex"
    else:
        fur_style = "normal"

    geom_mean = build_rabbit_geometry(
        label="mean",
        body_mass_g=mass_stats.mean,
        body_length_mm=len_stats.mean,
        ear_length_mm=ear_stats.mean,
        ear_lop_angle_deg=lop_stats.mean,
        hindlimb_length_mm=hind_stats.mean,
        tail_length_mm=tail_stats.mean,
        adiposity=adip_stats.mean,
        muscle_factor=ens["muscle_factor"],
        kyphosis_index=kyph_stats.mean,
        fur_length_mm=fur_stats.mean,
        fur_style=fur_style,
        coat_rgb=coat_rgb,
        belly_rgb=belly_rgb,
        point_rgb=point_rgb,
        eye_rgb=eye_rgb,
        ear_inner_rgb=ear_in_rgb,
        tail_rgb=tail_rgb,
    )
    geom_minus = build_rabbit_geometry(
        label="minus_1sigma",
        body_mass_g=max(150.0, mass_stats.mean - mass_stats.std),
        body_length_mm=max(160.0, len_stats.mean - len_stats.std),
        ear_length_mm=max(25.0, ear_stats.mean - ear_stats.std),
        ear_lop_angle_deg=lop_stats.mean,
        hindlimb_length_mm=max(60.0, hind_stats.mean - hind_stats.std),
        tail_length_mm=max(22.0, tail_stats.mean - tail_stats.std),
        adiposity=max(0.04, adip_stats.mean - adip_stats.std),
        muscle_factor=ens["muscle_factor"],
        kyphosis_index=max(0.01, kyph_stats.mean - kyph_stats.std),
        fur_length_mm=max(8.0, fur_stats.mean - fur_stats.std),
        fur_style=fur_style,
        coat_rgb=coat_rgb,
        belly_rgb=belly_rgb,
        point_rgb=point_rgb,
        eye_rgb=eye_rgb,
        ear_inner_rgb=ear_in_rgb,
        tail_rgb=tail_rgb,
    )
    geom_plus = build_rabbit_geometry(
        label="plus_1sigma",
        body_mass_g=mass_stats.mean + mass_stats.std,
        body_length_mm=len_stats.mean + len_stats.std,
        ear_length_mm=ear_stats.mean + ear_stats.std,
        ear_lop_angle_deg=lop_stats.mean,
        hindlimb_length_mm=hind_stats.mean + hind_stats.std,
        tail_length_mm=tail_stats.mean + tail_stats.std,
        adiposity=min(0.55, adip_stats.mean + adip_stats.std),
        muscle_factor=ens["muscle_factor"],
        kyphosis_index=min(0.40, kyph_stats.mean + kyph_stats.std),
        fur_length_mm=fur_stats.mean + fur_stats.std,
        fur_style=fur_style,
        coat_rgb=coat_rgb,
        belly_rgb=belly_rgb,
        point_rgb=point_rgb,
        eye_rgb=eye_rgb,
        ear_inner_rgb=ear_in_rgb,
        tail_rgb=tail_rgb,
    )

    # Full growth & aging trajectory (0.5 -> 120 mo)
    curve_ages = (0.5, 1.0, 2.0, 3.0, 4.5, 6.0, 8.0, 12.0, 18.0, 24.0, 36.0, 48.0, 60.0, 72.0, 84.0, 96.0, 108.0, 120.0)
    curve_pts: list[GrowthCurvePoint] = []
    curve_rng = np.random.default_rng(int(seed) + 2026)
    for ca in curve_ages:
        c_ens = _simulate_rabbit_at_age(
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
        l_s = _summarize_samples(c_ens["body_length"], "mm")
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
        "Baseline growth: Oryctolagus cuniculus (New Zealand White reference) Gompertz allometry (does >= bucks at maturity).",
        f"Environment: {RABBIT_ENVIRONMENTS[env_clean]['label']}.",
    ]
    active_muts = [
        f"{sym}={al}" for sym, al in norm_geno.items() if al != RABBIT_LOCI[sym].default_allele
    ]
    if active_muts:
        prov_notes.append("Active loci/traits: " + ", ".join(active_muts) + ".")
    else:
        prov_notes.append("Genotype: wild-type European agouti reference across all 8 loci/traits.")
    if genome_prov:
        prov_notes.append(f"MultiGenomeData coupled: {len(genome_prov)} locus state(s) inferred from genome.")
    if upstream_cell_factor is not None:
        prov_notes.append(f"Upstream Cell-scale coupling factor: {upstream_cell_factor:.3f}.")

    return RabbitOrganismData(
        species=RABBIT_SPECIES,
        strain=RABBIT_STRAIN,
        sex=sex_clean,
        age_months=age,
        life_stage=_rabbit_life_stage(age),
        environment=env_clean,
        genotype=tuple(sorted(norm_geno.items())),
        genome_derived_loci=genome_prov,
        body_mass_g=mass_stats,
        body_length_mm=len_stats,
        ear_length_mm=ear_stats,
        ear_lop_angle_deg=lop_stats,
        hindlimb_length_mm=hind_stats,
        tail_length_mm=tail_stats,
        trunk_girth_mm=girth_stats,
        adiposity_fraction=adip_stats,
        lean_mass_g=lean_stats,
        kyphosis_index=kyph_stats,
        fur_length_mm=fur_stats,
        coat_phenotype=coat_desc,
        geometry_mean=geom_mean,
        geometry_minus_1sigma=geom_minus,
        geometry_plus_1sigma=geom_plus,
        growth_curve=tuple(curve_pts),
        n_mc_samples=int(n_samples),
        environmental_cv_floor=ens["env_cv"],
        genetic_uncertainty_fraction=ens["gen_frac"],
        upstream_cell_factor=upstream_cell_factor,
        provenance_notes=tuple(prov_notes),
        scope_caveat=RABBIT_SCOPE_CAVEAT,
    )


# ---------------------------------------------------------------------------
# UncertaintySignal emission & Feature DAG node
# ---------------------------------------------------------------------------


def build_rabbit_organism_signals(
    data: RabbitOrganismData,
    *,
    source: str = "scale/organism",
) -> list[UncertaintySignal]:
    """Emit structured UncertaintySignals separating environmental, genetic, and scope doubt."""
    mass_cv = data.body_mass_g.std / max(1e-6, data.body_mass_g.mean)
    env_val = min(1.0, max(0.0, data.environmental_cv_floor / 0.35))
    gen_cv = mass_cv * math.sqrt(max(0.0, data.genetic_uncertainty_fraction))
    gen_val = min(1.0, max(0.0, gen_cv / 0.35))
    ens_val = min(1.0, max(0.0, mass_cv / 0.35))

    return [
        UncertaintySignal(
            kind=SignalKind.ENVIRONMENTAL_VARIANCE,
            value=env_val,
            raw=data.environmental_cv_floor * 100.0,
            units="% CV (body mass)",
            source=source,
            calibrated=False,
            details={
                "environment": data.environment,
                "age_months": data.age_months,
                "note": "Irreducible biological & husbandry spread in O. cuniculus",
            },
        ),
        UncertaintySignal(
            kind=SignalKind.GENETIC_EFFECT_UNCERTAINTY,
            value=gen_val,
            raw=gen_cv * 100.0,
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
            value=ens_val,
            raw=data.body_mass_g.std / 1000.0,
            units="kg (body mass std)",
            source=source,
            calibrated=False,
            details={
                "n_mc_samples": data.n_mc_samples,
                "mass_mean_kg": round(data.body_mass_g.mean / 1000.0, 3),
                "mass_cv": round(mass_cv, 4),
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


def rabbit_organism_feature(
    name: str = "scale/organism",
    *,
    sex: str = "female",
    age_months: float = RABBIT_DEFAULT_AGE_MONTHS,
    environment: str = "standard_pellet_hay",
    genotype: Mapping[str, str] | None = None,
    genome_feature: Feature | None = None,
    cell_feature: Feature | None = None,
    n_samples: int = RABBIT_DEFAULT_MC_SAMPLES,
    seed: int = RABBIT_DEFAULT_SEED,
) -> Feature:
    """Create a DAG Feature node computing the parametric Oryctolagus cuniculus model."""
    norm_override = normalize_rabbit_genotype(genotype) if genotype else {}
    inputs: list[Feature] = []
    if genome_feature is not None:
        inputs.append(genome_feature)
    if cell_feature is not None:
        inputs.append(cell_feature)

    params: dict[str, Any] = {
        "species": RABBIT_SPECIES,
        "strain": RABBIT_STRAIN,
        "sex": str(sex).strip().lower(),
        "age_months": round(float(age_months), 4),
        "environment": str(environment).strip().lower(),
        "genotype": sorted(norm_override.items()),
        "n_samples": int(n_samples),
        "seed": int(seed),
    }

    def compute(p: dict[str, Any], upstream: list[Result]) -> Result:
        up_map = {feat.name: res for feat, res in zip(inputs, upstream)}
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
            elif hasattr(cv, "probabilities") and isinstance(cv.probabilities, Mapping):
                diff = float(cv.probabilities.get("Differentiation", 0.5))
                cell_factor = 0.90 + 0.20 * diff
                cell_std = 0.05

        data = compute_rabbit_morphology(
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
        signals = build_rabbit_organism_signals(data, source=name)
        mass_cv = data.body_mass_g.std / max(1e-6, data.body_mass_g.mean)
        overall_u = min(1.0, max(0.15, mass_cv / 0.35))
        return Result(
            value=data,
            uncertainty=overall_u,
            fidelity="parametric-allometric",
            meta={
                "species": RABBIT_SPECIES,
                "strain": RABBIT_STRAIN,
                "sex": data.sex,
                "age_months": data.age_months,
                "environment": data.environment,
                SIGNALS_META_KEY: signals_to_meta(signals),
            },
        )

    return Feature(name=name, kind="organism", compute=compute, inputs=inputs, params=params)


def parse_rabbit_organism_context(context: str) -> dict[str, Any]:
    """Parse ScaleLevelSpec.context for the rabbit organism model.

    Examples:
      - "" -> defaults (female, 48.0 mo, standard_pellet_hay, WT)
      - "male, 96mo, high_energy_diet, HMGA2=dw_het, TYR=himalayan"
      - "sex=female; age=48; env=restricted_forage; MSTN=hom_lof; EAR_CARRIAGE=full_lop"
    """
    out: dict[str, Any] = {
        "sex": "female",
        "age_months": RABBIT_DEFAULT_AGE_MONTHS,
        "environment": "standard_pellet_hay",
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
            if kl == "sex" and v.lower() in RABBIT_SEXES:
                out["sex"] = v.lower()
            elif kl in ("age", "age_months"):
                m = re.search(r"([0-9]+(?:\.[0-9]+)?)", v)
                if m:
                    out["age_months"] = max(
                        RABBIT_MIN_AGE_MONTHS, min(RABBIT_MAX_AGE_MONTHS, float(m.group(1)))
                    )
            elif kl in ("env", "environment", "diet") and v.lower() in RABBIT_ENVIRONMENTS:
                out["environment"] = v.lower()
            elif kl in _RABBIT_LOCUS_ALIASES:
                out["genotype"][_RABBIT_LOCUS_ALIASES[kl]] = v
        elif low in RABBIT_SEXES:
            out["sex"] = low
        elif low in RABBIT_ENVIRONMENTS:
            out["environment"] = low
        elif re.match(r"^[0-9]+(?:\.[0-9]+)?\s*(?:mo|months?)$", low):
            m = re.match(r"^([0-9]+(?:\.[0-9]+)?)", low)
            if m:
                out["age_months"] = max(
                    RABBIT_MIN_AGE_MONTHS, min(RABBIT_MAX_AGE_MONTHS, float(m.group(1)))
                )
    return out

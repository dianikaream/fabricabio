"""Parametric Organism-level model for Equus caballus (Horse reference).

This module implements a scientifically honest, literature-grounded parametric
3D allometric morphology model for the Thoroughbred / Warmblood horse
(Equus caballus) wired into FabricaBio's Feature DAG, MultiGenomeData, and
UncertaintySignal architecture.

Scientific scope & honesty:
- This is NOT a first-principles DNA-to-3D developmental morphogenesis simulator.
- Baseline growth and aging trajectories (1.0 to 360 months / 1 mo foal to 30 yr
  senior) follow published Thoroughbred / Warmblood E. caballus Gompertz growth
  curves (adult male ~520 kg, female ~485 kg, withers height ~162 cm) plus
  late-life sarcopenia and mild dorsal swayback/lordosis-kyphosis drift.
- Single-gene trait effects use published equine genetics effect sizes and
  epistasis rules for 8 well-characterized loci (LCORL, HMGA2, MSTN, MC1R, ASIP,
  SLC45A2, DMRT3, KIT).
- Unmodeled polygenic breed background, husbandry, and individual biological
  variation are represented explicitly via an irreducible environmental variance
  floor (~8.5-12% CV in adult body mass on pasture forage, higher on high-starch
  stall diets and in geriatric horses) propagated through a seeded Monte Carlo
  ensemble.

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
# Constants, reference metadata, and literature-grounded equine trait loci
# ---------------------------------------------------------------------------

HORSE_SPECIES = "Equus caballus"
HORSE_STRAIN = "Thoroughbred / Warmblood reference"
HORSE_MIN_AGE_MONTHS = 1.0
HORSE_MAX_AGE_MONTHS = 360.0
HORSE_DEFAULT_AGE_MONTHS = 144.0  # Middle-aged (12 yr) adult reference
HORSE_DEFAULT_MC_SAMPLES = 200
HORSE_DEFAULT_SEED = 42

HORSE_SEXES = ("male", "female")

HORSE_ENVIRONMENTS: dict[str, dict[str, Any]] = {
    "pasture_forage": {
        "label": "Pasture Forage",
        "description": "Balanced pasture grass & hay forage maintenance (reference adult ~520 kg male / ~485 kg female).",
        "mass_mult": 1.00,
        "adiposity_delta": 0.00,
        "muscle_mult": 1.00,
        "env_cv_floor": 0.090,
    },
    "performance_grain": {
        "label": "Performance Grain",
        "description": "Athletic conditioning & performance grain producing leaner adiposity and elevated hindlimb muscle.",
        "mass_mult": 1.02,
        "adiposity_delta": -0.04,
        "muscle_mult": 1.08,
        "env_cv_floor": 0.085,
    },
    "high_starch_stall": {
        "label": "High-Starch Stall",
        "description": "High-starch stalled / sedentary diet driving higher adiposity and broader mass variance.",
        "mass_mult": 1.16,
        "adiposity_delta": 0.09,
        "muscle_mult": 0.94,
        "env_cv_floor": 0.125,
    },
}

HORSE_LIFE_STAGE_PRESETS: tuple[dict[str, Any], ...] = (
    {"id": "foal", "label": "Foal", "age_months": 2.0, "note": "Long-legged neonatal & nursing growth"},
    {"id": "yearling", "label": "Yearling", "age_months": 12.0, "note": "Rapid skeletal elongation (~85% adult withers)"},
    {"id": "young_adult", "label": "Young Adult", "age_months": 48.0, "note": "4 yr peak athletic maturity"},
    {"id": "middle_aged", "label": "Middle-Aged", "age_months": 144.0, "note": "12 yr prime mature adult reference"},
    {"id": "senior", "label": "Senior", "age_months": 264.0, "note": "22 yr geriatric sarcopenia & mild back sway"},
)

HORSE_SCOPE_CAVEAT = (
    "Parametric allometric template for Equus caballus (Thoroughbred / Warmblood reference) "
    "grounded in published equine Gompertz growth curves and 8 single-gene loci "
    "(LCORL, HMGA2, MSTN, MC1R, ASIP, SLC45A2, DMRT3, KIT) with an explicit irreducible "
    "environmental variance floor. Not a first-principles DNA-to-3D morphogenesis simulation."
)

HORSE_LOCI: dict[str, LocusSpec] = {
    "LCORL": LocusSpec(
        symbol="LCORL",
        name="Ligand Dependent Nuclear Receptor Corepressor Like (Stature)",
        alleles=("C/C", "C/T", "T/T"),
        default_allele="C/C",
        phenotype_summary="C/C standard riding (~162 cm); C/T tall Warmblood (~173 cm); T/T Draft-scale (~184 cm).",
        citation="Makvandi-Nejad et al. 2012 (PLoS ONE 7:e39929); Signer-Hasler et al. 2012",
        category="morphology",
        notes="Major equine body-size & withers-height QTL on ECA3.",
    ),
    "HMGA2": LocusSpec(
        symbol="HMGA2",
        name="High Mobility Group AT-Hook 2 (Pony / Miniature Stature)",
        alleles=("+/+", "p/+", "p/p"),
        default_allele="+/+",
        phenotype_summary="+/+ standard stature; p/+ compact pony (~132 cm); p/p miniature horse (~86 cm).",
        citation="Frischknecht et al. 2015 (PLoS Genet 11:e1005749)",
        category="morphology",
        notes="Missense variant c.83G>A drives dramatic proportional stature reduction in Shetland/miniature horses.",
    ),
    "MSTN": LocusSpec(
        symbol="MSTN",
        name="Myostatin ('Speed Gene' & Hindlimb Musculature)",
        alleles=("T/T", "C/T", "C/C"),
        default_allele="C/T",
        phenotype_summary="T/T endurance/stayer; C/T middle-distance; C/C sprinter (+14% muscle mass & PCSA).",
        citation="Hill et al. 2010 (PLoS ONE 5:e8645); Petersen et al. 2013",
        category="morphology",
        notes="Intronic SNP & SINE insertion modulate fast-twitch hindlimb hypertrophy and sprint power.",
    ),
    "MC1R": LocusSpec(
        symbol="MC1R",
        name="Melanocortin 1 Receptor (Extension: Bay/Black vs Chestnut)",
        alleles=("E/-", "e/e"),
        default_allele="E/-",
        phenotype_summary="E/- eumelanin capable (bay/black); e/e chestnut/sorrel pheomelanin (epistatic over ASIP).",
        citation="Marklund et al. 1996 (Mamm Genome 7:895-899)",
        category="pigmentation",
        notes="Recessive S83F mutation eliminates black pigment in coat, mane, tail, and lower legs.",
    ),
    "ASIP": LocusSpec(
        symbol="ASIP",
        name="Agouti Signaling Protein (Bay vs Solid Black)",
        alleles=("A/-", "a/a"),
        default_allele="A/-",
        phenotype_summary="A/- bay (reddish-brown body + black mane/tail/legs); a/a solid black (when E/-).",
        citation="Rieder et al. 2001 (Mamm Genome 12:450-455)",
        category="pigmentation",
        notes="11 bp exon 2 deletion produces uniform black coat on an E/- background.",
    ),
    "SLC45A2": LocusSpec(
        symbol="SLC45A2",
        name="Solute Carrier Family 45 Member 2 (Cream Dilution / MATP)",
        alleles=("n/n", "Cr/n", "Cr/Cr"),
        default_allele="n/n",
        phenotype_summary="n/n undiluted; Cr/n buckskin (on bay) or palomino (on chestnut); Cr/Cr perlino/cremello.",
        citation="Mariat et al. 2003 (Genet Sel Evol 35:119-133)",
        category="pigmentation",
        notes="Incomplete dominant dilution of pheomelanin (Cr/n) and both pigments + blue eyes (Cr/Cr).",
    ),
    "DMRT3": LocusSpec(
        symbol="DMRT3",
        name="Doublesex and Mab-3 Related Transcription Factor 3 ('Gait Keeper')",
        alleles=("C/C", "C/A", "A/A"),
        default_allele="C/C",
        phenotype_summary="C/C standard trot/gallop; C/A gaited-capable; A/A ambling/pacing gait specialist.",
        citation="Andersson et al. 2012 (Nature 488:642-646)",
        category="morphology",
        notes="Premature stop mutation alters spinal central pattern generator limb coordination.",
    ),
    "KIT": LocusSpec(
        symbol="KIT",
        name="KIT Proto-Oncogene (Tobiano Pinto Spotting)",
        alleles=("+/+", "To/+"),
        default_allele="+/+",
        phenotype_summary="+/+ solid coat; To/+ tobiano white spotting over legs, flanks, and dorsal saddle.",
        citation="Brooks et al. 2007 (Cytogenet Genome Res 119:225-230)",
        category="pigmentation",
        notes="ECA3 chromosomal inversion downstream of KIT produces classic tobiano white markings.",
    ),
}

_HORSE_LOCUS_ALIASES: dict[str, str] = {sym.lower(): sym for sym in HORSE_LOCI}
_HORSE_LOCUS_ALIASES.update(
    {
        "stature": "LCORL",
        "pony": "HMGA2",
        "speed": "MSTN",
        "myostatin": "MSTN",
        "extension": "MC1R",
        "agouti": "ASIP",
        "cream": "SLC45A2",
        "matp": "SLC45A2",
        "gait": "DMRT3",
        "tobiano": "KIT",
        "pinto": "KIT",
    }
)

_HORSE_ALLELE_ALIASES: dict[str, dict[str, str]] = {
    "LCORL": {
        "c/c": "C/C",
        "C/C": "C/C",
        "wt": "C/C",
        "standard": "C/C",
        "c/t": "C/T",
        "C/T": "C/T",
        "tall": "C/T",
        "warmblood": "C/T",
        "t/t": "T/T",
        "T/T": "T/T",
        "draft": "T/T",
    },
    "HMGA2": {
        "+/+": "+/+",
        "wt": "+/+",
        "standard": "+/+",
        "p/+": "p/+",
        "pony": "p/+",
        "het": "p/+",
        "p/p": "p/p",
        "mini": "p/p",
        "miniature": "p/p",
        "hom": "p/p",
    },
    "MSTN": {
        "t/t": "T/T",
        "T/T": "T/T",
        "stayer": "T/T",
        "endurance": "T/T",
        "c/t": "C/T",
        "C/T": "C/T",
        "wt": "C/T",
        "middle": "C/T",
        "c/c": "C/C",
        "C/C": "C/C",
        "sprinter": "C/C",
    },
    "MC1R": {
        "e/-": "E/-",
        "E/-": "E/-",
        "wt": "E/-",
        "e/e": "e/e",
        "chestnut": "e/e",
        "sorrel": "e/e",
        "hom_lof": "e/e",
    },
    "ASIP": {
        "a/-": "A/-",
        "A/-": "A/-",
        "wt": "A/-",
        "bay": "A/-",
        "a/a": "a/a",
        "black": "a/a",
        "hom_lof": "a/a",
    },
    "SLC45A2": {
        "n/n": "n/n",
        "wt": "n/n",
        "cr/n": "Cr/n",
        "Cr/n": "Cr/n",
        "cream": "Cr/n",
        "het": "Cr/n",
        "cr/cr": "Cr/Cr",
        "Cr/Cr": "Cr/Cr",
        "double_cream": "Cr/Cr",
        "cremello": "Cr/Cr",
    },
    "DMRT3": {
        "c/c": "C/C",
        "C/C": "C/C",
        "wt": "C/C",
        "c/a": "C/A",
        "C/A": "C/A",
        "het": "C/A",
        "a/a": "A/A",
        "A/A": "A/A",
        "gaited": "A/A",
    },
    "KIT": {
        "+/+": "+/+",
        "wt": "+/+",
        "solid": "+/+",
        "to/+": "To/+",
        "To/+": "To/+",
        "tobiano": "To/+",
        "pinto": "To/+",
    },
}


# ---------------------------------------------------------------------------
# Frozen, pickle-free data containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HorseMorphologyGeometry:
    """Parametric 3D anatomical geometry of a horse (mean or +/- 1sigma envelope).

    Coordinate convention (right-handed, mm):
        +X: anterior (towards muzzle), 0 at rump/croup base
        +Y: dorsal (upward, 0 at ground plane)
        +Z: right lateral (+Z right, -Z left)
    """

    label: str
    body_mass_g: float
    body_length_mm: float
    withers_height_mm: float
    torso_length_mm: float
    torso_radius_y_mm: float
    torso_radius_z_mm: float
    neck_length_mm: float
    head_length_mm: float
    head_radius_mm: float
    snout_length_mm: float
    ear_length_mm: float
    ear_width_mm: float
    tail_length_mm: float
    tail_radius_mm: float
    forelimb_length_mm: float
    hindlimb_length_mm: float
    limb_radius_mm: float
    kyphosis_index: float
    fur_length_mm: float
    fur_style: str  # "normal"
    is_tobiano: bool
    gait_phenotype: str
    coat_rgb: tuple[int, int, int]
    belly_rgb: tuple[int, int, int]
    point_rgb: tuple[int, int, int]
    mane_rgb: tuple[int, int, int]
    hoof_rgb: tuple[int, int, int]
    eye_rgb: tuple[int, int, int]
    ear_inner_rgb: tuple[int, int, int]
    tail_rgb: tuple[int, int, int]
    spine_points: tuple[tuple[float, float, float], ...]
    tail_points: tuple[tuple[float, float, float], ...]
    segments: tuple[BodySegment, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "body_mass_g": round(self.body_mass_g, 2),
            "body_length_mm": round(self.body_length_mm, 2),
            "withers_height_mm": round(self.withers_height_mm, 2),
            "torso_length_mm": round(self.torso_length_mm, 2),
            "torso_radius_y_mm": round(self.torso_radius_y_mm, 2),
            "torso_radius_z_mm": round(self.torso_radius_z_mm, 2),
            "neck_length_mm": round(self.neck_length_mm, 2),
            "head_length_mm": round(self.head_length_mm, 2),
            "head_radius_mm": round(self.head_radius_mm, 2),
            "snout_length_mm": round(self.snout_length_mm, 2),
            "ear_length_mm": round(self.ear_length_mm, 2),
            "ear_width_mm": round(self.ear_width_mm, 2),
            "tail_length_mm": round(self.tail_length_mm, 2),
            "tail_radius_mm": round(self.tail_radius_mm, 2),
            "forelimb_length_mm": round(self.forelimb_length_mm, 2),
            "hindlimb_length_mm": round(self.hindlimb_length_mm, 2),
            "limb_radius_mm": round(self.limb_radius_mm, 2),
            "kyphosis_index": round(self.kyphosis_index, 4),
            "fur_length_mm": round(self.fur_length_mm, 2),
            "fur_style": self.fur_style,
            "is_tobiano": self.is_tobiano,
            "gait_phenotype": self.gait_phenotype,
            "coat_rgb": list(self.coat_rgb),
            "belly_rgb": list(self.belly_rgb),
            "point_rgb": list(self.point_rgb),
            "mane_rgb": list(self.mane_rgb),
            "hoof_rgb": list(self.hoof_rgb),
            "eye_rgb": list(self.eye_rgb),
            "ear_inner_rgb": list(self.ear_inner_rgb),
            "tail_rgb": list(self.tail_rgb),
            "spine_points": [[round(c, 3) for c in pt] for pt in self.spine_points],
            "tail_points": [[round(c, 3) for c in pt] for pt in self.tail_points],
            "segments": [s.to_dict() for s in self.segments],
        }


@dataclass(frozen=True)
class HorseOrganismData:
    """Complete output of the parametric Equus caballus organism model."""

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
    withers_height_mm: MeasurementStats
    ear_length_mm: MeasurementStats
    hindlimb_length_mm: MeasurementStats
    tail_length_mm: MeasurementStats
    trunk_girth_mm: MeasurementStats
    adiposity_fraction: MeasurementStats
    lean_mass_g: MeasurementStats
    kyphosis_index: MeasurementStats
    fur_length_mm: MeasurementStats
    coat_phenotype: str
    gait_phenotype: str
    geometry_mean: HorseMorphologyGeometry
    geometry_minus_1sigma: HorseMorphologyGeometry
    geometry_plus_1sigma: HorseMorphologyGeometry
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
            "species_id": "horse",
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
                "withers_height_mm": self.withers_height_mm.to_dict(),
                "ear_length_mm": self.ear_length_mm.to_dict(),
                "hindlimb_length_mm": self.hindlimb_length_mm.to_dict(),
                "tail_length_mm": self.tail_length_mm.to_dict(),
                "trunk_girth_mm": self.trunk_girth_mm.to_dict(),
                "adiposity_fraction": self.adiposity_fraction.to_dict(),
                "lean_mass_g": self.lean_mass_g.to_dict(),
                "kyphosis_index": self.kyphosis_index.to_dict(),
                "fur_length_mm": self.fur_length_mm.to_dict(),
            },
            "coat_phenotype": self.coat_phenotype,
            "gait_phenotype": self.gait_phenotype,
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


def _horse_life_stage(age_months: float) -> str:
    if age_months < 6.0:
        return "foal"
    if age_months < 24.0:
        return "yearling"
    if age_months < 84.0:
        return "young_adult"
    if age_months < 216.0:
        return "middle_aged"
    return "senior"


def normalize_horse_genotype(genotype: Mapping[str, str] | None) -> dict[str, str]:
    """Validate and canonicalize an equine genotype mapping."""
    resolved = {sym: spec.default_allele for sym, spec in HORSE_LOCI.items()}
    if not genotype:
        return resolved

    for raw_k, raw_v in genotype.items():
        k_clean = str(raw_k).strip().lower()
        sym = _HORSE_LOCUS_ALIASES.get(k_clean)
        if sym is None:
            raise ValueError(
                f"Unknown equine locus {raw_k!r}; supported loci: {sorted(HORSE_LOCI.keys())}"
            )
        v_raw = str(raw_v).strip()
        v_low = v_raw.lower()
        spec = HORSE_LOCI[sym]
        if v_raw in spec.alleles:
            resolved[sym] = v_raw
            continue
        alias_map = _HORSE_ALLELE_ALIASES.get(sym, {})
        mapped = alias_map.get(v_raw) or alias_map.get(v_low)
        if mapped is not None and mapped in spec.alleles:
            resolved[sym] = mapped
            continue
        raise ValueError(
            f"Invalid allele {raw_v!r} for equine locus {sym}; valid alleles: {spec.alleles}"
        )
    return resolved


def extract_horse_genotype_from_genome(
    genome: MultiGenomeData | GenomeData | None,
) -> tuple[dict[str, str], tuple[tuple[str, str, str], ...]]:
    """Derive equine locus alleles from annotated MultiGenomeData features if present."""
    if genome is None:
        return {}, ()
    mg = as_multi_genome(genome)
    derived: dict[str, str] = {}
    provenance: list[tuple[str, str, str]] = []
    for chrom in mg.chromosomes:
        for feat in chrom.features:
            name_low = feat.name.strip().lower()
            sym = _HORSE_LOCUS_ALIASES.get(name_low)
            if sym is None:
                continue
            notes_low = " ".join(f"{k}={v}" for k, v in feat.qualifiers).lower() + " " + feat.kind.lower()
            allele = None
            if sym == "LCORL":
                if "t/t" in notes_low or "draft" in notes_low:
                    allele = "T/T"
                elif "c/t" in notes_low or "tall" in notes_low:
                    allele = "C/T"
            elif sym == "HMGA2":
                if "p/p" in notes_low or "mini" in notes_low:
                    allele = "p/p"
                elif "p/+" in notes_low or "pony" in notes_low:
                    allele = "p/+"
            elif sym == "MSTN":
                if "c/c" in notes_low or "sprinter" in notes_low:
                    allele = "C/C"
                elif "t/t" in notes_low or "stayer" in notes_low:
                    allele = "T/T"
            elif sym == "MC1R":
                if "e/e" in notes_low or "chestnut" in notes_low or "lof" in notes_low:
                    allele = "e/e"
            elif sym == "ASIP":
                if "a/a" in notes_low or "black" in notes_low or "lof" in notes_low:
                    allele = "a/a"
            elif sym == "SLC45A2":
                if "cr/cr" in notes_low or "cremello" in notes_low:
                    allele = "Cr/Cr"
                elif "cr/n" in notes_low or "cream" in notes_low:
                    allele = "Cr/n"
            elif sym == "DMRT3":
                if "a/a" in notes_low or "gaited" in notes_low:
                    allele = "A/A"
                elif "c/a" in notes_low:
                    allele = "C/A"
            elif sym == "KIT":
                if "to/+" in notes_low or "tobiano" in notes_low:
                    allele = "To/+"
            if allele is not None:
                derived[sym] = allele
                provenance.append((sym, allele, f"{chrom.name}:{feat.name}"))
    return derived, tuple(provenance)


# ---------------------------------------------------------------------------
# Equine coat color epistasis (MC1R x ASIP x SLC45A2 x KIT)
# ---------------------------------------------------------------------------


def _resolve_horse_coat(
    genotype: Mapping[str, str],
) -> tuple[
    str,
    bool,
    tuple[int, int, int],
    tuple[int, int, int],
    tuple[int, int, int],
    tuple[int, int, int],
    tuple[int, int, int],
    tuple[int, int, int],
    tuple[int, int, int],
    tuple[int, int, int],
]:
    """Resolve authentic equine coat phenotype and RGB palette."""
    mc1r = genotype["MC1R"]
    asip = genotype["ASIP"]
    cream = genotype["SLC45A2"]
    is_tobiano = genotype["KIT"] == "To/+"

    is_chestnut = mc1r == "e/e"
    is_bay = (not is_chestnut) and (asip == "A/-")

    if cream == "Cr/Cr":
        # Double cream dilution: Cremello (on chestnut), Perlino (on bay), Smoky Cream (on black)
        eye_rgb = (118, 178, 226)
        hoof_rgb = (206, 192, 168)
        ear_in_rgb = (232, 194, 186)
        if is_chestnut:
            coat_rgb = (242, 234, 214)
            belly_rgb = (248, 242, 228)
            point_rgb = (238, 228, 204)
            mane_rgb = (246, 240, 222)
            base_name = "Cremello (e/e, Cr/Cr)"
        elif is_bay:
            coat_rgb = (236, 224, 198)
            belly_rgb = (244, 236, 216)
            point_rgb = (204, 174, 134)
            mane_rgb = (196, 162, 118)
            base_name = "Perlino (E/-, A/-, Cr/Cr)"
        else:
            coat_rgb = (228, 216, 194)
            belly_rgb = (238, 228, 210)
            point_rgb = (212, 198, 174)
            mane_rgb = (214, 198, 172)
            base_name = "Smoky Cream (E/-, a/a, Cr/Cr)"
    elif cream == "Cr/n":
        # Single cream dilution: Palomino (on chestnut), Buckskin (on bay), Smoky Black (on black)
        eye_rgb = (78, 54, 34)
        hoof_rgb = (68, 60, 56)
        ear_in_rgb = (198, 164, 148)
        if is_chestnut:
            coat_rgb = (216, 176, 98)
            belly_rgb = (234, 204, 138)
            point_rgb = (206, 166, 92)
            mane_rgb = (244, 238, 222)  # Flaxen/ivory palomino mane & tail
            base_name = "Palomino (e/e, Cr/n)"
        elif is_bay:
            coat_rgb = (202, 162, 96)
            belly_rgb = (222, 190, 134)
            point_rgb = (36, 32, 30)  # Dark buckskin points
            mane_rgb = (30, 26, 26)
            base_name = "Buckskin (E/-, A/-, Cr/n)"
        else:
            coat_rgb = (48, 42, 38)
            belly_rgb = (62, 54, 48)
            point_rgb = (34, 30, 28)
            mane_rgb = (32, 28, 28)
            base_name = "Smoky Black (E/-, a/a, Cr/n)"
    else:
        # Undiluted (n/n): Bay, Black, or Chestnut/Sorrel
        eye_rgb = (54, 38, 26)
        hoof_rgb = (48, 44, 42)
        ear_in_rgb = (176, 136, 122)
        if is_chestnut:
            coat_rgb = (168, 86, 42)
            belly_rgb = (194, 118, 68)
            point_rgb = (152, 76, 36)
            mane_rgb = (182, 102, 48)
            base_name = "Chestnut / Sorrel (e/e)"
        elif is_bay:
            coat_rgb = (138, 72, 36)
            belly_rgb = (168, 102, 58)
            point_rgb = (30, 26, 26)  # Classic black points on bay
            mane_rgb = (26, 24, 24)
            base_name = "Bay (E/-, A/-)"
        else:
            coat_rgb = (34, 34, 38)
            belly_rgb = (46, 46, 52)
            point_rgb = (26, 26, 30)
            mane_rgb = (24, 24, 28)
            base_name = "Solid Black (E/-, a/a)"

    if is_tobiano:
        base_name += " · Tobiano Pinto (KIT To/+)"

    return (
        base_name,
        is_tobiano,
        coat_rgb,
        belly_rgb,
        point_rgb,
        mane_rgb,
        hoof_rgb,
        eye_rgb,
        ear_in_rgb,
        mane_rgb,
    )


# ---------------------------------------------------------------------------
# Baseline Gompertz growth + Monte Carlo ensemble
# ---------------------------------------------------------------------------


def _summarize_samples(arr: np.ndarray, units: str) -> MeasurementStats:
    return MeasurementStats(
        mean=float(np.mean(arr)),
        std=float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        p05=float(np.percentile(arr, 5)),
        p95=float(np.percentile(arr, 95)),
        units=units,
    )


def _simulate_horse_at_age(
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
    env_cfg = HORSE_ENVIRONMENTS[environment]

    # Stature loci: LCORL (standard / tall warmblood / draft) & HMGA2 (standard / pony / miniature)
    lcorl = genotype["LCORL"]
    hmga2 = genotype["HMGA2"]
    mstn = genotype["MSTN"]

    lcorl_h = 1.00 if lcorl == "C/C" else (1.07 if lcorl == "C/T" else 1.135)
    lcorl_m = 1.00 if lcorl == "C/C" else (1.17 if lcorl == "C/T" else 1.48)

    hmga2_h = 1.00 if hmga2 == "+/+" else (0.815 if hmga2 == "p/+" else 0.53)
    hmga2_m = 1.00 if hmga2 == "+/+" else (0.60 if hmga2 == "p/+" else 0.20)

    if mstn == "C/C":
        mstn_mass = 1.08
        muscle_factor = 1.14 * env_cfg["muscle_mult"]
    elif mstn == "T/T":
        mstn_mass = 0.95
        muscle_factor = 0.93 * env_cfg["muscle_mult"]
    else:
        mstn_mass = 1.00
        muscle_factor = 1.00 * env_cfg["muscle_mult"]

    # Reference adult mass: male ~520 kg (520,000 g), female ~485 kg (485,000 g)
    adult_mass_ref = (520_000.0 if sex == "male" else 485_000.0) * lcorl_m * hmga2_m
    birth_mass = adult_mass_ref * 0.095  # ~50 kg foal for a 520 kg horse

    # Gompertz somatic growth curve (~65% adult mass at 12 mo, ~95% by 42 mo)
    k_g = 0.105
    t_inf = 6.5
    gomp = math.exp(-math.exp(-k_g * (age_months - t_inf)))
    gomp0 = math.exp(-math.exp(-k_g * (0.0 - t_inf)))
    frac = max(0.0, min(1.0, (gomp - gomp0) / max(1e-6, 1.0 - gomp0)))
    base_mass = birth_mass + (adult_mass_ref - birth_mass) * frac

    # Prime plateau + mild geriatric weight loss (>216 mo / 18 yr)
    senior_loss = 1.0 - 0.10 * max(0.0, (age_months - 216.0) / 144.0)
    age_mass = base_mass * max(0.84, senior_loss)

    gen_cv = 0.025 if (lcorl != "C/C" or hmga2 != "+/+" or mstn != "C/T") else 0.015
    cell_mult = 1.0 if upstream_cell_factor is None else max(0.70, min(1.35, float(upstream_cell_factor)))
    env_cv = env_cfg["env_cv_floor"] * (1.0 + 0.22 * max(0.0, (age_months - 216.0) / 144.0))
    tot_cv = math.hypot(env_cv, math.hypot(gen_cv, upstream_cell_std))

    mass_mean = age_mass * env_cfg["mass_mult"] * mstn_mass * cell_mult
    mass_samples = np.clip(
        rng.normal(mass_mean, mass_mean * tot_cv, size=n_samples),
        12_000.0,
        1_250_000.0,
    )

    # Withers height (mm): adult ~1620 mm (male) / ~1580 mm (female); foals born tall (~60% adult withers)
    adult_withers_ref = (1620.0 if sex == "male" else 1580.0) * lcorl_h * hmga2_h
    h_frac = 0.60 + 0.40 * (frac ** 0.58)
    withers_samples = np.clip(
        adult_withers_ref * h_frac * rng.normal(1.0, 0.022, size=n_samples),
        520.0,
        2100.0,
    )

    # Body length (point of shoulder to croup, mm): ~1.03x withers height in adults
    body_len_samples = np.clip(
        withers_samples * (0.86 + 0.17 * frac) * rng.normal(1.0, 0.025, size=n_samples),
        460.0,
        2250.0,
    )

    # Ear length (~165 mm adult) & hindlimb length (~1080 mm adult)
    ear_samples = np.clip(
        165.0 * (withers_samples / 1620.0) ** 0.78 * rng.normal(1.0, 0.035, size=n_samples),
        75.0,
        230.0,
    )
    hind_samples = np.clip(
        withers_samples * 0.66 * (muscle_factor ** 0.04) * rng.normal(1.0, 0.025, size=n_samples),
        340.0,
        1450.0,
    )
    tail_samples = np.clip(
        withers_samples * 0.56 * rng.normal(1.0, 0.04, size=n_samples),
        280.0,
        1200.0,
    )

    # Adiposity fraction (~0.12 pasture adult)
    base_adip = 0.07 + 0.05 * frac + env_cfg["adiposity_delta"]
    if mstn == "C/C":
        base_adip -= 0.02
    adip_samples = np.clip(rng.normal(base_adip, 0.020, size=n_samples), 0.04, 0.32)
    lean_samples = mass_samples * (1.0 - adip_samples) * 0.73 * (muscle_factor ** 0.15)

    # Heart girth (mm): ~1880 mm for 520 kg adult
    girth_samples = np.clip(
        1880.0 * (mass_samples / 520_000.0) ** 0.35 * (1.0 + 0.28 * (adip_samples - 0.12)),
        650.0,
        2650.0,
    )

    # Dorsal sway / kyphosis index
    kyph_base = 0.05 + 0.08 * max(0.0, (age_months - 192.0) / 168.0)
    kyph_samples = np.clip(rng.normal(kyph_base, 0.012, size=n_samples), 0.02, 0.24)

    # Coat hair length (~14 mm summer/reference equine coat)
    fur_samples = np.clip(rng.normal(14.0, 1.5, size=n_samples), 8.0, 24.0)

    gen_frac = (gen_cv**2) / max(1e-9, tot_cv**2)
    return {
        "mass": mass_samples,
        "body_length": body_len_samples,
        "withers_height": withers_samples,
        "ear_length": ear_samples,
        "hindlimb_length": hind_samples,
        "tail_length": tail_samples,
        "trunk_girth": girth_samples,
        "adiposity": adip_samples,
        "lean_mass": lean_samples,
        "kyphosis": kyph_samples,
        "fur_length": fur_samples,
        "muscle_factor": muscle_factor,
        "env_cv_floor": env_cv,
        "genetic_uncertainty_fraction": gen_frac,
    }


def build_horse_geometry(
    *,
    label: str,
    body_mass_g: float,
    body_length_mm: float,
    withers_height_mm: float,
    ear_length_mm: float,
    hindlimb_length_mm: float,
    tail_length_mm: float,
    adiposity: float,
    muscle_factor: float,
    kyphosis_index: float,
    fur_length_mm: float,
    is_tobiano: bool,
    gait_phenotype: str,
    coat_rgb: tuple[int, int, int],
    belly_rgb: tuple[int, int, int],
    point_rgb: tuple[int, int, int],
    mane_rgb: tuple[int, int, int],
    hoof_rgb: tuple[int, int, int],
    eye_rgb: tuple[int, int, int],
    ear_inner_rgb: tuple[int, int, int],
    tail_rgb: tuple[int, int, int],
) -> HorseMorphologyGeometry:
    """Construct parametric 3D equine geometry (mm, ground plane y=0, +X anterior)."""
    torso_len = body_length_mm * 0.78
    neck_len = withers_height_mm * 0.46
    head_len = withers_height_mm * 0.36
    snout_len = head_len * 0.56
    head_r = head_len * 0.25

    fat_scale = 1.0 + 0.45 * (adiposity - 0.12)
    musc_scale = muscle_factor ** 0.22
    torso_ry = withers_height_mm * 0.205 * fat_scale * musc_scale
    torso_rz = withers_height_mm * 0.160 * fat_scale * musc_scale

    forelimb_len = withers_height_mm * 0.62
    limb_r = max(18.0, withers_height_mm * 0.036 * musc_scale)

    barrel_y = withers_height_mm - torso_ry * 1.05
    sway = kyphosis_index * torso_len * 0.14

    withers_x = torso_len * 0.88
    poll_x = withers_x + neck_len * 0.62
    poll_y = withers_height_mm + neck_len * 0.54
    muzzle_x = poll_x + head_len * 0.82
    muzzle_y = poll_y - head_len * 0.56

    spine_pts = (
        (0.0, barrel_y + torso_ry * 0.14, 0.0),
        (torso_len * 0.28, barrel_y + torso_ry * 0.06 - sway * 0.5, 0.0),
        (torso_len * 0.58, barrel_y + torso_ry * 0.04 - sway, 0.0),
        (withers_x, barrel_y + torso_ry * 0.24, 0.0),
        (withers_x + neck_len * 0.34, withers_height_mm + neck_len * 0.26, 0.0),
        (poll_x, poll_y, 0.0),
        (muzzle_x, muzzle_y, 0.0),
    )

    tail_r = max(16.0, withers_height_mm * 0.028)
    t0 = np.array([spine_pts[0][0] - torso_len * 0.07, spine_pts[0][1] + torso_ry * 0.32, 0.0])
    tail_pts_list = []
    for i in range(8):
        u = i / 7.0
        tx = t0[0] - tail_length_mm * (0.28 * math.sin(u * math.pi * 0.7) + 0.12 * u)
        ty = max(withers_height_mm * 0.16, t0[1] - tail_length_mm * (0.86 * (u**1.15)))
        tail_pts_list.append((float(tx), float(ty), 0.0))
    tail_pts = tuple(tail_pts_list)

    ear_w = ear_length_mm * 0.48
    segments = (
        BodySegment("torso", "ellipsoid", (torso_len * 0.46, barrel_y, 0.0), (torso_len * 0.52, torso_ry, torso_rz), (0.0, 0.0, 0.0), coat_rgb),
        BodySegment("head", "ellipsoid", (poll_x + head_len * 0.35, poll_y - head_len * 0.24, 0.0), (head_len * 0.5, head_r, head_r * 0.85), (0.0, 0.0, 0.0), coat_rgb),
    )

    return HorseMorphologyGeometry(
        label=label,
        body_mass_g=float(body_mass_g),
        body_length_mm=float(body_length_mm),
        withers_height_mm=float(withers_height_mm),
        torso_length_mm=float(torso_len),
        torso_radius_y_mm=float(torso_ry),
        torso_radius_z_mm=float(torso_rz),
        neck_length_mm=float(neck_len),
        head_length_mm=float(head_len),
        head_radius_mm=float(head_r),
        snout_length_mm=float(snout_len),
        ear_length_mm=float(ear_length_mm),
        ear_width_mm=float(ear_w),
        tail_length_mm=float(tail_length_mm),
        tail_radius_mm=float(tail_r),
        forelimb_length_mm=float(forelimb_len),
        hindlimb_length_mm=float(hindlimb_length_mm),
        limb_radius_mm=float(limb_r),
        kyphosis_index=float(kyphosis_index),
        fur_length_mm=float(fur_length_mm),
        fur_style="normal",
        is_tobiano=is_tobiano,
        gait_phenotype=gait_phenotype,
        coat_rgb=coat_rgb,
        belly_rgb=belly_rgb,
        point_rgb=point_rgb,
        mane_rgb=mane_rgb,
        hoof_rgb=hoof_rgb,
        eye_rgb=eye_rgb,
        ear_inner_rgb=ear_inner_rgb,
        tail_rgb=tail_rgb,
        spine_points=spine_pts,
        tail_points=tail_pts,
        segments=segments,
    )


def compute_horse_morphology(
    *,
    sex: str = "male",
    age_months: float = HORSE_DEFAULT_AGE_MONTHS,
    environment: str = "pasture_forage",
    genotype: Mapping[str, str] | None = None,
    genome: MultiGenomeData | GenomeData | None = None,
    upstream_cell_factor: float | None = None,
    upstream_cell_std: float = 0.0,
    n_samples: int = HORSE_DEFAULT_MC_SAMPLES,
    seed: int = HORSE_DEFAULT_SEED,
) -> HorseOrganismData:
    """Compute parametric Equus caballus morphology with Monte Carlo uncertainty."""
    sex_clean = str(sex).strip().lower()
    if sex_clean not in HORSE_SEXES:
        raise ValueError(f"Unsupported sex {sex!r}; choose from {HORSE_SEXES}")
    env_clean = str(environment).strip().lower()
    if env_clean not in HORSE_ENVIRONMENTS:
        raise ValueError(
            f"Unsupported equine environment {environment!r}; choose from {tuple(HORSE_ENVIRONMENTS)}"
        )
    age_clamped = max(HORSE_MIN_AGE_MONTHS, min(HORSE_MAX_AGE_MONTHS, float(age_months)))

    genome_geno, genome_prov = extract_horse_genotype_from_genome(genome)
    merged: dict[str, str] = dict(genome_geno)
    if genotype:
        merged.update({str(k): str(v) for k, v in genotype.items()})
    norm_geno = normalize_horse_genotype(merged)

    rng = np.random.default_rng(int(seed))
    ens = _simulate_horse_at_age(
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
    len_stats = _summarize_samples(ens["body_length"], "mm")
    withers_stats = _summarize_samples(ens["withers_height"], "mm")
    ear_stats = _summarize_samples(ens["ear_length"], "mm")
    hind_stats = _summarize_samples(ens["hindlimb_length"], "mm")
    tail_stats = _summarize_samples(ens["tail_length"], "mm")
    girth_stats = _summarize_samples(ens["trunk_girth"], "mm")
    adip_stats = _summarize_samples(ens["adiposity"], "fraction")
    lean_stats = _summarize_samples(ens["lean_mass"], "g")
    kyph_stats = _summarize_samples(ens["kyphosis"], "index")
    fur_stats = _summarize_samples(ens["fur_length"], "mm")

    (
        coat_desc,
        is_tobiano,
        coat_rgb,
        belly_rgb,
        point_rgb,
        mane_rgb,
        hoof_rgb,
        eye_rgb,
        ear_in_rgb,
        tail_rgb,
    ) = _resolve_horse_coat(norm_geno)

    dmrt3 = norm_geno["DMRT3"]
    if dmrt3 == "A/A":
        gait_desc = "Ambling / Pacing Gait Specialist (DMRT3 A/A)"
    elif dmrt3 == "C/A":
        gait_desc = "Gaited-Capable (DMRT3 C/A)"
    else:
        gait_desc = "Standard Walk / Trot / Gallop (DMRT3 C/C)"

    geom_mean = build_horse_geometry(
        label="mean",
        body_mass_g=mass_stats.mean,
        body_length_mm=len_stats.mean,
        withers_height_mm=withers_stats.mean,
        ear_length_mm=ear_stats.mean,
        hindlimb_length_mm=hind_stats.mean,
        tail_length_mm=tail_stats.mean,
        adiposity=adip_stats.mean,
        muscle_factor=ens["muscle_factor"],
        kyphosis_index=kyph_stats.mean,
        fur_length_mm=fur_stats.mean,
        is_tobiano=is_tobiano,
        gait_phenotype=gait_desc,
        coat_rgb=coat_rgb,
        belly_rgb=belly_rgb,
        point_rgb=point_rgb,
        mane_rgb=mane_rgb,
        hoof_rgb=hoof_rgb,
        eye_rgb=eye_rgb,
        ear_inner_rgb=ear_in_rgb,
        tail_rgb=tail_rgb,
    )
    geom_minus = build_horse_geometry(
        label="minus_1sigma",
        body_mass_g=max(12_000.0, mass_stats.mean - mass_stats.std),
        body_length_mm=max(460.0, len_stats.mean - len_stats.std),
        withers_height_mm=max(520.0, withers_stats.mean - withers_stats.std),
        ear_length_mm=max(75.0, ear_stats.mean - ear_stats.std),
        hindlimb_length_mm=max(340.0, hind_stats.mean - hind_stats.std),
        tail_length_mm=max(280.0, tail_stats.mean - tail_stats.std),
        adiposity=max(0.04, adip_stats.mean - adip_stats.std),
        muscle_factor=ens["muscle_factor"],
        kyphosis_index=max(0.02, kyph_stats.mean - kyph_stats.std),
        fur_length_mm=max(8.0, fur_stats.mean - fur_stats.std),
        is_tobiano=is_tobiano,
        gait_phenotype=gait_desc,
        coat_rgb=coat_rgb,
        belly_rgb=belly_rgb,
        point_rgb=point_rgb,
        mane_rgb=mane_rgb,
        hoof_rgb=hoof_rgb,
        eye_rgb=eye_rgb,
        ear_inner_rgb=ear_in_rgb,
        tail_rgb=tail_rgb,
    )
    geom_plus = build_horse_geometry(
        label="plus_1sigma",
        body_mass_g=mass_stats.mean + mass_stats.std,
        body_length_mm=len_stats.mean + len_stats.std,
        withers_height_mm=withers_stats.mean + withers_stats.std,
        ear_length_mm=ear_stats.mean + ear_stats.std,
        hindlimb_length_mm=hind_stats.mean + hind_stats.std,
        tail_length_mm=tail_stats.mean + tail_stats.std,
        adiposity=min(0.32, adip_stats.mean + adip_stats.std),
        muscle_factor=ens["muscle_factor"],
        kyphosis_index=min(0.24, kyph_stats.mean + kyph_stats.std),
        fur_length_mm=fur_stats.mean + fur_stats.std,
        is_tobiano=is_tobiano,
        gait_phenotype=gait_desc,
        coat_rgb=coat_rgb,
        belly_rgb=belly_rgb,
        point_rgb=point_rgb,
        mane_rgb=mane_rgb,
        hoof_rgb=hoof_rgb,
        eye_rgb=eye_rgb,
        ear_inner_rgb=ear_in_rgb,
        tail_rgb=tail_rgb,
    )

    curve_ages = (1.0, 3.0, 6.0, 12.0, 18.0, 24.0, 36.0, 48.0, 72.0, 108.0, 144.0, 180.0, 216.0, 264.0, 312.0, 360.0)
    curve_pts: list[GrowthCurvePoint] = []
    curve_rng = np.random.default_rng(int(seed) + 4049)
    for ca in curve_ages:
        c_ens = _simulate_horse_at_age(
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
        "Baseline growth: Equus caballus (Thoroughbred / Warmblood reference) Gompertz allometry.",
        f"Environment: {HORSE_ENVIRONMENTS[env_clean]['label']}.",
        f"Locomotion gait locus: {gait_desc}.",
    ]
    active_muts = [
        f"{sym}={al}" for sym, al in norm_geno.items() if al != HORSE_LOCI[sym].default_allele
    ]
    if active_muts:
        prov_notes.append("Active non-WT equine loci: " + ", ".join(active_muts) + ".")
    else:
        prov_notes.append("Genotype: wild-type bay Thoroughbred / Warmblood reference.")
    if genome_prov:
        prov_notes.append(
            "Genome-derived alleles: " + ", ".join(f"{loc}={a} ({s})" for loc, a, s in genome_prov)
        )

    return HorseOrganismData(
        species=HORSE_SPECIES,
        strain=HORSE_STRAIN,
        sex=sex_clean,
        age_months=age_clamped,
        life_stage=_horse_life_stage(age_clamped),
        environment=env_clean,
        genotype=tuple(sorted(norm_geno.items())),
        genome_derived_loci=genome_prov,
        body_mass_g=mass_stats,
        body_length_mm=len_stats,
        withers_height_mm=withers_stats,
        ear_length_mm=ear_stats,
        hindlimb_length_mm=hind_stats,
        tail_length_mm=tail_stats,
        trunk_girth_mm=girth_stats,
        adiposity_fraction=adip_stats,
        lean_mass_g=lean_stats,
        kyphosis_index=kyph_stats,
        fur_length_mm=fur_stats,
        coat_phenotype=coat_desc,
        gait_phenotype=gait_desc,
        geometry_mean=geom_mean,
        geometry_minus_1sigma=geom_minus,
        geometry_plus_1sigma=geom_plus,
        growth_curve=tuple(curve_pts),
        n_mc_samples=max(20, int(n_samples)),
        environmental_cv_floor=float(ens["env_cv_floor"]),
        genetic_uncertainty_fraction=float(ens["genetic_uncertainty_fraction"]),
        upstream_cell_factor=upstream_cell_factor,
        provenance_notes=tuple(prov_notes),
        scope_caveat=HORSE_SCOPE_CAVEAT,
    )


def build_horse_organism_signals(
    data: HorseOrganismData, *, source: str = "scale/organism"
) -> list[UncertaintySignal]:
    """Build UncertaintySignal diagnostics for the Equine organism model."""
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


def horse_organism_feature(
    name: str = "scale/organism",
    *,
    sex: str = "male",
    age_months: float = HORSE_DEFAULT_AGE_MONTHS,
    environment: str = "pasture_forage",
    genotype: Mapping[str, str] | None = None,
    genome_feature: Feature | None = None,
    cell_feature: Feature | None = None,
    n_samples: int = HORSE_DEFAULT_MC_SAMPLES,
    seed: int = HORSE_DEFAULT_SEED,
) -> Feature:
    """Wrap the Equus caballus organism model as a cacheable FabricaBio Feature."""
    norm_override = normalize_horse_genotype(genotype)
    inputs: list[Feature] = []
    if genome_feature is not None:
        inputs.append(genome_feature)
    if cell_feature is not None:
        inputs.append(cell_feature)
    params: dict[str, Any] = {
        "species": HORSE_SPECIES,
        "strain": HORSE_STRAIN,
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
        data = compute_horse_morphology(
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
        signals = build_horse_organism_signals(data, source=name)
        mass_cv = data.body_mass_g.std / max(1e-6, data.body_mass_g.mean)
        overall_u = min(1.0, max(0.15, mass_cv / 0.35))
        return Result(
            value=data,
            uncertainty=overall_u,
            fidelity="parametric-allometric",
            meta={
                "species": HORSE_SPECIES,
                "strain": HORSE_STRAIN,
                "sex": data.sex,
                "age_months": data.age_months,
                "environment": data.environment,
                SIGNALS_META_KEY: signals_to_meta(signals),
            },
        )

    return Feature(name=name, kind="organism", compute=compute, inputs=inputs, params=params)


def parse_horse_organism_context(context: str) -> dict[str, Any]:
    """Parse ScaleLevelSpec.context for the Equus caballus organism model."""
    out: dict[str, Any] = {
        "sex": "male",
        "age_months": HORSE_DEFAULT_AGE_MONTHS,
        "environment": "pasture_forage",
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
            if kl == "sex" and v.lower() in HORSE_SEXES:
                out["sex"] = v.lower()
            elif kl in ("age", "age_months"):
                m = re.search(r"([0-9]+(?:\.[0-9]+)?)", v)
                if m:
                    out["age_months"] = max(
                        HORSE_MIN_AGE_MONTHS, min(HORSE_MAX_AGE_MONTHS, float(m.group(1)))
                    )
            elif kl in ("env", "environment", "diet") and v.lower() in HORSE_ENVIRONMENTS:
                out["environment"] = v.lower()
            elif kl in _HORSE_LOCUS_ALIASES:
                out["genotype"][_HORSE_LOCUS_ALIASES[kl]] = v
        elif low in HORSE_SEXES:
            out["sex"] = low
        elif low in HORSE_ENVIRONMENTS:
            out["environment"] = low
        elif re.match(r"^[0-9]+(?:\.[0-9]+)?\s*(?:mo|months?)$", low):
            m = re.match(r"^([0-9]+(?:\.[0-9]+)?)", low)
            if m:
                out["age_months"] = max(
                    HORSE_MIN_AGE_MONTHS, min(HORSE_MAX_AGE_MONTHS, float(m.group(1)))
                )
    return out

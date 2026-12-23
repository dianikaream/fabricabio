"""Parametric Organism-level model for Felis catus (Domestic Cat reference).

This module implements a scientifically honest, literature-grounded parametric
3D allometric morphology model for the Domestic Shorthair cat (Felis catus)
wired into FabricaBio's Feature DAG, MultiGenomeData, and UncertaintySignal
architecture.

Scientific scope & honesty:
- This is NOT a first-principles DNA-to-3D developmental morphogenesis simulator.
- Baseline growth and aging trajectories (0.5 to 216 months / 2 wk kitten to 18 yr
  senior) follow published domestic F. catus Gompertz growth curves (adult male
  ~4.6 kg, female ~3.9 kg) plus late-life sarcopenia and mild spinal kyphosis.
- Single-gene trait effects use published feline genetics effect sizes and
  epistasis rules for 8 well-characterized loci (TYR, ASIP, MC1R, MLPH, FGF5,
  KRT71, TBXT, MSTN), including embryonic lethality enforcement for homozygous
  Manx TBXT M/M.
- Unmodeled polygenic background, husbandry, and individual biological variation
  are represented explicitly via an irreducible environmental variance floor
  (~10-14% CV in adult body mass on indoor maintenance, higher on high-calorie
  diets and in geriatric cats) propagated through a seeded Monte Carlo ensemble.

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
# Constants, reference metadata, and literature-grounded feline trait loci
# ---------------------------------------------------------------------------

CAT_SPECIES = "Felis catus"
CAT_STRAIN = "Domestic Shorthair reference"
CAT_MIN_AGE_MONTHS = 0.5
CAT_MAX_AGE_MONTHS = 216.0
CAT_DEFAULT_AGE_MONTHS = 84.0  # Middle-aged (7 yr) adult reference
CAT_DEFAULT_MC_SAMPLES = 200
CAT_DEFAULT_SEED = 42

CAT_SEXES = ("male", "female")

CAT_ENVIRONMENTS: dict[str, dict[str, Any]] = {
    "indoor_maintenance": {
        "label": "Indoor Maintenance",
        "description": "Balanced indoor feline maintenance diet (reference adult ~4.6 kg male / ~3.9 kg female).",
        "mass_mult": 1.00,
        "adiposity_delta": 0.00,
        "muscle_mult": 1.00,
        "env_cv_floor": 0.110,
    },
    "high_calorie_indoor": {
        "label": "High-Calorie Indoor",
        "description": "Ad-libitum energy-dense indoor diet driving higher adiposity and broader mass variance.",
        "mass_mult": 1.28,
        "adiposity_delta": 0.13,
        "muscle_mult": 0.96,
        "env_cv_floor": 0.155,
    },
    "active_outdoor": {
        "label": "Active Outdoor",
        "description": "Active outdoor/foraging lifestyle producing leaner body condition and stronger musculature.",
        "mass_mult": 0.94,
        "adiposity_delta": -0.06,
        "muscle_mult": 1.08,
        "env_cv_floor": 0.105,
    },
}

CAT_LIFE_STAGE_PRESETS: tuple[dict[str, Any], ...] = (
    {"id": "kitten", "label": "Kitten", "age_months": 1.5, "note": "Rapid post-weaning somatic growth"},
    {"id": "juvenile", "label": "Juvenile", "age_months": 6.0, "note": "Adolescent elongation & lean gain"},
    {"id": "young_adult", "label": "Young Adult", "age_months": 24.0, "note": "Peak athletic feline prime"},
    {"id": "middle_aged", "label": "Middle-Aged", "age_months": 84.0, "note": "7 yr mature adult reference"},
    {"id": "senior", "label": "Senior", "age_months": 168.0, "note": "14 yr geriatric sarcopenia & mild kyphosis"},
)

CAT_SCOPE_CAVEAT = (
    "Parametric allometric template for Felis catus (Domestic Shorthair reference) "
    "grounded in published feline Gompertz growth curves and 8 single-gene loci "
    "(TYR, ASIP, MC1R, MLPH, FGF5, KRT71, TBXT, MSTN) with an explicit irreducible "
    "environmental variance floor. Not a first-principles DNA-to-3D morphogenesis simulation."
)

CAT_LOCI: dict[str, LocusSpec] = {
    "TYR": LocusSpec(
        symbol="TYR",
        name="Tyrosinase (Colorpoint / Albino)",
        alleles=("C/C", "cs/cs", "c/c"),
        default_allele="C/C",
        phenotype_summary="C/C full color; cs/cs Siamese temperature-sensitive dark extremity points; c/c albino.",
        citation="Lyons et al. 2005 (Anim Genet 36:119-126); Imes et al. 2006",
        category="pigmentation",
        notes="Temperature-sensitive TYR G302R (cs) restricts melanin to cooler face mask, ears, paws, and tail.",
    ),
    "ASIP": LocusSpec(
        symbol="ASIP",
        name="Agouti Signaling Protein (Tabby vs Solid)",
        alleles=("A/-", "a/a"),
        default_allele="A/-",
        phenotype_summary="A/- banded agouti/tabby coat; a/a solid non-agouti self coat.",
        citation="Eizirik et al. 2003 (Curr Biol 13:448-453)",
        category="pigmentation",
        notes="2 bp deletion in exon 2 (a/a) masks tabby striping on eumelanin coats.",
    ),
    "MC1R": LocusSpec(
        symbol="MC1R",
        name="Melanocortin 1 Receptor (Extension / Amber)",
        alleles=("E/-", "e/e"),
        default_allele="E/-",
        phenotype_summary="E/- black/brown eumelanin capable; e/e amber/red-orange pheomelanin coat.",
        citation="Peterschmitt et al. 2009 (Anim Genet 40:547-552)",
        category="pigmentation",
        notes="Recessive loss-of-function shifts pigment synthesis toward warm amber/orange pheomelanin.",
    ),
    "MLPH": LocusSpec(
        symbol="MLPH",
        name="Melanophilin (Dilute)",
        alleles=("D/-", "d/d"),
        default_allele="D/-",
        phenotype_summary="D/- dense pigment; d/d dilute blue-gray (on black) or cream (on amber/red).",
        citation="Ishida et al. 2006 (Genomics 88:698-705)",
        category="pigmentation",
        notes="Single-base deletion causes melanosome clumping and optical dilution.",
    ),
    "FGF5": LocusSpec(
        symbol="FGF5",
        name="Fibroblast Growth Factor 5 (Coat Length)",
        alleles=("L/-", "l/l"),
        default_allele="L/-",
        phenotype_summary="L/- shorthair (~22 mm); l/l longhair (~62 mm, higher coat insulation).",
        citation="Drögemüller et al. 2007 (J Hered 98:468-474); Kehler et al. 2007",
        category="coat",
        notes="Prolongs anagen hair-growth phase across four known feline FGF5 mutations.",
    ),
    "KRT71": LocusSpec(
        symbol="KRT71",
        name="Keratin 71 (Devon Rex / Sphynx)",
        alleles=("+/+", "re/re", "hr/hr"),
        default_allele="+/+",
        phenotype_summary="+/+ normal coat; re/re Devon Rex wavy short coat; hr/hr Sphynx hairless.",
        citation="Gandolfi et al. 2010 (Anim Genet 41:653-658); Gandolfi et al. 2013",
        category="coat",
        notes="Sphynx hr/hr nearly eliminates fur insulation, increasing thermoregulatory sensitivity.",
    ),
    "TBXT": LocusSpec(
        symbol="TBXT",
        name="T-Box Transcription Factor T (Manx Taillessness)",
        alleles=("+/+", "M/+"),
        default_allele="+/+",
        phenotype_summary="+/+ full-length tail (~28 cm); M/+ Manx bobtail/tailless (M/M embryonic lethal).",
        citation="Buckingham et al. 2013 (Mamm Genome 24:400-408)",
        category="morphology",
        notes="Autosomal dominant tail truncation; homozygous M/M is embryonic lethal and rejected.",
    ),
    "MSTN": LocusSpec(
        symbol="MSTN",
        name="Myostatin (Skeletal Muscle Mass)",
        alleles=("+/+", "+/-", "-/-"),
        default_allele="+/+",
        phenotype_summary="+/+ wild-type; +/- athletic (+10% lean muscle); -/- hypermuscular (+24% lean muscle).",
        citation="McPherron & Lee 1997; feline MSTN comparative allometry",
        category="morphology",
        notes="Increases skeletal muscle physiological cross-sectional area and hindlimb leap impulse.",
    ),
}

_CAT_LOCUS_ALIASES: dict[str, str] = {sym.lower(): sym for sym in CAT_LOCI}
_CAT_LOCUS_ALIASES.update(
    {
        "tyrosinase": "TYR",
        "agouti": "ASIP",
        "tabby": "ASIP",
        "extension": "MC1R",
        "dilute": "MLPH",
        "longhair": "FGF5",
        "sphynx": "KRT71",
        "rex": "KRT71",
        "manx": "TBXT",
        "t": "TBXT",
        "myostatin": "MSTN",
    }
)

_CAT_ALLELE_ALIASES: dict[str, dict[str, str]] = {
    "TYR": {
        "c/c": "c/c",
        "albino": "c/c",
        "hom_lof": "c/c",
        "C/C": "C/C",
        "wt": "C/C",
        "full": "C/C",
        "cs/cs": "cs/cs",
        "c^s/c^s": "cs/cs",
        "siamese": "cs/cs",
        "colorpoint": "cs/cs",
        "point": "cs/cs",
    },
    "ASIP": {
        "a/-": "A/-",
        "A/-": "A/-",
        "wt": "A/-",
        "agouti": "A/-",
        "tabby": "A/-",
        "a/a": "a/a",
        "solid": "a/a",
        "hom_lof": "a/a",
    },
    "MC1R": {
        "e/-": "E/-",
        "E/-": "E/-",
        "wt": "E/-",
        "e/e": "e/e",
        "amber": "e/e",
        "red": "e/e",
        "orange": "e/e",
        "hom_lof": "e/e",
    },
    "MLPH": {
        "d/-": "D/-",
        "D/-": "D/-",
        "wt": "D/-",
        "dense": "D/-",
        "d/d": "d/d",
        "dilute": "d/d",
        "blue": "d/d",
        "hom_lof": "d/d",
    },
    "FGF5": {
        "l/-": "L/-",
        "L/-": "L/-",
        "wt": "L/-",
        "short": "L/-",
        "shorthair": "L/-",
        "l/l": "l/l",
        "long": "l/l",
        "longhair": "l/l",
        "hom_lof": "l/l",
    },
    "KRT71": {
        "+/+": "+/+",
        "wt": "+/+",
        "normal": "+/+",
        "re/re": "re/re",
        "rex": "re/re",
        "devon_rex": "re/re",
        "hr/hr": "hr/hr",
        "sphynx": "hr/hr",
        "hairless": "hr/hr",
        "hom_lof": "hr/hr",
    },
    "TBXT": {
        "+/+": "+/+",
        "wt": "+/+",
        "normal": "+/+",
        "m/+": "M/+",
        "M/+": "M/+",
        "manx": "M/+",
        "bobtail": "M/+",
        "tailless": "M/+",
        "het": "M/+",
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
}

_LETHAL_TBXT_ALIASES = frozenset({"m/m", "hom", "hom_lof", "ko", "-/-", "lethal"})


# ---------------------------------------------------------------------------
# Frozen, pickle-free data containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CatMorphologyGeometry:
    """Parametric 3D anatomical geometry of a cat (mean or +/- 1sigma envelope).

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
    tail_length_mm: float
    tail_radius_mm: float
    forelimb_length_mm: float
    hindlimb_length_mm: float
    limb_radius_mm: float
    kyphosis_index: float
    fur_length_mm: float
    fur_style: str  # "normal" | "longhair" | "rex" | "hairless"
    coat_pattern: str  # "tabby" | "solid" | "siamese" | "albino" | "hairless"
    coat_rgb: tuple[int, int, int]
    belly_rgb: tuple[int, int, int]
    point_rgb: tuple[int, int, int]
    stripe_rgb: tuple[int, int, int]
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
            "torso_length_mm": round(self.torso_length_mm, 2),
            "torso_radius_y_mm": round(self.torso_radius_y_mm, 2),
            "torso_radius_z_mm": round(self.torso_radius_z_mm, 2),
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
            "coat_pattern": self.coat_pattern,
            "coat_rgb": list(self.coat_rgb),
            "belly_rgb": list(self.belly_rgb),
            "point_rgb": list(self.point_rgb),
            "stripe_rgb": list(self.stripe_rgb),
            "eye_rgb": list(self.eye_rgb),
            "ear_inner_rgb": list(self.ear_inner_rgb),
            "tail_rgb": list(self.tail_rgb),
            "spine_points": [[round(c, 3) for c in pt] for pt in self.spine_points],
            "tail_points": [[round(c, 3) for c in pt] for pt in self.tail_points],
            "segments": [s.to_dict() for s in self.segments],
        }


@dataclass(frozen=True)
class CatOrganismData:
    """Complete output of the parametric Felis catus organism model."""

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
    hindlimb_length_mm: MeasurementStats
    tail_length_mm: MeasurementStats
    trunk_girth_mm: MeasurementStats
    adiposity_fraction: MeasurementStats
    lean_mass_g: MeasurementStats
    kyphosis_index: MeasurementStats
    fur_length_mm: MeasurementStats
    coat_phenotype: str
    geometry_mean: CatMorphologyGeometry
    geometry_minus_1sigma: CatMorphologyGeometry
    geometry_plus_1sigma: CatMorphologyGeometry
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
            "species_id": "cat",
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


def _cat_life_stage(age_months: float) -> str:
    if age_months < 3.0:
        return "kitten"
    if age_months < 12.0:
        return "juvenile"
    if age_months < 48.0:
        return "young_adult"
    if age_months < 132.0:
        return "middle_aged"
    return "senior"


def normalize_cat_genotype(genotype: Mapping[str, str] | None) -> dict[str, str]:
    """Validate and canonicalize a feline genotype mapping, enforcing TBXT M/M lethality."""
    resolved = {sym: spec.default_allele for sym, spec in CAT_LOCI.items()}
    if not genotype:
        return resolved

    for raw_k, raw_v in genotype.items():
        k_clean = str(raw_k).strip().lower()
        sym = _CAT_LOCUS_ALIASES.get(k_clean)
        if sym is None:
            raise ValueError(
                f"Unknown feline locus {raw_k!r}; supported loci: {sorted(CAT_LOCI.keys())}"
            )
        v_raw = str(raw_v).strip()
        v_low = v_raw.lower()

        if sym == "TBXT" and v_low in _LETHAL_TBXT_ALIASES:
            raise ValueError(
                f"TBXT={v_raw!r} (homozygous Manx M/M) is embryonic-lethal in Felis catus "
                "and cannot produce a viable organism. Use '+/+' or 'M/+'."
            )

        spec = CAT_LOCI[sym]
        if v_raw in spec.alleles:
            resolved[sym] = v_raw
            continue
        alias_map = _CAT_ALLELE_ALIASES.get(sym, {})
        mapped = alias_map.get(v_raw) or alias_map.get(v_low)
        if mapped is not None and mapped in spec.alleles:
            resolved[sym] = mapped
            continue
        raise ValueError(
            f"Invalid allele {raw_v!r} for feline locus {sym}; valid alleles: {spec.alleles}"
        )
    return resolved


def extract_cat_genotype_from_genome(
    genome: MultiGenomeData | GenomeData | None,
) -> tuple[dict[str, str], tuple[tuple[str, str, str], ...]]:
    """Derive feline locus alleles from annotated MultiGenomeData features if present."""
    if genome is None:
        return {}, ()
    mg = as_multi_genome(genome)
    derived: dict[str, str] = {}
    provenance: list[tuple[str, str, str]] = []
    for chrom in mg.chromosomes:
        for feat in chrom.features:
            name_low = feat.name.strip().lower()
            sym = _CAT_LOCUS_ALIASES.get(name_low)
            if sym is None:
                continue
            notes_low = " ".join(
                f"{k}={v}" for k, v in feat.qualifiers
            ).lower() + " " + feat.kind.lower()
            allele = None
            if sym == "TYR":
                if "albino" in notes_low or "c/c" in notes_low or "ko" in notes_low:
                    allele = "c/c"
                elif "siamese" in notes_low or "cs/cs" in notes_low or "colorpoint" in notes_low:
                    allele = "cs/cs"
            elif sym == "ASIP":
                if "solid" in notes_low or "a/a" in notes_low or "lof" in notes_low:
                    allele = "a/a"
            elif sym == "MC1R":
                if "amber" in notes_low or "e/e" in notes_low or "lof" in notes_low:
                    allele = "e/e"
            elif sym == "MLPH":
                if "dilute" in notes_low or "d/d" in notes_low or "lof" in notes_low:
                    allele = "d/d"
            elif sym == "FGF5":
                if "long" in notes_low or "l/l" in notes_low or "lof" in notes_low:
                    allele = "l/l"
            elif sym == "KRT71":
                if "sphynx" in notes_low or "hairless" in notes_low or "hr/hr" in notes_low:
                    allele = "hr/hr"
                elif "rex" in notes_low or "re/re" in notes_low:
                    allele = "re/re"
            elif sym == "TBXT":
                if "manx" in notes_low or "m/+" in notes_low or "bobtail" in notes_low:
                    allele = "M/+"
            elif sym == "MSTN":
                if "hom" in notes_low or "-/-" in notes_low or "ko" in notes_low:
                    allele = "-/-"
                elif "het" in notes_low or "+/-" in notes_low:
                    allele = "+/-"
            if allele is not None:
                derived[sym] = allele
                provenance.append((sym, allele, f"{chrom.name}:{feat.name}"))
    return derived, tuple(provenance)


# ---------------------------------------------------------------------------
# Coat color & texture epistasis
# ---------------------------------------------------------------------------


def _resolve_cat_coat(
    genotype: Mapping[str, str],
) -> tuple[
    str,
    str,
    str,
    tuple[int, int, int],
    tuple[int, int, int],
    tuple[int, int, int],
    tuple[int, int, int],
    tuple[int, int, int],
    tuple[int, int, int],
    tuple[int, int, int],
]:
    """Resolve feline coat phenotype, fur_style, coat_pattern, and RGB palette."""
    tyr = genotype["TYR"]
    asip = genotype["ASIP"]
    mc1r = genotype["MC1R"]
    mlph = genotype["MLPH"]
    fgf5 = genotype["FGF5"]
    krt71 = genotype["KRT71"]

    if krt71 == "hr/hr":
        fur_style = "hairless"
    elif krt71 == "re/re":
        fur_style = "rex"
    elif fgf5 == "l/l":
        fur_style = "longhair"
    else:
        fur_style = "normal"

    is_dilute = mlph == "d/d"
    is_amber = mc1r == "e/e"
    is_tabby = asip == "A/-"

    # Albino (TYR c/c) overrides all coat pigment
    if tyr == "c/c":
        coat_rgb = (244, 241, 236)
        belly_rgb = (249, 246, 242)
        point_rgb = (240, 236, 230)
        stripe_rgb = (236, 232, 226)
        eye_rgb = (212, 92, 110)
        ear_in_rgb = (236, 178, 184)
        tail_rgb = (242, 238, 232)
        desc = "Albino white (TYR c/c)"
        if fur_style == "hairless":
            desc += " · Sphynx hairless"
        elif fur_style == "rex":
            desc += " · Devon Rex wavy"
        elif fur_style == "longhair":
            desc += " · Longhair"
        return (
            desc,
            fur_style,
            "hairless" if fur_style == "hairless" else "albino",
            coat_rgb,
            belly_rgb,
            point_rgb,
            stripe_rgb,
            eye_rgb,
            ear_in_rgb,
            tail_rgb,
        )

    # Sphynx hairless (KRT71 hr/hr)
    if fur_style == "hairless":
        if tyr == "cs/cs":
            coat_rgb = (224, 198, 184)
            belly_rgb = (234, 210, 198)
            point_rgb = (118, 96, 86) if not is_dilute else (146, 144, 152)
            eye_rgb = (82, 168, 226)
            desc = "Sphynx Hairless Colorpoint (KRT71 hr/hr, TYR cs/cs)"
        elif is_dilute:
            coat_rgb = (178, 170, 172)
            belly_rgb = (206, 194, 194)
            point_rgb = (152, 144, 148)
            eye_rgb = (156, 188, 96)
            desc = "Sphynx Blue-Taupe Hairless (KRT71 hr/hr, MLPH d/d)"
        else:
            coat_rgb = (218, 184, 172)
            belly_rgb = (232, 202, 190)
            point_rgb = (194, 158, 148)
            eye_rgb = (154, 186, 92)
            desc = "Sphynx Pink-Taupe Hairless (KRT71 hr/hr)"
        return (
            desc,
            fur_style,
            "hairless",
            coat_rgb,
            belly_rgb,
            point_rgb,
            coat_rgb,
            eye_rgb,
            (226, 164, 166),
            point_rgb,
        )

    # Siamese colorpoint (TYR cs/cs)
    if tyr == "cs/cs":
        coat_rgb = (234, 224, 204)
        belly_rgb = (242, 236, 222)
        if is_amber:
            point_rgb = (214, 142, 78) if not is_dilute else (222, 188, 140)
            pt_name = "Cream Point" if is_dilute else "Flame Point"
        else:
            point_rgb = (54, 42, 36) if not is_dilute else (112, 122, 136)
            pt_name = "Blue Point" if is_dilute else "Seal Point"
        stripe_rgb = point_rgb
        eye_rgb = (72, 162, 232)  # Classic Siamese sapphire blue eyes
        ear_in_rgb = (196, 162, 156)
        tail_rgb = point_rgb
        desc = f"Siamese {pt_name} (TYR cs/cs)"
        if fur_style == "longhair":
            desc += " · Balinese Longhair"
        elif fur_style == "rex":
            desc += " · Devon Rex"
        return (
            desc,
            fur_style,
            "siamese",
            coat_rgb,
            belly_rgb,
            point_rgb,
            stripe_rgb,
            eye_rgb,
            ear_in_rgb,
            tail_rgb,
        )

    # Full-color coats (TYR C/C)
    if is_amber:
        if is_dilute:
            coat_rgb = (224, 198, 152)
            belly_rgb = (240, 224, 192)
            stripe_rgb = (192, 156, 108)
            base_name = "Cream Tabby" if is_tabby else "Solid Cream"
        else:
            coat_rgb = (208, 128, 56)
            belly_rgb = (236, 188, 134)
            stripe_rgb = (156, 76, 28)
            base_name = "Amber/Orange Tabby" if is_tabby else "Solid Amber"
        eye_rgb = (204, 158, 58)
        ear_in_rgb = (222, 168, 166)
    else:
        if is_dilute:
            if is_tabby:
                coat_rgb = (138, 146, 158)
                belly_rgb = (182, 188, 196)
                stripe_rgb = (84, 92, 106)
                base_name = "Blue Tabby"
            else:
                coat_rgb = (112, 122, 138)
                belly_rgb = (134, 144, 158)
                stripe_rgb = (98, 108, 124)
                base_name = "Solid Blue-Gray"
            eye_rgb = (182, 194, 78)
            ear_in_rgb = (198, 156, 162)
        else:
            if is_tabby:
                coat_rgb = (146, 122, 96)
                belly_rgb = (206, 190, 168)
                stripe_rgb = (54, 42, 34)
                base_name = "Brown Mackerel Tabby"
            else:
                coat_rgb = (40, 38, 42)
                belly_rgb = (52, 50, 56)
                stripe_rgb = (30, 28, 32)
                base_name = "Solid Black"
            eye_rgb = (144, 188, 72)
            ear_in_rgb = (196, 150, 154)

    pattern = "tabby" if is_tabby else "solid"
    if fur_style == "longhair":
        base_name += " · Longhair (FGF5 l/l)"
    elif fur_style == "rex":
        base_name += " · Devon Rex (KRT71 re/re)"
    return (
        base_name,
        fur_style,
        pattern,
        coat_rgb,
        belly_rgb,
        coat_rgb,
        stripe_rgb,
        eye_rgb,
        ear_in_rgb,
        coat_rgb,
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


def _simulate_cat_at_age(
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
    env_cfg = CAT_ENVIRONMENTS[environment]

    # Reference adult mass: male ~4600 g, female ~3900 g
    adult_mass_ref = 4600.0 if sex == "male" else 3900.0
    birth_mass = 110.0

    # Gompertz somatic growth curve (reaches ~90% adult mass by ~12 mo)
    k_g = 0.34
    t_inf = 3.2
    gomp = math.exp(-math.exp(-k_g * (age_months - t_inf)))
    gomp0 = math.exp(-math.exp(-k_g * (0.0 - t_inf)))
    frac = max(0.0, min(1.0, (gomp - gomp0) / max(1e-6, 1.0 - gomp0)))
    base_mass = birth_mass + (adult_mass_ref - birth_mass) * frac

    # Mild middle-age weight plateau and geriatric sarcopenia (>132 mo)
    mid_gain = 1.0 + 0.05 * math.exp(-((age_months - 84.0) / 48.0) ** 2)
    senior_loss = 1.0 - 0.12 * max(0.0, (age_months - 132.0) / 84.0)
    age_mass = base_mass * mid_gain * max(0.80, senior_loss)

    # Environment & MSTN muscle factor
    mstn = genotype["MSTN"]
    if mstn == "-/-":
        mstn_mass = 1.18
        muscle_factor = 1.24 * env_cfg["muscle_mult"]
        gen_cv = 0.045
    elif mstn == "+/-":
        mstn_mass = 1.08
        muscle_factor = 1.10 * env_cfg["muscle_mult"]
        gen_cv = 0.025
    else:
        mstn_mass = 1.00
        muscle_factor = 1.00 * env_cfg["muscle_mult"]
        gen_cv = 0.015

    cell_mult = 1.0 if upstream_cell_factor is None else max(0.70, min(1.35, float(upstream_cell_factor)))
    env_cv = env_cfg["env_cv_floor"] * (1.0 + 0.25 * max(0.0, (age_months - 132.0) / 84.0))
    tot_cv = math.hypot(env_cv, math.hypot(gen_cv, upstream_cell_std))

    mass_mean = age_mass * env_cfg["mass_mult"] * mstn_mass * cell_mult
    mass_samples = np.clip(
        rng.normal(mass_mean, mass_mean * tot_cv, size=n_samples),
        120.0,
        11500.0,
    )

    # Allometric head-body length (mm): adult ~460 mm (male) / ~435 mm (female)
    len_scale = (mass_samples / 4600.0) ** 0.305
    body_len_samples = np.clip(
        460.0 * len_scale * rng.normal(1.0, 0.030, size=n_samples),
        140.0,
        620.0,
    )

    # Ear length (~56 mm adult) & hindlimb length (~215 mm adult)
    ear_samples = np.clip(
        56.0 * (body_len_samples / 460.0) ** 0.85 * rng.normal(1.0, 0.04, size=n_samples),
        18.0,
        82.0,
    )
    hind_samples = np.clip(
        218.0 * (body_len_samples / 460.0) ** 1.02 * (muscle_factor ** 0.08) * rng.normal(1.0, 0.035, size=n_samples),
        60.0,
        300.0,
    )

    # Tail length: normal ~285 mm adult; Manx M/+ bobtail ~38 mm
    tbxt = genotype["TBXT"]
    if tbxt == "M/+":
        tail_samples = np.clip(
            38.0 * (body_len_samples / 460.0) * rng.normal(1.0, 0.18, size=n_samples),
            12.0,
            75.0,
        )
    else:
        tail_samples = np.clip(
            285.0 * (body_len_samples / 460.0) * rng.normal(1.0, 0.045, size=n_samples),
            70.0,
            390.0,
        )

    # Adiposity fraction (~0.19 indoor adult)
    base_adip = 0.12 + 0.07 * frac + env_cfg["adiposity_delta"]
    if mstn == "-/-":
        base_adip -= 0.05
    elif mstn == "+/-":
        base_adip -= 0.025
    adip_samples = np.clip(rng.normal(base_adip, 0.028, size=n_samples), 0.05, 0.48)
    lean_samples = mass_samples * (1.0 - adip_samples) * 0.72 * (muscle_factor ** 0.18)

    # Trunk girth (mm)
    girth_samples = np.clip(
        335.0 * (mass_samples / 4600.0) ** 0.36 * (1.0 + 0.35 * (adip_samples - 0.19)),
        110.0,
        540.0,
    )

    # Kyphosis index (feline flexible spine; mild increase in geriatric cats)
    kyph_base = 0.06 + 0.09 * max(0.0, (age_months - 120.0) / 96.0)
    kyph_samples = np.clip(rng.normal(kyph_base, 0.015, size=n_samples), 0.02, 0.28)

    # Fur length (mm)
    krt71 = genotype["KRT71"]
    fgf5 = genotype["FGF5"]
    if krt71 == "hr/hr":
        fur_base = 1.2
    elif krt71 == "re/re":
        fur_base = 11.0
    elif fgf5 == "l/l":
        fur_base = 62.0 * (0.45 + 0.55 * frac)
    else:
        fur_base = 22.0 * (0.55 + 0.45 * frac)
    fur_samples = np.clip(rng.normal(fur_base, max(0.3, fur_base * 0.08), size=n_samples), 0.6, 95.0)

    gen_frac = (gen_cv**2) / max(1e-9, tot_cv**2)
    return {
        "mass": mass_samples,
        "body_length": body_len_samples,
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


def build_cat_geometry(
    *,
    label: str,
    body_mass_g: float,
    body_length_mm: float,
    ear_length_mm: float,
    hindlimb_length_mm: float,
    tail_length_mm: float,
    adiposity: float,
    muscle_factor: float,
    kyphosis_index: float,
    fur_length_mm: float,
    fur_style: str,
    coat_pattern: str,
    coat_rgb: tuple[int, int, int],
    belly_rgb: tuple[int, int, int],
    point_rgb: tuple[int, int, int],
    stripe_rgb: tuple[int, int, int],
    eye_rgb: tuple[int, int, int],
    ear_inner_rgb: tuple[int, int, int],
    tail_rgb: tuple[int, int, int],
) -> CatMorphologyGeometry:
    """Construct parametric 3D feline geometry (mm, ground plane y=0, +X anterior)."""
    torso_len = body_length_mm * 0.72
    head_len = body_length_mm * 0.23
    snout_len = head_len * 0.30
    head_r = head_len * 0.44

    fat_scale = 1.0 + 0.55 * (adiposity - 0.19)
    musc_scale = muscle_factor ** 0.25
    torso_ry = body_length_mm * 0.135 * fat_scale * musc_scale
    torso_rz = body_length_mm * 0.110 * fat_scale * musc_scale

    forelimb_len = hindlimb_length_mm * 0.90
    limb_r = max(6.0, body_length_mm * 0.032 * musc_scale)
    stand_y = forelimb_len * 0.88 + torso_ry * 0.45

    arch = kyphosis_index * torso_len * 0.18
    spine_pts = (
        (0.0, stand_y + torso_ry * 0.12, 0.0),
        (torso_len * 0.25, stand_y + torso_ry * 0.18 + arch * 0.5, 0.0),
        (torso_len * 0.55, stand_y + torso_ry * 0.10 + arch, 0.0),
        (torso_len * 0.82, stand_y + torso_ry * 0.20, 0.0),
        (torso_len * 1.00, stand_y + torso_ry * 0.62, 0.0),
        (torso_len * 1.00 + head_len * 0.52, stand_y + torso_ry * 0.82, 0.0),
        (torso_len * 1.00 + head_len * 1.05, stand_y + torso_ry * 0.72, 0.0),
    )

    tail_r = max(4.5, body_length_mm * 0.024 * (1.28 if fur_style == "longhair" else 0.75 if fur_style == "hairless" else 1.0))
    t0 = np.array([spine_pts[0][0] - torso_len * 0.08, spine_pts[0][1] + torso_ry * 0.22, 0.0])
    if tail_length_mm < 90.0:
        tail_pts = tuple(
            (
                float(t0[0] - tail_length_mm * (i / 4.0) * 0.85),
                float(t0[1] + tail_length_mm * (i / 4.0) * 0.35),
                0.0,
            )
            for i in range(5)
        )
    else:
        tail_pts_list = []
        for i in range(8):
            u = i / 7.0
            tx = t0[0] - tail_length_mm * (0.76 * u + 0.08 * math.sin(u * math.pi))
            ty = t0[1] + tail_length_mm * (0.10 * math.sin(u * math.pi) + 0.42 * (u**1.8))
            tz = tail_length_mm * 0.04 * math.sin(u * math.pi)
            tail_pts_list.append((float(tx), float(ty), float(tz)))
        tail_pts = tuple(tail_pts_list)

    ear_w = ear_length_mm * 0.68
    segments = (
        BodySegment("torso", "ellipsoid", (torso_len * 0.45, stand_y, 0.0), (torso_len * 0.55, torso_ry, torso_rz), (0.0, 0.0, 0.0), coat_rgb),
        BodySegment("head", "ellipsoid", spine_pts[5], (head_len * 0.52, head_r, head_r * 0.95), (0.0, 0.0, 0.0), coat_rgb),
    )

    return CatMorphologyGeometry(
        label=label,
        body_mass_g=float(body_mass_g),
        body_length_mm=float(body_length_mm),
        torso_length_mm=float(torso_len),
        torso_radius_y_mm=float(torso_ry),
        torso_radius_z_mm=float(torso_rz),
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
        fur_style=fur_style,
        coat_pattern=coat_pattern,
        coat_rgb=coat_rgb,
        belly_rgb=belly_rgb,
        point_rgb=point_rgb,
        stripe_rgb=stripe_rgb,
        eye_rgb=eye_rgb,
        ear_inner_rgb=ear_inner_rgb,
        tail_rgb=tail_rgb,
        spine_points=spine_pts,
        tail_points=tail_pts,
        segments=segments,
    )


def compute_cat_morphology(
    *,
    sex: str = "male",
    age_months: float = CAT_DEFAULT_AGE_MONTHS,
    environment: str = "indoor_maintenance",
    genotype: Mapping[str, str] | None = None,
    genome: MultiGenomeData | GenomeData | None = None,
    upstream_cell_factor: float | None = None,
    upstream_cell_std: float = 0.0,
    n_samples: int = CAT_DEFAULT_MC_SAMPLES,
    seed: int = CAT_DEFAULT_SEED,
) -> CatOrganismData:
    """Compute parametric Felis catus morphology with Monte Carlo uncertainty."""
    sex_clean = str(sex).strip().lower()
    if sex_clean not in CAT_SEXES:
        raise ValueError(f"Unsupported sex {sex!r}; choose from {CAT_SEXES}")
    env_clean = str(environment).strip().lower()
    if env_clean not in CAT_ENVIRONMENTS:
        raise ValueError(
            f"Unsupported feline environment {environment!r}; choose from {tuple(CAT_ENVIRONMENTS)}"
        )
    age_clamped = max(CAT_MIN_AGE_MONTHS, min(CAT_MAX_AGE_MONTHS, float(age_months)))

    genome_geno, genome_prov = extract_cat_genotype_from_genome(genome)
    merged: dict[str, str] = dict(genome_geno)
    if genotype:
        merged.update({str(k): str(v) for k, v in genotype.items()})
    norm_geno = normalize_cat_genotype(merged)

    rng = np.random.default_rng(int(seed))
    ens = _simulate_cat_at_age(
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
        fur_style,
        coat_pattern,
        coat_rgb,
        belly_rgb,
        point_rgb,
        stripe_rgb,
        eye_rgb,
        ear_in_rgb,
        tail_rgb,
    ) = _resolve_cat_coat(norm_geno)

    geom_mean = build_cat_geometry(
        label="mean",
        body_mass_g=mass_stats.mean,
        body_length_mm=len_stats.mean,
        ear_length_mm=ear_stats.mean,
        hindlimb_length_mm=hind_stats.mean,
        tail_length_mm=tail_stats.mean,
        adiposity=adip_stats.mean,
        muscle_factor=ens["muscle_factor"],
        kyphosis_index=kyph_stats.mean,
        fur_length_mm=fur_stats.mean,
        fur_style=fur_style,
        coat_pattern=coat_pattern,
        coat_rgb=coat_rgb,
        belly_rgb=belly_rgb,
        point_rgb=point_rgb,
        stripe_rgb=stripe_rgb,
        eye_rgb=eye_rgb,
        ear_inner_rgb=ear_in_rgb,
        tail_rgb=tail_rgb,
    )
    geom_minus = build_cat_geometry(
        label="minus_1sigma",
        body_mass_g=max(120.0, mass_stats.mean - mass_stats.std),
        body_length_mm=max(140.0, len_stats.mean - len_stats.std),
        ear_length_mm=max(18.0, ear_stats.mean - ear_stats.std),
        hindlimb_length_mm=max(60.0, hind_stats.mean - hind_stats.std),
        tail_length_mm=max(12.0, tail_stats.mean - tail_stats.std),
        adiposity=max(0.05, adip_stats.mean - adip_stats.std),
        muscle_factor=ens["muscle_factor"],
        kyphosis_index=max(0.02, kyph_stats.mean - kyph_stats.std),
        fur_length_mm=max(0.6, fur_stats.mean - fur_stats.std),
        fur_style=fur_style,
        coat_pattern=coat_pattern,
        coat_rgb=coat_rgb,
        belly_rgb=belly_rgb,
        point_rgb=point_rgb,
        stripe_rgb=stripe_rgb,
        eye_rgb=eye_rgb,
        ear_inner_rgb=ear_in_rgb,
        tail_rgb=tail_rgb,
    )
    geom_plus = build_cat_geometry(
        label="plus_1sigma",
        body_mass_g=mass_stats.mean + mass_stats.std,
        body_length_mm=len_stats.mean + len_stats.std,
        ear_length_mm=ear_stats.mean + ear_stats.std,
        hindlimb_length_mm=hind_stats.mean + hind_stats.std,
        tail_length_mm=tail_stats.mean + tail_stats.std,
        adiposity=min(0.48, adip_stats.mean + adip_stats.std),
        muscle_factor=ens["muscle_factor"],
        kyphosis_index=min(0.28, kyph_stats.mean + kyph_stats.std),
        fur_length_mm=fur_stats.mean + fur_stats.std,
        fur_style=fur_style,
        coat_pattern=coat_pattern,
        coat_rgb=coat_rgb,
        belly_rgb=belly_rgb,
        point_rgb=point_rgb,
        stripe_rgb=stripe_rgb,
        eye_rgb=eye_rgb,
        ear_inner_rgb=ear_in_rgb,
        tail_rgb=tail_rgb,
    )

    curve_ages = (0.5, 1.5, 3.0, 6.0, 9.0, 12.0, 18.0, 24.0, 48.0, 84.0, 120.0, 144.0, 168.0, 192.0, 216.0)
    curve_pts: list[GrowthCurvePoint] = []
    curve_rng = np.random.default_rng(int(seed) + 3037)
    for ca in curve_ages:
        c_ens = _simulate_cat_at_age(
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
        "Baseline growth: Felis catus (Domestic Shorthair reference) Gompertz allometry (males > females at maturity).",
        f"Environment: {CAT_ENVIRONMENTS[env_clean]['label']}.",
    ]
    active_muts = [
        f"{sym}={al}" for sym, al in norm_geno.items() if al != CAT_LOCI[sym].default_allele
    ]
    if active_muts:
        prov_notes.append("Active non-WT feline loci: " + ", ".join(active_muts) + ".")
    else:
        prov_notes.append("Genotype: wild-type brown mackerel tabby Domestic Shorthair reference.")
    if genome_prov:
        prov_notes.append(
            "Genome-derived alleles: " + ", ".join(f"{loc}={a} ({s})" for loc, a, s in genome_prov)
        )

    return CatOrganismData(
        species=CAT_SPECIES,
        strain=CAT_STRAIN,
        sex=sex_clean,
        age_months=age_clamped,
        life_stage=_cat_life_stage(age_clamped),
        environment=env_clean,
        genotype=tuple(sorted(norm_geno.items())),
        genome_derived_loci=genome_prov,
        body_mass_g=mass_stats,
        body_length_mm=len_stats,
        ear_length_mm=ear_stats,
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
        n_mc_samples=max(20, int(n_samples)),
        environmental_cv_floor=float(ens["env_cv_floor"]),
        genetic_uncertainty_fraction=float(ens["genetic_uncertainty_fraction"]),
        upstream_cell_factor=upstream_cell_factor,
        provenance_notes=tuple(prov_notes),
        scope_caveat=CAT_SCOPE_CAVEAT,
    )


def build_cat_organism_signals(
    data: CatOrganismData, *, source: str = "scale/organism"
) -> list[UncertaintySignal]:
    """Build UncertaintySignal diagnostics for the Feline organism model."""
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


def cat_organism_feature(
    name: str = "scale/organism",
    *,
    sex: str = "male",
    age_months: float = CAT_DEFAULT_AGE_MONTHS,
    environment: str = "indoor_maintenance",
    genotype: Mapping[str, str] | None = None,
    genome_feature: Feature | None = None,
    cell_feature: Feature | None = None,
    n_samples: int = CAT_DEFAULT_MC_SAMPLES,
    seed: int = CAT_DEFAULT_SEED,
) -> Feature:
    """Wrap the Felis catus organism model as a cacheable FabricaBio Feature."""
    norm_override = normalize_cat_genotype(genotype)
    inputs: list[Feature] = []
    if genome_feature is not None:
        inputs.append(genome_feature)
    if cell_feature is not None:
        inputs.append(cell_feature)
    params: dict[str, Any] = {
        "species": CAT_SPECIES,
        "strain": CAT_STRAIN,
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
        data = compute_cat_morphology(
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
        signals = build_cat_organism_signals(data, source=name)
        mass_cv = data.body_mass_g.std / max(1e-6, data.body_mass_g.mean)
        overall_u = min(1.0, max(0.15, mass_cv / 0.35))
        return Result(
            value=data,
            uncertainty=overall_u,
            fidelity="parametric-allometric",
            meta={
                "species": CAT_SPECIES,
                "strain": CAT_STRAIN,
                "sex": data.sex,
                "age_months": data.age_months,
                "environment": data.environment,
                SIGNALS_META_KEY: signals_to_meta(signals),
            },
        )

    return Feature(name=name, kind="organism", compute=compute, inputs=inputs, params=params)


def parse_cat_organism_context(context: str) -> dict[str, Any]:
    """Parse ScaleLevelSpec.context for the Felis catus organism model."""
    out: dict[str, Any] = {
        "sex": "male",
        "age_months": CAT_DEFAULT_AGE_MONTHS,
        "environment": "indoor_maintenance",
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
            if kl == "sex" and v.lower() in CAT_SEXES:
                out["sex"] = v.lower()
            elif kl in ("age", "age_months"):
                m = re.search(r"([0-9]+(?:\.[0-9]+)?)", v)
                if m:
                    out["age_months"] = max(
                        CAT_MIN_AGE_MONTHS, min(CAT_MAX_AGE_MONTHS, float(m.group(1)))
                    )
            elif kl in ("env", "environment", "diet") and v.lower() in CAT_ENVIRONMENTS:
                out["environment"] = v.lower()
            elif kl in _CAT_LOCUS_ALIASES:
                out["genotype"][_CAT_LOCUS_ALIASES[kl]] = v
        elif low in CAT_SEXES:
            out["sex"] = low
        elif low in CAT_ENVIRONMENTS:
            out["environment"] = low
        elif re.match(r"^[0-9]+(?:\.[0-9]+)?\s*(?:mo|months?)$", low):
            m = re.match(r"^([0-9]+(?:\.[0-9]+)?)", low)
            if m:
                out["age_months"] = max(
                    CAT_MIN_AGE_MONTHS, min(CAT_MAX_AGE_MONTHS, float(m.group(1)))
                )
    return out

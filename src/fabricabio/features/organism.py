"""Parametric Organism-level model for Mus musculus (C57BL/6J reference).

This module implements a scientifically honest, literature-grounded parametric
3D allometric morphology model for the laboratory mouse (Mus musculus, strain
C57BL/6J) wired into FabricaBio's Feature DAG, MultiGenomeData, and
UncertaintySignal architecture.

Scientific scope & honesty:
- This is NOT a first-principles DNA-to-3D developmental morphogenesis simulator.
- Baseline growth and aging trajectories (0.5 to 30 months) follow published
  C57BL/6J laboratory reference curves (Jackson Laboratory Stock #000664 /
  Mouse Phenome Database) using Gompertz growth + late-life senescence and
  kyphosis scaling.
- Single-gene trait effects use published MGI / JAX effect sizes and standard
  errors for 8 well-characterized loci (Ghr, Mstn, Lep, Tyr, Mc1r, Asip, Fgf5, T).
- Unmodeled polygenic background, housing/microbiome, and individual biological
  variation are represented explicitly via an irreducible environmental variance
  floor (~9-12% CV in adult body mass on standard chow, higher on high-fat diet
  and in aged mice) propagated through a seeded Monte Carlo ensemble.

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

# ---------------------------------------------------------------------------
# Constants, reference metadata, and literature-grounded mouse trait loci
# ---------------------------------------------------------------------------

SPECIES = "Mus musculus"
STRAIN = "C57BL/6J"
MIN_AGE_MONTHS = 0.5
MAX_AGE_MONTHS = 30.0
DEFAULT_AGE_MONTHS = 12.0  # Middle-aged C57BL/6J reference
DEFAULT_MC_SAMPLES = 200
DEFAULT_SEED = 42

SEXES = ("male", "female")
ENVIRONMENTS: dict[str, dict[str, Any]] = {
    "standard_chow": {
        "label": "Standard Chow (reference)",
        "description": "Standard laboratory rodent chow (~10-13% kcal fat, ad libitum).",
        "mass_adult_mult": 1.0,
        "mass_adult_se": 0.02,
        "adiposity_delta": 0.0,
        "kyphosis_mult": 1.0,
        "cv_mult": 1.0,
    },
    "high_fat_diet": {
        "label": "High-Fat Diet (60% kcal fat)",
        "description": "Diet-induced obesity (e.g. Research Diets D12492) post-weaning: "
        "increases adult body mass (+32-40%), adiposity, and inter-individual variance.",
        "mass_adult_mult": 1.36,
        "mass_adult_se": 0.08,
        "adiposity_delta": 0.18,
        "kyphosis_mult": 1.08,
        "cv_mult": 1.45,
    },
    "caloric_restriction": {
        "label": "Caloric Restriction (~30% CR)",
        "description": "Chronic ~30% caloric restriction post-weaning: reduces adult mass "
        "and adiposity, and slows age-related spinal kyphosis.",
        "mass_adult_mult": 0.75,
        "mass_adult_se": 0.04,
        "adiposity_delta": -0.10,
        "kyphosis_mult": 0.65,
        "cv_mult": 0.85,
    },
}

LIFE_STAGE_PRESETS: tuple[dict[str, Any], ...] = (
    {"id": "juvenile", "label": "Juvenile", "age_months": 1.0, "note": "~4 weeks, post-weaning growth"},
    {"id": "young_adult", "label": "Young Adult", "age_months": 3.0, "note": "~13 weeks, skeletal maturity"},
    {"id": "middle_aged", "label": "Middle-Aged", "age_months": 12.0, "note": "~1 year, peak adult mass"},
    {"id": "aged", "label": "Aged", "age_months": 24.0, "note": "~2 years, sarcopenia & kyphosis"},
)

SCOPE_CAVEAT = (
    "Parametric allometric template grounded in C57BL/6J reference growth curves "
    "(JAX Stock #000664 / Mouse Phenome Database) and published MGI single-locus "
    "effect sizes, with an explicit irreducible environmental variance floor. "
    "Not a first-principles DNA-to-3D developmental morphogenesis simulation."
)


@dataclass(frozen=True)
class LocusSpec:
    """Published single-locus morphological/pigmentation effect specification."""

    symbol: str
    name: str
    alleles: tuple[str, ...]
    default_allele: str
    phenotype_summary: str
    citation: str
    category: str
    notes: str = ""


MOUSE_LOCI: dict[str, LocusSpec] = {
    "Ghr": LocusSpec(
        symbol="Ghr",
        name="Growth hormone receptor",
        alleles=("wt", "het", "hom_lof"),
        default_allele="wt",
        phenotype_summary="Ghr-/- (Laron dwarf): ~48% reduced adult body mass, ~25% shorter body length",
        citation="Zhou et al. (1997) PNAS 94:13215 (Ghr^tm1Kop); JAX/MGI",
        category="size",
    ),
    "Mstn": LocusSpec(
        symbol="Mstn",
        name="Myostatin (Gdf8)",
        alleles=("wt", "het", "hom_lof"),
        default_allele="wt",
        phenotype_summary="Mstn-/- ('mighty mouse'): ~30% higher lean/body mass, muscular trunk & limbs",
        citation="McPherron et al. (1997) Nature 387:83 (Mstn^tm1Sjl); JAX/MGI",
        category="muscle",
    ),
    "Lep": LocusSpec(
        symbol="Lep",
        name="Leptin (obese)",
        alleles=("wt", "het", "hom_lof"),
        default_allele="wt",
        phenotype_summary="Lep^ob/ob: severe hyperphagic obesity (~2.0x adult mass, marked trunk girth expansion)",
        citation="Ingalls et al. (1950) J Hered; Zhang et al. (1994) Nature 372:425 (Lep^ob)",
        category="adiposity",
    ),
    "Tyr": LocusSpec(
        symbol="Tyr",
        name="Tyrosinase (albino)",
        alleles=("wt", "het", "hom_lof"),
        default_allele="wt",
        phenotype_summary="Tyr^c/c (albino): complete melanin loss -> white coat & pink/red eyes (epistatic)",
        citation="Classic mouse albino locus (Tyr^c); JAX/MGI",
        category="pigmentation",
    ),
    "Mc1r": LocusSpec(
        symbol="Mc1r",
        name="Melanocortin 1 receptor (extension)",
        alleles=("wt", "het", "hom_lof"),
        default_allele="wt",
        phenotype_summary="Mc1r^e/e (recessive yellow): pheomelanin yellow/tan coat (masked by Tyr c/c)",
        citation="Robbins et al. (1993) Cell 72:827 (Mc1r^e); JAX/MGI",
        category="pigmentation",
    ),
    "Asip": LocusSpec(
        symbol="Asip",
        name="Agouti signaling protein (A locus)",
        alleles=("wt", "het", "gof"),
        default_allele="wt",
        phenotype_summary="C57BL/6J reference is non-agouti black (a/a, 'wt'); A/a ('het') or A/A ('gof') -> agouti brown",
        citation="Bultman et al. (1992) Cell 71:1195 (Asip); JAX/MGI",
        category="pigmentation",
    ),
    "Fgf5": LocusSpec(
        symbol="Fgf5",
        name="Fibroblast growth factor 5 (angora)",
        alleles=("wt", "het", "hom_lof"),
        default_allele="wt",
        phenotype_summary="Fgf5^go/go (angora): ~50% longer pelage/fur due to prolonged anagen phase",
        citation="Hebert et al. (1994) Cell 78:1017 (Fgf5^go); JAX/MGI",
        category="coat",
    ),
    "T": LocusSpec(
        symbol="T",
        name="Brachyury (T-box transcription factor T)",
        alleles=("wt", "het"),
        default_allele="wt",
        phenotype_summary="T/+ (Brachyury): ~50% shortened tail (T/T homozygote is embryonic lethal)",
        citation="Dobrovolskaia-Zavadskaia (1927); Herrmann et al. (1990) Nature 343:617",
        category="skeleton",
        notes="Homozygous T/T is embryonic lethal at ~E10.5; only wt and het (T/+) are viable postnatal states.",
    ),
}

_LOCUS_ALIASES: dict[str, str] = {
    "ghr": "Ghr",
    "growth hormone receptor": "Ghr",
    "mstn": "Mstn",
    "gdf8": "Mstn",
    "myostatin": "Mstn",
    "lep": "Lep",
    "ob": "Lep",
    "leptin": "Lep",
    "tyr": "Tyr",
    "tyrosinase": "Tyr",
    "albino": "Tyr",
    "mc1r": "Mc1r",
    "melanocortin 1 receptor": "Mc1r",
    "asip": "Asip",
    "agouti": "Asip",
    "nonagouti": "Asip",
    "fgf5": "Fgf5",
    "angora": "Fgf5",
    "t": "T",
    "tbxt": "T",
    "brachyury": "T",
}

# ---------------------------------------------------------------------------
# Frozen, pickle-free data containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MeasurementStats:
    """Summary statistics from the Monte Carlo morphology ensemble."""

    mean: float
    std: float
    p05: float
    p95: float
    units: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean": round(self.mean, 4),
            "std": round(self.std, 4),
            "p05": round(self.p05, 4),
            "p95": round(self.p95, 4),
            "units": self.units,
        }


@dataclass(frozen=True)
class BodySegment:
    """One 3D anatomical ellipsoid/capsule primitive in mouse body coordinates (mm).

    Coordinate convention (right-handed, mm):
        +X: anterior (towards snout), 0 at rump/pelvis base
        +Y: dorsal (upward, 0 at ground plane)
        +Z: right lateral (+Z right, -Z left)
    """

    name: str
    kind: str
    center: tuple[float, float, float]
    radii: tuple[float, float, float]
    rotation: tuple[float, float, float]
    color_rgb: tuple[int, int, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "center": [round(v, 3) for v in self.center],
            "radii": [round(v, 3) for v in self.radii],
            "rotation": [round(v, 4) for v in self.rotation],
            "color_rgb": list(self.color_rgb),
        }


@dataclass(frozen=True)
class MouseMorphologyGeometry:
    """Parametric 3D anatomical geometry of a mouse (mean or +/- 1sigma envelope)."""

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
    tail_base_radius_mm: float
    tail_tip_radius_mm: float
    forelimb_length_mm: float
    hindlimb_length_mm: float
    limb_radius_mm: float
    kyphosis_index: float
    fur_length_mm: float
    coat_rgb: tuple[int, int, int]
    belly_rgb: tuple[int, int, int]
    eye_rgb: tuple[int, int, int]
    ear_rgb: tuple[int, int, int]
    tail_rgb: tuple[int, int, int]
    spine_points: tuple[tuple[float, float, float], ...]
    tail_points: tuple[tuple[float, float, float], ...]
    segments: tuple[BodySegment, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "body_mass_g": round(self.body_mass_g, 3),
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
            "tail_base_radius_mm": round(self.tail_base_radius_mm, 2),
            "tail_tip_radius_mm": round(self.tail_tip_radius_mm, 2),
            "forelimb_length_mm": round(self.forelimb_length_mm, 2),
            "hindlimb_length_mm": round(self.hindlimb_length_mm, 2),
            "limb_radius_mm": round(self.limb_radius_mm, 2),
            "kyphosis_index": round(self.kyphosis_index, 4),
            "fur_length_mm": round(self.fur_length_mm, 2),
            "coat_rgb": list(self.coat_rgb),
            "belly_rgb": list(self.belly_rgb),
            "eye_rgb": list(self.eye_rgb),
            "ear_rgb": list(self.ear_rgb),
            "tail_rgb": list(self.tail_rgb),
            "spine_points": [[round(c, 3) for c in pt] for pt in self.spine_points],
            "tail_points": [[round(c, 3) for c in pt] for pt in self.tail_points],
            "segments": [s.to_dict() for s in self.segments],
        }


@dataclass(frozen=True)
class GrowthCurvePoint:
    """One age point along the organism growth & aging trajectory."""

    age_months: float
    mass_mean_g: float
    mass_std_g: float
    mass_p05_g: float
    mass_p95_g: float
    body_length_mean_mm: float
    body_length_std_mm: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "age_months": round(self.age_months, 2),
            "mass_mean_g": round(self.mass_mean_g, 3),
            "mass_std_g": round(self.mass_std_g, 3),
            "mass_p05_g": round(self.mass_p05_g, 3),
            "mass_p95_g": round(self.mass_p95_g, 3),
            "body_length_mean_mm": round(self.body_length_mean_mm, 2),
            "body_length_std_mm": round(self.body_length_std_mm, 2),
        }


@dataclass(frozen=True)
class OrganismData:
    """Complete output of the parametric Mus musculus (C57BL/6J) organism model."""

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
    tail_length_mm: MeasurementStats
    trunk_girth_mm: MeasurementStats
    adiposity_fraction: MeasurementStats
    lean_mass_g: MeasurementStats
    kyphosis_index: MeasurementStats
    fur_length_mm: MeasurementStats
    coat_phenotype: str
    geometry_mean: MouseMorphologyGeometry
    geometry_minus_1sigma: MouseMorphologyGeometry
    geometry_plus_1sigma: MouseMorphologyGeometry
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


def life_stage_for_age(age_months: float) -> str:
    if age_months < 2.0:
        return "juvenile"
    if age_months < 6.0:
        return "young_adult"
    if age_months < 10.0:
        return "mature_adult"
    if age_months < 18.0:
        return "middle_aged"
    return "aged"


def normalize_genotype(genotype: Mapping[str, str] | None = None) -> dict[str, str]:
    """Validate and fill defaults for all 8 mouse trait loci."""
    out = {sym: spec.default_allele for sym, spec in MOUSE_LOCI.items()}
    if not genotype:
        return out
    for raw_k, raw_v in genotype.items():
        key = _LOCUS_ALIASES.get(str(raw_k).strip().lower())
        if key is None:
            raise ValueError(
                f"Unknown mouse locus {raw_k!r}; supported loci: {', '.join(MOUSE_LOCI)}"
            )
        spec = MOUSE_LOCI[key]
        val = str(raw_v).strip().lower()
        if key == "Asip" and val in ("a/a", "non-agouti", "black"):
            val = "wt"
        elif key == "Asip" and val in ("a/a+", "a+/a", "agouti_het"):
            val = "het"
        elif key == "Asip" and val in ("a+/a+", "agouti", "hom_gof"):
            val = "gof"
        elif val in ("ko", "lof", "-/-", "null", "c/c", "e/e", "ob/ob", "go/go"):
            val = "hom_lof"
        elif val in ("+/-", "t/+", "heterozygous"):
            val = "het"
        elif val in ("+/+", "wildtype", "wild_type"):
            val = "wt"
        if val not in spec.alleles:
            raise ValueError(
                f"Invalid allele {raw_v!r} for locus {key}; allowed: {spec.alleles}"
            )
        out[key] = val
    return out


def extract_mouse_loci_from_genome(
    genome: MultiGenomeData | GenomeData | None,
) -> tuple[dict[str, str], tuple[tuple[str, str, str], ...]]:
    """Inspect a MultiGenomeData or GenomeData for mouse locus annotations/edits.

    Recognizes annotations whose name, id, or gene/locus_tag qualifier matches
    one of the 8 modeled mouse loci (Ghr, Mstn, Lep, Tyr, Mc1r, Asip, Fgf5, T).
    Infers allelic state from explicit allele qualifiers, disruption/knockout
    notes, or premature stop / frameshift in a CDS annotation.
    """
    if genome is None:
        return {}, ()
    mg = as_multi_genome(genome)
    inferred: dict[str, str] = {}
    provenance: list[tuple[str, str, str]] = []

    ko_symbols: set[str] = set()
    for contig in mg.contigs:
        for edit in contig.edit_history:
            if "knockout" in edit.operation.lower() or "delete" in edit.operation.lower():
                tokens = re.findall(r"[A-Za-z0-9_]+", edit.detail)
                for tok in tokens:
                    sym = _LOCUS_ALIASES.get(tok.lower())
                    if sym:
                        ko_symbols.add(sym)

    for contig in mg.contigs:
        for ann in contig.annotations:
            qdict = {k.lower(): (" ".join(v) if isinstance(v, (tuple, list)) else str(v)) for k, v in ann.qualifiers}
            candidates = [
                ann.name,
                ann.id,
                qdict.get("gene", ""),
                qdict.get("locus_tag", ""),
                qdict.get("product", ""),
            ]
            matched_sym: str | None = None
            for cand in candidates:
                c = cand.strip().lower()
                if not c:
                    continue
                if c in _LOCUS_ALIASES:
                    matched_sym = _LOCUS_ALIASES[c]
                    break
                head = re.split(r"[^a-z0-9]+", c)[0]
                if head in _LOCUS_ALIASES and head != "t":
                    matched_sym = _LOCUS_ALIASES[head]
                    break
            if matched_sym is None:
                continue

            spec = MOUSE_LOCI[matched_sym]
            raw_allele = qdict.get("allele", "").strip().lower()
            note_blob = " ".join(
                [ann.name, qdict.get("note", ""), qdict.get("phenotype", ""), raw_allele]
            ).lower()

            allele: str | None = None
            reason = f"contig:{contig.name}/{ann.name}"

            if raw_allele:
                try:
                    allele = normalize_genotype({matched_sym: raw_allele})[matched_sym]
                    reason += f" (allele={raw_allele})"
                except ValueError:
                    allele = None

            if allele is None:
                if matched_sym == "Asip":
                    if any(w in note_blob for w in ("agouti", "gof", "a/a+", "a+/a+")):
                        allele = "het" if "het" in note_blob else "gof"
                        reason += " (agouti annotation)"
                    else:
                        allele = "wt"
                elif matched_sym == "T":
                    if any(
                        w in note_blob
                        for w in ("brachyury", "het", "t/+", "knockout", "ko", "lof", "disrupt", "frameshift", "null", "del")
                    ):
                        allele = "het"
                        reason += " (T/+ disruption)"
                    else:
                        allele = "wt"
                else:
                    if any(
                        w in note_blob
                        for w in ("hom_lof", "knockout", "_ko", " ko", "null", "lof", "frameshift", "disrupt", "ob/ob", "c/c", "e/e", "go/go", "albino", "dwarf")
                    ):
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
                    allele = "het" if matched_sym == "T" else ("hom_lof" if "hom_lof" in spec.alleles else "wt")
                    reason += f" (CDS frameshift len={cds_len})"

            if allele in spec.alleles:
                inferred[matched_sym] = allele
                provenance.append((matched_sym, allele, reason))

    for sym in sorted(ko_symbols):
        if sym not in inferred:
            spec = MOUSE_LOCI[sym]
            al = "het" if sym == "T" else ("hom_lof" if "hom_lof" in spec.alleles else "wt")
            inferred[sym] = al
            provenance.append((sym, al, f"genome edit history knockout ({sym})"))

    return inferred, tuple(provenance)


# ---------------------------------------------------------------------------
# Baseline C57BL/6J allometric growth & aging curves
# ---------------------------------------------------------------------------


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, x))))


def _baseline_c57bl6j(age_months: float, sex: str) -> dict[str, float]:
    """Mean C57BL/6J reference morphology at age_months on standard chow.

    Grounded in JAX Stock #000664 / Mouse Phenome Database growth curves:
    - Male mass: ~7.5 g (0.5 mo) -> ~16 g (1 mo) -> ~27.5 g (3 mo) ->
      ~35.5 g (12 mo) -> ~32.5 g (24 mo)
    - Female mass: ~7.2 g (0.5 mo) -> ~14 g (1 mo) -> ~21.5 g (3 mo) ->
      ~28.5 g (12 mo) -> ~27.0 g (24 mo)
    """
    t = float(age_months)
    if sex == "male":
        m_asymptote = 36.2
        b_gomp = 1.95
        k_gomp = 0.68
        sen_drop = 0.14
        len_max = 101.5
        tail_max = 86.5
        adip_peak = 0.22
    else:
        m_asymptote = 29.2
        b_gomp = 1.85
        k_gomp = 0.62
        sen_drop = 0.10
        len_max = 96.5
        tail_max = 83.0
        adip_peak = 0.24

    growth = m_asymptote * math.exp(-b_gomp * math.exp(-k_gomp * t))
    senescence = 1.0 - sen_drop * _sigmoid((t - 21.0) / 3.5)
    mass_g = max(3.5, growth * senescence)

    body_len_mm = len_max * (1.0 - 0.56 * math.exp(-0.95 * t))
    kyphosis = 0.038 + 0.025 * _sigmoid((t - 10.5) / 2.8) + 0.165 * _sigmoid((t - 21.0) / 3.2)
    body_len_mm *= 1.0 - 0.10 * max(0.0, kyphosis - 0.05)

    tail_len_mm = tail_max * (1.0 - 0.50 * math.exp(-1.15 * t))

    adiposity = 0.09 + (adip_peak - 0.09) * (1.0 - math.exp(-0.22 * t))
    adiposity *= 1.0 - 0.18 * _sigmoid((t - 22.0) / 3.5)

    env_cv = 0.095 + 0.045 * _sigmoid((t - 18.0) / 4.0)

    return {
        "mass_g": mass_g,
        "body_length_mm": body_len_mm,
        "tail_length_mm": tail_len_mm,
        "adiposity": max(0.05, min(0.65, adiposity)),
        "kyphosis": kyphosis,
        "env_cv": env_cv,
    }


def _coat_and_eye_colors(genotype: Mapping[str, str]) -> tuple[
    tuple[int, int, int],
    tuple[int, int, int],
    tuple[int, int, int],
    tuple[int, int, int],
    tuple[int, int, int],
    str,
]:
    """Resolve classic mouse coat-color epistasis: Tyr > Mc1r > Asip."""
    if genotype["Tyr"] == "hom_lof":
        return (
            (242, 239, 233),
            (248, 246, 242),
            (214, 74, 86),
            (238, 186, 188),
            (236, 192, 194),
            "Albino white coat, pink eyes (Tyr c/c; epistatic)",
        )
    if genotype["Mc1r"] == "hom_lof":
        return (
            (210, 162, 84),
            (232, 198, 134),
            (26, 22, 20),
            (204, 158, 146),
            (196, 154, 132),
            "Recessive yellow / pheomelanin tan coat (Mc1r e/e)",
        )
    if genotype["Asip"] in ("het", "gof"):
        label = "Agouti brown (Asip A/A)" if genotype["Asip"] == "gof" else "Agouti brown (Asip A/a)"
        return (
            (126, 102, 76),
            (168, 150, 126),
            (24, 20, 18),
            (166, 132, 126),
            (148, 120, 110),
            label,
        )
    return (
        (46, 44, 48),
        (68, 66, 72),
        (16, 14, 16),
        (118, 96, 100),
        (112, 92, 96),
        "Non-agouti black (C57BL/6J reference, a/a)",
    )


def _postweaning_ramp(age_months: float) -> float:
    """Smooth ramp from 0 at birth/early weaning to 1 in adulthood for diet/obesity loci."""
    return _sigmoid((age_months - 1.3) / 0.6)


# ---------------------------------------------------------------------------
# Parametric 3D mouse geometry builder
# ---------------------------------------------------------------------------


def build_mouse_geometry(
    *,
    label: str,
    body_mass_g: float,
    body_length_mm: float,
    tail_length_mm: float,
    adiposity: float,
    muscle_factor: float,
    kyphosis_index: float,
    fur_length_mm: float,
    coat_rgb: tuple[int, int, int],
    belly_rgb: tuple[int, int, int],
    eye_rgb: tuple[int, int, int],
    ear_rgb: tuple[int, int, int],
    tail_rgb: tuple[int, int, int],
) -> MouseMorphologyGeometry:
    """Construct a consistent, anatomically proportioned 3D parametric mouse (mm).

    Coordinate frame:
        +X = anterior (pelvis at x ~ 0, snout at x ~ body_length_mm)
        +Y = dorsal (ground plane at y = 0)
        +Z = right lateral (bilaterally symmetric around z = 0)
    """
    L = max(35.0, float(body_length_mm))
    head_len = L * 0.275
    torso_len = L * 0.725
    snout_len = head_len * 0.44

    vol_mm3 = max(2500.0, (body_mass_g / 1.03) * 1000.0)
    torso_vol = vol_mm3 * 0.76
    r_eq = math.sqrt(max(25.0, torso_vol / ((4.0 / 3.0) * math.pi * (torso_len * 0.5))))
    width_bias = 1.0 + 0.32 * max(0.0, adiposity - 0.18) + 0.08 * (muscle_factor - 1.0)
    torso_rz = r_eq * width_bias
    torso_ry = r_eq / math.sqrt(max(0.75, width_bias)) * (1.0 + 0.06 * (muscle_factor - 1.0))

    head_r = min(torso_ry * 0.68, L * 0.095) * (1.0 + 0.04 * (muscle_factor - 1.0))
    ear_len = L * 0.145
    ear_w = ear_len * 0.72

    forelimb_len = L * 0.21
    hindlimb_len = L * 0.26
    limb_r = max(2.2, L * 0.036 * math.sqrt(max(0.6, muscle_factor)) * (1.0 + 0.15 * max(0.0, adiposity - 0.2)))

    belly_clearance = max(3.5, forelimb_len * 0.36 - 2.5 * max(0.0, adiposity - 0.25))
    spine_base_y = belly_clearance + torso_ry

    n_spine = 11
    spine_pts: list[tuple[float, float, float]] = []
    for i in range(n_spine):
        u = i / (n_spine - 1)
        x = u * L
        arch = kyphosis_index * torso_len * math.sin(math.pi * min(1.0, u / 0.78))
        head_dip = -torso_ry * 0.22 * max(0.0, (u - 0.72) / 0.28) * (1.0 + 1.5 * kyphosis_index)
        y = spine_base_y + arch + head_dip
        spine_pts.append((x, y, 0.0))

    tail_len = max(8.0, float(tail_length_mm))
    tail_base_r = max(1.4, L * 0.025)
    tail_tip_r = max(0.55, tail_base_r * 0.32)
    n_tail = 10
    tail_pts: list[tuple[float, float, float]] = []
    rump_y = spine_pts[0][1] - torso_ry * 0.15
    for i in range(n_tail):
        u = i / (n_tail - 1)
        tx = -u * tail_len * 0.94
        ty = max(tail_tip_r + 0.5, rump_y * (1.0 - 0.72 * (u ** 0.85)))
        tz = math.sin(u * math.pi * 1.15) * (tail_len * 0.08)
        tail_pts.append((tx, ty, tz))

    def _spine_at(u: float) -> tuple[float, float]:
        idx_f = max(0.0, min(1.0, u)) * (n_spine - 1)
        i0 = int(math.floor(idx_f))
        i1 = min(n_spine - 1, i0 + 1)
        frac = idx_f - i0
        x = spine_pts[i0][0] * (1 - frac) + spine_pts[i1][0] * frac
        y = spine_pts[i0][1] * (1 - frac) + spine_pts[i1][1] * frac
        return x, y

    px, py = _spine_at(0.18)
    ax, ay = _spine_at(0.42)
    tx_, ty_ = _spine_at(0.62)
    hx, hy = _spine_at(0.82)
    sx, sy = _spine_at(0.94)
    nx, ny = _spine_at(0.995)

    head_pitch = math.atan2(sy - hy, max(1e-3, sx - hx))

    segments: list[BodySegment] = [
        BodySegment(
            name="pelvis",
            kind="ellipsoid",
            center=(px, py - torso_ry * 0.05, 0.0),
            radii=(torso_len * 0.30, torso_ry * 0.94, torso_rz * 0.96),
            rotation=(0.0, 0.0, 0.12 + kyphosis_index * 0.6),
            color_rgb=coat_rgb,
        ),
        BodySegment(
            name="abdomen",
            kind="ellipsoid",
            center=(ax, ay - torso_ry * 0.08, 0.0),
            radii=(torso_len * 0.36, torso_ry * 1.04, torso_rz * 1.05),
            rotation=(0.0, 0.0, 0.0),
            color_rgb=coat_rgb,
        ),
        BodySegment(
            name="belly",
            kind="ellipsoid",
            center=(ax + torso_len * 0.02, ay - torso_ry * 0.38, 0.0),
            radii=(torso_len * 0.31, torso_ry * 0.68, torso_rz * 0.88),
            rotation=(0.0, 0.0, 0.0),
            color_rgb=belly_rgb,
        ),
        BodySegment(
            name="thorax",
            kind="ellipsoid",
            center=(tx_, ty_ - torso_ry * 0.05, 0.0),
            radii=(torso_len * 0.27, torso_ry * 0.84, torso_rz * 0.82),
            rotation=(0.0, 0.0, -0.15 - kyphosis_index * 0.8),
            color_rgb=coat_rgb,
        ),
        BodySegment(
            name="head",
            kind="ellipsoid",
            center=(hx, hy, 0.0),
            radii=(head_len * 0.48, head_r * 0.94, head_r * 0.92),
            rotation=(0.0, 0.0, head_pitch),
            color_rgb=coat_rgb,
        ),
        BodySegment(
            name="snout",
            kind="ellipsoid",
            center=(sx, sy - head_r * 0.14, 0.0),
            radii=(snout_len * 0.62, head_r * 0.56, head_r * 0.54),
            rotation=(0.0, 0.0, head_pitch - 0.12),
            color_rgb=coat_rgb,
        ),
        BodySegment(
            name="nose",
            kind="sphere",
            center=(nx, ny - head_r * 0.20, 0.0),
            radii=(head_r * 0.22, head_r * 0.20, head_r * 0.22),
            rotation=(0.0, 0.0, 0.0),
            color_rgb=ear_rgb,
        ),
    ]

    for side_name, sgn in (("right", 1.0), ("left", -1.0)):
        segments.append(
            BodySegment(
                name=f"ear_{side_name}",
                kind="ellipsoid",
                center=(hx - head_len * 0.18, hy + head_r * 0.88, sgn * head_r * 0.72),
                radii=(ear_len * 0.22, ear_len * 0.56, ear_w * 0.46),
                rotation=(sgn * 0.35, sgn * 0.28, -0.32),
                color_rgb=ear_rgb,
            )
        )
        segments.append(
            BodySegment(
                name=f"eye_{side_name}",
                kind="sphere",
                center=(hx + head_len * 0.18, hy + head_r * 0.20, sgn * head_r * 0.70),
                radii=(head_r * 0.22, head_r * 0.22, head_r * 0.22),
                rotation=(0.0, 0.0, 0.0),
                color_rgb=eye_rgb,
            )
        )
        segments.append(
            BodySegment(
                name=f"forelimb_{side_name}",
                kind="ellipsoid",
                center=(tx_ + torso_len * 0.06, max(limb_r * 1.4, (ty_ - torso_ry * 0.55) * 0.55), sgn * torso_rz * 0.62),
                radii=(limb_r * 1.15, forelimb_len * 0.42, limb_r * 0.95),
                rotation=(0.0, 0.0, -0.18),
                color_rgb=coat_rgb,
            )
        )
        segments.append(
            BodySegment(
                name=f"forepaw_{side_name}",
                kind="ellipsoid",
                center=(tx_ + torso_len * 0.11, limb_r * 0.55, sgn * torso_rz * 0.64),
                radii=(limb_r * 1.45, limb_r * 0.55, limb_r * 0.85),
                rotation=(0.0, 0.0, 0.0),
                color_rgb=ear_rgb,
            )
        )
        segments.append(
            BodySegment(
                name=f"hindlimb_{side_name}",
                kind="ellipsoid",
                center=(px - torso_len * 0.04, max(limb_r * 1.6, (py - torso_ry * 0.45) * 0.58), sgn * torso_rz * 0.74),
                radii=(limb_r * 1.55, hindlimb_len * 0.44, limb_r * 1.15),
                rotation=(0.0, 0.0, 0.24),
                color_rgb=coat_rgb,
            )
        )
        segments.append(
            BodySegment(
                name=f"hindpaw_{side_name}",
                kind="ellipsoid",
                center=(px + torso_len * 0.04, limb_r * 0.60, sgn * torso_rz * 0.78),
                radii=(limb_r * 1.95, limb_r * 0.58, limb_r * 0.92),
                rotation=(0.0, 0.0, 0.0),
                color_rgb=ear_rgb,
            )
        )

    for i in range(n_tail - 1):
        p0 = tail_pts[i]
        p1 = tail_pts[i + 1]
        u_mid = (i + 0.5) / (n_tail - 1)
        r_seg = tail_base_r * (1.0 - u_mid) + tail_tip_r * u_mid
        mid = ((p0[0] + p1[0]) * 0.5, (p0[1] + p1[1]) * 0.5, (p0[2] + p1[2]) * 0.5)
        seg_len = math.dist(p0, p1)
        segments.append(
            BodySegment(
                name=f"tail_{i}",
                kind="capsule",
                center=mid,
                radii=(max(r_seg, seg_len * 0.58), r_seg, r_seg),
                rotation=(0.0, math.atan2(p1[2] - p0[2], p0[0] - p1[0]), math.atan2(p0[1] - p1[1], max(1e-3, p0[0] - p1[0]))),
                color_rgb=tail_rgb,
            )
        )

    return MouseMorphologyGeometry(
        label=label,
        body_mass_g=float(body_mass_g),
        body_length_mm=float(L),
        torso_length_mm=float(torso_len),
        torso_radius_y_mm=float(torso_ry),
        torso_radius_z_mm=float(torso_rz),
        head_length_mm=float(head_len),
        head_radius_mm=float(head_r),
        snout_length_mm=float(snout_len),
        ear_length_mm=float(ear_len),
        ear_width_mm=float(ear_w),
        tail_length_mm=float(tail_len),
        tail_base_radius_mm=float(tail_base_r),
        tail_tip_radius_mm=float(tail_tip_r),
        forelimb_length_mm=float(forelimb_len),
        hindlimb_length_mm=float(hindlimb_len),
        limb_radius_mm=float(limb_r),
        kyphosis_index=float(kyphosis_index),
        fur_length_mm=float(fur_length_mm),
        coat_rgb=coat_rgb,
        belly_rgb=belly_rgb,
        eye_rgb=eye_rgb,
        ear_rgb=ear_rgb,
        tail_rgb=tail_rgb,
        spine_points=tuple(spine_pts),
        tail_points=tuple(tail_pts),
        segments=tuple(segments),
    )


# ---------------------------------------------------------------------------
# Monte Carlo ensemble simulation
# ---------------------------------------------------------------------------


def _summarize_samples(samples: np.ndarray, units: str) -> MeasurementStats:
    return MeasurementStats(
        mean=float(np.mean(samples)),
        std=float(np.std(samples, ddof=1)) if len(samples) > 1 else 0.0,
        p05=float(np.percentile(samples, 5)),
        p95=float(np.percentile(samples, 95)),
        units=units,
    )


def _simulate_at_age(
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
    """Run seeded Monte Carlo morphology ensemble at a single age."""
    base = _baseline_c57bl6j(age_months, sex)
    env_cfg = ENVIRONMENTS[environment]
    ramp = _postweaning_ramp(age_months)

    env_cv = base["env_cv"] * env_cfg["cv_mult"]
    z_env_size = rng.normal(0.0, 1.0, size=n_samples)
    z_env_len = 0.65 * z_env_size + math.sqrt(1.0 - 0.65**2) * rng.normal(0.0, 1.0, size=n_samples)
    z_env_tail = 0.45 * z_env_len + math.sqrt(1.0 - 0.45**2) * rng.normal(0.0, 1.0, size=n_samples)

    env_mass_mult = np.clip(1.0 + env_cv * z_env_size, 0.55, 1.65)
    env_len_mult = np.clip(1.0 + (env_cv * 0.36) * z_env_len, 0.80, 1.25)
    env_tail_mult = np.clip(1.0 + (env_cv * 0.48) * z_env_tail, 0.75, 1.30)

    env_diet_draw = rng.normal(env_cfg["mass_adult_mult"], env_cfg["mass_adult_se"], size=n_samples)
    diet_mass_mult = np.clip(1.0 + ramp * (env_diet_draw - 1.0), 0.50, 1.90)

    gen_mass_mult = np.ones(n_samples)
    gen_len_mult = np.ones(n_samples)
    gen_tail_mult = np.ones(n_samples)
    muscle_mult = np.ones(n_samples)
    adiposity_delta = np.full(n_samples, ramp * env_cfg["adiposity_delta"])
    fur_mult = np.ones(n_samples)
    gen_var_contrib = 0.0

    if genotype["Ghr"] == "hom_lof":
        m_eff = np.clip(rng.normal(0.52, 0.05, size=n_samples), 0.36, 0.70)
        l_eff = np.clip(rng.normal(0.75, 0.03, size=n_samples), 0.64, 0.86)
        t_eff = np.clip(rng.normal(0.82, 0.04, size=n_samples), 0.68, 0.94)
        gen_mass_mult *= 1.0 + ramp * (m_eff - 1.0)
        gen_len_mult *= 1.0 + ramp * (l_eff - 1.0)
        gen_tail_mult *= 1.0 + ramp * (t_eff - 1.0)
        gen_var_contrib += (0.05 / 0.52) ** 2
    elif genotype["Ghr"] == "het":
        m_eff = np.clip(rng.normal(0.95, 0.025, size=n_samples), 0.86, 1.04)
        gen_mass_mult *= 1.0 + ramp * (m_eff - 1.0)
        gen_var_contrib += (0.025 / 0.95) ** 2

    if genotype["Mstn"] == "hom_lof":
        m_eff = np.clip(rng.normal(1.31, 0.07, size=n_samples), 1.12, 1.55)
        gen_mass_mult *= 1.0 + ramp * (m_eff - 1.0)
        muscle_mult *= 1.0 + ramp * (m_eff - 1.0)
        adiposity_delta -= ramp * 0.05
        gen_var_contrib += (0.07 / 1.31) ** 2
    elif genotype["Mstn"] == "het":
        m_eff = np.clip(rng.normal(1.10, 0.035, size=n_samples), 1.00, 1.22)
        gen_mass_mult *= 1.0 + ramp * (m_eff - 1.0)
        muscle_mult *= 1.0 + ramp * (m_eff - 1.0)
        gen_var_contrib += (0.035 / 1.10) ** 2

    if genotype["Lep"] == "hom_lof":
        m_eff = np.clip(rng.normal(2.05, 0.18, size=n_samples), 1.55, 2.65)
        l_eff = np.clip(rng.normal(0.93, 0.025, size=n_samples), 0.85, 1.01)
        gen_mass_mult *= 1.0 + ramp * (m_eff - 1.0)
        gen_len_mult *= 1.0 + ramp * (l_eff - 1.0)
        adiposity_delta += ramp * 0.30
        gen_var_contrib += (0.18 / 2.05) ** 2
    elif genotype["Lep"] == "het":
        m_eff = np.clip(rng.normal(1.06, 0.03, size=n_samples), 0.96, 1.16)
        gen_mass_mult *= 1.0 + ramp * (m_eff - 1.0)
        adiposity_delta += ramp * 0.03
        gen_var_contrib += (0.03 / 1.06) ** 2

    if genotype["T"] == "het":
        t_eff = np.clip(rng.normal(0.48, 0.09, size=n_samples), 0.22, 0.74)
        gen_tail_mult *= t_eff
        gen_var_contrib += (0.09 / 0.48) ** 2

    if genotype["Fgf5"] == "hom_lof":
        fur_mult *= np.clip(rng.normal(1.50, 0.08, size=n_samples), 1.28, 1.75)
        gen_var_contrib += (0.08 / 1.50) ** 2
    elif genotype["Fgf5"] == "het":
        fur_mult *= np.clip(rng.normal(1.04, 0.02, size=n_samples), 0.98, 1.10)

    cell_mult = np.ones(n_samples)
    if upstream_cell_factor is not None:
        c_draw = rng.normal(upstream_cell_factor, max(0.0, upstream_cell_std), size=n_samples)
        cell_mult = np.clip(1.0 + 0.30 * (c_draw - 1.0), 0.75, 1.25)

    mass_samples = np.clip(
        base["mass_g"] * env_mass_mult * diet_mass_mult * gen_mass_mult * cell_mult,
        2.5,
        120.0,
    )
    len_samples = np.clip(
        base["body_length_mm"] * env_len_mult * gen_len_mult,
        35.0,
        130.0,
    )
    tail_samples = np.clip(
        base["tail_length_mm"] * env_tail_mult * gen_tail_mult,
        8.0,
        120.0,
    )
    adip_samples = np.clip(
        base["adiposity"] + adiposity_delta + rng.normal(0.0, 0.028, size=n_samples),
        0.04,
        0.68,
    )
    lean_samples = mass_samples * (1.0 - adip_samples)
    kyph_samples = np.clip(
        base["kyphosis"] * env_cfg["kyphosis_mult"] * (1.0 + rng.normal(0.0, 0.14, size=n_samples)),
        0.01,
        0.40,
    )
    fur_samples = np.clip(
        6.5 * (0.75 + 0.25 * ramp) * fur_mult * (1.0 + rng.normal(0.0, 0.06, size=n_samples)),
        3.0,
        14.0,
    )

    torso_len = len_samples * 0.725
    vol_mm3 = (mass_samples / 1.03) * 1000.0 * 0.76
    r_eq = np.sqrt(np.maximum(25.0, vol_mm3 / ((4.0 / 3.0) * math.pi * (torso_len * 0.5))))
    girth_samples = 2.0 * math.pi * r_eq

    total_rel_var = env_cv**2 + gen_var_contrib
    gen_frac = float(gen_var_contrib / total_rel_var) if total_rel_var > 0 else 0.0

    return {
        "mass": mass_samples,
        "body_length": len_samples,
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


def compute_mouse_morphology(
    *,
    sex: str = "male",
    age_months: float = DEFAULT_AGE_MONTHS,
    environment: str = "standard_chow",
    genotype: Mapping[str, str] | None = None,
    genome: MultiGenomeData | GenomeData | None = None,
    upstream_cell_factor: float | None = None,
    upstream_cell_std: float = 0.0,
    n_samples: int = DEFAULT_MC_SAMPLES,
    seed: int = DEFAULT_SEED,
) -> OrganismData:
    """Compute parametric Mus musculus (C57BL/6J) morphology, growth curve, and 3D geometry."""
    sex_clean = str(sex).strip().lower()
    if sex_clean not in SEXES:
        raise ValueError(f"sex must be one of {SEXES}, got {sex!r}")
    age = float(age_months)
    if not (MIN_AGE_MONTHS <= age <= MAX_AGE_MONTHS):
        raise ValueError(
            f"age_months must be in [{MIN_AGE_MONTHS}, {MAX_AGE_MONTHS}], got {age_months!r}"
        )
    env_clean = str(environment).strip().lower()
    if env_clean not in ENVIRONMENTS:
        raise ValueError(
            f"environment must be one of {tuple(ENVIRONMENTS)}, got {environment!r}"
        )
    if n_samples < 10:
        raise ValueError(f"n_samples must be >= 10, got {n_samples}")

    genome_loci, genome_prov = extract_mouse_loci_from_genome(genome)
    merged: dict[str, str] = dict(genome_loci)
    if genotype:
        merged.update(genotype)
    norm_geno = normalize_genotype(merged)

    rng = np.random.default_rng(int(seed))
    ens = _simulate_at_age(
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
    tail_stats = _summarize_samples(ens["tail_length"], "mm")
    girth_stats = _summarize_samples(ens["trunk_girth"], "mm")
    adip_stats = _summarize_samples(ens["adiposity"], "fraction")
    lean_stats = _summarize_samples(ens["lean_mass"], "g")
    kyph_stats = _summarize_samples(ens["kyphosis"], "index")
    fur_stats = _summarize_samples(ens["fur_length"], "mm")

    coat_rgb, belly_rgb, eye_rgb, ear_rgb, tail_rgb, coat_desc = _coat_and_eye_colors(norm_geno)

    geom_mean = build_mouse_geometry(
        label="mean",
        body_mass_g=mass_stats.mean,
        body_length_mm=len_stats.mean,
        tail_length_mm=tail_stats.mean,
        adiposity=adip_stats.mean,
        muscle_factor=ens["muscle_factor"],
        kyphosis_index=kyph_stats.mean,
        fur_length_mm=fur_stats.mean,
        coat_rgb=coat_rgb,
        belly_rgb=belly_rgb,
        eye_rgb=eye_rgb,
        ear_rgb=ear_rgb,
        tail_rgb=tail_rgb,
    )
    geom_minus = build_mouse_geometry(
        label="minus_1sigma",
        body_mass_g=max(2.5, mass_stats.mean - mass_stats.std),
        body_length_mm=max(35.0, len_stats.mean - len_stats.std),
        tail_length_mm=max(8.0, tail_stats.mean - tail_stats.std),
        adiposity=max(0.04, adip_stats.mean - adip_stats.std),
        muscle_factor=ens["muscle_factor"],
        kyphosis_index=max(0.01, kyph_stats.mean - kyph_stats.std * 0.5),
        fur_length_mm=max(3.0, fur_stats.mean - fur_stats.std),
        coat_rgb=coat_rgb,
        belly_rgb=belly_rgb,
        eye_rgb=eye_rgb,
        ear_rgb=ear_rgb,
        tail_rgb=tail_rgb,
    )
    geom_plus = build_mouse_geometry(
        label="plus_1sigma",
        body_mass_g=mass_stats.mean + mass_stats.std,
        body_length_mm=len_stats.mean + len_stats.std,
        tail_length_mm=tail_stats.mean + tail_stats.std,
        adiposity=min(0.68, adip_stats.mean + adip_stats.std),
        muscle_factor=ens["muscle_factor"],
        kyphosis_index=min(0.40, kyph_stats.mean + kyph_stats.std * 0.5),
        fur_length_mm=fur_stats.mean + fur_stats.std,
        coat_rgb=coat_rgb,
        belly_rgb=belly_rgb,
        eye_rgb=eye_rgb,
        ear_rgb=ear_rgb,
        tail_rgb=tail_rgb,
    )

    curve_ages = (
        0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0,
        12.0, 15.0, 18.0, 21.0, 24.0, 27.0, 30.0,
    )
    curve_rng = np.random.default_rng(int(seed) + 1009)
    curve_pts: list[GrowthCurvePoint] = []
    for ca in curve_ages:
        ce = _simulate_at_age(
            age_months=ca,
            sex=sex_clean,
            environment=env_clean,
            genotype=norm_geno,
            rng=curve_rng,
            n_samples=min(120, int(n_samples)),
            upstream_cell_factor=upstream_cell_factor,
            upstream_cell_std=upstream_cell_std,
        )
        ms = _summarize_samples(ce["mass"], "g")
        ls = _summarize_samples(ce["body_length"], "mm")
        curve_pts.append(
            GrowthCurvePoint(
                age_months=ca,
                mass_mean_g=ms.mean,
                mass_std_g=ms.std,
                mass_p05_g=ms.p05,
                mass_p95_g=ms.p95,
                body_length_mean_mm=ls.mean,
                body_length_std_mm=ls.std,
            )
        )

    provenance_notes = [
        f"Reference strain: {SPECIES} ({STRAIN}) growth & aging curves (JAX Stock #000664 / MPD).",
        f"Environment: {ENVIRONMENTS[env_clean]['label']} ({ENVIRONMENTS[env_clean]['description']}).",
        f"Monte Carlo ensemble: N={n_samples} samples, irreducible environmental CV floor = {ens['env_cv']*100:.1f}%.",
    ]
    non_wt = [f"{k}={v}" for k, v in norm_geno.items() if v != MOUSE_LOCI[k].default_allele]
    if non_wt:
        provenance_notes.append(f"Active single-locus variants: {', '.join(non_wt)} (MGI/JAX effect sizes).")
    else:
        provenance_notes.append("Genotype: C57BL/6J wild-type reference across all 8 modeled loci.")
    if genome_prov:
        provenance_notes.append(
            f"Genome-coupled loci inferred from MultiGenomeData: {len(genome_prov)} annotation(s)."
        )
    if upstream_cell_factor is not None:
        provenance_notes.append(
            f"Coupled to upstream Cell-scale output (relative activity factor = {upstream_cell_factor:.3f})."
        )

    return OrganismData(
        species=SPECIES,
        strain=STRAIN,
        sex=sex_clean,
        age_months=age,
        life_stage=life_stage_for_age(age),
        environment=env_clean,
        genotype=tuple(sorted(norm_geno.items())),
        genome_derived_loci=genome_prov,
        body_mass_g=mass_stats,
        body_length_mm=len_stats,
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
        provenance_notes=tuple(provenance_notes),
        scope_caveat=SCOPE_CAVEAT,
    )


# ---------------------------------------------------------------------------
# UncertaintySignal builders & Feature DAG node
# ---------------------------------------------------------------------------


def build_organism_signals(data: OrganismData, source: str) -> list[UncertaintySignal]:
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
                "note": "Irreducible biological & environmental spread among inbred C57BL/6J mice",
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
            raw=data.body_mass_g.std,
            units="g (body mass std)",
            source=source,
            calibrated=False,
            details={
                "n_mc_samples": data.n_mc_samples,
                "mass_mean_g": round(data.body_mass_g.mean, 3),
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


def mouse_organism_feature(
    name: str = "scale/organism",
    *,
    sex: str = "male",
    age_months: float = DEFAULT_AGE_MONTHS,
    environment: str = "standard_chow",
    genotype: Mapping[str, str] | None = None,
    genome_feature: Feature | None = None,
    cell_feature: Feature | None = None,
    n_samples: int = DEFAULT_MC_SAMPLES,
    seed: int = DEFAULT_SEED,
) -> Feature:
    """Create a DAG Feature node computing the parametric Mus musculus organism model.

    Changing sex, age_months, environment, genotype, or upstream genome_feature /
    cell_feature automatically invalidates the cached Result.
    """
    norm_geno = normalize_genotype(genotype) if genotype else {}
    inputs: list[Feature] = []
    if genome_feature is not None:
        inputs.append(genome_feature)
    if cell_feature is not None:
        inputs.append(cell_feature)

    params: dict[str, Any] = {
        "species": SPECIES,
        "strain": STRAIN,
        "sex": str(sex).strip().lower(),
        "age_months": round(float(age_months), 4),
        "environment": str(environment).strip().lower(),
        "genotype": sorted(norm_geno.items()),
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

        data = compute_mouse_morphology(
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
        signals = build_organism_signals(data, source=name)
        mass_cv = data.body_mass_g.std / max(1e-6, data.body_mass_g.mean)
        overall_u = min(1.0, max(0.15, mass_cv / 0.35))
        return Result(
            value=data,
            uncertainty=overall_u,
            fidelity="parametric-allometric",
            meta={
                "species": SPECIES,
                "strain": STRAIN,
                "sex": data.sex,
                "age_months": data.age_months,
                "environment": data.environment,
                SIGNALS_META_KEY: signals_to_meta(signals),
            },
        )

    return Feature(name=name, kind="organism", compute=compute, inputs=inputs, params=params)


def parse_organism_context(context: str) -> dict[str, Any]:
    """Parse ScaleLevelSpec.context for the mouse organism model.

    Supports flexible key=value or comma-delimited strings, e.g.:
      - "" -> defaults (male, 12.0 mo, standard_chow, WT)
      - "female, 24mo, high_fat_diet, Lep=hom_lof, Tyr=hom_lof"
      - "sex=male; age=12; env=caloric_restriction; Ghr=hom_lof"
    """
    out: dict[str, Any] = {
        "sex": "male",
        "age_months": DEFAULT_AGE_MONTHS,
        "environment": "standard_chow",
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
            if kl == "sex" and v.lower() in SEXES:
                out["sex"] = v.lower()
            elif kl in ("age", "age_months"):
                m = re.search(r"([0-9]+(?:\.[0-9]+)?)", v)
                if m:
                    out["age_months"] = max(MIN_AGE_MONTHS, min(MAX_AGE_MONTHS, float(m.group(1))))
            elif kl in ("env", "environment", "diet") and v.lower() in ENVIRONMENTS:
                out["environment"] = v.lower()
            elif kl in _LOCUS_ALIASES:
                out["genotype"][_LOCUS_ALIASES[kl]] = v
        elif low in SEXES:
            out["sex"] = low
        elif low in ENVIRONMENTS:
            out["environment"] = low
        elif re.match(r"^[0-9]+(?:\.[0-9]+)?\s*(?:mo|months?)$", low):
            m = re.match(r"^([0-9]+(?:\.[0-9]+)?)", low)
            if m:
                out["age_months"] = max(MIN_AGE_MONTHS, min(MAX_AGE_MONTHS, float(m.group(1))))
    return out

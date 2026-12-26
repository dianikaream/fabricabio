"""Disk-backed indexed reference genome engine (.fai FASTA + SQLite GFF3/GTF).

Supports:
- Pure-Python .fai FASTA indexing and O(1) byte-offset seek() slicing (<1 ms even on 2.7 Gb
  genomes).
- Streaming GFF3 / GTF / .gff3.gz / .gtf.gz -> SQLite indexing with composite indexes.
- Hierarchical lazy tree queries:
    root -> Chromosomes (+ collapsed Unplaced Scaffolds) -> [10 Mb bins if >200 genes]
         -> Gene / Locus -> Transcripts (mRNA) -> Exons / CDS / UTRs
- Fast search by gene symbol, locus ID, organ/system tag, or genomic coordinates
  (chr4:1200000-1250000).
- Copy-on-write edit overlay (GenomePatch) applied on the fly to slices while keeping FASTAs
  read-only.
- Curated built-in SQLite reference presets for Mouse (GRCm39) and Rabbit (mOryCun1.1), clearly
  distinguishing actively simulated MODEL loci from reference-annotated REF organ/region loci.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
import sqlite3
import threading
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .genome_presets_extended import (
    CAT_CURATED_LOCI,
    CAT_FCA126_CHROMS,
    HORSE_CURATED_LOCI,
    HORSE_EQUCAB3_CHROMS,
    HUMAN_CURATED_LOCI,
    HUMAN_GRCH38_CHROMS,
)

SCHEMA_VERSION = "1.0"
BIN_THRESHOLD_GENES = 200
BIN_SIZE_BP = 10_000_000  # 10 Mb window bins

ORGAN_REGION_LABELS: dict[str, str] = {
    "brain": "Brain & CNS",
    "heart": "Heart & Cardiovascular",
    "lungs": "Lungs & Respiratory",
    "liver": "Liver & Metabolism",
    "gi_tract": "GI Tract & Cecum",
    "kidneys": "Kidneys & Renal",
    "skeleton": "Skeleton & Bone",
    "ribcage": "Ribcage & Thorax",
    "coat": "Coat & Pigmentation",
    "ears": "Ears & Pinna",
    "tail": "Tail & Caudal Axis",
    "limbs_muscle": "Limbs & Skeletal Muscle",
    "body_frame": "Body Frame & Growth",
}

VALID_ORGAN_REGIONS = tuple(ORGAN_REGION_LABELS.keys())

_REGION_ALIASES: dict[str, str] = {
    "brain": "brain",
    "cns": "brain",
    "neural": "brain",
    "heart": "heart",
    "cardiac": "heart",
    "cardiovascular": "heart",
    "lungs": "lungs",
    "lung": "lungs",
    "pulmonary": "lungs",
    "respiratory": "lungs",
    "liver": "liver",
    "hepatic": "liver",
    "gi_tract": "gi_tract",
    "gi": "gi_tract",
    "gut": "gi_tract",
    "cecum": "gi_tract",
    "intestine": "gi_tract",
    "kidneys": "kidneys",
    "kidney": "kidneys",
    "renal": "kidneys",
    "skeleton": "skeleton",
    "bone": "skeleton",
    "skull": "skeleton",
    "spine": "skeleton",
    "ribcage": "ribcage",
    "ribs": "ribcage",
    "thorax": "ribcage",
    "coat": "coat",
    "fur": "coat",
    "skin": "coat",
    "pelage": "coat",
    "ears": "ears",
    "ear": "ears",
    "pinna": "ears",
    "tail": "tail",
    "caudal": "tail",
    "limbs_muscle": "limbs_muscle",
    "limbs": "limbs_muscle",
    "limb": "limbs_muscle",
    "muscle": "limbs_muscle",
    "hindlimb": "limbs_muscle",
    "body_frame": "body_frame",
    "frame": "body_frame",
    "torso": "body_frame",
    "trunk": "body_frame",
    "body": "body_frame",
    "growth": "body_frame",
}


def normalize_organ_region(region: str) -> str:
    key = re.sub(r"[\s\-/]+", "_", str(region or "").strip().lower())
    if key in _REGION_ALIASES:
        return _REGION_ALIASES[key]
    raise ValueError(f"Unknown organ/body region {region!r}; expected one of {VALID_ORGAN_REGIONS}")


def _contig_sort_key(name: str) -> tuple[int, int, str]:
    """Natural chromosome sort: chr1..chrN, chrX, chrY, chrM/MT, then unplaced scaffolds."""
    raw = str(name or "").strip()
    low = raw.lower()
    stripped = low[3:] if low.startswith("chr") else low
    if stripped.isdigit():
        return (0, int(stripped), raw)
    if stripped == "x":
        return (1, 1, raw)
    if stripped == "y":
        return (1, 2, raw)
    if stripped in ("m", "mt", "mtdna"):
        return (1, 3, raw)
    return (2, 0, raw)


def _is_primary_chromosome(name: str) -> bool:
    s = name.strip()
    if s.lower().startswith("chr"):
        s = s[3:]
    return bool(re.match(r"^(?:[0-9]{1,2}|[A-F][0-9]|X|Y|M|MT)$", s, flags=re.IGNORECASE))


# ---------------------------------------------------------------------------
# Pure-Python .fai FASTA Indexer & Byte-Offset Slicer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FaiRecord:
    name: str
    length: int
    offset: int
    line_bases: int
    line_width: int


def parse_fai(fai_path: str | Path) -> dict[str, FaiRecord]:
    records: dict[str, FaiRecord] = {}
    with Path(fai_path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 5:
                continue
            rec = FaiRecord(
                name=parts[0],
                length=int(parts[1]),
                offset=int(parts[2]),
                line_bases=int(parts[3]),
                line_width=int(parts[4]),
            )
            records[rec.name] = rec
    return records


def index_fasta(fasta_path: str | Path, *, force: bool = False) -> dict[str, FaiRecord]:
    """Read or generate a standard .fai index in a single streaming pass (no RAM load)."""
    fp = Path(fasta_path)
    if not fp.exists():
        raise FileNotFoundError(f"FASTA file not found: {fp}")
    fai_path = Path(f"{fp}.fai")
    if not force and fai_path.exists() and fai_path.stat().st_mtime >= fp.stat().st_mtime:
        return parse_fai(fai_path)

    records: dict[str, FaiRecord] = {}
    cur_name: str | None = None
    cur_offset = 0
    cur_length = 0
    cur_line_bases = 0
    cur_line_width = 0

    def _flush() -> None:
        if cur_name is not None:
            records[cur_name] = FaiRecord(
                name=cur_name,
                length=cur_length,
                offset=cur_offset,
                line_bases=cur_line_bases or cur_length,
                line_width=cur_line_width or cur_length,
            )

    with fp.open("rb") as fh:
        while True:
            pos = fh.tell()
            raw = fh.readline()
            if not raw:
                break
            if raw.startswith(b">"):
                _flush()
                header = raw[1:].decode("utf-8", errors="replace").strip()
                cur_name = header.split()[0] if header else f"contig_{len(records) + 1}"
                cur_offset = fh.tell()
                cur_length = 0
                cur_line_bases = 0
                cur_line_width = 0
            elif cur_name is not None:
                stripped = raw.rstrip(b"\r\n")
                if not stripped:
                    continue
                if cur_length == 0:
                    cur_offset = pos
                    cur_line_bases = len(stripped)
                    cur_line_width = len(raw)
                cur_length += len(stripped)
        _flush()

    try:
        with fai_path.open("w", encoding="utf-8") as out:
            for rec in records.values():
                out.write(
                    f"{rec.name}\t{rec.length}\t{rec.offset}\t{rec.line_bases}\t{rec.line_width}\n"
                )
    except OSError:
        pass
    return records


def read_fasta_slice(
    fasta_path: str | Path,
    contig: str,
    start: int,
    end: int,
    *,
    fai: dict[str, FaiRecord] | None = None,
) -> str:
    """Slice 1-based inclusive [start, end] from a FASTA via O(1) byte-offset seek()."""
    fp = Path(fasta_path)
    idx = fai if fai is not None else index_fasta(fp)
    rec = idx.get(contig)
    if rec is None:
        # Try chr-prefix toggle fallback
        alt = contig[3:] if contig.lower().startswith("chr") else f"chr{contig}"
        rec = idx.get(alt)
    if rec is None:
        raise KeyError(f"Contig {contig!r} not found in FASTA index for {fp.name}")
    if rec.length <= 0:
        return ""

    s = max(1, int(start))
    e = min(rec.length, int(end))
    if e < s:
        return ""

    s0 = s - 1
    e0 = e - 1
    lb = max(1, rec.line_bases)
    lw = max(lb, rec.line_width)

    byte_start = rec.offset + (s0 // lb) * lw + (s0 % lb)
    byte_end = rec.offset + (e0 // lb) * lw + (e0 % lb) + 1
    n_bytes = max(0, byte_end - byte_start)

    with fp.open("rb") as fh:
        fh.seek(byte_start)
        chunk = fh.read(n_bytes)

    seq = chunk.replace(b"\r", b"").replace(b"\n", b"").decode("ascii", errors="replace").upper()
    return seq


# ---------------------------------------------------------------------------
# Copy-on-Write Edit Overlay
# ---------------------------------------------------------------------------


@dataclass
class GenomePatch:
    id: str
    contig: str
    start: int  # 1-based inclusive
    end: int  # 1-based inclusive
    ref_seq: str
    alt_seq: str
    gene_symbol: str = ""
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def apply_patches_to_slice(
    contig: str,
    start: int,
    end: int,
    sequence: str,
    patches: list[GenomePatch],
) -> tuple[str, list[dict[str, Any]]]:
    """Apply copy-on-write patches overlapping [start, end] on contig without mutating FASTA."""
    matching = [p for p in patches if p.contig == contig and p.end >= start and p.start <= end]
    if not matching:
        return sequence, []

    # Sort descending by start so length-changing indels don't shift earlier offsets
    matching.sort(key=lambda p: (p.start, p.end), reverse=True)
    seq = sequence
    applied: list[dict[str, Any]] = []
    for p in matching:
        rel_s = max(0, p.start - start)
        rel_e = min(len(seq), p.end - start + 1)
        if seq:
            seq = seq[:rel_s] + p.alt_seq.upper() + seq[rel_e:]
        applied.append(p.to_dict())
    applied.reverse()
    return seq, applied


# ---------------------------------------------------------------------------
# Curated Built-in Species Reference Presets (Mouse GRCm39 & Rabbit mOryCun1.1)
# ---------------------------------------------------------------------------

MOUSE_GRCM39_CHROMS: list[tuple[str, int]] = [
    ("chr1", 195_154_279),
    ("chr2", 181_755_017),
    ("chr3", 159_745_316),
    ("chr4", 156_860_686),
    ("chr5", 151_758_149),
    ("chr6", 149_588_044),
    ("chr7", 144_995_196),
    ("chr8", 130_127_694),
    ("chr9", 124_359_700),
    ("chr10", 130_530_862),
    ("chr11", 121_973_369),
    ("chr12", 120_092_757),
    ("chr13", 120_883_175),
    ("chr14", 125_139_656),
    ("chr15", 104_073_951),
    ("chr16", 98_207_768),
    ("chr17", 95_294_699),
    ("chr18", 90_720_763),
    ("chr19", 61_420_004),
    ("chrX", 169_476_592),
    ("chrY", 91_455_967),
    ("chrM", 16_299),
]

RABBIT_ORYCUN_CHROMS: list[tuple[str, int]] = [
    ("chr1", 194_850_757),
    ("chr2", 174_290_012),
    ("chr3", 159_428_119),
    ("chr4", 94_920_818),
    ("chr5", 37_913_415),
    ("chr6", 27_972_530),
    ("chr7", 171_460_443),
    ("chr8", 111_796_252),
    ("chr9", 116_610_426),
    ("chr10", 47_997_282),
    ("chr11", 87_574_195),
    ("chr12", 155_399_401),
    ("chr13", 143_421_695),
    ("chr14", 164_585_325),
    ("chr15", 111_594_739),
    ("chr16", 84_341_172),
    ("chr17", 86_213_911),
    ("chr18", 71_965_493),
    ("chr19", 58_398_250),
    ("chr20", 35_441_631),
    ("chr21", 14_822_646),
    ("chrX", 111_795_828),
    ("chrY", 15_920_000),
    ("chrM", 17_245),
]


# Each locus entry:
# (symbol, full_name, contig, start, end, strand, coupled_to_model, model_locus, organs, role,
# n_exons)
_LocusTuple = tuple[str, str, str, int, int, str, bool, str | None, tuple[str, ...], str, int]

MOUSE_CURATED_LOCI: list[_LocusTuple] = [
    # --- 8 Actively Modeled Mouse Loci (MODEL) ---
    (
        "Ghr",
        "Growth hormone receptor",
        "chr15",
        3_312_000,
        3_569_000,
        "+",
        True,
        "Ghr",
        ("body_frame", "skeleton", "liver"),
        (
            "Coupled to 3D simulator: mediates GH/IGF-1 endocrine growth axis; LOF causes "
            "Laron-type "
            "dwarfism and reduced skeletal frame."
        ),
        10,
    ),
    (
        "Mstn",
        "Myostatin (Gdf8)",
        "chr1",
        53_061_000,
        53_068_000,
        "-",
        True,
        "Mstn",
        ("limbs_muscle", "body_frame"),
        (
            "Coupled to 3D simulator: TGF-beta negative regulator of skeletal muscle mass; LOF "
            "drives "
            "double-muscling and higher hindlimb force."
        ),
        3,
    ),
    (
        "Lep",
        "Leptin (ob locus)",
        "chr6",
        29_009_000,
        29_023_000,
        "+",
        True,
        "Lep",
        ("body_frame", "gi_tract", "liver"),
        (
            "Coupled to 3D simulator: adipokine satiety hormone; LOF causes hyperphagia, severe "
            "visceral/subcutaneous adiposity, and altered BMR."
        ),
        3,
    ),
    (
        "Tyr",
        "Tyrosinase (albino c locus)",
        "chr7",
        87_088_000,
        87_156_000,
        "-",
        True,
        "Tyr",
        ("coat",),
        (
            "Coupled to 3D simulator: rate-limiting melanin biosynthesis enzyme; LOF produces "
            "complete "
            "oculocutaneous albinism."
        ),
        5,
    ),
    (
        "Mc1r",
        "Melanocortin 1 receptor (extension e locus)",
        "chr8",
        123_474_000,
        123_477_000,
        "+",
        True,
        "Mc1r",
        ("coat",),
        (
            "Coupled to 3D simulator: G-protein receptor switching melanocytes between dark "
            "eumelanin "
            "and yellow/red pheomelanin."
        ),
        1,
    ),
    (
        "Asip",
        "Agouti signaling protein (a locus)",
        "chr2",
        154_791_000,
        154_920_000,
        "+",
        True,
        "Asip",
        ("coat",),
        (
            "Coupled to 3D simulator: paracrine MC1R antagonist producing banded agouti hair "
            "shafts or "
            "solid non-agouti black coats."
        ),
        4,
    ),
    (
        "Fgf5",
        "Fibroblast growth factor 5 (angora go locus)",
        "chr5",
        98_234_000,
        98_258_000,
        "-",
        True,
        "Fgf5",
        ("coat",),
        (
            "Coupled to 3D simulator: hair-cycle anagen-to-catagen signal; LOF extends hair growth "
            "phase and increases coat insulation."
        ),
        3,
    ),
    (
        "T",
        "Brachyury (T-box transcription factor T)",
        "chr17",
        8_434_000,
        8_443_000,
        "+",
        True,
        "T",
        ("tail", "skeleton"),
        (
            "Coupled to 3D simulator: notochord and posterior mesoderm transcription factor; "
            "heterozygosity shortens caudal vertebral column."
        ),
        8,
    ),
    # --- Reference Organ & Body-Region Loci (REF, not kinetically simulated) ---
    (
        "Pax6",
        "Paired box 6",
        "chr2",
        105_517_000,
        105_547_000,
        "+",
        False,
        None,
        ("brain",),
        (
            "REF locus: master transcription factor for forebrain patterning, cortical "
            "neurogenesis, "
            "and optic development."
        ),
        13,
    ),
    (
        "Foxg1",
        "Forkhead box G1",
        "chr12",
        49_401_000,
        49_406_000,
        "+",
        False,
        None,
        ("brain",),
        (
            "REF locus: telencephalic transcriptional repressor governing cerebral cortex "
            "progenitor "
            "expansion."
        ),
        2,
    ),
    (
        "Bdnf",
        "Brain-derived neurotrophic factor",
        "chr2",
        109_516_000,
        109_568_000,
        "+",
        False,
        None,
        ("brain",),
        (
            "REF locus: neurotrophin supporting synaptic plasticity, neuronal survival, and "
            "hippocampal circuits."
        ),
        8,
    ),
    (
        "Nkx2-5",
        "NK2 homeobox 5",
        "chr17",
        26_838_000,
        26_842_000,
        "+",
        False,
        None,
        ("heart",),
        (
            "REF locus: core cardiac transcription factor directing myocardial differentiation and "
            "conduction system morphogenesis."
        ),
        2,
    ),
    (
        "Myh6",
        "Myosin heavy chain 6 (alpha-MHC)",
        "chr14",
        54_966_000,
        54_992_000,
        "-",
        False,
        None,
        ("heart",),
        (
            "REF locus: fast cardiac sarcomeric myosin heavy chain isoform driving high-frequency "
            "rodent ventricular contraction."
        ),
        39,
    ),
    (
        "Gata4",
        "GATA binding protein 4",
        "chr14",
        63_196_000,
        63_254_000,
        "+",
        False,
        None,
        ("heart", "liver"),
        (
            "REF locus: zinc-finger transcription factor essential for heart tube looping, septal "
            "development, and hepatic bud specification."
        ),
        7,
    ),
    (
        "Tbx5",
        "T-box transcription factor 5",
        "chr5",
        119_803_000,
        119_856_000,
        "+",
        False,
        None,
        ("heart", "limbs_muscle"),
        "REF locus: regulates cardiac septation, conduction system, and forelimb bud initiation.",
        9,
    ),
    (
        "Nkx2-1",
        "NK2 homeobox 1 (TTF-1)",
        "chr12",
        56_532_000,
        56_537_000,
        "-",
        False,
        None,
        ("lungs", "brain"),
        (
            "REF locus: lung epithelial lineage transcription factor activating surfactant genes "
            "and "
            "branching morphogenesis."
        ),
        3,
    ),
    (
        "Sftpc",
        "Surfactant associated protein C",
        "chr14",
        70_521_000,
        70_524_000,
        "-",
        False,
        None,
        ("lungs",),
        (
            "REF locus: hydrophobic alveolar type-II surfactant protein reducing alveolar surface "
            "tension during respiration."
        ),
        6,
    ),
    (
        "Foxf1",
        "Forkhead box F1",
        "chr8",
        121_078_000,
        121_083_000,
        "+",
        False,
        None,
        ("lungs", "gi_tract"),
        (
            "REF locus: splanchnic mesoderm factor controlling pulmonary microvascular "
            "development and "
            "gut smooth muscle."
        ),
        2,
    ),
    (
        "Hnf4a",
        "Hepatocyte nuclear factor 4 alpha",
        "chr2",
        163_341_000,
        163_407_000,
        "+",
        False,
        None,
        ("liver", "kidneys"),
        (
            "REF locus: master nuclear receptor for hepatocyte differentiation, lipid transport, "
            "and "
            "gluconeogenesis."
        ),
        10,
    ),
    (
        "Alb",
        "Serum albumin",
        "chr5",
        90_460_000,
        90_477_000,
        "+",
        False,
        None,
        ("liver",),
        (
            "REF locus: major hepatic plasma protein maintaining colloid osmotic pressure and "
            "carrier "
            "transport."
        ),
        15,
    ),
    (
        "Cyp3a11",
        "Cytochrome P450 3a11",
        "chr5",
        145_840_000,
        145_867_000,
        "-",
        False,
        None,
        ("liver",),
        "REF locus: primary murine hepatic xenobiotic and steroid monooxygenase.",
        13,
    ),
    (
        "Cdx2",
        "Caudal type homeobox 2",
        "chr5",
        147_301_000,
        147_308_000,
        "-",
        False,
        None,
        ("gi_tract",),
        (
            "REF locus: intestine-specific homeobox transcription factor establishing absorptive "
            "enterocyte identity."
        ),
        3,
    ),
    (
        "Lgr5",
        "Leucine-rich repeat-containing G-protein coupled receptor 5",
        "chr10",
        115_394_000,
        115_526_000,
        "+",
        False,
        None,
        ("gi_tract",),
        (
            "REF locus: canonical marker of cycling intestinal crypt stem cells driving mucosal "
            "renewal."
        ),
        18,
    ),
    (
        "Muc2",
        "Mucin 2",
        "chr7",
        141_520_000,
        141_548_000,
        "+",
        False,
        None,
        ("gi_tract",),
        "REF locus: gel-forming intestinal mucin building the protective colonic mucus barrier.",
        12,
    ),
    (
        "Wt1",
        "Wilms tumor 1",
        "chr2",
        105_008_000,
        105_054_000,
        "-",
        False,
        None,
        ("kidneys",),
        (
            "REF locus: metanephric mesenchyme regulator essential for nephron induction and "
            "podocyte "
            "maturation."
        ),
        10,
    ),
    (
        "Pax2",
        "Paired box 2",
        "chr19",
        44_751_000,
        44_830_000,
        "+",
        False,
        None,
        ("kidneys",),
        (
            "REF locus: ureteric bud and nephric duct transcription factor governing renal "
            "branching "
            "morphogenesis."
        ),
        12,
    ),
    (
        "Aqp2",
        "Aquaporin 2",
        "chr15",
        99_578_000,
        99_583_000,
        "+",
        False,
        None,
        ("kidneys",),
        (
            "REF locus: vasopressin-regulated collecting-duct water channel controlling urine "
            "concentration."
        ),
        4,
    ),
    (
        "Runx2",
        "RUNX family transcription factor 2",
        "chr17",
        44_495_000,
        44_716_000,
        "+",
        False,
        None,
        ("skeleton", "ribcage"),
        (
            "REF locus: master osteoblast differentiation factor essential for intramembranous and "
            "endochondral ossification."
        ),
        8,
    ),
    (
        "Col1a1",
        "Collagen type I alpha 1 chain",
        "chr11",
        94_936_000,
        94_953_000,
        "-",
        False,
        None,
        ("skeleton", "ribcage"),
        (
            "REF locus: primary structural fibrillar collagen conferring tensile strength to "
            "cortical "
            "bone matrix."
        ),
        16,
    ),
    (
        "Sox9",
        "SRY-box transcription factor 9",
        "chr11",
        112_782_000,
        112_788_000,
        "+",
        False,
        None,
        ("skeleton", "ribcage", "ears"),
        (
            "REF locus: master chondrogenesis transcription factor directing cartilage templates "
            "of "
            "ribs, limbs, and pinna."
        ),
        3,
    ),
    (
        "Hoxc6",
        "Homeobox C6",
        "chr15",
        102_989_000,
        102_993_000,
        "+",
        False,
        None,
        ("ribcage", "skeleton"),
        (
            "REF locus: thoracic identity Hox gene defining the cervical-to-thoracic boundary and "
            "rib-bearing vertebrae."
        ),
        2,
    ),
    (
        "Myf5",
        "Myogenic factor 5",
        "chr10",
        107_484_000,
        107_488_000,
        "+",
        False,
        None,
        ("ribcage", "limbs_muscle"),
        (
            "REF locus: somitic myogenic regulatory factor required for rib cage induction and "
            "epaxial "
            "trunk musculature."
        ),
        3,
    ),
    (
        "Krt71",
        "Keratin 71",
        "chr15",
        101_704_000,
        101_713_000,
        "-",
        False,
        None,
        ("coat",),
        (
            "REF locus: inner root sheath hair keratin controlling hair shaft curvature and coat "
            "texture."
        ),
        9,
    ),
    (
        "Hoxa2",
        "Homeobox A2",
        "chr6",
        52_164_000,
        52_167_000,
        "-",
        False,
        None,
        ("ears",),
        (
            "REF locus: second pharyngeal arch selector gene essential for external ear pinna "
            "morphogenesis."
        ),
        2,
    ),
    (
        "Bmp5",
        "Bone morphogenetic protein 5 (short-ear se locus)",
        "chr9",
        75_813_000,
        75_928_000,
        "-",
        False,
        None,
        ("ears", "skeleton"),
        (
            "REF locus: classic murine short-ear locus controlling auricular cartilage growth and "
            "skeletal element shaping."
        ),
        7,
    ),
    (
        "Wnt3a",
        "Wingless-type MMTV integration site 3A",
        "chr11",
        59_295_000,
        59_335_000,
        "+",
        False,
        None,
        ("tail", "skeleton"),
        (
            "REF locus: posterior presomitic mesoderm morphogen sustaining somitogenesis and tail "
            "elongation."
        ),
        4,
    ),
    (
        "Myod1",
        "Myogenic differentiation 1",
        "chr7",
        46_376_000,
        46_379_000,
        "+",
        False,
        None,
        ("limbs_muscle",),
        (
            "REF locus: master bHLH transcription factor committing satellite cells to skeletal "
            "myogenesis."
        ),
        3,
    ),
    (
        "Pitx1",
        "Paired-like homeodomain transcription factor 1",
        "chr13",
        55_933_000,
        55_940_000,
        "-",
        False,
        None,
        ("limbs_muscle", "skeleton"),
        (
            "REF locus: hindlimb-specific selector transcription factor shaping pelvic and "
            "hindlimb "
            "musculoskeletal anatomy."
        ),
        3,
    ),
    (
        "Igf1",
        "Insulin-like growth factor 1",
        "chr10",
        87_858_000,
        87_938_000,
        "+",
        False,
        None,
        ("body_frame", "liver", "skeleton"),
        (
            "REF locus: primary downstream endocrine effector of GHR signaling driving postnatal "
            "somatic and bone growth."
        ),
        6,
    ),
]

RABBIT_CURATED_LOCI: list[_LocusTuple] = [
    # --- 7 Single-Gene + 1 Polygenic Modeled Rabbit Loci (MODEL) ---
    (
        "HMGA2",
        "High mobility group AT-hook 2 (Dwarf locus Dw)",
        "chr4",
        46_512_000,
        46_648_000,
        "+",
        True,
        "HMGA2",
        ("body_frame", "skeleton", "ears"),
        (
            "Coupled to 3D simulator: classic rabbit dwarfism locus (12.1 kb deletion); "
            "heterozygotes "
            "have compact frame and shorter ears."
        ),
        5,
    ),
    (
        "MSTN",
        "Myostatin (GDF8)",
        "chr7",
        118_405_000,
        118_412_000,
        "-",
        True,
        "MSTN",
        ("limbs_muscle", "body_frame"),
        (
            "Coupled to 3D simulator: negative regulator of skeletal muscle hypertrophy; LOF "
            "increases "
            "hindlimb lean mass and hop force."
        ),
        3,
    ),
    (
        "TYR",
        "Tyrosinase (C albino / chinchilla / Himalayan locus)",
        "chr1",
        159_112_000,
        159_190_000,
        "+",
        True,
        "TYR",
        ("coat",),
        (
            "Coupled to 3D simulator: melanin biosynthesis enzyme; controls full pigment, "
            "chinchilla, "
            "temperature-sensitive Himalayan, and REW albino."
        ),
        5,
    ),
    (
        "MC1R",
        "Melanocortin 1 receptor (Extension E locus)",
        "chr5",
        33_812_000,
        33_815_000,
        "+",
        True,
        "MC1R",
        ("coat",),
        (
            "Coupled to 3D simulator: controls eumelanin vs pheomelanin balance (dominant "
            "black/steel "
            "vs recessive fawn/orange)."
        ),
        1,
    ),
    (
        "ASIP",
        "Agouti signaling protein (A locus)",
        "chr4",
        26_145_000,
        26_210_000,
        "+",
        True,
        "ASIP",
        ("coat",),
        (
            "Coupled to 3D simulator: wild-type banded agouti coat vs tan/otter vs solid recessive "
            "self coat."
        ),
        4,
    ),
    (
        "FGF5",
        "Fibroblast growth factor 5 (Angora L locus)",
        "chr15",
        71_920_000,
        71_944_000,
        "-",
        True,
        "FGF5",
        ("coat",),
        (
            "Coupled to 3D simulator: hair-cycle regulator; LOF produces long Angora wool coat and "
            "elevated thermal insulation."
        ),
        3,
    ),
    (
        "LIPH",
        "Lipase H (Rex coat locus)",
        "chr14",
        121_480_000,
        121_522_000,
        "+",
        True,
        "LIPH",
        ("coat",),
        (
            "Coupled to 3D simulator: follicular lysophosphatidic acid synthase; LOF creates plush "
            "short Rex pelage without protruding guard hairs."
        ),
        10,
    ),
    (
        "EAR_CARRIAGE",
        "Crown-cartilage & ear-carriage polygenic QTL (Lop)",
        "chr4",
        51_200_000,
        51_480_000,
        "+",
        True,
        "EAR_CARRIAGE",
        ("ears", "skeleton"),
        (
            "Coupled to 3D simulator: polygenic cranial crown-cartilage & pinna-base QTL governing "
            "erect vs half-lop vs full-lop ear carriage."
        ),
        4,
    ),
    # --- Reference Organ & Body-Region Loci (REF, not kinetically simulated) ---
    (
        "PAX6",
        "Paired box 6",
        "chr1",
        108_410_000,
        108_442_000,
        "+",
        False,
        None,
        ("brain",),
        (
            "REF locus: forebrain and optic patterning transcription factor in lagomorph CNS "
            "development."
        ),
        13,
    ),
    (
        "FOXG1",
        "Forkhead box G1",
        "chr17",
        29_105_000,
        29_110_000,
        "+",
        False,
        None,
        ("brain",),
        "REF locus: telencephalic neural progenitor regulator shaping cerebral hemisphere growth.",
        2,
    ),
    (
        "BDNF",
        "Brain-derived neurotrophic factor",
        "chr1",
        112_850_000,
        112_902_000,
        "+",
        False,
        None,
        ("brain",),
        "REF locus: neurotrophin supporting cortical and hippocampal synaptic plasticity.",
        8,
    ),
    (
        "NKX2-5",
        "NK2 homeobox 5",
        "chr3",
        39_180_000,
        39_185_000,
        "+",
        False,
        None,
        ("heart",),
        (
            "REF locus: master cardiac transcription factor regulating ventricular chamber and "
            "conduction morphogenesis."
        ),
        2,
    ),
    (
        "MYH6",
        "Myosin heavy chain 6 (alpha-MHC)",
        "chr17",
        19_420_000,
        19_448_000,
        "-",
        False,
        None,
        ("heart",),
        (
            "REF locus: cardiac sarcomeric myosin heavy chain modulating rabbit myocardial "
            "contractility."
        ),
        38,
    ),
    (
        "GATA4",
        "GATA binding protein 4",
        "chr2",
        34_620_000,
        34_678_000,
        "+",
        False,
        None,
        ("heart", "liver"),
        (
            "REF locus: transcriptional regulator of cardiac septation and hepatic endoderm "
            "specification."
        ),
        7,
    ),
    (
        "TBX5",
        "T-box transcription factor 5",
        "chr21",
        8_140_000,
        8_192_000,
        "+",
        False,
        None,
        ("heart", "limbs_muscle"),
        "REF locus: coordinates cardiac conduction patterning and forelimb morphogenesis.",
        9,
    ),
    (
        "NKX2-1",
        "NK2 homeobox 1 (TTF-1)",
        "chr17",
        36_210_000,
        36_215_000,
        "-",
        False,
        None,
        ("lungs", "brain"),
        "REF locus: pulmonary epithelial lineage factor activating alveolar surfactant expression.",
        3,
    ),
    (
        "SFTPC",
        "Surfactant protein C",
        "chr2",
        41_905_000,
        41_909_000,
        "-",
        False,
        None,
        ("lungs",),
        "REF locus: alveolar type-II surfactant protein stabilizing lung compliance.",
        6,
    ),
    (
        "FOXF1",
        "Forkhead box F1",
        "chr5",
        31_420_000,
        31_426_000,
        "+",
        False,
        None,
        ("lungs", "gi_tract"),
        (
            "REF locus: splanchnic mesoderm factor regulating pulmonary vasculature and gut "
            "musculature."
        ),
        2,
    ),
    (
        "HNF4A",
        "Hepatocyte nuclear factor 4 alpha",
        "chr4",
        31_880_000,
        31_945_000,
        "+",
        False,
        None,
        ("liver", "kidneys"),
        "REF locus: master nuclear receptor driving hepatic metabolic gene programs.",
        10,
    ),
    (
        "ALB",
        "Serum albumin",
        "chr15",
        64_120_000,
        64_138_000,
        "+",
        False,
        None,
        ("liver",),
        "REF locus: abundant hepatic plasma protein maintaining blood oncotic pressure.",
        15,
    ),
    (
        "CYP3A6",
        "Cytochrome P450 3A6",
        "chr6",
        12_410_000,
        12_439_000,
        "-",
        False,
        None,
        ("liver",),
        (
            "REF locus: primary rabbit hepatic cytochrome P450 monooxygenase for xenobiotic "
            "metabolism."
        ),
        13,
    ),
    (
        "CDX2",
        "Caudal type homeobox 2",
        "chr14",
        38_710_000,
        38_718_000,
        "-",
        False,
        None,
        ("gi_tract",),
        (
            "REF locus: intestinal homeobox factor regulating hindgut & large cecal epithelium "
            "identity in herbivorous lagomorphs."
        ),
        3,
    ),
    (
        "LGR5",
        "Leucine-rich repeat-containing GPCR 5",
        "chr4",
        49_820_000,
        49_948_000,
        "+",
        False,
        None,
        ("gi_tract",),
        (
            "REF locus: intestinal crypt stem-cell receptor sustaining rapid hindgut & cecum "
            "mucosal "
            "turnover."
        ),
        18,
    ),
    (
        "MUC2",
        "Mucin 2",
        "chr1",
        184_210_000,
        184_240_000,
        "+",
        False,
        None,
        ("gi_tract",),
        (
            "REF locus: secreted intestinal mucin protecting the high-fiber hindgut fermentation "
            "tract."
        ),
        12,
    ),
    (
        "WT1",
        "Wilms tumor 1",
        "chr1",
        107_920_000,
        107_966_000,
        "-",
        False,
        None,
        ("kidneys",),
        (
            "REF locus: renal transcriptional regulator required for nephron and glomerular "
            "podocyte "
            "development."
        ),
        10,
    ),
    (
        "PAX2",
        "Paired box 2",
        "chr18",
        41_220_000,
        41_298_000,
        "+",
        False,
        None,
        ("kidneys",),
        "REF locus: drives ureteric bud branching and collecting-system specification.",
        12,
    ),
    (
        "AQP2",
        "Aquaporin 2",
        "chr4",
        73_105_000,
        73_110_000,
        "+",
        False,
        None,
        ("kidneys",),
        (
            "REF locus: collecting-duct water channel mediating renal water balance and "
            "calcium-rich "
            "lagomorph urine regulation."
        ),
        4,
    ),
    (
        "RUNX2",
        "RUNX family transcription factor 2",
        "chr12",
        52_640_000,
        52_860_000,
        "+",
        False,
        None,
        ("skeleton", "ribcage"),
        (
            "REF locus: master osteoblast transcription factor governing lightweight high-strength "
            "rabbit bone ossification."
        ),
        8,
    ),
    (
        "COL1A1",
        "Collagen type I alpha 1 chain",
        "chr19",
        39_140_000,
        39_158_000,
        "-",
        False,
        None,
        ("skeleton", "ribcage"),
        (
            "REF locus: principal bone matrix fibrillar collagen supporting skeletal load "
            "tolerance "
            "during high-impulse hopping."
        ),
        16,
    ),
    (
        "SOX9",
        "SRY-box transcription factor 9",
        "chr19",
        48_920_000,
        48_926_000,
        "+",
        False,
        None,
        ("skeleton", "ribcage", "ears"),
        (
            "REF locus: master chondrogenesis factor shaping rib cartilage, limb templates, and "
            "elongated rabbit ear pinna cartilage."
        ),
        3,
    ),
    (
        "HOXC6",
        "Homeobox C6",
        "chr4",
        76_410_000,
        76_414_000,
        "+",
        False,
        None,
        ("ribcage", "skeleton"),
        "REF locus: thoracic Hox gene patterning the 12-pair ribcage and sternal attachment.",
        2,
    ),
    (
        "MYF5",
        "Myogenic factor 5",
        "chr4",
        68_230_000,
        68_234_000,
        "+",
        False,
        None,
        ("ribcage", "limbs_muscle"),
        (
            "REF locus: somitic myogenic factor directing rib induction and trunk/intercostal "
            "musculature."
        ),
        3,
    ),
    (
        "HOXA2",
        "Homeobox A2",
        "chr10",
        29_810_000,
        29_813_000,
        "-",
        False,
        None,
        ("ears",),
        (
            "REF locus: pharyngeal arch selector controlling external pinna elongation and "
            "vascular "
            "heat-radiator morphology."
        ),
        2,
    ),
    (
        "TBXT",
        "T-box transcription factor T (Brachyury)",
        "chr12",
        141_220_000,
        141_229_000,
        "+",
        False,
        None,
        ("tail", "skeleton"),
        (
            "REF locus: posterior axial mesoderm factor controlling short lagomorph caudal "
            "vertebral "
            "count (scut tail)."
        ),
        8,
    ),
    (
        "HOXB13",
        "Homeobox B13",
        "chr19",
        36_490_000,
        36_494_000,
        "-",
        False,
        None,
        ("tail",),
        (
            "REF locus: posterior Hox regulator terminating caudal somite elongation in "
            "short-tailed "
            "mammals."
        ),
        2,
    ),
    (
        "MYOD1",
        "Myogenic differentiation 1",
        "chr1",
        149_620_000,
        149_624_000,
        "+",
        False,
        None,
        ("limbs_muscle",),
        (
            "REF locus: skeletal myogenesis transcription factor driving fast-twitch hindlimb "
            "extensor "
            "development."
        ),
        3,
    ),
    (
        "PITX1",
        "Paired-like homeodomain transcription factor 1",
        "chr3",
        61_440_000,
        61_447_000,
        "-",
        False,
        None,
        ("limbs_muscle", "skeleton"),
        (
            "REF locus: hindlimb identity selector underlying the enlarged lagomorph femur, "
            "tibia, and "
            "calcaneal lever arm."
        ),
        3,
    ),
    (
        "IGF1",
        "Insulin-like growth factor 1",
        "chr4",
        61_205_000,
        61_285_000,
        "+",
        False,
        None,
        ("body_frame", "liver", "skeleton"),
        "REF locus: endocrine growth effector scaling postnatal body mass and long-bone length.",
        6,
    ),
]


# ---------------------------------------------------------------------------
# Oncology driver REF loci (educational computational oncology presets)
# ---------------------------------------------------------------------------
# Reference-annotated (REF) cancer driver genes so that selecting a computational
# oncology preset can highlight its driver genes in the genome tree. Coordinates are
# approximate reference-assembly spans for tree navigation only; these loci are not
# coupled to the morphology MODEL.
_ONCOLOGY_DRIVER_LOCI: dict[str, list[_LocusTuple]] = {
    "mouse": [
        ("Egfr", "Epidermal growth factor receptor", "chr11", 16_752_203, 16_918_158, "+", False, None, ("lungs",), "REF oncology driver: EGFR; computational NSCLC (nsclc_egfr) preset driver.", 28),
        ("Braf", "B-Raf proto-oncogene", "chr6", 39_570_688, 39_693_282, "-", False, None, ("coat", "liver"), "REF oncology driver: BRAF (V600E-class); computational melanoma (melanoma_braf) preset driver.", 18),
        ("Kras", "KRAS proto-oncogene GTPase", "chr6", 145_162_425, 145_195_965, "-", False, None, ("gi_tract", "lungs"), "REF oncology driver: KRAS (G12C-class); computational GI/pancreatic carcinoma (gi_kras_g12c) preset driver.", 6),
        ("Trp53", "Tumor protein p53", "chr11", 69_455_873, 69_469_242, "-", False, None, ("liver",), "REF oncology driver: TP53; computational hepatocellular carcinoma (hcc_liver) preset driver.", 11),
        ("Ctnnb1", "Catenin beta 1", "chr9", 120_928_211, 120_958_842, "+", False, None, ("liver",), "REF oncology driver: CTNNB1; computational hepatocellular carcinoma (hcc_liver) preset driver.", 15),
        ("Ezh2", "Enhancer of zeste homolog 2", "chr6", 47_530_039, 47_595_341, "-", False, None, ("heart", "liver"), "REF oncology driver: EZH2; computational DLBCL (dlbcl_ezh2_bcl2) preset driver.", 20),
        ("Bcl2", "B-cell lymphoma 2", "chr1", 106_538_179, 106_714_090, "-", False, None, ("heart", "liver"), "REF oncology driver: BCL2; computational DLBCL (dlbcl_ezh2_bcl2) preset driver.", 3),
    ],
    "rabbit": [
        ("EGFR", "Epidermal growth factor receptor", "chr12", 118_420_000, 118_610_000, "+", False, None, ("lungs",), "REF oncology driver: EGFR; computational NSCLC (nsclc_egfr) preset driver.", 28),
        ("BRAF", "B-Raf proto-oncogene", "chr7", 146_210_000, 146_400_000, "-", False, None, ("coat", "liver"), "REF oncology driver: BRAF (V600E-class); computational melanoma (melanoma_braf) preset driver.", 18),
        ("KRAS", "KRAS proto-oncogene GTPase", "chr4", 21_350_000, 21_395_000, "-", False, None, ("gi_tract", "lungs"), "REF oncology driver: KRAS (G12C-class); computational GI/pancreatic carcinoma (gi_kras_g12c) preset driver.", 6),
        ("TP53", "Tumor protein p53", "chr19", 31_240_000, 31_262_000, "-", False, None, ("liver",), "REF oncology driver: TP53; computational hepatocellular carcinoma (hcc_liver) preset driver.", 11),
        ("CTNNB1", "Catenin beta 1", "chr14", 52_180_000, 52_225_000, "+", False, None, ("liver",), "REF oncology driver: CTNNB1; computational hepatocellular carcinoma (hcc_liver) preset driver.", 15),
        ("EZH2", "Enhancer of zeste homolog 2", "chr7", 153_600_000, 153_675_000, "-", False, None, ("heart", "liver"), "REF oncology driver: EZH2; computational DLBCL (dlbcl_ezh2_bcl2) preset driver.", 20),
        ("BCL2", "BCL2 apoptosis regulator", "chr9", 14_820_000, 15_010_000, "-", False, None, ("heart", "liver"), "REF oncology driver: BCL2; computational DLBCL (dlbcl_ezh2_bcl2) preset driver.", 3),
    ],
    "cat": [
        ("EGFR", "Epidermal growth factor receptor", "chrA2", 71_350_000, 71_540_000, "+", False, None, ("lungs",), "REF oncology driver: EGFR; computational NSCLC (nsclc_egfr) preset driver.", 28),
        ("BRAF", "B-Raf proto-oncogene", "chrA2", 12_480_000, 12_670_000, "-", False, None, ("coat", "liver"), "REF oncology driver: BRAF (V600E-class); computational melanoma (melanoma_braf) preset driver.", 18),
        ("KRAS", "KRAS proto-oncogene GTPase", "chrB4", 62_150_000, 62_195_000, "-", False, None, ("gi_tract", "lungs"), "REF oncology driver: KRAS (G12C-class); computational GI/pancreatic carcinoma (gi_kras_g12c) preset driver.", 6),
        ("TP53", "Tumor protein p53", "chrE1", 40_120_000, 40_142_000, "-", False, None, ("liver",), "REF oncology driver: TP53; computational hepatocellular carcinoma (hcc_liver) preset driver.", 11),
        ("CTNNB1", "Catenin beta 1", "chrA1", 33_260_000, 33_305_000, "+", False, None, ("liver",), "REF oncology driver: CTNNB1; computational hepatocellular carcinoma (hcc_liver) preset driver.", 15),
        ("EZH2", "Enhancer of zeste homolog 2", "chrA2", 4_820_000, 4_895_000, "-", False, None, ("heart", "liver"), "REF oncology driver: EZH2; computational DLBCL (dlbcl_ezh2_bcl2) preset driver.", 20),
        ("BCL2", "BCL2 apoptosis regulator", "chrD2", 51_340_000, 51_530_000, "-", False, None, ("heart", "liver"), "REF oncology driver: BCL2; computational DLBCL (dlbcl_ezh2_bcl2) preset driver.", 3),
    ],
    "horse": [
        ("EGFR", "Epidermal growth factor receptor", "chr4", 38_420_000, 38_610_000, "+", False, None, ("lungs",), "REF oncology driver: EGFR; computational NSCLC (nsclc_egfr) preset driver.", 28),
        ("BRAF", "B-Raf proto-oncogene", "chr4", 88_150_000, 88_340_000, "-", False, None, ("coat", "liver"), "REF oncology driver: BRAF (V600E-class); computational melanoma (melanoma_braf) preset driver.", 18),
        ("KRAS", "KRAS proto-oncogene GTPase", "chr6", 71_240_000, 71_285_000, "-", False, None, ("gi_tract", "lungs"), "REF oncology driver: KRAS (G12C-class); computational GI/pancreatic carcinoma (gi_kras_g12c) preset driver.", 6),
        ("TP53", "Tumor protein p53", "chr11", 24_680_000, 24_702_000, "-", False, None, ("liver",), "REF oncology driver: TP53; computational hepatocellular carcinoma (hcc_liver) preset driver.", 11),
        ("CTNNB1", "Catenin beta 1", "chr16", 42_310_000, 42_355_000, "+", False, None, ("liver",), "REF oncology driver: CTNNB1; computational hepatocellular carcinoma (hcc_liver) preset driver.", 15),
        ("EZH2", "Enhancer of zeste homolog 2", "chr4", 95_420_000, 95_495_000, "-", False, None, ("heart", "liver"), "REF oncology driver: EZH2; computational DLBCL (dlbcl_ezh2_bcl2) preset driver.", 20),
        ("BCL2", "BCL2 apoptosis regulator", "chr8", 18_650_000, 18_840_000, "-", False, None, ("heart", "liver"), "REF oncology driver: BCL2; computational DLBCL (dlbcl_ezh2_bcl2) preset driver.", 3),
    ],
    "human": [
        ("EGFR", "Epidermal growth factor receptor", "chr7", 55_019_017, 55_211_628, "+", False, None, ("lungs",), "REF oncology driver: EGFR; computational NSCLC (nsclc_egfr) preset driver.", 28),
        ("BRAF", "B-Raf proto-oncogene", "chr7", 140_719_327, 140_924_929, "-", False, None, ("coat", "liver"), "REF oncology driver: BRAF (V600E-class); computational melanoma (melanoma_braf) preset driver.", 18),
        ("KRAS", "KRAS proto-oncogene GTPase", "chr12", 25_205_246, 25_250_936, "-", False, None, ("gi_tract", "lungs"), "REF oncology driver: KRAS (G12C-class); computational GI/pancreatic carcinoma (gi_kras_g12c) preset driver.", 6),
        ("TP53", "Tumor protein p53", "chr17", 7_668_421, 7_687_490, "-", False, None, ("liver",), "REF oncology driver: TP53; computational hepatocellular carcinoma (hcc_liver) preset driver.", 11),
        ("CTNNB1", "Catenin beta 1", "chr3", 41_194_741, 41_260_096, "+", False, None, ("liver",), "REF oncology driver: CTNNB1; computational hepatocellular carcinoma (hcc_liver) preset driver.", 15),
        ("EZH2", "Enhancer of zeste homolog 2", "chr7", 148_504_464, 148_581_441, "-", False, None, ("heart", "liver"), "REF oncology driver: EZH2; computational DLBCL (dlbcl_ezh2_bcl2) preset driver.", 20),
        ("BCL2", "BCL2 apoptosis regulator", "chr18", 63_123_346, 63_320_128, "-", False, None, ("heart", "liver"), "REF oncology driver: BCL2; computational DLBCL (dlbcl_ezh2_bcl2) preset driver.", 3),
    ],
}


def _append_oncology_loci(existing: list[_LocusTuple], species: str) -> None:
    have = {item[0].lower() for item in existing}
    for loc in _ONCOLOGY_DRIVER_LOCI[species]:
        if loc[0].lower() not in have:
            existing.append(loc)


_append_oncology_loci(MOUSE_CURATED_LOCI, "mouse")
_append_oncology_loci(RABBIT_CURATED_LOCI, "rabbit")
_append_oncology_loci(CAT_CURATED_LOCI, "cat")
_append_oncology_loci(HORSE_CURATED_LOCI, "horse")
_append_oncology_loci(HUMAN_CURATED_LOCI, "human")


def _species_loci_lookup(species: str) -> dict[str, _LocusTuple]:
    sp = str(species or "mouse").strip().lower()
    src_map = {
        "mouse": MOUSE_CURATED_LOCI,
        "rabbit": RABBIT_CURATED_LOCI,
        "cat": CAT_CURATED_LOCI,
        "horse": HORSE_CURATED_LOCI,
        "human": HUMAN_CURATED_LOCI,
    }
    src = src_map.get(sp, MOUSE_CURATED_LOCI)
    return {item[0].lower(): item for item in src}


# ---------------------------------------------------------------------------
# SQLite Schema & Builder
# ---------------------------------------------------------------------------


def _init_db_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        PRAGMA journal_mode = DELETE;
        PRAGMA synchronous = NORMAL;

        CREATE TABLE IF NOT EXISTS meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS contigs (
            name TEXT PRIMARY KEY,
            length INTEGER NOT NULL,
            kind TEXT NOT NULL,
            sort_order INTEGER NOT NULL
        );

        CREATE TABLE IF NOT EXISTS features (
            id TEXT PRIMARY KEY,
            parent_id TEXT,
            contig TEXT NOT NULL,
            feature_type TEXT NOT NULL,
            start INTEGER NOT NULL,
            end INTEGER NOT NULL,
            strand TEXT NOT NULL DEFAULT '+',
            gene_symbol TEXT,
            name TEXT,
            description TEXT,
            coupled_to_model INTEGER NOT NULL DEFAULT 0,
            model_locus TEXT,
            organs_json TEXT NOT NULL DEFAULT '[]',
            role TEXT NOT NULL DEFAULT ''
        );

        CREATE INDEX IF NOT EXISTS idx_feat_contig_type_pos
            ON features(contig, feature_type, start, end);
        CREATE INDEX IF NOT EXISTS idx_feat_parent
            ON features(parent_id);
        CREATE INDEX IF NOT EXISTS idx_feat_symbol
            ON features(gene_symbol COLLATE NOCASE);
        CREATE INDEX IF NOT EXISTS idx_feat_type
            ON features(feature_type);
        """
    )


def build_builtin_preset_db(species: str, db_path: str | Path) -> Path:
    """Create (or reuse) the curated SQLite preset DB for Mouse (GRCm39) or Rabbit (mOryCun1.1)."""
    sp = str(species or "mouse").strip().lower()
    preset_map = {
        "mouse": ("GRCm39", MOUSE_GRCM39_CHROMS, MOUSE_CURATED_LOCI),
        "rabbit": ("mOryCun1.1", RABBIT_ORYCUN_CHROMS, RABBIT_CURATED_LOCI),
        "cat": ("F.catus_Fca126_mat1.0", CAT_FCA126_CHROMS, CAT_CURATED_LOCI),
        "horse": ("EquCab3.0", HORSE_EQUCAB3_CHROMS, HORSE_CURATED_LOCI),
        "human": ("GRCh38", HUMAN_GRCH38_CHROMS, HUMAN_CURATED_LOCI),
    }
    if sp not in preset_map:
        raise ValueError(f"Unsupported species {species!r}; expected one of {tuple(preset_map)}")

    out = Path(db_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    assembly, chroms, loci = preset_map[sp]

    # Reuse if already built with matching schema & locus count
    if out.exists() and out.stat().st_size > 0:
        try:
            with sqlite3.connect(str(out)) as conn:
                row = conn.execute("SELECT value FROM meta WHERE key='preset_sig'").fetchone()
                expected_sig = f"{SCHEMA_VERSION}:{sp}:{assembly}:{len(loci)}"
                if row and row[0] == expected_sig:
                    return out
        except sqlite3.DatabaseError:
            pass

    tmp = out.with_suffix(".sqlite.tmp")
    if tmp.exists():
        tmp.unlink()

    with sqlite3.connect(str(tmp)) as conn:
        _init_db_schema(conn)
        meta_rows = [
            ("schema_version", SCHEMA_VERSION),
            ("species", sp),
            ("assembly", assembly),
            ("source", "builtin"),
            ("fasta_path", ""),
            ("gff_path", ""),
            ("preset_sig", f"{SCHEMA_VERSION}:{sp}:{assembly}:{len(loci)}"),
        ]
        conn.executemany("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", meta_rows)

        contig_rows = [
            (cname, clen, "chromosome" if _is_primary_chromosome(cname) else "scaffold", idx)
            for idx, (cname, clen) in enumerate(chroms)
        ]
        conn.executemany(
            "INSERT OR REPLACE INTO contigs(name, length, kind, sort_order) VALUES (?, ?, ?, ?)",
            contig_rows,
        )

        feat_rows: list[tuple[Any, ...]] = []
        for (
            sym,
            full_name,
            contig,
            start,
            end,
            strand,
            coupled,
            model_locus,
            organs,
            role,
            n_exons,
        ) in loci:
            gene_id = f"{sp}_{sym}"
            tx_id = f"{gene_id}_t1"
            feat_rows.append(
                (
                    gene_id,
                    None,
                    contig,
                    "gene",
                    start,
                    end,
                    strand,
                    sym,
                    full_name,
                    role,
                    1 if coupled else 0,
                    model_locus,
                    json.dumps(list(organs)),
                    role,
                )
            )
            feat_rows.append(
                (
                    tx_id,
                    gene_id,
                    contig,
                    "mRNA",
                    start,
                    end,
                    strand,
                    sym,
                    f"{sym}-201 (canonical transcript)",
                    f"Canonical mRNA for {sym}",
                    1 if coupled else 0,
                    model_locus,
                    json.dumps(list(organs)),
                    role,
                )
            )
            # Partition gene span into realistic exon + CDS subfeatures
            span = max(300, end - start)
            count = max(1, min(n_exons, 12))
            step = max(120, span // count)
            for i in range(count):
                ex_s = start + i * step
                ex_e = min(end, ex_s + max(90, min(step - 20, 420)))
                if ex_e <= ex_s:
                    ex_e = min(end, ex_s + 90)
                ex_id = f"{tx_id}_ex{i + 1}"
                feat_rows.append(
                    (
                        ex_id,
                        tx_id,
                        contig,
                        "exon",
                        ex_s,
                        ex_e,
                        strand,
                        sym,
                        f"Exon {i + 1}",
                        "",
                        0,
                        None,
                        "[]",
                        "",
                    )
                )
                cds_s = ex_s + (15 if i == 0 and ex_e - ex_s > 60 else 0)
                cds_e = ex_e - (15 if i == count - 1 and ex_e - cds_s > 60 else 0)
                if cds_e > cds_s:
                    feat_rows.append(
                        (
                            f"{tx_id}_cds{i + 1}",
                            tx_id,
                            contig,
                            "CDS",
                            cds_s,
                            cds_e,
                            strand,
                            sym,
                            f"CDS {i + 1}",
                            "",
                            0,
                            None,
                            "[]",
                            "",
                        )
                    )

        conn.executemany(
            """INSERT OR REPLACE INTO features(
                id, parent_id, contig, feature_type, start, end, strand,
                gene_symbol, name, description, coupled_to_model, model_locus, organs_json, role
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            feat_rows,
        )
        conn.commit()

    tmp.replace(out)
    return out


def _parse_gff_attrs(raw: str, is_gtf: bool) -> dict[str, str]:
    attrs: dict[str, str] = {}
    if is_gtf:
        for m in re.finditer(r'([A-Za-z0-9_.-]+)\s+"([^"]*)"', raw):
            attrs[m.group(1)] = m.group(2)
    else:
        for part in raw.split(";"):
            part = part.strip()
            if not part or "=" not in part:
                continue
            k, v = part.split("=", 1)
            attrs[k.strip()] = v.strip()
    return attrs


def build_sqlite_from_gff(
    gff_path: str | Path,
    db_path: str | Path,
    *,
    species: str = "mouse",
    assembly: str | None = None,
    fasta_path: str | Path | None = None,
    fai: dict[str, FaiRecord] | None = None,
) -> Path:
    """Stream a GFF3 / GTF / .gff3.gz file into an indexed SQLite database."""
    gp = Path(gff_path)
    if not gp.exists():
        raise FileNotFoundError(f"Annotation file not found: {gp}")

    out = Path(db_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".sqlite.tmp")
    if tmp.exists():
        tmp.unlink()

    low_name = gp.name.lower()
    is_gz = low_name.endswith(".gz")
    is_gtf = ".gtf" in low_name
    sp = str(species or "mouse").strip().lower()
    loci_map = _species_loci_lookup(sp)

    contig_lengths: dict[str, int] = {}
    if fai:
        for cname, rec in fai.items():
            contig_lengths[cname] = rec.length

    allowed_types = {
        "gene": "gene",
        "pseudogene": "gene",
        "mrna": "mRNA",
        "transcript": "mRNA",
        "lnc_rna": "mRNA",
        "exon": "exon",
        "cds": "CDS",
        "five_prime_utr": "five_prime_UTR",
        "three_prime_utr": "three_prime_UTR",
    }

    opener = gzip.open if is_gz else open
    batch: list[tuple[Any, ...]] = []
    seen_ids: set[str] = set()
    auto_counter = 0

    with sqlite3.connect(str(tmp)) as conn:
        _init_db_schema(conn)

        def _flush_batch() -> None:
            if not batch:
                return
            conn.executemany(
                """INSERT OR REPLACE INTO features(
                    id, parent_id, contig, feature_type, start, end, strand,
                    gene_symbol, name, description, coupled_to_model, model_locus, organs_json, role
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                batch,
            )
            batch.clear()

        with opener(gp, "rt", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if not line:
                    continue
                if line.startswith("##sequence-region"):
                    parts = line.strip().split()
                    if len(parts) >= 4:
                        try:
                            contig_lengths[parts[1]] = max(
                                contig_lengths.get(parts[1], 0), int(parts[3])
                            )
                        except ValueError:
                            pass
                    continue
                if line.startswith("#"):
                    continue
                cols = line.rstrip("\r\n").split("\t")
                if len(cols) < 9:
                    continue
                contig, _src, raw_type, s_str, e_str, _score, strand, _phase, attr_str = cols
                ftype = allowed_types.get(raw_type.lower())
                if ftype is None:
                    continue
                try:
                    start = int(s_str)
                    end = int(e_str)
                except ValueError:
                    continue
                contig_lengths[contig] = max(contig_lengths.get(contig, 0), end)
                attrs = _parse_gff_attrs(attr_str, is_gtf)

                if is_gtf:
                    if ftype == "gene":
                        fid = attrs.get("gene_id") or f"g_{auto_counter}"
                        parent_id = None
                    elif ftype == "mRNA":
                        fid = attrs.get("transcript_id") or f"t_{auto_counter}"
                        parent_id = attrs.get("gene_id")
                    else:
                        auto_counter += 1
                        fid = f"{attrs.get('transcript_id', 'tx')}_{ftype}_{auto_counter}"
                        parent_id = attrs.get("transcript_id") or attrs.get("gene_id")
                    sym = attrs.get("gene_name") or attrs.get("gene") or attrs.get("gene_id") or fid
                    name = attrs.get("transcript_name") or sym
                    desc = attrs.get("description") or ""
                else:
                    fid = attrs.get("ID") or ""
                    if not fid:
                        auto_counter += 1
                        fid = f"{contig}_{ftype}_{start}_{end}_{auto_counter}"
                    parent_raw = attrs.get("Parent") or ""
                    parent_id = parent_raw.split(",")[0].strip() if parent_raw else None
                    sym = attrs.get("gene") or attrs.get("Name") or attrs.get("gene_name") or fid
                    name = attrs.get("Name") or sym
                    desc = attrs.get("description") or attrs.get("product") or ""

                if fid in seen_ids:
                    auto_counter += 1
                    fid = f"{fid}_{auto_counter}"
                seen_ids.add(fid)

                coupled = 0
                model_locus: str | None = None
                organs_json = "[]"
                role = desc
                if ftype in ("gene", "mRNA"):
                    hit = loci_map.get(sym.lower())
                    if hit is not None:
                        coupled = 1 if hit[6] else 0
                        model_locus = hit[7]
                        organs_json = json.dumps(list(hit[8]))
                        role = hit[9] if not desc else f"{hit[9]} ({desc})"

                batch.append(
                    (
                        fid,
                        parent_id,
                        contig,
                        ftype,
                        start,
                        end,
                        strand if strand in ("+", "-") else "+",
                        sym,
                        name,
                        desc,
                        coupled,
                        model_locus,
                        organs_json,
                        role,
                    )
                )
                if len(batch) >= 2000:
                    _flush_batch()

        _flush_batch()

        sorted_contigs = sorted(contig_lengths.items(), key=lambda kv: _contig_sort_key(kv[0]))
        conn.executemany(
            "INSERT OR REPLACE INTO contigs(name, length, kind, sort_order) VALUES (?, ?, ?, ?)",
            [
                (cname, clen, "chromosome" if _is_primary_chromosome(cname) else "scaffold", idx)
                for idx, (cname, clen) in enumerate(sorted_contigs)
            ],
        )

        meta_rows = [
            ("schema_version", SCHEMA_VERSION),
            ("species", sp),
            (
                "assembly",
                assembly or gp.stem.replace(".gff3", "").replace(".gff", "").replace(".gtf", ""),
            ),
            ("source", "local"),
            ("fasta_path", str(Path(fasta_path).resolve()) if fasta_path else ""),
            ("gff_path", str(gp.resolve())),
        ]
        conn.executemany("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", meta_rows)
        conn.commit()

    tmp.replace(out)
    return out


# ---------------------------------------------------------------------------
# Indexed Reference Genome Query Engine
# ---------------------------------------------------------------------------


class ReferenceGenomeIndex:
    """Thread-safe query interface over a single SQLite-indexed reference genome."""

    def __init__(self, db_path: str | Path, fasta_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path)
        self.fasta_path = Path(fasta_path) if fasta_path else None
        self._fai: dict[str, FaiRecord] | None = None
        self._lock = threading.RLock()
        self.patches: list[GenomePatch] = []

        if self.fasta_path is None:
            meta = self._read_meta()
            fp = meta.get("fasta_path", "")
            if fp:
                self.fasta_path = Path(fp)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _read_meta(self) -> dict[str, str]:
        with self._connect() as conn:
            return {r["key"]: r["value"] for r in conn.execute("SELECT key, value FROM meta")}

    def _ensure_fai(self) -> dict[str, FaiRecord] | None:
        if self.fasta_path is None or not self.fasta_path.exists():
            return None
        with self._lock:
            if self._fai is None:
                self._fai = index_fasta(self.fasta_path)
            return self._fai

    def status(self) -> dict[str, Any]:
        with self._connect() as conn:
            meta = {r["key"]: r["value"] for r in conn.execute("SELECT key, value FROM meta")}
            chrom_count = conn.execute(
                "SELECT COUNT(*) FROM contigs WHERE kind='chromosome'"
            ).fetchone()[0]
            scaffold_count = conn.execute(
                "SELECT COUNT(*) FROM contigs WHERE kind='scaffold'"
            ).fetchone()[0]
            gene_count = conn.execute(
                "SELECT COUNT(*) FROM features WHERE feature_type='gene'"
            ).fetchone()[0]
            coupled_count = conn.execute(
                "SELECT COUNT(*) FROM features WHERE feature_type='gene' AND coupled_to_model=1"
            ).fetchone()[0]
        return {
            "species": meta.get("species", "mouse"),
            "assembly": meta.get("assembly", "unknown"),
            "source": meta.get("source", "builtin"),
            "fasta_loaded": bool(self.fasta_path and self.fasta_path.exists()),
            "fasta_path": str(self.fasta_path) if self.fasta_path else "",
            "gff_path": meta.get("gff_path", ""),
            "chromosome_count": int(chrom_count),
            "scaffold_count": int(scaffold_count),
            "gene_count": int(gene_count),
            "coupled_gene_count": int(coupled_count),
            "patch_count": len(self.patches),
            "patches": [p.to_dict() for p in self.patches],
        }

    def _contig_gene_count(self, conn: sqlite3.Connection, contig: str) -> int:
        row = conn.execute(
            "SELECT COUNT(*) FROM features WHERE contig=? AND feature_type='gene'",
            (contig,),
        ).fetchone()
        return int(row[0]) if row else 0

    def _compute_gene_path(
        self, conn: sqlite3.Connection, contig: str, start: int, gene_id: str
    ) -> list[str]:
        crow = conn.execute("SELECT kind FROM contigs WHERE name=?", (contig,)).fetchone()
        kind = (
            crow["kind"]
            if crow
            else ("chromosome" if _is_primary_chromosome(contig) else "scaffold")
        )
        path = ["root"]
        if kind == "scaffold":
            path.append("scaffolds")
        path.append(f"chrom:{contig}")
        if self._contig_gene_count(conn, contig) > BIN_THRESHOLD_GENES:
            b_idx = max(0, (int(start) - 1) // BIN_SIZE_BP)
            b_start = b_idx * BIN_SIZE_BP + 1
            b_end = (b_idx + 1) * BIN_SIZE_BP
            path.append(f"bin:{contig}:{b_start}:{b_end}")
        path.append(f"gene:{gene_id}")
        return path

    def _feature_row_to_node(
        self,
        conn: sqlite3.Connection,
        row: sqlite3.Row,
        *,
        include_path: bool = False,
        include_counts: bool = False,
    ) -> dict[str, Any]:
        ftype = row["feature_type"]
        fid = row["id"]
        if ftype == "gene":
            nid = f"gene:{fid}"
            kind = "gene"
            label = row["gene_symbol"] or row["name"] or fid
            child_cnt = conn.execute(
                "SELECT COUNT(*) FROM features WHERE parent_id=?", (fid,)
            ).fetchone()[0]
        elif ftype == "mRNA":
            nid = f"tx:{fid}"
            kind = "transcript"
            label = row["name"] or fid
            child_cnt = conn.execute(
                "SELECT COUNT(*) FROM features WHERE parent_id=?", (fid,)
            ).fetchone()[0]
        else:
            nid = f"sub:{fid}"
            kind = ftype
            label = row["name"] or f"{ftype} ({row['start']:,}-{row['end']:,})"
            child_cnt = 0

        try:
            organs = json.loads(row["organs_json"] or "[]")
        except json.JSONDecodeError:
            organs = []

        node: dict[str, Any] = {
            "id": nid,
            "feature_id": fid,
            "label": label,
            "symbol": row["gene_symbol"] or label,
            "name": row["name"] or label,
            "kind": kind,
            "has_children": bool(child_cnt > 0),
            "count": int(child_cnt),
            "contig": row["contig"],
            "start": int(row["start"]),
            "end": int(row["end"]),
            "strand": row["strand"] or "+",
            "coupled_to_model": bool(row["coupled_to_model"]),
            "model_locus": row["model_locus"],
            "organs": organs,
            "role": row["role"] or row["description"] or "",
        }
        if include_path and ftype == "gene":
            node["path_ids"] = self._compute_gene_path(conn, row["contig"], int(row["start"]), fid)
        if include_counts and ftype == "gene":
            tx_rows = conn.execute(
                "SELECT id FROM features WHERE parent_id=? AND feature_type='mRNA'", (fid,)
            ).fetchall()
            tx_ids = [r["id"] for r in tx_rows]
            exon_count = 0
            if tx_ids:
                qmarks = ",".join("?" for _ in tx_ids)
                exon_count = conn.execute(
                    f"SELECT COUNT(*) FROM features WHERE parent_id IN ({qmarks}) "
                    "AND feature_type='exon'",
                    tx_ids,
                ).fetchone()[0]
            node["transcript_count"] = len(tx_ids)
            node["exon_count"] = int(exon_count)
        return node

    def get_tree_children(self, node_id: str = "root") -> dict[str, Any]:
        nid = str(node_id or "root").strip()
        with self._connect() as conn:
            if nid == "root":
                chroms = conn.execute(
                    "SELECT name, length FROM contigs WHERE kind='chromosome' ORDER BY "
                    "sort_order ASC"
                ).fetchall()
                counts = {
                    r["contig"]: int(r["cnt"])
                    for r in conn.execute(
                        "SELECT contig, COUNT(*) AS cnt FROM features WHERE feature_type='gene' "
                        "GROUP BY contig"
                    )
                }
                coupled_counts = {
                    r["contig"]: int(r["cnt"])
                    for r in conn.execute(
                        "SELECT contig, COUNT(*) AS cnt FROM features WHERE feature_type='gene' "
                        "AND coupled_to_model=1 GROUP BY contig"
                    )
                }
                children: list[dict[str, Any]] = []
                for c in chroms:
                    cname = c["name"]
                    gcnt = counts.get(cname, 0)
                    children.append(
                        {
                            "id": f"chrom:{cname}",
                            "label": cname,
                            "kind": "chromosome",
                            "has_children": gcnt > 0,
                            "count": gcnt,
                            "coupled_count": coupled_counts.get(cname, 0),
                            "contig": cname,
                            "start": 1,
                            "end": int(c["length"]),
                            "length": int(c["length"]),
                            "coupled_to_model": coupled_counts.get(cname, 0) > 0,
                            "organs": [],
                            "role": f"{int(c['length']) / 1e6:.1f} Mb · {gcnt} annotated loci",
                        }
                    )
                scaff_cnt = conn.execute(
                    "SELECT COUNT(*) FROM contigs WHERE kind='scaffold'"
                ).fetchone()[0]
                if scaff_cnt > 0:
                    children.append(
                        {
                            "id": "scaffolds",
                            "label": f"Unplaced Scaffolds ({scaff_cnt})",
                            "kind": "folder",
                            "has_children": True,
                            "count": int(scaff_cnt),
                            "contig": None,
                            "start": None,
                            "end": None,
                            "coupled_to_model": False,
                            "organs": [],
                            "role": "Unplaced assembly scaffolds",
                        }
                    )
                return {"node_id": nid, "children": children}

            if nid == "scaffolds":
                scaffs = conn.execute(
                    "SELECT name, length FROM contigs WHERE kind='scaffold' ORDER BY sort_order ASC"
                ).fetchall()
                counts = {
                    r["contig"]: int(r["cnt"])
                    for r in conn.execute(
                        "SELECT contig, COUNT(*) AS cnt FROM features WHERE feature_type='gene' "
                        "GROUP BY contig"
                    )
                }
                children = [
                    {
                        "id": f"chrom:{s['name']}",
                        "label": s["name"],
                        "kind": "scaffold",
                        "has_children": counts.get(s["name"], 0) > 0,
                        "count": counts.get(s["name"], 0),
                        "contig": s["name"],
                        "start": 1,
                        "end": int(s["length"]),
                        "length": int(s["length"]),
                        "coupled_to_model": False,
                        "organs": [],
                        "role": f"{int(s['length']):,} bp scaffold",
                    }
                    for s in scaffs
                ]
                return {"node_id": nid, "children": children}

            if nid.startswith("chrom:"):
                contig = nid[len("chrom:") :]
                total_genes = self._contig_gene_count(conn, contig)
                if total_genes > BIN_THRESHOLD_GENES:
                    # Group into 10 Mb window bins
                    bin_rows = conn.execute(
                        """SELECT ((start - 1) / ?) AS bidx, COUNT(*) AS cnt,
                                  SUM(coupled_to_model) AS ccnt
                           FROM features
                           WHERE contig=? AND feature_type='gene'
                           GROUP BY bidx
                           ORDER BY bidx ASC""",
                        (BIN_SIZE_BP, contig),
                    ).fetchall()
                    children = []
                    for br in bin_rows:
                        bidx = int(br["bidx"])
                        bs = bidx * BIN_SIZE_BP + 1
                        be = (bidx + 1) * BIN_SIZE_BP
                        children.append(
                            {
                                "id": f"bin:{contig}:{bs}:{be}",
                                "label": f"{bidx * 10}–{(bidx + 1) * 10} Mb",
                                "kind": "bin",
                                "has_children": True,
                                "count": int(br["cnt"]),
                                "contig": contig,
                                "start": bs,
                                "end": be,
                                "coupled_to_model": bool(br["ccnt"] and int(br["ccnt"]) > 0),
                                "organs": [],
                                "role": f"{int(br['cnt'])} genes in {contig}:{bs:,}-{be:,}",
                            }
                        )
                    return {"node_id": nid, "children": children}

                rows = conn.execute(
                    """SELECT * FROM features
                       WHERE contig=? AND feature_type='gene'
                       ORDER BY start ASC, gene_symbol ASC""",
                    (contig,),
                ).fetchall()
                return {
                    "node_id": nid,
                    "children": [
                        self._feature_row_to_node(conn, r, include_counts=True) for r in rows
                    ],
                }

            if nid.startswith("bin:"):
                parts = nid.split(":")
                if len(parts) != 4:
                    raise ValueError(f"Malformed bin node_id: {nid!r}")
                _, contig, bs_s, be_s = parts
                bs, be = int(bs_s), int(be_s)
                rows = conn.execute(
                    """SELECT * FROM features
                       WHERE contig=? AND feature_type='gene' AND start >= ? AND start <= ?
                       ORDER BY start ASC, gene_symbol ASC""",
                    (contig, bs, be),
                ).fetchall()
                return {
                    "node_id": nid,
                    "children": [
                        self._feature_row_to_node(conn, r, include_counts=True) for r in rows
                    ],
                }

            if nid.startswith("gene:"):
                fid = nid[len("gene:") :]
                rows = conn.execute(
                    """SELECT * FROM features
                       WHERE parent_id=?
                       ORDER BY CASE feature_type
                           WHEN 'mRNA' THEN 0 WHEN 'exon' THEN 1 ELSE 2 END, start ASC""",
                    (fid,),
                ).fetchall()
                return {
                    "node_id": nid,
                    "children": [self._feature_row_to_node(conn, r) for r in rows],
                }

            if nid.startswith("tx:"):
                fid = nid[len("tx:") :]
                rows = conn.execute(
                    """SELECT * FROM features
                       WHERE parent_id=?
                       ORDER BY start ASC,
                           CASE feature_type WHEN 'exon' THEN 0 WHEN 'CDS' THEN 1 ELSE 2 END""",
                    (fid,),
                ).fetchall()
                return {
                    "node_id": nid,
                    "children": [self._feature_row_to_node(conn, r) for r in rows],
                }

            raise ValueError(f"Unknown tree node_id: {nid!r}")

    def search(self, query: str, *, limit: int = 50) -> dict[str, Any]:
        q = str(query or "").strip()
        if not q:
            return {"query": q, "mode": "empty", "results": []}

        # 1. Check coordinate query: e.g. chr4:1200000-1250000 or 4:1,200,000-1,250,000
        coord_m = re.match(
            r"^(chr)?([0-9A-Za-z_.-]+)\s*:\s*([0-9,]+)\s*-\s*([0-9,]+)$", q, re.IGNORECASE
        )
        with self._connect() as conn:
            if coord_m:
                prefix, cbody, s_s, e_s = coord_m.groups()
                s_val = int(s_s.replace(",", ""))
                e_val = int(e_s.replace(",", ""))
                if e_val < s_val:
                    s_val, e_val = e_val, s_val
                cand_contigs = [f"chr{cbody}" if prefix else cbody, f"chr{cbody}", cbody]
                contig = cand_contigs[0]
                for cc in cand_contigs:
                    hit = conn.execute(
                        "SELECT name FROM contigs WHERE LOWER(name)=LOWER(?)", (cc,)
                    ).fetchone()
                    if hit:
                        contig = hit["name"]
                        break
                rows = conn.execute(
                    """SELECT * FROM features
                       WHERE contig=? AND feature_type='gene' AND end >= ? AND start <= ?
                       ORDER BY coupled_to_model DESC, start ASC
                       LIMIT ?""",
                    (contig, s_val, e_val, limit),
                ).fetchall()
                results = [
                    self._feature_row_to_node(conn, r, include_path=True, include_counts=True)
                    for r in rows
                ]
                return {
                    "query": q,
                    "mode": "coordinates",
                    "region": {"contig": contig, "start": s_val, "end": e_val},
                    "results": results,
                }

            # 2. Check if query matches an organ/region name
            q_norm = re.sub(r"[\s\-/]+", "_", q.lower())
            organ_tag = _REGION_ALIASES.get(q_norm)

            like = f"%{q}%"
            if organ_tag:
                rows = conn.execute(
                    """SELECT * FROM features
                       WHERE feature_type='gene' AND (
                           organs_json LIKE ? OR gene_symbol LIKE ? OR name LIKE ? OR role LIKE ?
                       )
                       ORDER BY coupled_to_model DESC,
                                CASE WHEN LOWER(gene_symbol)=LOWER(?) THEN 0 ELSE 1 END,
                                gene_symbol ASC
                       LIMIT ?""",
                    (f'%"{organ_tag}"%', like, like, like, q, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """SELECT * FROM features
                       WHERE feature_type='gene' AND (
                           gene_symbol LIKE ?
                               OR name LIKE ? OR id LIKE ? OR role LIKE ? OR organs_json LIKE ?
                       )
                       ORDER BY CASE WHEN LOWER(gene_symbol)=LOWER(?) THEN 0 ELSE 1 END,
                                coupled_to_model DESC,
                                gene_symbol ASC
                       LIMIT ?""",
                    (like, like, like, like, like, q, limit),
                ).fetchall()

            results = [
                self._feature_row_to_node(conn, r, include_path=True, include_counts=True)
                for r in rows
            ]
            return {"query": q, "mode": "text", "results": results}

    def get_organ_loci(self, region: str) -> dict[str, Any]:
        norm = normalize_organ_region(region)
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT * FROM features
                   WHERE feature_type='gene' AND organs_json LIKE ?
                   ORDER BY coupled_to_model DESC, gene_symbol ASC""",
                (f'%"{norm}"%',),
            ).fetchall()
            loci = [
                self._feature_row_to_node(conn, r, include_path=True, include_counts=True)
                for r in rows
            ]
        return {
            "region": norm,
            "region_label": ORGAN_REGION_LABELS[norm],
            "count": len(loci),
            "coupled_count": sum(1 for loc in loci if loc["coupled_to_model"]),
            "reference_count": sum(1 for loc in loci if not loc["coupled_to_model"]),
            "loci": loci,
        }

    def get_slice(
        self, contig: str, start: int, end: int, *, max_bp: int = 20_000
    ) -> dict[str, Any]:
        s = max(1, int(start))
        e = max(s, int(end))
        truncated = False
        eff_end = e
        if e - s + 1 > max_bp:
            eff_end = s + max_bp - 1
            truncated = True

        with self._connect() as conn:
            overlapping = conn.execute(
                """SELECT * FROM features
                   WHERE contig=? AND feature_type='gene' AND end >= ? AND start <= ?
                   ORDER BY start ASC LIMIT 20""",
                (contig, s, e),
            ).fetchall()
            genes = [self._feature_row_to_node(conn, r, include_counts=True) for r in overlapping]

        fai = self._ensure_fai()
        if fai is not None and self.fasta_path is not None:
            raw_seq = read_fasta_slice(self.fasta_path, contig, s, eff_end, fai=fai)
            patched_seq, applied = apply_patches_to_slice(contig, s, eff_end, raw_seq, self.patches)
            return {
                "contig": contig,
                "start": s,
                "end": eff_end,
                "requested_end": e,
                "truncated": truncated,
                "has_sequence": True,
                "sequence": patched_seq,
                "length": len(patched_seq),
                "applied_patches": applied,
                "overlapping_genes": genes,
            }

        # Built-in preset (no multi-GB FASTA on disk): return coordinate summary + any matching
        # patches
        _, applied = apply_patches_to_slice(contig, s, eff_end, "", self.patches)
        return {
            "contig": contig,
            "start": s,
            "end": eff_end,
            "requested_end": e,
            "truncated": truncated,
            "has_sequence": False,
            "sequence": "",
            "length": e - s + 1,
            "note": (
                "Built-in coordinate index preset (no local multi-GB FASTA loaded). "
                "Load a local reference .fa/.fna + .gff3 to slice exact genomic base pairs."
            ),
            "applied_patches": applied,
            "overlapping_genes": genes,
        }

    def add_patch(
        self,
        *,
        contig: str,
        start: int,
        end: int,
        ref_seq: str = "",
        alt_seq: str = "",
        gene_symbol: str = "",
        note: str = "",
    ) -> GenomePatch:
        s = int(start)
        e = int(end)
        if s < 1 or e < s:
            raise ValueError(f"Invalid patch coordinates: {s}-{e}")
        patch = GenomePatch(
            id=f"patch_{uuid.uuid4().hex[:8]}",
            contig=str(contig).strip(),
            start=s,
            end=e,
            ref_seq=str(ref_seq or "").strip().upper(),
            alt_seq=str(alt_seq or "").strip().upper(),
            gene_symbol=str(gene_symbol or "").strip(),
            note=str(note or "").strip(),
        )
        with self._lock:
            self.patches.append(patch)
        return patch

    def clear_patches(self, patch_id: str | None = None) -> int:
        with self._lock:
            if patch_id:
                before = len(self.patches)
                self.patches = [p for p in self.patches if p.id != patch_id]
                return before - len(self.patches)
            n = len(self.patches)
            self.patches.clear()
            return n


class GenomeIndexManager:
    """Manages active ReferenceGenomeIndex instances per species ('mouse', 'rabbit')."""

    def __init__(self, cache_dir: str | Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._active: dict[str, ReferenceGenomeIndex] = {}

    def _norm_species(self, species: str) -> str:
        sp = str(species or "mouse").strip().lower()
        if sp not in ("mouse", "rabbit", "cat", "horse", "human"):
            raise ValueError(f"Unsupported species {species!r}; expected 'mouse', 'rabbit', 'cat', 'horse', or 'human'")
        return sp

    def get(self, species: str = "mouse") -> ReferenceGenomeIndex:
        sp = self._norm_species(species)
        with self._lock:
            idx = self._active.get(sp)
            if idx is None:
                db_path = build_builtin_preset_db(sp, self.cache_dir / f"builtin_{sp}_v1.sqlite")
                idx = ReferenceGenomeIndex(db_path)
                self._active[sp] = idx
            return idx

    def load_builtin(self, species: str = "mouse") -> ReferenceGenomeIndex:
        sp = self._norm_species(species)
        with self._lock:
            db_path = build_builtin_preset_db(sp, self.cache_dir / f"builtin_{sp}_v1.sqlite")
            idx = ReferenceGenomeIndex(db_path)
            self._active[sp] = idx
            return idx

    def load_local(
        self,
        *,
        species: str,
        gff_path: str | Path,
        fasta_path: str | Path | None = None,
        assembly: str | None = None,
    ) -> ReferenceGenomeIndex:
        sp = self._norm_species(species)
        gp = Path(gff_path).expanduser().resolve()
        if not gp.exists():
            raise FileNotFoundError(f"GFF3/GTF file not found: {gp}")

        fp: Path | None = None
        fai: dict[str, FaiRecord] | None = None
        if fasta_path:
            fp = Path(fasta_path).expanduser().resolve()
            if not fp.exists():
                raise FileNotFoundError(f"FASTA file not found: {fp}")
            fai = index_fasta(fp)

        key_raw = f"{sp}|{gp}|{gp.stat().st_mtime_ns}|{fp or ''}"
        digest = hashlib.sha256(key_raw.encode("utf-8")).hexdigest()[:16]
        db_path = self.cache_dir / f"local_{sp}_{digest}.sqlite"
        if not db_path.exists():
            build_sqlite_from_gff(
                gp, db_path, species=sp, assembly=assembly, fasta_path=fp, fai=fai
            )

        idx = ReferenceGenomeIndex(db_path, fasta_path=fp)
        with self._lock:
            self._active[sp] = idx
        return idx

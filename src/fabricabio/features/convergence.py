"""Orthologous gene-family convergence index for trait-to-gene resolution.

Implements v1 of FabricaBio's genome-compiler convergence primitive:

    trait -> independent lineages -> orthologous gene-family intersection -> ranked candidates

Core design principles:
- Operates on orthologous gene families (precomputed NCBI Orthologs), not raw genomes or
  codons. Each organism is represented as a binary membership vector over orthologous families.
- Supports pairwise set operations: conserved core (AND) and symmetric difference (XOR), with
  explicit warnings when closely related species make naive two-species diffs noisy.
- Controls for phylogenetic confounding using the NCBI Taxonomy tree: if trait-positive
  species collapse into a single clade (e.g. one taxonomic order), shared families reflect
  common ancestry rather than independent convergence and resolution is refused.
- Enforces honest three-way resolution:
    1. KNOWN_GENE_SET -- curated, experimentally characterized gene set (explicit provenance).
    2. CONVERGENCE_CANDIDATE -- statistically supported multi-clade orthology convergence.
    3. UNRESOLVED -- no statistically supported family-level convergence (e.g., sequence-level
       substitution convergence in a conserved gene, non-homologous functional convergence, or
       phylogenetic confounding).

Codon usage tables and recoding are intentionally out of scope for v1; CodonUsageProfile
provides a non-blocking extension point for v2 chassis compatibility checks.
"""

from __future__ import annotations

import gzip
import json
import math
import os
import sqlite3
import tarfile
import urllib.request
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

import numpy as np

SCHEMA_VERSION = "1.0"
DEFAULT_ORTHOLOGY_DIR = Path(
    os.environ.get("FABRICABIO_ORTHOLOGY_DIR", "/workspace/fabricabio_data/orthology/ncbi")
)

NCBI_ORTHOLOGY_URLS: dict[str, str] = {
    "gene_orthologs.gz": "https://ftp.ncbi.nlm.nih.gov/gene/DATA/gene_orthologs.gz",
    "Homo_sapiens.gene_info.gz": (
        "https://ftp.ncbi.nlm.nih.gov/gene/DATA/GENE_INFO/Mammalia/Homo_sapiens.gene_info.gz"
    ),
    "Danio_rerio.gene_info.gz": (
        "https://ftp.ncbi.nlm.nih.gov/gene/DATA/GENE_INFO/"
        "Non-mammalian_vertebrates/Danio_rerio.gene_info.gz"
    ),
    "taxdump.tar.gz": "https://ftp.ncbi.nlm.nih.gov/pub/taxonomy/taxdump.tar.gz",
}

# Vertebrata root tax_id and default NCBI Orthologs anchor taxa within Vertebrata
VERTEBRATA_TAX_ID = 7742
VERTEBRATE_ANCHOR_TAX_IDS: tuple[int, ...] = (9606, 7955)  # Homo sapiens, Danio rerio


class ResolutionStatus(StrEnum):
    """Explicit three-way resolution outcome for trait-to-gene queries."""

    KNOWN_GENE_SET = "known_gene_set"
    CONVERGENCE_CANDIDATE = "convergence_candidate"
    UNRESOLVED = "unresolved"


class ConfidenceLevel(StrEnum):
    """Qualitative confidence tier paired with resolution status."""

    HIGH = "high"
    MODERATE = "moderate"
    LOW = "low"
    NONE = "none"


class ConvergenceMode(StrEnum):
    """Direction of gene-family presence/absence convergence to evaluate."""

    PRESENCE = "presence"
    ABSENCE = "absence"
    BOTH = "both"


@dataclass(frozen=True)
class CodonUsageProfile:
    """v2 extension hook for per-organism codon usage tables and GC bias.

    Out of scope for v1 orthology convergence, kept as a lightweight schema so
    downstream codon-recoding and chassis-compatibility layers can attach cleanly
    without changing the v1 API.
    """

    tax_id: int
    gc_content: float | None = None
    codon_frequencies: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class TaxonInfo:
    """Taxonomic metadata and root-to-leaf NCBI lineage for one organism."""

    tax_id: int
    scientific_name: str
    lineage: tuple[int, ...]
    rank_names: dict[str, str] = field(default_factory=dict)
    codon_profile: CodonUsageProfile | None = None

    def clade_at_rank(self, rank: str = "order") -> str:
        """Return clade label at the requested taxonomic rank, with safe fallback."""
        if rank in self.rank_names:
            return self.rank_names[rank]
        for fallback in ("superorder", "class", "phylum", "family"):
            if fallback in self.rank_names:
                return self.rank_names[fallback]
        return f"tax:{self.tax_id}"


@dataclass(frozen=True)
class GeneFamily:
    """An orthologous gene family anchored in a reference taxon."""

    family_id: str
    anchor_tax_id: int
    anchor_gene_id: int
    symbol: str
    description: str


@dataclass(frozen=True)
class KnownTraitRecord:
    """Curated, experimentally characterized gene set for a trait."""

    trait: str
    genes: tuple[str, ...]
    mechanism: str
    provenance: str
    notes: str = ""


# Curated registry kept strictly separate from blind orthology inference.
KNOWN_TRAIT_GENE_SETS: dict[str, KnownTraitRecord] = {
    "echolocation_prestin": KnownTraitRecord(
        trait="echolocation_prestin",
        genes=("SLC26A5", "TMC1", "KCNQ4", "CDH23", "PCDH15", "OTOF"),
        mechanism="parallel_amino_acid_substitution",
        provenance=(
            "Li et al. (2010) Current Biology 20:R55-R56; Liu et al. (2010) "
            "Current Biology 20:R53-R54; Parker et al. (2013) Nature 502:228-231"
        ),
        notes=(
            "Known convergence is at the sequence/substitution level in conserved mammalian "
            "auditory genes, not gene-family presence/absence."
        ),
    ),
    "enamel_biomineralization": KnownTraitRecord(
        trait="enamel_biomineralization",
        genes=("ENAM", "AMBN", "AMELX", "MMP20", "DSPP", "ODAM", "AMTN", "ACP4"),
        mechanism="gene_family_presence_and_convergent_loss",
        provenance=(
            "Meredith et al. (2014) Science 346:1254390; Sire et al. (2008) "
            "Cells Tissues Organs 186:25-48"
        ),
        notes=(
            "Enamel and dentin matrix families conserved across toothed vertebrates and "
            "independently lost or pseudogenized in birds, turtles, baleen whales, and pangolins."
        ),
    ),
}


@dataclass(frozen=True)
class SetDiffResult:
    """Pairwise orthologous gene-family set comparison (AND / XOR) between two species."""

    species_a: int
    species_b: int
    name_a: str
    name_b: str
    shared_core_count: int
    only_in_a_count: int
    only_in_b_count: int
    symmetric_difference_count: int
    jaccard_similarity: float
    phylogenetic_distance: float
    lca_tax_id: int
    lca_name: str
    shared_core: tuple[str, ...]
    only_in_a: tuple[str, ...]
    only_in_b: tuple[str, ...]
    symmetric_difference: tuple[str, ...]
    warning: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PhylogenyAssessment:
    """Assessment of taxonomic independence across trait-positive lineages."""

    n_trait_species: int
    n_independent_clades: int
    clade_rank: str
    clade_labels: tuple[str, ...]
    species_per_clade: dict[str, int]
    mean_pairwise_phylo_distance: float
    min_inter_clade_distance: float
    is_phylogenetically_confounded: bool
    confounding_reason: str | None
    confidence_multiplier: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CandidateFamily:
    """One ranked orthologous gene-family candidate from a convergence query."""

    family_id: str
    symbol: str
    description: str
    direction: Literal["presence", "absence"]
    trait_present: int
    trait_total: int
    background_present: int
    background_total: int
    clades_supporting: int
    total_independent_clades: int
    clade_balanced_trait_rate: float
    background_rate: float
    clade_balanced_delta: float
    enrichment_ratio: float
    fisher_p_value: float
    bh_fdr: float
    convergence_score: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ConvergenceQueryResult:
    """Full structured output of a trait-to-gene convergence query."""

    trait: str
    mode: ConvergenceMode
    status: ResolutionStatus
    confidence: ConfidenceLevel
    phylogeny: PhylogenyAssessment
    candidates: tuple[CandidateFamily, ...]
    known_genes: tuple[str, ...]
    explanation: str
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "trait": self.trait,
            "mode": self.mode.value,
            "status": self.status.value,
            "confidence": self.confidence.value,
            "phylogeny": self.phylogeny.to_dict(),
            "candidates": [c.to_dict() for c in self.candidates],
            "known_genes": list(self.known_genes),
            "explanation": self.explanation,
            "diagnostics": self.diagnostics,
        }


# ---------------------------------------------------------------------------
# Resumable downloader & NCBI Orthologs SQLite builder
# ---------------------------------------------------------------------------


def _download_file_resumable(url: str, dest: Path, timeout: int = 60) -> Path:
    """Download url to dest using HTTP Range resume when supported."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    remote_size: int | None = None
    try:
        head_req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(head_req, timeout=timeout) as resp:
            cl = resp.headers.get("Content-Length")
            if cl and cl.isdigit():
                remote_size = int(cl)
    except Exception:
        remote_size = None

    if dest.exists() and remote_size is not None and dest.stat().st_size == remote_size:
        return dest
    if dest.exists() and remote_size is None and dest.stat().st_size > 0:
        return dest

    part = dest.with_suffix(dest.suffix + ".part")
    existing = part.stat().st_size if part.exists() else 0
    headers: dict[str, str] = {}
    mode = "wb"
    if existing > 0 and (remote_size is None or existing < remote_size):
        headers["Range"] = f"bytes={existing}-"
        mode = "ab"

    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if mode == "ab" and resp.status != 206:
            mode = "wb"
        with open(part, mode) as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)

    part.replace(dest)
    return dest


def download_ncbi_orthology(
    cache_dir: Path | str = DEFAULT_ORTHOLOGY_DIR,
    *,
    timeout: int = 60,
) -> dict[str, Path]:
    """Download and extract NCBI Orthologs + Taxonomy files into a durable folder.

    Re-runnable and resumable: already-complete files are left untouched and
    partially downloaded .part files resume via HTTP Range requests.
    """
    target_dir = Path(cache_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for filename, url in NCBI_ORTHOLOGY_URLS.items():
        paths[filename] = _download_file_resumable(url, target_dir / filename, timeout=timeout)

    nodes_path = target_dir / "nodes.dmp"
    names_path = target_dir / "names.dmp"
    if not (nodes_path.exists() and names_path.exists()):
        with tarfile.open(paths["taxdump.tar.gz"], "r:gz") as tf:
            for member_name in ("nodes.dmp", "names.dmp"):
                member = tf.getmember(member_name)
                extracted = tf.extractfile(member)
                if extracted is None:
                    continue
                with open(target_dir / member_name, "wb") as out:
                    while True:
                        buf = extracted.read(1024 * 1024)
                        if not buf:
                            break
                        out.write(buf)
    paths["nodes.dmp"] = nodes_path
    paths["names.dmp"] = names_path
    return paths


def _load_ncbi_taxonomy(
    nodes_path: Path,
    names_path: Path,
    target_tax_ids: set[int],
) -> tuple[dict[int, TaxonInfo], dict[int, str]]:
    """Load parent/rank/scientific names for target_tax_ids and their ancestors."""
    parent_of: dict[int, int] = {}
    rank_of: dict[int, str] = {}
    with open(nodes_path, encoding="utf-8") as fh:
        for line in fh:
            parts = line.split("\t|\t", 3)
            tid = int(parts[0].strip())
            parent_of[tid] = int(parts[1].strip())
            rank_of[tid] = parts[2].strip()

    needed_ids: set[int] = set()
    lineages: dict[int, tuple[int, ...]] = {}
    for tid in target_tax_ids:
        if tid not in parent_of:
            continue
        chain: list[int] = []
        cur = tid
        seen: set[int] = set()
        while cur not in seen:
            seen.add(cur)
            chain.append(cur)
            needed_ids.add(cur)
            nxt = parent_of.get(cur, cur)
            if nxt == cur:
                break
            cur = nxt
        chain.reverse()
        lineages[tid] = tuple(chain)

    sci_names: dict[int, str] = {}
    with open(names_path, encoding="utf-8") as fh:
        for line in fh:
            if "scientific name" not in line:
                continue
            parts = [p.strip() for p in line.split("|")]
            if len(parts) >= 4 and parts[3] == "scientific name":
                tid = int(parts[0])
                if tid in needed_ids:
                    sci_names[tid] = parts[1]

    taxa: dict[int, TaxonInfo] = {}
    for tid, chain in lineages.items():
        rank_names: dict[str, str] = {}
        for anc in chain:
            rk = rank_of.get(anc, "no rank")
            if rk != "no rank" and anc in sci_names:
                rank_names[rk] = sci_names[anc]
        taxa[tid] = TaxonInfo(
            tax_id=tid,
            scientific_name=sci_names.get(tid, f"tax:{tid}"),
            lineage=chain,
            rank_names=rank_names,
        )
    return taxa, sci_names


def _load_gene_info_symbols(path: Path) -> dict[int, tuple[str, str]]:
    """Parse NCBI *.gene_info.gz into {gene_id: (symbol, description)}."""
    out: dict[int, tuple[str, str]] = {}
    if not path.exists():
        return out
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        fh.readline()
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 9:
                out[int(parts[1])] = (parts[2], parts[8])
    return out


def build_orthology_sqlite(
    raw_dir: Path | str,
    db_path: Path | str,
    *,
    anchor_tax_ids: Sequence[int] = VERTEBRATE_ANCHOR_TAX_IDS,
    root_clade_tax_id: int | None = VERTEBRATA_TAX_ID,
    tax_ids_filter: Iterable[int] | None = None,
) -> dict[str, Any]:
    """Compile a clade-scoped SQLite convergence index from NCBI Orthologs files."""
    raw = Path(raw_dir)
    db = Path(db_path)
    db.parent.mkdir(parents=True, exist_ok=True)
    anchors = {int(t) for t in anchor_tax_ids}
    explicit_taxa = {int(t) for t in tax_ids_filter} if tax_ids_filter is not None else None

    gene_annotations: dict[tuple[int, int], tuple[str, str]] = {}
    for anchor_tid, fname in (
        (9606, "Homo_sapiens.gene_info.gz"),
        (7955, "Danio_rerio.gene_info.gz"),
    ):
        if anchor_tid in anchors:
            for gid, sym_desc in _load_gene_info_symbols(raw / fname).items():
                gene_annotations[(anchor_tid, gid)] = sym_desc

    orth_path = raw / "gene_orthologs.gz"
    family_members: dict[tuple[int, int], set[int]] = defaultdict(set)
    observed_taxa: set[int] = set()
    with gzip.open(orth_path, "rt", encoding="utf-8") as fh:
        fh.readline()
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                continue
            t1 = int(parts[0])
            if t1 not in anchors:
                continue
            t2 = int(parts[3])
            if explicit_taxa is not None and t2 not in explicit_taxa:
                continue
            g1 = int(parts[1])
            family_members[(t1, g1)].add(t2)
            observed_taxa.add(t2)
            if explicit_taxa is None or t1 in explicit_taxa:
                family_members[(t1, g1)].add(t1)
                observed_taxa.add(t1)

    taxa_info, all_names = _load_ncbi_taxonomy(
        raw / "nodes.dmp",
        raw / "names.dmp",
        observed_taxa,
    )

    if root_clade_tax_id is not None:
        valid_taxa = {
            tid: info
            for tid, info in taxa_info.items()
            if root_clade_tax_id in info.lineage
        }
    else:
        valid_taxa = taxa_info
    valid_tid_set = set(valid_taxa.keys())

    tmp_db = db.with_suffix(db.suffix + ".tmp")
    if tmp_db.exists():
        tmp_db.unlink()

    conn = sqlite3.connect(str(tmp_db))
    try:
        conn.executescript(
            """
            PRAGMA journal_mode = OFF;
            PRAGMA synchronous = OFF;
            CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE taxa (
                tax_id INTEGER PRIMARY KEY,
                scientific_name TEXT NOT NULL,
                lineage_json TEXT NOT NULL,
                rank_names_json TEXT NOT NULL
            );
            CREATE TABLE ancestor_names (
                tax_id INTEGER PRIMARY KEY,
                scientific_name TEXT NOT NULL
            );
            CREATE TABLE families (
                family_id TEXT PRIMARY KEY,
                anchor_tax_id INTEGER NOT NULL,
                anchor_gene_id INTEGER NOT NULL,
                symbol TEXT NOT NULL,
                description TEXT NOT NULL
            );
            CREATE TABLE membership (
                family_id TEXT NOT NULL,
                tax_id INTEGER NOT NULL,
                PRIMARY KEY (family_id, tax_id)
            ) WITHOUT ROWID;
            CREATE INDEX idx_families_symbol ON families(symbol);
            CREATE INDEX idx_membership_tax ON membership(tax_id);
            """
        )

        conn.executemany(
            "INSERT INTO taxa VALUES (?, ?, ?, ?)",
            [
                (
                    tid,
                    info.scientific_name,
                    json.dumps(list(info.lineage)),
                    json.dumps(info.rank_names),
                )
                for tid, info in sorted(valid_taxa.items())
            ],
        )

        anc_ids = {anc for info in valid_taxa.values() for anc in info.lineage}
        conn.executemany(
            "INSERT INTO ancestor_names VALUES (?, ?)",
            [(aid, all_names.get(aid, f"tax:{aid}")) for aid in sorted(anc_ids)],
        )

        fam_rows: list[tuple[str, int, int, str, str]] = []
        mem_rows: list[tuple[str, int]] = []
        for (anchor_tid, anchor_gid), members in sorted(family_members.items()):
            kept = members & valid_tid_set
            if not kept:
                continue
            fid = f"NCBI:{anchor_tid}:{anchor_gid}"
            sym, desc = gene_annotations.get((anchor_tid, anchor_gid), (str(anchor_gid), ""))
            fam_rows.append((fid, anchor_tid, anchor_gid, sym, desc))
            for tid in sorted(kept):
                mem_rows.append((fid, tid))

        conn.executemany("INSERT INTO families VALUES (?, ?, ?, ?, ?)", fam_rows)
        conn.executemany("INSERT INTO membership VALUES (?, ?)", mem_rows)

        meta = {
            "schema_version": SCHEMA_VERSION,
            "source": "NCBI Gene Orthologs (gene_orthologs.gz) + NCBI Taxonomy",
            "root_clade_tax_id": str(root_clade_tax_id),
            "anchor_tax_ids": json.dumps(sorted(anchors)),
            "n_taxa": str(len(valid_taxa)),
            "n_families": str(len(fam_rows)),
            "n_memberships": str(len(mem_rows)),
        }
        conn.executemany("INSERT INTO meta VALUES (?, ?)", list(meta.items()))
        conn.commit()
    finally:
        conn.close()

    tmp_db.replace(db)
    return {
        "db_path": str(db),
        "n_taxa": len(valid_taxa),
        "n_families": len(fam_rows),
        "n_memberships": len(mem_rows),
        "size_bytes": db.stat().st_size,
    }


# ---------------------------------------------------------------------------
# Pure-Python exact statistics (Fisher exact test + Benjamini-Hochberg FDR)
# ---------------------------------------------------------------------------


def _log_choose(n: int, k: int) -> float:
    if k < 0 or k > n:
        return float("-inf")
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def fisher_exact_greater(a: int, b: int, c: int, d: int) -> float:
    """One-sided (greater) Fisher exact test p-value for a 2x2 table [[a, b], [c, d]]."""
    n1 = a + b
    n2 = c + d
    k_tot = a + c
    n_tot = n1 + n2
    if n1 == 0 or n2 == 0 or k_tot == 0 or k_tot == n_tot:
        return 1.0
    denom = _log_choose(n_tot, k_tot)
    upper = min(n1, k_tot)
    p = 0.0
    for x in range(a, upper + 1):
        rem = k_tot - x
        if 0 <= rem <= n2:
            p += math.exp(_log_choose(n1, x) + _log_choose(n2, rem) - denom)
    return min(1.0, max(0.0, p))


def benjamini_hochberg(p_values: Sequence[float]) -> list[float]:
    """Compute Benjamini-Hochberg FDR-adjusted q-values preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda pair: pair[1])
    q_values = [1.0] * m
    running_min = 1.0
    for rank_from_end, (orig_idx, pval) in enumerate(reversed(indexed)):
        rank = m - rank_from_end
        q = min(running_min, (pval * m) / rank)
        running_min = q
        q_values[orig_idx] = min(1.0, max(0.0, q))
    return q_values


# ---------------------------------------------------------------------------
# ConvergenceIndex engine
# ---------------------------------------------------------------------------


class ConvergenceIndex:
    """In-memory orthologous gene-family presence/absence matrix and convergence engine."""

    def __init__(
        self,
        taxa: dict[int, TaxonInfo],
        families: Sequence[GeneFamily],
        presence_matrix: np.ndarray,
        ancestor_names: dict[int, str] | None = None,
        metadata: dict[str, str] | None = None,
    ) -> None:
        if presence_matrix.shape != (len(families), len(taxa)):
            raise ValueError(
                f"presence_matrix shape {presence_matrix.shape} does not match "
                f"({len(families)}, {len(taxa)})"
            )
        self.taxa: dict[int, TaxonInfo] = dict(taxa)
        self.tax_ids: tuple[int, ...] = tuple(sorted(taxa.keys()))
        self._tax_to_col: dict[int, int] = {tid: idx for idx, tid in enumerate(self.tax_ids)}
        self.families: tuple[GeneFamily, ...] = tuple(families)
        self._fam_to_row: dict[str, int] = {
            fam.family_id: idx for idx, fam in enumerate(self.families)
        }
        self._symbol_to_rows: dict[str, list[int]] = defaultdict(list)
        for idx, fam in enumerate(self.families):
            self._symbol_to_rows[fam.symbol.upper()].append(idx)
        self.presence: np.ndarray = np.asarray(presence_matrix, dtype=np.uint8)
        self.ancestor_names: dict[int, str] = dict(ancestor_names or {})
        for tid, info in self.taxa.items():
            self.ancestor_names.setdefault(tid, info.scientific_name)
        self.metadata: dict[str, str] = dict(metadata or {})

    @classmethod
    def from_records(
        cls,
        taxa: Sequence[TaxonInfo],
        families: Sequence[GeneFamily],
        memberships: dict[str, Iterable[int]],
        ancestor_names: dict[int, str] | None = None,
        metadata: dict[str, str] | None = None,
    ) -> ConvergenceIndex:
        """Build a ConvergenceIndex directly from Python records (offline / unit-test friendly)."""
        taxa_map = {t.tax_id: t for t in taxa}
        sorted_tids = sorted(taxa_map.keys())
        tid_to_col = {tid: i for i, tid in enumerate(sorted_tids)}
        mat = np.zeros((len(families), len(sorted_tids)), dtype=np.uint8)
        for row, fam in enumerate(families):
            for tid in memberships.get(fam.family_id, ()):
                col = tid_to_col.get(tid)
                if col is not None:
                    mat[row, col] = 1
        return cls(
            taxa=taxa_map,
            families=families,
            presence_matrix=mat,
            ancestor_names=ancestor_names,
            metadata=metadata,
        )

    @classmethod
    def from_sqlite(
        cls,
        db_path: Path | str,
        *,
        tax_ids: Iterable[int] | None = None,
        anchor_tax_ids: Iterable[int] | None = None,
    ) -> ConvergenceIndex:
        """Load a ConvergenceIndex (or a species subset) from a compiled SQLite file."""
        conn = sqlite3.connect(str(db_path))
        try:
            meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
            anc_names = dict(
                conn.execute("SELECT tax_id, scientific_name FROM ancestor_names").fetchall()
            )
            if tax_ids is not None:
                wanted = sorted({int(t) for t in tax_ids})
                placeholders = ",".join("?" for _ in wanted)
                taxon_rows = conn.execute(
                    f"SELECT tax_id, scientific_name, lineage_json, rank_names_json "
                    f"FROM taxa WHERE tax_id IN ({placeholders})",
                    wanted,
                ).fetchall()
            else:
                taxon_rows = conn.execute(
                    "SELECT tax_id, scientific_name, lineage_json, rank_names_json FROM taxa"
                ).fetchall()

            taxa_map: dict[int, TaxonInfo] = {}
            for tid, name, lin_json, rk_json in taxon_rows:
                taxa_map[int(tid)] = TaxonInfo(
                    tax_id=int(tid),
                    scientific_name=name,
                    lineage=tuple(int(x) for x in json.loads(lin_json)),
                    rank_names=dict(json.loads(rk_json)),
                )
            sorted_tids = sorted(taxa_map.keys())
            tid_to_col = {tid: i for i, tid in enumerate(sorted_tids)}

            if anchor_tax_ids is not None:
                anc_list = sorted({int(a) for a in anchor_tax_ids})
                ph = ",".join("?" for _ in anc_list)
                fam_rows = conn.execute(
                    f"SELECT family_id, anchor_tax_id, anchor_gene_id, symbol, description "
                    f"FROM families WHERE anchor_tax_id IN ({ph}) ORDER BY family_id",
                    anc_list,
                ).fetchall()
            else:
                fam_rows = conn.execute(
                    "SELECT family_id, anchor_tax_id, anchor_gene_id, symbol, description "
                    "FROM families ORDER BY family_id"
                ).fetchall()

            families = [
                GeneFamily(
                    family_id=fid,
                    anchor_tax_id=int(atid),
                    anchor_gene_id=int(agid),
                    symbol=sym,
                    description=desc,
                )
                for fid, atid, agid, sym, desc in fam_rows
            ]
            fid_to_row = {fam.family_id: idx for idx, fam in enumerate(families)}
            mat = np.zeros((len(families), len(sorted_tids)), dtype=np.uint8)

            if sorted_tids:
                if tax_ids is not None:
                    ph = ",".join("?" for _ in sorted_tids)
                    cur = conn.execute(
                        f"SELECT family_id, tax_id FROM membership WHERE tax_id IN ({ph})",
                        sorted_tids,
                    )
                else:
                    cur = conn.execute("SELECT family_id, tax_id FROM membership")
                for fid, tid in cur:
                    r = fid_to_row.get(fid)
                    c = tid_to_col.get(int(tid))
                    if r is not None and c is not None:
                        mat[r, c] = 1
        finally:
            conn.close()

        return cls(
            taxa=taxa_map,
            families=families,
            presence_matrix=mat,
            ancestor_names=anc_names,
            metadata=meta,
        )

    # ------------------------------------------------------------------
    # Phylogeny helpers
    # ------------------------------------------------------------------

    def lca(self, tax_a: int, tax_b: int) -> tuple[int, str, float]:
        """Return (lca_tax_id, lca_name, normalized_phylo_distance) for two taxa."""
        info_a = self._require_taxon(tax_a)
        info_b = self._require_taxon(tax_b)
        lin_a = info_a.lineage
        lin_b = info_b.lineage
        if not lin_a or not lin_b:
            return (1, "root", 1.0 if tax_a != tax_b else 0.0)
        lca_depth = 0
        lca_tid = lin_a[0]
        for xa, xb in zip(lin_a, lin_b, strict=False):
            if xa == xb:
                lca_depth += 1
                lca_tid = xa
            else:
                break
        max_len = max(len(lin_a), len(lin_b))
        dist = 1.0 - (lca_depth / max_len) if max_len > 0 else 0.0
        lca_name = self.ancestor_names.get(lca_tid, f"tax:{lca_tid}")
        return lca_tid, lca_name, round(dist, 4)

    def assess_phylogeny(
        self,
        trait_tax_ids: Sequence[int],
        *,
        clade_rank: str = "order",
    ) -> PhylogenyAssessment:
        """Evaluate whether trait-positive species span genuinely independent clades."""
        unique_tids = list(dict.fromkeys(int(t) for t in trait_tax_ids))
        for tid in unique_tids:
            self._require_taxon(tid)

        clade_members: dict[str, list[int]] = defaultdict(list)
        for tid in unique_tids:
            clade = self.taxa[tid].clade_at_rank(clade_rank)
            clade_members[clade].append(tid)

        clade_labels = tuple(sorted(clade_members.keys()))
        n_clades = len(clade_labels)

        pair_dists: list[float] = []
        inter_clade_dists: list[float] = []
        for i, tid_a in enumerate(unique_tids):
            clade_a = self.taxa[tid_a].clade_at_rank(clade_rank)
            for tid_b in unique_tids[i + 1 :]:
                _, _, dist = self.lca(tid_a, tid_b)
                pair_dists.append(dist)
                if self.taxa[tid_b].clade_at_rank(clade_rank) != clade_a:
                    inter_clade_dists.append(dist)

        mean_dist = float(np.mean(pair_dists)) if pair_dists else 0.0
        min_inter = min(inter_clade_dists) if inter_clade_dists else 0.0

        confounded = False
        reason: str | None = None
        if len(unique_tids) < 2:
            confounded = True
            reason = (
                "Fewer than two trait-positive species provided; convergence cannot be "
                "evaluated from a single lineage."
            )
            multiplier = 0.0
        elif n_clades < 2:
            confounded = True
            reason = (
                f"All {len(unique_tids)} trait-positive species belong to a single "
                f"{clade_rank} ({clade_labels[0]}); shared gene families reflect common "
                "ancestry rather than independent evolutionary convergence."
            )
            multiplier = 0.20
        elif n_clades == 2 and min_inter < 0.20:
            confounded = True
            reason = (
                f"Trait-positive clades ({', '.join(clade_labels)}) are closely related "
                f"(min phylogenetic distance {min_inter:.3f} < 0.20); intersection is "
                "heavily inflated by shared ancestry."
            )
            multiplier = 0.35
        elif n_clades == 2:
            multiplier = 0.85 if min_inter >= 0.30 else 0.65
        else:
            multiplier = 1.0 if min_inter >= 0.25 else 0.80

        return PhylogenyAssessment(
            n_trait_species=len(unique_tids),
            n_independent_clades=n_clades,
            clade_rank=clade_rank,
            clade_labels=clade_labels,
            species_per_clade={k: len(v) for k, v in sorted(clade_members.items())},
            mean_pairwise_phylo_distance=round(mean_dist, 4),
            min_inter_clade_distance=round(min_inter, 4),
            is_phylogenetically_confounded=confounded,
            confounding_reason=reason,
            confidence_multiplier=round(multiplier, 3),
        )

    # ------------------------------------------------------------------
    # Set-operation primitives (AND / XOR)
    # ------------------------------------------------------------------

    def diff_species(
        self,
        tax_a: int,
        tax_b: int,
        *,
        anchor_tax_id: int | None = None,
        max_listed_symbols: int = 50,
    ) -> SetDiffResult:
        """Compute orthologous gene-family AND (shared core) and XOR (symmetric difference)."""
        col_a = self._require_col(tax_a)
        col_b = self._require_col(tax_b)
        vec_a = self.presence[:, col_a].astype(bool)
        vec_b = self.presence[:, col_b].astype(bool)

        if anchor_tax_id is not None:
            mask = np.array(
                [fam.anchor_tax_id == anchor_tax_id for fam in self.families],
                dtype=bool,
            )
            vec_a = vec_a & mask
            vec_b = vec_b & mask

        shared_idx = np.flatnonzero(vec_a & vec_b)
        only_a_idx = np.flatnonzero(vec_a & ~vec_b)
        only_b_idx = np.flatnonzero(~vec_a & vec_b)
        xor_idx = np.flatnonzero(vec_a ^ vec_b)
        union_count = int(shared_idx.size + xor_idx.size)
        jaccard = (shared_idx.size / union_count) if union_count > 0 else 0.0
        lca_tid, lca_name, phylo_dist = self.lca(tax_a, tax_b)

        warning: str | None = None
        if jaccard >= 0.70:
            warning = (
                f"High shared gene-family overlap (Jaccard={jaccard:.3f}, LCA={lca_name}): "
                "a two-species presence/absence XOR is dominated by lineage-specific noise "
                "and misses copy-number, regulatory, and sequence-level divergence. Use "
                "multi-lineage convergence queries instead."
            )

        def _syms(indices: np.ndarray) -> tuple[str, ...]:
            return tuple(self.families[int(i)].symbol for i in indices[:max_listed_symbols])

        return SetDiffResult(
            species_a=tax_a,
            species_b=tax_b,
            name_a=self.taxa[tax_a].scientific_name,
            name_b=self.taxa[tax_b].scientific_name,
            shared_core_count=int(shared_idx.size),
            only_in_a_count=int(only_a_idx.size),
            only_in_b_count=int(only_b_idx.size),
            symmetric_difference_count=int(xor_idx.size),
            jaccard_similarity=round(jaccard, 4),
            phylogenetic_distance=phylo_dist,
            lca_tax_id=lca_tid,
            lca_name=lca_name,
            shared_core=_syms(shared_idx),
            only_in_a=_syms(only_a_idx),
            only_in_b=_syms(only_b_idx),
            symmetric_difference=_syms(xor_idx),
            warning=warning,
        )

    def conserved_core(
        self,
        tax_ids: Sequence[int],
        *,
        min_fraction: float = 1.0,
    ) -> list[GeneFamily]:
        """Return gene families present in at least min_fraction of tax_ids (AND)."""
        cols = [self._require_col(int(t)) for t in dict.fromkeys(tax_ids)]
        if not cols:
            return []
        counts = self.presence[:, cols].sum(axis=1)
        threshold = math.ceil(len(cols) * min_fraction)
        return [self.families[int(i)] for i in np.flatnonzero(counts >= threshold)]

    # ------------------------------------------------------------------
    # Multi-lineage convergence query & three-way trait resolution
    # ------------------------------------------------------------------

    def query_convergence(
        self,
        trait: str,
        trait_tax_ids: Sequence[int],
        background_tax_ids: Sequence[int],
        *,
        mode: ConvergenceMode = ConvergenceMode.PRESENCE,
        clade_rank: str = "order",
        anchor_tax_ids: Sequence[int] | None = None,
        fdr_threshold: float = 0.10,
        min_clade_delta: float = 0.50,
        clade_support_threshold: float = 0.50,
        max_candidates: int = 50,
        inspect_symbols: Sequence[str] | None = None,
    ) -> ConvergenceQueryResult:
        """Infer candidate gene families via blind multi-lineage orthology convergence.

        Does NOT consult KNOWN_TRAIT_GENE_SETS. Returns UNRESOLVED whenever
        phylogenetic confounding is detected or no orthologous family achieves
        statistically supported multi-clade convergence.
        """
        t_ids = list(dict.fromkeys(int(t) for t in trait_tax_ids))
        t_set = set(t_ids)
        b_ids = [int(t) for t in dict.fromkeys(background_tax_ids) if int(t) not in t_set]
        if not b_ids:
            raise ValueError("background_tax_ids must contain at least one non-trait species")

        t_cols = [self._require_col(tid) for tid in t_ids]
        b_cols = [self._require_col(tid) for tid in b_ids]
        phylogeny = self.assess_phylogeny(t_ids, clade_rank=clade_rank)

        clade_to_cols: dict[str, list[int]] = defaultdict(list)
        for tid, col in zip(t_ids, t_cols, strict=True):
            clade_to_cols[self.taxa[tid].clade_at_rank(clade_rank)].append(col)
        clade_col_lists = list(clade_to_cols.values())
        n_clades = len(clade_col_lists)

        all_cols = t_cols + b_cols
        active_mask = self.presence[:, all_cols].sum(axis=1) > 0
        if anchor_tax_ids is not None:
            anc_set = {int(a) for a in anchor_tax_ids}
            anc_mask = np.array(
                [fam.anchor_tax_id in anc_set for fam in self.families],
                dtype=bool,
            )
            active_mask = active_mask & anc_mask
        active_rows = np.flatnonzero(active_mask)

        directions: tuple[Literal["presence", "absence"], ...]
        if mode == ConvergenceMode.PRESENCE:
            directions = ("presence",)
        elif mode == ConvergenceMode.ABSENCE:
            directions = ("absence",)
        else:
            directions = ("presence", "absence")

        n_t = len(t_cols)
        n_b = len(b_cols)
        trait_present_vec = self.presence[active_rows][:, t_cols].sum(axis=1)
        bg_present_vec = self.presence[active_rows][:, b_cols].sum(axis=1)

        clade_pres_rates = np.column_stack(
            [self.presence[active_rows][:, cols].mean(axis=1) for cols in clade_col_lists]
        )

        scored_all: list[CandidateFamily] = []
        pvals: list[float] = []
        raw_meta: list[
            tuple[int, Literal["presence", "absence"], int, int, int, float, float, float, float]
        ] = []

        for direction in directions:
            for local_i, row_idx in enumerate(active_rows):
                t_pres = int(trait_present_vec[local_i])
                b_pres = int(bg_present_vec[local_i])
                if direction == "presence":
                    a, b = t_pres, n_t - t_pres
                    c, d = b_pres, n_b - b_pres
                    clade_rates = clade_pres_rates[local_i]
                    bg_rate = b_pres / n_b
                else:
                    a, b = n_t - t_pres, t_pres
                    c, d = n_b - b_pres, b_pres
                    clade_rates = 1.0 - clade_pres_rates[local_i]
                    bg_rate = (n_b - b_pres) / n_b

                clade_trait_rate = float(clade_rates.mean())
                clade_delta = clade_trait_rate - bg_rate
                clades_supp = int(np.sum(clade_rates >= clade_support_threshold))
                enrichment = (clade_trait_rate + 1e-6) / (bg_rate + 1e-6)
                pval = fisher_exact_greater(a, b, c, d)
                pvals.append(pval)
                raw_meta.append(
                    (
                        int(row_idx),
                        direction,
                        t_pres,
                        b_pres,
                        clades_supp,
                        clade_trait_rate,
                        bg_rate,
                        clade_delta,
                        enrichment,
                    )
                )

        qvals = benjamini_hochberg(pvals)
        for meta, pval, qval in zip(raw_meta, pvals, qvals, strict=True):
            (
                row_idx,
                direction,
                t_pres,
                b_pres,
                clades_supp,
                clade_trait_rate,
                bg_rate,
                clade_delta,
                enrichment,
            ) = meta
            fam = self.families[row_idx]
            clade_frac = clades_supp / max(1, n_clades)
            stat_term = max(0.0, 1.0 - min(1.0, qval / max(fdr_threshold, 1e-9)))
            raw_score = max(0.0, clade_delta) * clade_frac * (0.5 + 0.5 * stat_term)
            final_score = round(min(1.0, raw_score * phylogeny.confidence_multiplier), 4)
            scored_all.append(
                CandidateFamily(
                    family_id=fam.family_id,
                    symbol=fam.symbol,
                    description=fam.description,
                    direction=direction,
                    trait_present=t_pres,
                    trait_total=n_t,
                    background_present=b_pres,
                    background_total=n_b,
                    clades_supporting=clades_supp,
                    total_independent_clades=n_clades,
                    clade_balanced_trait_rate=round(clade_trait_rate, 4),
                    background_rate=round(bg_rate, 4),
                    clade_balanced_delta=round(clade_delta, 4),
                    enrichment_ratio=round(min(enrichment, 9999.0), 3),
                    fisher_p_value=float(f"{pval:.3e}"),
                    bh_fdr=float(f"{qval:.3e}"),
                    convergence_score=final_score,
                )
            )

        scored_all.sort(
            key=lambda c: (
                -c.convergence_score,
                c.bh_fdr,
                c.fisher_p_value,
                -c.clade_balanced_delta,
                c.symbol,
            )
        )

        inspected: dict[str, list[dict[str, Any]]] = {}
        if inspect_symbols:
            wanted_syms = {s.upper() for s in inspect_symbols}
            for rank_idx, cand in enumerate(scored_all, start=1):
                if cand.symbol.upper() in wanted_syms:
                    inspected.setdefault(cand.symbol.upper(), []).append(
                        {"rank": rank_idx, **cand.to_dict()}
                    )
            for sym in wanted_syms:
                inspected.setdefault(sym, [])

        min_clades_required = max(2, math.ceil(0.5 * n_clades))
        passing = [
            c
            for c in scored_all
            if (
                c.clades_supporting >= min_clades_required
                and c.clade_balanced_delta >= min_clade_delta
                and c.bh_fdr <= fdr_threshold
            )
        ]

        diagnostics: dict[str, Any] = {
            "n_families_tested": int(active_rows.size),
            "n_tests_total": len(scored_all),
            "n_passing_fdr": len(passing),
            "fdr_threshold": fdr_threshold,
            "min_clade_delta": min_clade_delta,
            "min_clades_required": min_clades_required,
            "trait_species": [self.taxa[t].scientific_name for t in t_ids],
            "background_species": [self.taxa[t].scientific_name for t in b_ids],
            "top_unfiltered": [c.to_dict() for c in scored_all[:5]],
        }
        if inspect_symbols:
            diagnostics["inspected_symbols"] = inspected

        if phylogeny.is_phylogenetically_confounded:
            return ConvergenceQueryResult(
                trait=trait,
                mode=mode,
                status=ResolutionStatus.UNRESOLVED,
                confidence=ConfidenceLevel.NONE,
                phylogeny=phylogeny,
                candidates=(),
                known_genes=(),
                explanation=(
                    f"UNRESOLVED (phylogenetically confounded): {phylogeny.confounding_reason} "
                    "Refusing to emit convergence candidates because shared ancestry inflates "
                    "gene-family intersection."
                ),
                diagnostics=diagnostics,
            )

        if not passing:
            return ConvergenceQueryResult(
                trait=trait,
                mode=mode,
                status=ResolutionStatus.UNRESOLVED,
                confidence=ConfidenceLevel.NONE,
                phylogeny=phylogeny,
                candidates=(),
                known_genes=(),
                explanation=(
                    f"UNRESOLVED: Tested {active_rows.size} orthologous gene families across "
                    f"{n_clades} independent {clade_rank}s "
                    f"({', '.join(phylogeny.clade_labels)}) vs {n_b} background species in "
                    f"'{mode.value}' mode; 0 families passed multi-clade convergence criteria "
                    f"(clades>={min_clades_required}, delta>={min_clade_delta:.2f}, "
                    f"BH-FDR<={fdr_threshold:.2f}). This trait may be governed by sequence-level "
                    "substitutions in conserved genes, regulatory divergence, or non-homologous "
                    "functional convergence rather than orthologous gene-family gain/loss."
                ),
                diagnostics=diagnostics,
            )

        best_fdr = passing[0].bh_fdr
        if (
            n_clades >= 3
            and best_fdr <= 0.05
            and phylogeny.confidence_multiplier >= 0.85
        ):
            confidence = ConfidenceLevel.HIGH
        elif phylogeny.confidence_multiplier >= 0.65:
            confidence = ConfidenceLevel.MODERATE
        else:
            confidence = ConfidenceLevel.LOW

        top_syms = ", ".join(c.symbol for c in passing[:8])
        return ConvergenceQueryResult(
            trait=trait,
            mode=mode,
            status=ResolutionStatus.CONVERGENCE_CANDIDATE,
            confidence=confidence,
            phylogeny=phylogeny,
            candidates=tuple(passing[:max_candidates]),
            known_genes=(),
            explanation=(
                f"CONVERGENCE_CANDIDATE ({confidence.value} confidence): Found {len(passing)} "
                f"orthologous gene families passing multi-clade '{mode.value}' convergence "
                f"across {n_clades} independent {clade_rank}s "
                f"({', '.join(phylogeny.clade_labels)}) at BH-FDR<={fdr_threshold:.2f}. "
                f"Top candidates: {top_syms}."
            ),
            diagnostics=diagnostics,
        )

    def resolve_trait(
        self,
        trait: str,
        *,
        trait_tax_ids: Sequence[int] | None = None,
        background_tax_ids: Sequence[int] | None = None,
        mode: ConvergenceMode = ConvergenceMode.PRESENCE,
        use_known_registry: bool = True,
        **query_kwargs: Any,
    ) -> ConvergenceQueryResult:
        """Top-level compiler entry point returning one of the three resolution outcomes.

        1. KNOWN_GENE_SET if use_known_registry=True and trait is in KNOWN_TRAIT_GENE_SETS.
        2. CONVERGENCE_CANDIDATE if multi-lineage orthology convergence succeeds.
        3. UNRESOLVED otherwise (including missing lineage lists or phylogenetic confounding).
        """
        key = trait.strip().lower()
        if use_known_registry and key in KNOWN_TRAIT_GENE_SETS:
            rec = KNOWN_TRAIT_GENE_SETS[key]
            empty_phylo = PhylogenyAssessment(
                n_trait_species=0,
                n_independent_clades=0,
                clade_rank="order",
                clade_labels=(),
                species_per_clade={},
                mean_pairwise_phylo_distance=0.0,
                min_inter_clade_distance=0.0,
                is_phylogenetically_confounded=False,
                confounding_reason=None,
                confidence_multiplier=1.0,
            )
            return ConvergenceQueryResult(
                trait=trait,
                mode=mode,
                status=ResolutionStatus.KNOWN_GENE_SET,
                confidence=ConfidenceLevel.HIGH,
                phylogeny=empty_phylo,
                candidates=(),
                known_genes=rec.genes,
                explanation=(
                    f"KNOWN_GENE_SET: Resolved '{trait}' from curated experimental registry "
                    f"(mechanism: {rec.mechanism}; provenance: {rec.provenance}). {rec.notes}"
                ),
                diagnostics={
                    "mechanism": rec.mechanism,
                    "provenance": rec.provenance,
                    "notes": rec.notes,
                },
            )

        if not trait_tax_ids or not background_tax_ids:
            empty_phylo = PhylogenyAssessment(
                n_trait_species=len(trait_tax_ids or ()),
                n_independent_clades=0,
                clade_rank="order",
                clade_labels=(),
                species_per_clade={},
                mean_pairwise_phylo_distance=0.0,
                min_inter_clade_distance=0.0,
                is_phylogenetically_confounded=True,
                confounding_reason=(
                    "Trait not in curated registry and insufficient trait/background "
                    "lineages were supplied for convergence inference."
                ),
                confidence_multiplier=0.0,
            )
            return ConvergenceQueryResult(
                trait=trait,
                mode=mode,
                status=ResolutionStatus.UNRESOLVED,
                confidence=ConfidenceLevel.NONE,
                phylogeny=empty_phylo,
                candidates=(),
                known_genes=(),
                explanation=(
                    f"UNRESOLVED: '{trait}' is not in the curated known-gene registry and "
                    "requires both trait_tax_ids and background_tax_ids to attempt "
                    "orthology convergence inference."
                ),
                diagnostics={},
            )

        return self.query_convergence(
            trait=trait,
            trait_tax_ids=trait_tax_ids,
            background_tax_ids=background_tax_ids,
            mode=mode,
            **query_kwargs,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _require_taxon(self, tax_id: int) -> TaxonInfo:
        info = self.taxa.get(int(tax_id))
        if info is None:
            raise KeyError(f"Taxon {tax_id} is not present in this ConvergenceIndex")
        return info

    def _require_col(self, tax_id: int) -> int:
        col = self._tax_to_col.get(int(tax_id))
        if col is None:
            raise KeyError(f"Taxon {tax_id} is not present in this ConvergenceIndex")
        return col

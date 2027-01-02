"""Tests for the orthologous gene-family convergence index."""

from __future__ import annotations

import gzip
from pathlib import Path

import pytest

from fabricabio.features.convergence import (
    CodonUsageProfile,
    ConfidenceLevel,
    ConvergenceIndex,
    ConvergenceMode,
    GeneFamily,
    ResolutionStatus,
    TaxonInfo,
    benjamini_hochberg,
    build_orthology_sqlite,
    fisher_exact_greater,
)

VERTEBRATA_SQLITE = Path("/workspace/fabricabio_data/orthology/vertebrata_convergence.sqlite")


def _make_synthetic_index() -> ConvergenceIndex:
    """Build a small multi-clade synthetic orthology index with known ground truth."""
    # 3 independent orders for trait+ (2 species each = 6 trait+ species)
    # plus 3 orders for background (3 species each = 9 background species)
    taxa = [
        # Order A (trait+)
        TaxonInfo(101, "Alpha one", (1, 10, 100, 101), {"phylum": "P1", "order": "OrdA"}),
        TaxonInfo(102, "Alpha two", (1, 10, 100, 102), {"phylum": "P1", "order": "OrdA"}),
        # Order B (trait+)
        TaxonInfo(201, "Beta one", (1, 20, 200, 201), {"phylum": "P2", "order": "OrdB"}),
        TaxonInfo(202, "Beta two", (1, 20, 200, 202), {"phylum": "P2", "order": "OrdB"}),
        # Order C (trait+)
        TaxonInfo(301, "Gamma one", (1, 30, 300, 301), {"phylum": "P3", "order": "OrdC"}),
        TaxonInfo(302, "Gamma two", (1, 30, 300, 302), {"phylum": "P3", "order": "OrdC"}),
        # Background species across diverse orders
        TaxonInfo(401, "Bg A1", (1, 10, 400, 401), {"phylum": "P1", "order": "OrdBg1"}),
        TaxonInfo(402, "Bg A2", (1, 10, 400, 402), {"phylum": "P1", "order": "OrdBg1"}),
        TaxonInfo(403, "Bg A3", (1, 10, 400, 403), {"phylum": "P1", "order": "OrdBg1"}),
        TaxonInfo(501, "Bg B1", (1, 20, 500, 501), {"phylum": "P2", "order": "OrdBg2"}),
        TaxonInfo(502, "Bg B2", (1, 20, 500, 502), {"phylum": "P2", "order": "OrdBg2"}),
        TaxonInfo(503, "Bg B3", (1, 20, 500, 503), {"phylum": "P2", "order": "OrdBg2"}),
        TaxonInfo(601, "Bg C1", (1, 30, 600, 601), {"phylum": "P3", "order": "OrdBg3"}),
        TaxonInfo(602, "Bg C2", (1, 30, 600, 602), {"phylum": "P3", "order": "OrdBg3"}),
        TaxonInfo(603, "Bg C3", (1, 30, 600, 603), {"phylum": "P3", "order": "OrdBg3"}),
    ]
    all_tids = [t.tax_id for t in taxa]
    trait_tids = [101, 102, 201, 202, 301, 302]
    bg_tids = [401, 402, 403, 501, 502, 503, 601, 602, 603]

    families = [
        GeneFamily("FAM:CONV_GAIN", 9606, 1, "CONVGAIN1", "True convergent presence"),
        GeneFamily("FAM:CONV_LOSS", 9606, 2, "CONVLOSS1", "True convergent loss"),
        GeneFamily("FAM:PRESTIN_LIKE", 9606, 3, "SLC26A5", "Universally conserved gene"),
        GeneFamily("FAM:CLADE_A_ONLY", 9606, 4, "CLADEA1", "Lineage-specific to OrdA"),
    ]
    memberships: dict[str, list[int]] = {
        "FAM:CONV_GAIN": trait_tids,
        "FAM:CONV_LOSS": bg_tids,
        "FAM:PRESTIN_LIKE": all_tids,
        "FAM:CLADE_A_ONLY": [101, 102],
    }
    # Add 20 conserved housekeeping families so background noise & Jaccard are realistic
    for i in range(20):
        fid = f"FAM:CORE_{i}"
        families.append(GeneFamily(fid, 9606, 100 + i, f"CORE{i}", "Conserved core gene"))
        memberships[fid] = all_tids

    ancestor_names = {1: "root", 10: "Phylum1", 20: "Phylum2", 30: "Phylum3", 100: "OrdA"}
    return ConvergenceIndex.from_records(
        taxa=taxa,
        families=families,
        memberships=memberships,
        ancestor_names=ancestor_names,
    )


def test_fisher_exact_and_bh_fdr() -> None:
    # Extreme separation: 6/6 vs 0/9 -> p = 1 / C(15, 6) = 1 / 5005
    p = fisher_exact_greater(6, 0, 0, 9)
    assert p == pytest.approx(1.0 / 5005.0, rel=1e-6)
    # Identical rates: 6/6 vs 9/9 -> p = 1.0
    assert fisher_exact_greater(6, 0, 9, 0) == 1.0
    # BH-FDR monotonicity and bounds
    q = benjamini_hochberg([0.001, 0.04, 0.03, 0.8])
    assert len(q) == 4
    assert q[0] == pytest.approx(0.004, rel=1e-6)
    assert q[2] <= q[1] <= q[3] <= 1.0


def test_pairwise_set_diff_and_xor_warning() -> None:
    idx = _make_synthetic_index()
    diff = idx.diff_species(101, 201)
    assert diff.shared_core_count == 22  # 20 CORE + SLC26A5 + CONVGAIN1
    assert diff.only_in_a_count == 1  # CLADEA1
    assert diff.only_in_b_count == 0
    assert diff.symmetric_difference_count == 1
    assert diff.jaccard_similarity > 0.90
    assert diff.warning is not None
    assert "two-species presence/absence XOR" in diff.warning

    core = idx.conserved_core([101, 201, 401])
    core_syms = {f.symbol for f in core}
    assert "SLC26A5" in core_syms
    assert "CONVGAIN1" not in core_syms


def test_presence_and_absence_convergence_recovery() -> None:
    idx = _make_synthetic_index()
    trait = [101, 102, 201, 202, 301, 302]
    bg = [401, 402, 403, 501, 502, 503, 601, 602, 603]

    res_pres = idx.query_convergence(
        trait="synthetic_gain",
        trait_tax_ids=trait,
        background_tax_ids=bg,
        mode=ConvergenceMode.PRESENCE,
        inspect_symbols=["SLC26A5"],
    )
    assert res_pres.status == ResolutionStatus.CONVERGENCE_CANDIDATE
    assert res_pres.confidence == ConfidenceLevel.HIGH
    assert [c.symbol for c in res_pres.candidates] == ["CONVGAIN1"]
    # Conserved SLC26A5 has zero delta and is reported transparently in diagnostics
    inspected = res_pres.diagnostics["inspected_symbols"]["SLC26A5"][0]
    assert inspected["clade_balanced_delta"] == 0.0
    assert inspected["fisher_p_value"] == 1.0

    res_abs = idx.query_convergence(
        trait="synthetic_loss",
        trait_tax_ids=trait,
        background_tax_ids=bg,
        mode=ConvergenceMode.ABSENCE,
    )
    assert res_abs.status == ResolutionStatus.CONVERGENCE_CANDIDATE
    assert res_abs.confidence == ConfidenceLevel.HIGH
    assert [c.symbol for c in res_abs.candidates] == ["CONVLOSS1"]


def test_phylogenetic_confounding_refuses_resolution() -> None:
    idx = _make_synthetic_index()
    # Both species belong to OrdA -> single clade -> phylogenetically confounded
    res = idx.query_convergence(
        trait="single_clade_trait",
        trait_tax_ids=[101, 102],
        background_tax_ids=[401, 402, 403, 501, 502, 503],
        mode=ConvergenceMode.PRESENCE,
    )
    assert res.phylogeny.is_phylogenetically_confounded is True
    assert res.phylogeny.n_independent_clades == 1
    assert res.status == ResolutionStatus.UNRESOLVED
    assert res.confidence == ConfidenceLevel.NONE
    assert res.candidates == ()
    assert "phylogenetically confounded" in res.explanation


def test_unresolved_when_no_family_converges() -> None:
    idx = _make_synthetic_index()
    # Pick mixed species that share no unique family relative to background
    res = idx.query_convergence(
        trait="non_family_trait",
        trait_tax_ids=[401, 501, 601],
        background_tax_ids=[402, 403, 502, 503, 602, 603],
        mode=ConvergenceMode.PRESENCE,
    )
    assert res.phylogeny.is_phylogenetically_confounded is False
    assert res.status == ResolutionStatus.UNRESOLVED
    assert res.confidence == ConfidenceLevel.NONE
    assert res.candidates == ()


def test_resolve_trait_three_outcomes() -> None:
    idx = _make_synthetic_index()
    # 1. Known curated gene set
    known = idx.resolve_trait("echolocation_prestin", use_known_registry=True)
    assert known.status == ResolutionStatus.KNOWN_GENE_SET
    assert known.confidence == ConfidenceLevel.HIGH
    assert "SLC26A5" in known.known_genes

    # 2. Convergence candidate (bypassing known registry)
    inferred = idx.resolve_trait(
        "synthetic_gain",
        trait_tax_ids=[101, 102, 201, 202, 301, 302],
        background_tax_ids=[401, 402, 403, 501, 502, 503, 601, 602, 603],
        mode=ConvergenceMode.PRESENCE,
    )
    assert inferred.status == ResolutionStatus.CONVERGENCE_CANDIDATE
    assert inferred.known_genes == ()
    assert len(inferred.candidates) == 1

    # 3. Unresolved when unknown trait has no lineages
    unres = idx.resolve_trait("totally_unknown_trait")
    assert unres.status == ResolutionStatus.UNRESOLVED
    assert unres.confidence == ConfidenceLevel.NONE
    assert unres.to_dict()["status"] == "unresolved"


def test_sqlite_build_and_reload_roundtrip(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    # Minimal synthetic NCBI taxonomy (root=1 -> Vertebrata=7742 -> 9606, 9739, 8364)
    (raw / "nodes.dmp").write_text(
        "1\t|\t1\t|\tno rank\t|\n"
        "7742\t|\t1\t|\tclade\t|\n"
        "9443\t|\t7742\t|\torder\t|\n"
        "91561\t|\t7742\t|\torder\t|\n"
        "8342\t|\t7742\t|\torder\t|\n"
        "9606\t|\t9443\t|\tspecies\t|\n"
        "9739\t|\t91561\t|\tspecies\t|\n"
        "8364\t|\t8342\t|\tspecies\t|\n",
        encoding="utf-8",
    )
    (raw / "names.dmp").write_text(
        "1\t|\troot\t|\t\t|\tscientific name\t|\n"
        "7742\t|\tVertebrata\t|\t\t|\tscientific name\t|\n"
        "9443\t|\tPrimates\t|\t\t|\tscientific name\t|\n"
        "91561\t|\tCetartiodactyla\t|\t\t|\tscientific name\t|\n"
        "8342\t|\tAnura\t|\t\t|\tscientific name\t|\n"
        "9606\t|\tHomo sapiens\t|\t\t|\tscientific name\t|\n"
        "9739\t|\tTursiops truncatus\t|\t\t|\tscientific name\t|\n"
        "8364\t|\tXenopus tropicalis\t|\t\t|\tscientific name\t|\n",
        encoding="utf-8",
    )
    with gzip.open(raw / "Homo_sapiens.gene_info.gz", "wt", encoding="utf-8") as fh:
        fh.write("#tax_id\tGeneID\tSymbol\tLocusTag\tSynonyms\tdbXrefs\tchr\tmap\tdesc\n")
        fh.write("9606\t375611\tSLC26A5\t-\t-\t-\t7\t-\tprestin\n")
        fh.write("9606\t1834\tDSPP\t-\t-\t-\t4\t-\tdentin sialophosphoprotein\n")
    with gzip.open(raw / "gene_orthologs.gz", "wt", encoding="utf-8") as fh:
        fh.write("#tax_id\tGeneID\trelationship\tOther_tax_id\tOther_GeneID\n")
        fh.write("9606\t375611\tOrtholog\t9739\t101321\n")
        fh.write("9606\t375611\tOrtholog\t8364\t100489\n")
        fh.write("9606\t1834\tOrtholog\t9739\t101322\n")

    db_path = tmp_path / "vert.sqlite"
    summary = build_orthology_sqlite(raw, db_path, anchor_tax_ids=(9606,))
    assert summary["n_taxa"] == 3
    assert summary["n_families"] == 2

    reloaded = ConvergenceIndex.from_sqlite(db_path)
    assert set(reloaded.taxa.keys()) == {9606, 9739, 8364}
    diff = reloaded.diff_species(8364, 9739)
    assert diff.shared_core == ("SLC26A5",)
    assert diff.only_in_b == ("DSPP",)


def test_codon_usage_profile_extension_hook() -> None:
    profile = CodonUsageProfile(tax_id=9606, gc_content=0.52, codon_frequencies={"ATG": 1.0})
    taxon = TaxonInfo(9606, "Homo sapiens", (1, 9606), {"order": "Primates"}, profile)
    assert taxon.codon_profile is not None
    assert taxon.codon_profile.gc_content == pytest.approx(0.52)


@pytest.mark.skipif(
    not VERTEBRATA_SQLITE.exists(),
    reason="Cached Vertebrata NCBI Orthologs SQLite index not built on this machine",
)
def test_real_ncbi_vertebrata_validation_smoke() -> None:
    # Smoke-verify real NCBI Vertebrata data: echolocation Prestin negative & frog-vs-whale diff
    taxa = [51298, 59479, 9739, 9733, 9402, 9771, 9606, 10090, 8364]
    idx = ConvergenceIndex.from_sqlite(VERTEBRATA_SQLITE, tax_ids=taxa, anchor_tax_ids=[9606])
    echo = idx.query_convergence(
        trait="echolocation",
        trait_tax_ids=[51298, 59479, 9739, 9733],
        background_tax_ids=[9402, 9771, 9606, 10090],
        mode=ConvergenceMode.PRESENCE,
        inspect_symbols=["SLC26A5"],
    )
    assert echo.status == ResolutionStatus.UNRESOLVED
    slc = echo.diagnostics["inspected_symbols"]["SLC26A5"][0]
    assert slc["trait_present"] == 4
    assert slc["background_present"] == 4
    assert slc["clade_balanced_delta"] == 0.0

    diff_fw = idx.diff_species(8364, 9739, anchor_tax_id=9606)
    assert diff_fw.shared_core_count > 10000
    assert diff_fw.warning is not None

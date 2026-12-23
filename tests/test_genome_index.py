"""Tests for disk-backed indexed reference genome engine (.fai + SQLite) & REST API."""

from __future__ import annotations

import gzip
import json
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.request import Request, urlopen

import pytest

from fabricabio.design.document import DesignDocument
from fabricabio.design.session import DesignSession
from fabricabio.features.genome_index import (
    BIN_THRESHOLD_GENES,
    VALID_ORGAN_REGIONS,
    GenomeIndexManager,
    ReferenceGenomeIndex,
    build_sqlite_from_gff,
    index_fasta,
    read_fasta_slice,
)
from fabricabio.gui.server import Workspace, make_handler


def _write_sample_fasta(path: Path) -> Path:
    # Multi-contig FASTA with 10-bp wrapped lines and an unplaced scaffold
    text = (
        ">chr1 synthetic chromosome 1\n"
        "ACGTACGTAC\n"
        "GGGGTTTTAA\n"
        "CCGGAA\n"
        ">chr4 synthetic chromosome 4\n"
        "TTTAAACCCG\n"
        "GGGTTTAAAC\n"
        ">scaffold_unplaced_1\n"
        "ATCGATCGAT\n"
    )
    path.write_text(text, encoding="utf-8")
    return path


def _write_sample_gff3(path: Path, *, gz: bool = False) -> Path:
    lines = [
        "##gff-version 3",
        "##sequence-region chr1 1 26",
        "##sequence-region chr4 1 20",
        "##sequence-region scaffold_unplaced_1 1 10",
        "chr1\tref\tgene\t1\t20\t.\t+\t.\tID=g_mstn;Name=MSTN;gene=MSTN;description=Myostatin",
        "chr1\tref\tmRNA\t1\t20\t.\t+\t.\tID=t_mstn;Parent=g_mstn;Name=MSTN-201",
        "chr1\tref\texon\t1\t8\t.\t+\t.\tID=e_mstn_1;Parent=t_mstn;Name=Exon1",
        "chr1\tref\tCDS\t2\t8\t.\t+\t0\tID=c_mstn_1;Parent=t_mstn;Name=CDS1",
        "chr4\tref\tgene\t3\t18\t.\t-\t.\tID=g_hmga2;Name=HMGA2;gene=HMGA2",
        "chr4\tref\tmRNA\t3\t18\t.\t-\t.\tID=t_hmga2;Parent=g_hmga2;Name=HMGA2-201",
        "scaffold_unplaced_1\tref\tgene\t1\t9\t.\t+\t.\tID=g_scaf;Name=SCAF1;gene=SCAF1",
    ]
    payload = "\n".join(lines) + "\n"
    if gz:
        with gzip.open(path, "wt", encoding="utf-8") as fh:
            fh.write(payload)
    else:
        path.write_text(payload, encoding="utf-8")
    return path


def test_fai_indexing_and_byte_offset_slicing(tmp_path: Path) -> None:
    fa = _write_sample_fasta(tmp_path / "ref.fa")
    fai = index_fasta(fa)
    assert (tmp_path / "ref.fa.fai").exists()
    assert set(fai.keys()) == {"chr1", "chr4", "scaffold_unplaced_1"}
    assert fai["chr1"].length == 26
    assert fai["chr4"].length == 20

    # Slice across line boundaries (1-based inclusive)
    assert read_fasta_slice(fa, "chr1", 1, 10, fai=fai) == "ACGTACGTAC"
    assert read_fasta_slice(fa, "chr1", 8, 15, fai=fai) == "TACGGGGT"
    assert read_fasta_slice(fa, "chr1", 21, 26, fai=fai) == "CCGGAA"
    # chr prefix fallback
    assert read_fasta_slice(fa, "4", 1, 6, fai=fai) == "TTTAAA"
    # Re-reading existing .fai works identically
    fai2 = index_fasta(fa)
    assert fai2["chr1"] == fai["chr1"]


@pytest.mark.parametrize("gz", [False, True])
def test_gff3_sqlite_indexing_tree_search_and_patches(tmp_path: Path, gz: bool) -> None:
    fa = _write_sample_fasta(tmp_path / "ref.fa")
    fai = index_fasta(fa)
    gff = _write_sample_gff3(tmp_path / ("ann.gff3.gz" if gz else "ann.gff3"), gz=gz)
    db = build_sqlite_from_gff(
        gff, tmp_path / "ref.sqlite", species="rabbit", assembly="TestAsm", fasta_path=fa, fai=fai
    )
    idx = ReferenceGenomeIndex(db, fasta_path=fa)

    st = idx.status()
    assert st["assembly"] == "TestAsm"
    assert st["source"] == "local"
    assert st["fasta_loaded"] is True
    assert st["chromosome_count"] == 2
    assert st["scaffold_count"] == 1
    assert st["gene_count"] == 3
    assert st["coupled_gene_count"] == 2  # MSTN & HMGA2 auto-tagged for rabbit!

    # Root -> chromosomes + collapsed scaffolds folder
    root = idx.get_tree_children("root")
    ids = [c["id"] for c in root["children"]]
    assert ids == ["chrom:chr1", "chrom:chr4", "scaffolds"]

    scaffs = idx.get_tree_children("scaffolds")
    assert [c["id"] for c in scaffs["children"]] == ["chrom:scaffold_unplaced_1"]

    # Chrom -> Gene -> Transcript -> Exon/CDS
    chr1_genes = idx.get_tree_children("chrom:chr1")["children"]
    assert len(chr1_genes) == 1
    g = chr1_genes[0]
    assert g["symbol"] == "MSTN"
    assert g["coupled_to_model"] is True
    assert "limbs_muscle" in g["organs"]

    txs = idx.get_tree_children(g["id"])["children"]
    assert len(txs) == 1 and txs[0]["kind"] == "transcript"
    subs = idx.get_tree_children(txs[0]["id"])["children"]
    assert {s["kind"] for s in subs} == {"exon", "CDS"}

    # Coordinate search & symbol search
    csearch = idx.search("chr4:1-10")
    assert csearch["mode"] == "coordinates"
    assert [r["symbol"] for r in csearch["results"]] == ["HMGA2"]
    assert csearch["results"][0]["path_ids"] == ["root", "chrom:chr4", "gene:g_hmga2"]

    # Copy-on-write patch overlay (FASTA stays untouched on disk)
    raw_before = fa.read_text(encoding="utf-8")
    sl0 = idx.get_slice("chr1", 1, 10)
    assert sl0["sequence"] == "ACGTACGTAC"

    patch = idx.add_patch(
        contig="chr1",
        start=3,
        end=5,
        ref_seq="GTA",
        alt_seq="TTT",
        gene_symbol="MSTN",
        note="test edit",
    )
    sl1 = idx.get_slice("chr1", 1, 10)
    assert sl1["sequence"] == "ACTTT" + "CGTAC"
    assert len(sl1["applied_patches"]) == 1
    assert fa.read_text(encoding="utf-8") == raw_before

    assert idx.clear_patches(patch.id) == 1
    assert idx.get_slice("chr1", 1, 10)["sequence"] == "ACGTACGTAC"


def test_automatic_10mb_binning_over_200_genes(tmp_path: Path) -> None:
    gff = tmp_path / "dense.gff3"
    n_genes = BIN_THRESHOLD_GENES + 45
    lines = ["##gff-version 3", "##sequence-region chr2 1 30000000"]
    for i in range(n_genes):
        pos = 1000 + i * 100_000  # spans 0..24.5 Mb -> 3 bins (0-10, 10-20, 20-30 Mb)
        lines.append(
            f"chr2\tref\tgene\t{pos}\t{pos + 500}\t.\t+\t.\tID=g{i};Name=GENE{i};gene=GENE{i}"
        )
    gff.write_text("\n".join(lines) + "\n", encoding="utf-8")
    db = build_sqlite_from_gff(
        gff, tmp_path / "dense.sqlite", species="mouse", assembly="DenseTest"
    )
    idx = ReferenceGenomeIndex(db)

    bins = idx.get_tree_children("chrom:chr2")["children"]
    assert len(bins) == 3
    assert all(b["kind"] == "bin" for b in bins)
    assert sum(b["count"] for b in bins) == n_genes

    bin0_genes = idx.get_tree_children(bins[0]["id"])["children"]
    assert len(bin0_genes) == bins[0]["count"]

    # Search returns ancestor path including the 10 Mb bin
    res = idx.search("GENE150")["results"]
    assert len(res) == 1
    assert len(res[0]["path_ids"]) == 4
    assert res[0]["path_ids"][2].startswith("bin:chr2:")


@pytest.mark.parametrize(
    "species,expected_asm,expected_chroms",
    [
        ("mouse", "GRCm39", 22),
        ("rabbit", "mOryCun1.1", 24),
    ],
)
def test_builtin_presets_and_organ_loci(
    tmp_path: Path, species: str, expected_asm: str, expected_chroms: int
) -> None:
    mgr = GenomeIndexManager(tmp_path / "cache")
    idx = mgr.get(species)
    st = idx.status()
    assert st["assembly"] == expected_asm
    assert st["source"] == "builtin"
    assert st["chromosome_count"] == expected_chroms
    assert st["coupled_gene_count"] == 8
    assert st["gene_count"] >= 35

    for region in VALID_ORGAN_REGIONS:
        ol = idx.get_organ_loci(region)
        assert ol["region"] == region
        assert ol["count"] >= 1, f"{species} missing loci for {region}"
        for loc in ol["loci"]:
            assert loc["path_ids"][0] == "root"
            assert loc["path_ids"][-1] == loc["id"]
            assert region in loc["organs"]


def test_genome_ref_http_api_endpoints(tmp_path: Path) -> None:
    designs_dir = tmp_path / "designs"
    designs_dir.mkdir()
    doc = DesignDocument.load(Path(__file__).resolve().parent.parent / "designs" / "gb1_demo.json")
    session = DesignSession(doc)
    ws = Workspace(session, None, designs_dir)
    handler_cls = make_handler(ws)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()

    def _get(path: str) -> dict:
        with urlopen(f"http://127.0.0.1:{port}{path}", timeout=10) as resp:
            assert resp.status == 200
            return json.loads(resp.read().decode("utf-8"))

    def _post(path: str, payload: dict) -> dict:
        req = Request(
            f"http://127.0.0.1:{port}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=10) as resp:
            assert resp.status == 200
            return json.loads(resp.read().decode("utf-8"))

    try:
        # 1. Status
        st = _get("/api/genome/ref/status?species=rabbit")
        assert st["assembly"] == "mOryCun1.1"
        assert st["coupled_gene_count"] == 8

        # 2. Tree root + expand chr4
        root = _get("/api/genome/ref/tree?species=rabbit&node_id=root")
        assert any(c["id"] == "chrom:chr4" for c in root["children"])
        chr4 = _get("/api/genome/ref/tree?species=rabbit&node_id=chrom:chr4")
        assert any(c["symbol"] == "HMGA2" and c["coupled_to_model"] for c in chr4["children"])

        # 3. Search
        sr = _get("/api/genome/ref/search?species=rabbit&q=HMGA2")
        assert sr["results"][0]["symbol"] == "HMGA2"

        # 4. Organ loci
        ol = _get("/api/genome/ref/organ_loci?species=rabbit&region=heart")
        assert ol["count"] >= 3
        assert any(loc["symbol"] == "MYH6" for loc in ol["loci"])

        # 5. Load local FASTA + GFF3, slice, patch, and restore builtin
        fa = _write_sample_fasta(tmp_path / "api_ref.fa")
        gff = _write_sample_gff3(tmp_path / "api_ref.gff3")
        loaded = _post(
            "/api/genome/ref/load",
            {
                "species": "rabbit",
                "fasta_path": str(fa),
                "gff_path": str(gff),
                "assembly": "LocalRabbitTest",
            },
        )
        assert loaded["ok"] is True
        assert loaded["status"]["assembly"] == "LocalRabbitTest"
        assert loaded["status"]["fasta_loaded"] is True

        sl = _get("/api/genome/ref/slice?species=rabbit&contig=chr1&start=1&end=10")
        assert sl["has_sequence"] is True
        assert sl["sequence"] == "ACGTACGTAC"

        patched = _post(
            "/api/genome/ref/patch",
            {
                "species": "rabbit",
                "contig": "chr1",
                "start": 1,
                "end": 4,
                "ref_seq": "ACGT",
                "alt_seq": "GGGG",
                "gene_symbol": "MSTN",
            },
        )
        assert patched["ok"] is True
        sl2 = _get("/api/genome/ref/slice?species=rabbit&contig=chr1&start=1&end=10")
        assert sl2["sequence"] == "GGGGACGTAC"

        restored = _post("/api/genome/ref/load", {"species": "rabbit", "preset": "builtin"})
        assert restored["status"]["assembly"] == "mOryCun1.1"
    finally:
        srv.shutdown()
        srv.server_close()

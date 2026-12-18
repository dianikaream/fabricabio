"""Tests for multi-chromosome genomes, multi-record I/O, DesignSession, and Genome UI API."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from fabricabio.design.document import DesignDocument
from fabricabio.design.registry import BackendRegistry
from fabricabio.design.session import DesignError, DesignSession
from fabricabio.design.views import demo_multi_genome, genome_view
from fabricabio.engine import DiskCache
from fabricabio.features.genome import (
    ContigData,
    MultiGenomeData,
    add_contig,
    apply_edit,
    cds_to_sequence_feature,
    edited_genome_feature,
    extract_cds_protein,
    genome_feature,
    insert_sequence,
    invert_region,
    knockout_feature,
    make_annotation,
    make_genome,
    mutate_codon,
    remove_contig,
    rename_contig,
    replace_feature,
)
from fabricabio.features.genome_io import (
    SBOL_FORMATS,
    export_genome_text,
    genbank_to_string,
    genome_to_sbol,
    import_genome_text,
    read_fasta_multi,
    read_genbank_multi,
    read_sbol_multi,
    sbol_available,
    write_fasta_genome,
    write_genbank,
    write_sbol,
)
from fabricabio.gui.server import Workspace, make_server

# ------------------------------------------------------------------ fixtures


def _two_contig_genome() -> MultiGenomeData:
    return demo_multi_genome()


# --------------------------------------------------- multi-chromosome core


def test_multichrom_creation_and_contig_ops() -> None:
    mg = _two_contig_genome()
    assert isinstance(mg, MultiGenomeData)
    assert isinstance(mg.contigs[0], ContigData)
    assert len(mg.contigs) == 2
    assert mg.contig_ids == ("chr1", "pExpression")
    assert mg.contig("chr1").kind == "chromosome"
    assert mg.contig("pExpression").kind == "plasmid"
    assert len(mg) == len(mg.contig("chr1")) + len(mg.contig("pExpression"))

    # Ambiguous contig() without contig_id raises when >1 contig
    with pytest.raises(ValueError, match="pass contig_id"):
        mg.contig()

    # Add a third contig (linear synthetic chromosome)
    extra = make_genome(
        "chr2",
        "ATG" + "GCT" * 10 + "TAA",
        circular=False,
        kind="chromosome",
        annotations=[make_annotation("cds2", "cds", 0, 36, 1, "CDS2")],
    )
    res_add = add_contig(mg, extra)
    mg3 = res_add.genome
    assert isinstance(mg3, MultiGenomeData)
    assert mg3.contig_ids == ("chr1", "pExpression", "chr2")

    # Duplicate contig name rejected
    with pytest.raises(ValueError, match="already exists"):
        add_contig(mg3, extra)

    # Rename contig
    res_ren = rename_contig(mg3, "chr2", "chr_aux")
    mg_ren = res_ren.genome
    assert mg_ren.contig_ids == ("chr1", "pExpression", "chr_aux")
    assert mg_ren.contig("chr_aux").sequence == extra.sequence

    # Remove contig
    res_rm = remove_contig(mg_ren, "chr_aux")
    mg2 = res_rm.genome
    assert mg2.contig_ids == ("chr1", "pExpression")

    # Cannot remove last remaining contig
    mg1 = remove_contig(mg2, "pExpression").genome
    with pytest.raises(ValueError, match="last contig"):
        remove_contig(mg1, "chr1")


def test_multichrom_targeted_edits_and_auto_resolution() -> None:
    mg = _two_contig_genome()
    chr1_before = mg.contig("chr1").sequence

    # Mutate codon 3 of egfp_cds on pExpression without specifying contig_id (unique feature ID)
    res = mutate_codon(mg, "egfp_cds", 3, "TAA")
    assert isinstance(res.genome, MultiGenomeData)
    assert res.genome.contig("chr1").sequence == chr1_before
    assert any("premature stop" in w for w in res.warnings)
    tr = extract_cds_protein(res.genome, "egfp_cds")
    assert not tr.valid
    assert tr.internal_stop_codons == (3,)

    # Targeted insert on chr1 leaves pExpression untouched
    p_before = mg.contig("pExpression").sequence
    res_ins = insert_sequence(mg, "GGATCC", position=10, contig_id="chr1")
    assert res_ins.genome.contig("pExpression").sequence == p_before
    assert len(res_ins.genome.contig("chr1")) == len(chr1_before) + 6

    # Replace feature + knockout + invert via apply_edit with contig_id
    res_rep = replace_feature(mg, "RBS_egfp", "AAGGAGGT", contig_id="pExpression")
    assert res_rep.genome.feature_sequence("RBS_egfp", contig_id="pExpression") == "AAGGAGGT"

    res_ko = knockout_feature(mg, "RBS_1", contig_id="chr1")
    assert "RBS_1" not in {a.id for a in res_ko.genome.contig("chr1").annotations}
    assert len(res_ko.genome.contig("pExpression")) == len(p_before)

    res_inv = invert_region(mg, 0, 12, contig_id="chr1")
    assert len(res_inv.genome.contig("chr1")) == len(chr1_before)

    # Dict dispatch for contig-level ops
    res_add = apply_edit(
        mg,
        {"op": "add_contig", "name": "pAux", "sequence": "ATGCGTAAATAA", "kind": "plasmid"},
    )
    assert "pAux" in res_add.genome.contig_ids


def test_multichrom_dag_and_disk_cache(tmp_path: Path) -> None:
    mg = _two_contig_genome()
    cache = DiskCache(tmp_path / "cache")
    edits = [
        {
            "op": "mutate_codon",
            "contig_id": "pExpression",
            "feature": "egfp_cds",
            "codon": 2,
            "sequence": "GCT",
        }
    ]
    base = genome_feature("org", mg)
    edited = edited_genome_feature("org_edited", base, edits)
    seq_node = cds_to_sequence_feature(edited, "egfp_cds", contig_id="pExpression")

    r1 = seq_node.evaluate(cache)
    assert r1.value.molecule == "protein"
    assert r1.value.sequence.startswith("MA")  # codon 2 mutated from V to A

    # Second graph hits DiskCache with pickle-free serialization
    base2 = genome_feature("org", mg)
    edited2 = edited_genome_feature("org_edited", base2, edits)
    seq_node2 = cds_to_sequence_feature(edited2, "egfp_cds", contig_id="pExpression")
    assert cache.get(edited2.key()) is not None
    r2 = seq_node2.evaluate(cache)
    assert r2.value.sequence == r1.value.sequence


# --------------------------------------------------- multi-record I/O


def test_multichrom_genbank_and_fasta_roundtrip(tmp_path: Path) -> None:
    mg = _two_contig_genome()

    gb_path = tmp_path / "demo.gb"
    write_genbank(mg, gb_path)
    mg_gb = read_genbank_multi(gb_path, name=mg.name)
    assert mg_gb.contig_ids == mg.contig_ids
    for orig, loaded in zip(mg.contigs, mg_gb.contigs, strict=True):
        assert loaded.sequence == orig.sequence
        assert loaded.circular == orig.circular
        assert loaded.kind == orig.kind
        assert len(loaded.annotations) == len(orig.annotations)
        for a0, a1 in zip(orig.annotations, loaded.annotations, strict=True):
            assert (a1.start, a1.end, a1.strand, a1.role) == (
                a0.start,
                a0.end,
                a0.strand,
                a0.role,
            )

    fa_path = tmp_path / "demo.fasta"
    write_fasta_genome(mg, fa_path)
    mg_fa = read_fasta_multi(fa_path, name=mg.name, circular=True)
    assert mg_fa.contig_ids == mg.contig_ids
    for orig, loaded in zip(mg.contigs, mg_fa.contigs, strict=True):
        assert loaded.sequence == orig.sequence


@pytest.mark.skipif(not sbol_available(), reason="sbol3 not installed")
@pytest.mark.parametrize("fmt", SBOL_FORMATS)
def test_multichrom_sbol3_roundtrip_and_validate(tmp_path: Path, fmt: str) -> None:
    mg = _two_contig_genome()
    doc = genome_to_sbol(mg)
    report = doc.validate()
    assert len(report.errors) == 0, f"SBOL3 errors: {report.errors}"
    assert len(report.warnings) == 0, f"SBOL3 warnings: {report.warnings}"

    out = tmp_path / f"demo.{fmt.replace('-', '')}"
    write_sbol(mg, out, file_format=fmt)
    loaded = read_sbol_multi(out, file_format=fmt)
    assert loaded.name == mg.name
    assert loaded.contig_ids == mg.contig_ids
    for orig, c in zip(mg.contigs, loaded.contigs, strict=True):
        assert c.sequence == orig.sequence
        assert c.circular == orig.circular
        assert c.kind == orig.kind
        assert len(c.annotations) == len(orig.annotations)
        for a0, a1 in zip(orig.annotations, c.annotations, strict=True):
            assert (a1.id, a1.role, a1.start, a1.end, a1.strand) == (
                a0.id,
                a0.role,
                a0.start,
                a0.end,
                a0.strand,
            )


def test_import_export_text_helpers() -> None:
    mg = _two_contig_genome()
    gb_text, errs, warns = export_genome_text(mg, "genbank")
    assert errs == [] and warns == []
    mg_gb = import_genome_text(gb_text, "genbank", name=mg.name)
    assert mg_gb.contig_ids == mg.contig_ids

    fa_text, _, _ = export_genome_text(mg, "fasta")
    mg_fa = import_genome_text(fa_text, "fasta", name=mg.name)
    assert len(mg_fa.contigs) == 2

    if sbol_available():
        ttl_text, s_errs, s_warns = export_genome_text(mg, "ttl")
        assert s_errs == [] and s_warns == []
        mg_sbol = import_genome_text(ttl_text, "ttl")
        assert mg_sbol.contig_ids == mg.contig_ids


# ------------------------------------------- DesignDocument & DesignSession


def test_existing_designs_backwards_compatible() -> None:
    designs_dir = Path("designs")
    for p in sorted(designs_dir.glob("*.json")):
        doc = DesignDocument.load(p)
        assert doc.genome is None
        assert "genome" not in doc.to_dict()


def test_design_document_and_session_genome_undo_redo(tmp_path: Path) -> None:
    doc = DesignDocument.load(Path("designs/gb1_demo.json"))
    session = DesignSession(doc, BackendRegistry(Path(".")))
    assert "genome" not in session.nodes

    # Attach multi-chromosome genome -> lazy node added, nothing computed
    mg = _two_contig_genome()
    session.set_genome(mg, "Load demo")
    assert "genome" in session.nodes
    assert session.node_status("genome") == "not_computed"

    # Save & reload DesignDocument with genome
    saved = tmp_path / "with_genome.json"
    session.doc.save(saved)
    reloaded = DesignDocument.load(saved)
    assert reloaded.genome is not None
    assert reloaded.genome.contig_ids == ("chr1", "pExpression")

    # Add contig -> undo -> redo
    session.add_genome_contig("pExtra", "ATGGCTAAATAA", circular=True, kind="plasmid")
    assert "pExtra" in session.doc.genome.contig_ids
    session.undo()
    assert "pExtra" not in session.doc.genome.contig_ids
    session.redo()
    assert "pExtra" in session.doc.genome.contig_ids

    # Rename & remove contig
    session.rename_genome_contig("pExtra", "pExtra2")
    assert "pExtra2" in session.doc.genome.contig_ids
    session.remove_genome_contig("pExtra2")
    assert "pExtra2" not in session.doc.genome.contig_ids

    # Sync valid CDS to protein target -> undo restores original GB1 target
    orig_seq = session.doc.target.sequence
    label, warns = session.sync_cds_to_target("egfp_cds", contig_id="pExpression")
    assert "EGFP" in label or "egfp_cds" in label
    assert warns == ()
    assert session.doc.target.sequence.startswith("MVSKGEELFT")
    session.undo()
    assert session.doc.target.sequence == orig_seq

    # Mutate codon to premature stop -> sync_cds_to_target refuses
    _, m_warns = session.apply_genome_edit(
        {
            "op": "mutate_codon",
            "contig_id": "pExpression",
            "feature": "egfp_cds",
            "codon": 3,
            "sequence": "TAA",
        }
    )
    assert any("premature stop" in w for w in m_warns)
    with pytest.raises(DesignError, match="internal stop"):
        session.sync_cds_to_target("egfp_cds", contig_id="pExpression")

    # Undo restores clean CDS
    session.undo()
    gv = genome_view(session)
    egfp = [a for a in gv["contigs"][1]["annotations"] if a["id"] == "egfp_cds"][0]
    assert egfp["cds"]["valid"] is True


# --------------------------------------------------- Web CAD HTTP API


def _req(base: str, method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(base + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def test_web_api_genome_endpoints(tmp_path: Path) -> None:
    src = Path("designs/gb1_demo.json")
    doc = DesignDocument.load(src)
    session = DesignSession(doc, BackendRegistry(Path(".")))
    ws = Workspace(session, src.resolve(), src.resolve().parent)
    server = make_server(ws, "127.0.0.1", 0)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # Initially no genome
        st, g0 = _req(base, "GET", "/api/genome")
        assert st == 200 and g0["has_genome"] is False

        # Export without genome -> 400
        st, err = _req(base, "GET", "/api/genome/export?format=genbank")
        assert st == 400 and "no genome" in err["error"]

        # Load demo multi-chromosome genome
        st, r = _req(base, "POST", "/api/genome/load", {"demo": True})
        assert st == 200 and r["ok"] is True
        assert r["genome"]["n_contigs"] == 2

        # Add, rename, remove contig
        st, r = _req(
            base,
            "POST",
            "/api/genome/contig/add",
            {"name": "pTest", "sequence": "ATGAAACCCGGGTAA", "kind": "plasmid", "circular": True},
        )
        assert st == 200 and r["genome"]["n_contigs"] == 3

        st, r = _req(
            base,
            "POST",
            "/api/genome/contig/rename",
            {"contig_id": "pTest", "new_name": "pRenamed"},
        )
        assert st == 200 and any(c["name"] == "pRenamed" for c in r["genome"]["contigs"])

        st, r = _req(base, "POST", "/api/genome/contig/remove", {"contig_id": "pRenamed"})
        assert st == 200 and r["genome"]["n_contigs"] == 2

        # Apply edit with warning + Undo
        st, r = _req(
            base,
            "POST",
            "/api/genome/edit",
            {
                "op": "mutate_codon",
                "contig_id": "pExpression",
                "feature": "egfp_cds",
                "codon": 3,
                "sequence": "TAA",
            },
        )
        assert st == 200 and any("premature stop" in w for w in r["warnings"])
        st, _ = _req(base, "POST", "/api/undo", {})
        assert st == 200

        # Export GenBank, FASTA, and all SBOL3 formats
        for fmt in ("genbank", "fasta", *SBOL_FORMATS):
            if fmt in SBOL_FORMATS and not sbol_available():
                continue
            st, exp = _req(base, "GET", f"/api/genome/export?format={fmt}")
            assert st == 200
            assert exp["content"]
            assert exp["validation_errors"] == []
            assert exp["validation_warnings"] == []

        # Import GenBank text back
        gb_text = genbank_to_string(_two_contig_genome())
        st, imp = _req(
            base,
            "POST",
            "/api/genome/import",
            {"format": "genbank", "content": gb_text, "name": "ImportedOrg"},
        )
        assert st == 200 and imp["genome"]["name"] == "ImportedOrg"
        assert imp["genome"]["n_contigs"] == 2

        # Extract CDS into design target
        st, ext = _req(
            base,
            "POST",
            "/api/genome/extract_cds",
            {"feature_id": "egfp_cds", "contig_id": "pExpression"},
        )
        assert st == 200
        assert ext["state"]["document"]["target"]["sequence"].startswith("MVSKGEELFT")
    finally:
        server.shutdown()
        server.server_close()

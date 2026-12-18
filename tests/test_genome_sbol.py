"""Tests for Milestone 5 genome-level editing and SBOL3 / GenBank interoperability."""

from __future__ import annotations

import random
import warnings
from dataclasses import replace

import pytest

from fabricabio.engine import DiskCache
from fabricabio.features import genome_io as gio
from fabricabio.features.genome import (
    GenomeData,
    apply_edit,
    cds_to_sequence_feature,
    delete_region,
    edited_genome_feature,
    extract_cds_protein,
    genome_feature,
    insert_cassette,
    insert_sequence,
    invert_region,
    knockout_feature,
    make_annotation,
    make_genome,
    mutate_codon,
    replace_feature,
    reverse_complement,
    substitute_bases,
)
from fabricabio.features.sequence import mutation_feature

needs_sbol = pytest.mark.skipif(not gio.sbol_available(), reason="optional sbol3 not installed")

# AAA TTGACA CCC AGGAGG GG ATGAAATTTGGGTAA TTTTT GCATGC AAA   (49 bp)
SEQ = "AAA" + "TTGACA" + "CCC" + "AGGAGG" + "GG" + "ATGAAATTTGGGTAA" + "TTTTT" + "GCATGC" + "AAA"


def plasmid(circular: bool = True) -> GenomeData:
    anns = [
        make_annotation("p", "promoter", 3, 9, 1, "P1"),
        make_annotation("r", "rbs", 12, 18),
        make_annotation("c", "cds", 20, 35, 1, "demo", {"product": ["demo peptide"]}),
        make_annotation("t", "terminator", 35, 40, 0),
        make_annotation("rv", "gene", 40, 46, -1),
    ]
    if circular:
        anns.append(make_annotation("o", "origin", 46, 3))
    return make_genome("pTEST", SEQ, circular=circular, description="test", annotations=anns)


def by_id(g: GenomeData) -> dict:
    return {a.id: a for a in g.annotations}


def feature_bases(g: GenomeData, fid: str) -> str:
    """Top-strand bases of a feature."""
    a = g.annotation(fid)
    n = len(g)
    idx = [(a.start + i) % n if g.circular else a.start + i for i in range(a.length(n))]
    return "".join(g.sequence[i] for i in idx)


# -- data model ---------------------------------------------------------------------


def test_annotation_validation():
    with pytest.raises(ValueError):
        make_genome("x", "ACGT", annotations=[make_annotation("a", "gene", 3, 1)])  # wrap on linear
    with pytest.raises(ValueError):
        make_genome("x", "ACGT", annotations=[make_annotation("a", "gene", 1, 1)])  # empty
    with pytest.raises(ValueError):
        make_genome("x", "ACGT", annotations=[make_annotation("a", "gene", 0, 9)])  # outside
    with pytest.raises(ValueError):
        make_genome(
            "x",
            "ACGT",
            annotations=[make_annotation("a", "gene", 0, 1), make_annotation("a", "gene", 1, 2)],
        )
    with pytest.raises(ValueError):
        make_genome("x", "ACGU-")
    g = make_genome(
        "x", "ACGTACGT", circular=True, annotations=[make_annotation("w", "gene", 6, 2)]
    )
    assert g.annotation("w").wraps_origin() and g.annotation("w").length(8) == 4
    assert g.feature_sequence("w") == "GTAC"


def test_params_roundtrip_is_lossless():
    g = plasmid()
    g = mutate_codon(g, "c", 2, "GCG").genome
    assert GenomeData.from_params(g.to_params()) == g


# -- insertion -------------------------------------------------------------------------


def test_insert_shifts_downstream_and_keeps_upstream():
    g = plasmid()
    r = insert_sequence(g, "GGGG", position=10)
    a = by_id(r.genome)
    assert r.genome.sequence[10:14] == "GGGG" and len(r.genome) == 53
    assert (a["p"].start, a["p"].end) == (3, 9)
    assert (a["r"].start, a["r"].end) == (16, 22)
    assert (a["c"].start, a["c"].end) == (24, 39)
    assert (a["o"].start, a["o"].end) == (50, 3)  # wrapping origin shifts its start only
    assert r.warnings == ()
    assert g.sequence == SEQ  # input unchanged


def test_insert_inside_cds_warns_and_extends_cds():
    g = plasmid()
    r = insert_sequence(g, "GGG", position=25)
    assert any("inside CDS c" in w for w in r.warnings)
    assert (r.genome.annotation("c").start, r.genome.annotation("c").end) == (20, 38)


def test_insert_relative_to_feature_boundaries():
    g = plasmid()
    before = insert_sequence(g, "AAAA", feature="c", where="before").genome
    assert before.feature_sequence("c") == "ATGAAATTTGGGTAA"
    assert before.annotation("c").start == 24
    after = insert_sequence(g, "AAAA", feature="c", where="after").genome
    assert after.feature_sequence("c") == "ATGAAATTTGGGTAA"
    assert after.annotation("c").end == 35
    assert after.annotation("t").start == 39


def test_insert_at_origin_of_circular_goes_inside_wrapping_feature():
    g = plasmid()
    r = insert_sequence(g, "GGGG", position=0)
    assert r.genome.sequence.startswith("GGGG")
    o = r.genome.annotation("o")
    assert (o.start, o.end) == (50, 7)
    assert feature_bases(r.genome, "o") == "AAAGGGGAAA"
    assert any("inside origin o" in w for w in r.warnings)
    end = insert_sequence(g, "GGGG", position=len(g)).genome
    assert end == r.genome.__class__(**{**r.genome.__dict__, "edit_history": end.edit_history})


def test_insert_cassette_carries_annotations_with_unique_ids():
    g = plasmid()
    cassette = make_genome(
        "cas",
        "ATGAAATAA",
        annotations=[make_annotation("c", "cds", 0, 9), make_annotation("s", "scar", 0, 2)],
    )
    # ids clash with existing "c": made unique
    r = insert_cassette(g, cassette, position=18)
    ids = [a.id for a in r.genome.annotations]
    assert "c_2" in ids and "s" in ids and len(ids) == len(set(ids))
    assert r.genome.feature_sequence("c_2") == "ATGAAATAA"
    r2 = insert_cassette(
        g,
        "ACGTAC",
        feature="r",
        where="after",
        annotations=[{"id": "ins", "role": "scar", "start": 0, "end": 6}],
    )
    assert r2.genome.annotation("ins").start == 18
    assert r2.genome.edit_history[-1].operation == "insert_cassette"


# -- deletion / knockout ------------------------------------------------------------


def test_delete_region_shifts_and_trims():
    g = plasmid()
    r = delete_region(g, 5, 7)
    a = by_id(r.genome)
    assert (a["p"].start, a["p"].end) == (3, 7)
    assert (a["r"].start, a["r"].end) == (10, 16)
    assert any("promoter p" in w and ("trimmed" in w or "deletion inside" in w) for w in r.warnings)
    inside = delete_region(g, 22, 28)
    assert any("deletion inside CDS c" in w for w in inside.warnings)
    assert inside.genome.annotation("c").length(len(inside.genome)) == 9


def test_delete_across_origin_rotates_circular_genome():
    g = plasmid()
    r = delete_region(g, 47, 2)  # deletes bases 47,48,0,1
    assert r.genome.sequence == SEQ[2:47]
    a = by_id(r.genome)
    assert (a["p"].start, a["p"].end) == (1, 7)
    assert feature_bases(r.genome, "p") == "TTGACA"
    assert feature_bases(r.genome, "o") == "AA"


def test_delete_refuses_whole_sequence_and_linear_wrap():
    g = plasmid()
    with pytest.raises(ValueError):
        delete_region(g, 0, len(g))
    lin = plasmid(circular=False)
    with pytest.raises(ValueError):
        delete_region(lin, 45, 3)


def test_knockout_feature_removes_it_and_trims_overlaps():
    g = plasmid()
    r = knockout_feature(g, "r")
    assert "r" not in by_id(r.genome)
    assert len(r.genome) == len(g) - 6
    assert r.genome.feature_sequence("c") == "ATGAAATTTGGGTAA"
    assert r.genome.annotation("c").start == 14
    # overlapping feature: rv overlaps nothing; knock out origin (wrapping)
    r2 = knockout_feature(g, "o")
    assert "o" not in by_id(r2.genome)
    assert len(r2.genome) == len(g) - 6


# -- replacement ----------------------------------------------------------------------


def test_replace_feature_promoter_swaps_and_shifts_downstream():
    g = plasmid()
    r = replace_feature(g, "p", "TTGACAGGCTAGCTCAGTCCTAGGTATAAT")  # longer promoter
    a = by_id(r.genome)
    assert r.genome.feature_sequence("p") == "TTGACAGGCTAGCTCAGTCCTAGGTATAAT"
    delta = 30 - 6
    assert a["r"].start == 12 + delta
    assert a["c"].start == 20 + delta
    assert (a["o"].start, a["o"].end) == (46 + delta, 3)
    assert a["p"].role == "promoter" and a["p"].name == "P1"


def test_replace_reverse_strand_feature_uses_feature_orientation():
    g = plasmid()
    original = g.feature_sequence("rv")
    r = replace_feature(g, "rv", "GGGCCC")
    assert r.genome.feature_sequence("rv") == "GGGCCC"
    assert original != "GGGCCC"
    assert r.genome.annotation("rv").strand == -1


def test_replace_wrapping_origin_feature():
    g = plasmid()
    r = replace_feature(g, "o", "CC")
    o = r.genome.annotation("o")
    assert feature_bases(r.genome, "o") == "CC"
    assert o.role == "origin"
    assert r.genome.feature_sequence("p") == "TTGACA"


# -- substitutions and codon edits ----------------------------------------------------


def test_substitute_bases_and_indel():
    g = plasmid()
    r = substitute_bases(g, 4, "C")
    assert r.genome.sequence[4] == "C" and len(r.genome) == len(g)
    ins = substitute_bases(g, 10, "GG", length=0)  # pure insertion
    assert len(ins.genome) == len(g) + 2
    assert len(ins.genome.annotations) == len(g.annotations)


def test_mutate_codon_forward_and_reverse_strand():
    g = plasmid()
    r = mutate_codon(g, "c", 2, "GCG")
    assert r.genome.feature_sequence("c") == "ATGGCGTTTGGGTAA"
    assert extract_cds_protein(r.genome, "c").protein == "MAFG"
    assert r.warnings == ()

    cds = "ATGAAATTTGGGTAA"
    seq = "CCCC" + reverse_complement(cds) + "GGGG" + cds
    rg = make_genome(
        "r",
        seq,
        annotations=[
            make_annotation("rev", "cds", 4, 19, -1),
            make_annotation("fwd", "cds", 23, 38),
        ],
    )
    for k, codon in [(1, "GTG"), (3, "GCG"), (5, "TAG")]:
        a = mutate_codon(rg, "rev", k, codon).genome.feature_sequence("rev")
        b = mutate_codon(rg, "fwd", k, codon).genome.feature_sequence("fwd")
        assert a == b
        assert a[3 * (k - 1) : 3 * k] == codon
    # boundary codons keep the CDS annotation intact
    first = mutate_codon(rg, "rev", 1, "GTG").genome
    assert first.annotation("rev").length(len(first)) == 15


def test_mutate_codon_reports_premature_stop_and_lost_terminal_stop():
    g = plasmid()
    r = mutate_codon(g, "c", 3, "TAG")
    assert any("premature stop" in w for w in r.warnings)
    tr = extract_cds_protein(r.genome, "c")
    assert tr.internal_stop_codons == (3,) and not tr.valid
    lost = mutate_codon(g, "c", 5, "CAA")
    assert any("terminal stop" in w for w in lost.warnings)
    with pytest.raises(ValueError):
        mutate_codon(g, "p", 1, "AAA")
    with pytest.raises(ValueError):
        mutate_codon(g, "c", 99, "AAA")


def test_cds_translation_checks_frameshift_start_and_stops():
    g = plasmid()
    ok = extract_cds_protein(g, "c")
    assert ok.protein == "MKFG" and ok.valid
    fs = substitute_bases(g, 23, "A", length=0).genome  # 1 bp insertion -> frameshift
    tr = extract_cds_protein(fs, "c")
    assert not tr.in_frame and any("frameshift" in w for w in tr.warnings)
    nostart = substitute_bases(g, 20, "C").genome  # ATG -> CTG: still a table-11 start codon
    assert extract_cds_protein(nostart, "c").starts_with_start_codon
    nostart = substitute_bases(g, 21, "C").genome  # ATG -> ACG: not a start codon
    assert not extract_cds_protein(nostart, "c").starts_with_start_codon


# -- inversion ------------------------------------------------------------------------


def test_invert_region_flips_contained_annotations():
    g = plasmid()
    r = invert_region(g, 20, 35)
    c = r.genome.annotation("c")
    assert c.strand == -1 and (c.start, c.end) == (20, 35)
    assert r.genome.feature_sequence("c") == "ATGAAATTTGGGTAA"
    assert r.genome.sequence[20:35] == reverse_complement("ATGAAATTTGGGTAA")


def test_invert_across_origin_and_partial_overlap_warning():
    g = plasmid()
    r = invert_region(g, 46, 3)
    o = r.genome.annotation("o")
    assert o.strand == -1 and (o.start, o.end) == (46, 3)
    assert feature_bases(r.genome, "o") == reverse_complement("AAAAAA")
    part = invert_region(g, 0, 5)
    assert any("partially overlaps" in w for w in part.warnings)


def test_invert_linear():
    lin = plasmid(circular=False)
    r = invert_region(lin, 40, 46)
    rv = r.genome.annotation("rv")
    assert rv.strand == 1 and r.genome.feature_sequence("rv") == "GCATGC"


# -- randomized property checks --------------------------------------------------------


def _random_genome(rng: random.Random) -> GenomeData:
    n = rng.randint(12, 60)
    circ = rng.random() < 0.6
    seq = "".join(rng.choice("ACGT") for _ in range(n))
    anns = []
    for k in range(rng.randint(0, 6)):
        s = rng.randrange(n)
        L = rng.randint(1, n if circ else n - s)
        e = (s + L) % n if circ else s + L
        anns.append(
            make_annotation(
                f"f{k}", rng.choice(["cds", "promoter", "gene"]), s, e, rng.choice([1, -1, 0])
            )
        )
    return make_genome("g", seq, circular=circ, annotations=anns)


def _idx(g, a):
    n = len(g)
    return [(a.start + i) % n if g.circular else a.start + i for i in range(a.length(n))]


def test_randomized_edits_preserve_feature_content():
    rng = random.Random(11)
    checked = 0
    for _ in range(1500):
        g = _random_genome(rng)
        n = len(g)
        op = rng.choice(["ins", "del", "inv", "rep"])
        if op == "ins":
            p = rng.randint(0, n)
            ins = "".join(rng.choice("ACGT") for _ in range(rng.randint(1, 5)))
            r = insert_sequence(g, ins, position=p).genome
            pp = 0 if (p == n and g.circular) else p
            for a in g.annotations:
                if not a.spans_whole_circle() and (pp == a.start or pp not in _idx(g, a)):
                    assert r.feature_sequence(a.id) == g.feature_sequence(a.id)
        elif op == "del":
            s = rng.randrange(n)
            d = rng.randint(1, max(1, n // 3))
            if not g.circular and s + d > n:
                d = n - s
            if d >= n or d == 0:
                continue
            e = (s + d) % n if g.circular else s + d
            if s == e:
                continue
            r = delete_region(g, s, e).genome
            deleted = {(s + i) % n if g.circular else s + i for i in range(d)}
            ids = by_id(r)
            for a in g.annotations:
                surv_idx = [i for i in _idx(g, a) if i not in deleted]
                if not surv_idx:
                    assert a.id not in ids
                    continue
                surv = "".join(g.sequence[i] for i in surv_idx)
                got_idx = _idx(r, ids[a.id])
                assert "".join(r.sequence[i] for i in got_idx) == surv
        elif op == "inv":
            s = rng.randrange(n)
            d = rng.randint(1, n - 1)
            e = s + d
            if e > n:
                e = e - n if g.circular else n
            if s == e:
                continue
            r = invert_region(g, s, e).genome
            region = {
                (s + i) % n if g.circular else s + i
                for i in range(d if e > s or g.circular else e - s)
            }
            for a in g.annotations:
                b = set(_idx(g, a))
                if b <= region:
                    ra = r.annotation(a.id)
                    assert ra.strand == -a.strand
                    if a.strand:
                        assert r.feature_sequence(a.id) == g.feature_sequence(a.id)
                elif not b & region:
                    assert r.feature_sequence(a.id) == g.feature_sequence(a.id)
        else:
            a = rng.choice(g.annotations) if g.annotations else None
            if a is None or a.length(n) == n:
                continue
            new = "".join(rng.choice("ACGT") for _ in range(rng.randint(1, 8)))
            r = replace_feature(g, a.id, new).genome
            assert r.feature_sequence(a.id) == new
            assert len(r) == n - a.length(n) + len(new)
        checked += 1
    assert checked > 1000


# -- DAG and cache ---------------------------------------------------------------------


def test_genome_nodes_cache_reuse_and_invalidation(tmp_path):
    cache = DiskCache(tmp_path / "cache")
    base = genome_feature("g", plasmid())
    edited = edited_genome_feature(
        "e", base, [{"op": "mutate_codon", "feature": "c", "codon": 2, "sequence": "GCG"}]
    )
    protein = cds_to_sequence_feature(edited, "c")
    mutant = mutation_feature("m", protein, ["A2G"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # caching must succeed (pickle-free dataclasses)
        assert protein.evaluate(cache).value.sequence == "MAFG"
        assert mutant.evaluate(cache).value.sequence == "MGFG"
    assert cache.get(edited.key()) is not None
    assert cache.get(edited.key()).value == edited.evaluate().value
    assert cache.get(base.key()).value == plasmid()

    edited.set_params(edits=[{"op": "mutate_codon", "feature": "c", "codon": 2, "sequence": "TGG"}])
    assert not edited.is_fresh and not protein.is_fresh and not mutant.is_fresh
    assert base.is_fresh
    assert protein.evaluate(cache).value.sequence == "MWFG"

    # a separately built, identical graph is served from the disk cache
    base2 = genome_feature("g", plasmid())
    edited2 = edited_genome_feature(
        "e", base2, [{"op": "mutate_codon", "feature": "c", "codon": 2, "sequence": "TGG"}]
    )
    protein2 = cds_to_sequence_feature(edited2, "c")
    assert protein2.key() == protein.key()
    assert protein2.evaluate(cache).value.sequence == "MWFG"
    assert not base2.is_fresh  # loaded from cache without evaluating upstream


def test_cds_bridge_reports_invalid_translation_and_keeps_internal_stops(tmp_path):
    base = genome_feature("g", plasmid())
    edited = edited_genome_feature(
        "e", base, [{"op": "mutate_codon", "feature": "c", "codon": 3, "sequence": "TAG"}]
    )
    res = cds_to_sequence_feature(edited, "c").evaluate()
    assert res.value.molecule == "protein"
    assert res.value.sequence == "MK*G"
    assert res.meta["valid"] is False
    assert res.meta["internal_stop_codons"] == [3]


def test_edited_genome_feature_records_warnings_and_rejects_unknown_ops():
    base = genome_feature("g", plasmid())
    node = edited_genome_feature("e", base, [{"op": "insert", "sequence": "GGG", "position": 25}])
    assert any("inside CDS" in w for w in node.evaluate().meta["warnings"])
    with pytest.raises(ValueError):
        edited_genome_feature("x", base, [{"op": "teleport"}])
    with pytest.raises(ValueError):
        apply_edit(plasmid(), {"op": "insert", "sequence": "GG", "positoin": 3})


def test_apply_edit_supports_all_operations():
    g = plasmid()
    for spec in [
        {"op": "insert", "sequence": "ACGT", "position": 1},
        {"op": "insert_cassette", "sequence": "ACGT", "feature": "r"},
        {"op": "delete_region", "start": 1, "end": 2},
        {"op": "knockout_feature", "feature": "r"},
        {"op": "replace_region", "start": 1, "end": 2, "sequence": "GGG"},
        {"op": "replace_feature", "feature": "t", "sequence": "AAAAAAA"},
        {"op": "substitute_bases", "position": 1, "sequence": "C"},
        {"op": "mutate_codon", "feature": "c", "codon": 2, "sequence": "GCG"},
        {"op": "invert_region", "start": 3, "end": 9},
    ]:
        out = apply_edit(g, spec).genome
        assert out.edit_history[-1].operation == spec["op"]


# -- GenBank / FASTA ---------------------------------------------------------------------


def _drop_added_labels(back: GenomeData, original: GenomeData) -> GenomeData:
    orig = {a.id: a for a in original.annotations}
    anns = []
    for a in back.annotations:
        o = orig.get(a.id)
        if o is not None and not o.qualifier("label") and a.qualifier("label") == (a.name,):
            a = replace(a, qualifiers=tuple(q for q in a.qualifiers if q[0] != "label"))
        anns.append(a)
    return replace(back, annotations=tuple(anns))


def genome_content(g: GenomeData):
    return (
        g.sequence,
        g.circular,
        sorted(
            (a.id, a.role, a.start, a.end, a.strand, a.name, a.qualifiers) for a in g.annotations
        ),
    )


def test_genbank_roundtrip(tmp_path):
    pytest.importorskip("Bio")
    g = plasmid()
    path = tmp_path / "p.gb"
    gio.write_genbank(g, path)
    text = path.read_text()
    assert "circular" in text.splitlines()[0]
    assert "join(47..49,1..3)" in text
    back = gio.read_genbank(path)
    # export adds /label (from the name) where the annotation had none; nothing else changes
    assert genome_content(_drop_added_labels(back, g)) == genome_content(g)
    assert back.sequence == g.sequence and back.circular == g.circular
    gio.write_genbank(back, tmp_path / "p2.gb")
    assert gio.read_genbank(tmp_path / "p2.gb") == back  # stable from the second round trip on


def test_genbank_linear_and_foreign_features(tmp_path):
    pytest.importorskip("Bio")
    from Bio import SeqIO
    from Bio.Seq import Seq
    from Bio.SeqFeature import SeqFeature, SimpleLocation
    from Bio.SeqRecord import SeqRecord

    rec = SeqRecord(
        Seq("ATGAAATTTGGGTAA" * 2),
        id="FOREIGN",
        name="FOREIGN",
        description="foreign record",
        annotations={"molecule_type": "DNA", "topology": "linear"},
    )
    rec.features.append(
        SeqFeature(SimpleLocation(0, 15, strand=-1), type="CDS", qualifiers={"gene": ["abc"]})
    )
    rec.features.append(SeqFeature(SimpleLocation(3, 9), type="misc_RNA"))
    path = tmp_path / "f.gb"
    SeqIO.write(rec, str(path), "genbank")
    g = gio.read_genbank(path)
    assert not g.circular and g.description == "foreign record"
    a = by_id(g)
    assert a["abc"].role == "cds" and a["abc"].strand == -1
    misc = [x for x in g.annotations if x.role == "misc_rna"][0]
    assert misc.qualifier("fabricabio_genbank_type") == ("misc_RNA",)
    gio.write_genbank(g, tmp_path / "f2.gb")
    again = gio.read_genbank(tmp_path / "f2.gb")
    assert "misc_RNA" in (tmp_path / "f2.gb").read_text()
    assert genome_content(_drop_added_labels(again, g)) == genome_content(g)


def test_fasta_roundtrip(tmp_path):
    pytest.importorskip("Bio")
    g = plasmid()
    path = tmp_path / "p.fasta"
    gio.write_fasta_genome(g, path)
    back = gio.read_fasta_genome(path, circular=True)
    assert back.sequence == g.sequence and back.name == g.name and back.circular
    assert back.annotations == ()


# -- SBOL3 ---------------------------------------------------------------------------------


def _same_except_history(a: GenomeData, b: GenomeData) -> bool:
    return replace(a, edit_history=()) == replace(b, edit_history=())


@needs_sbol
@pytest.mark.parametrize("fmt", ["xml", "ttl", "nt", "json-ld"])
def test_sbol3_roundtrip_all_formats(tmp_path, fmt):
    g = mutate_codon(plasmid(), "c", 2, "GCG").genome
    path = tmp_path / ("g." + fmt.replace("-", ""))
    errors, warns = gio.write_sbol(g, path, fmt)
    assert errors == [] and warns == []
    back = gio.read_sbol(path, file_format=fmt)
    assert _same_except_history(back, g)
    assert back.edit_history == ()  # edit history is not stored in SBOL


@needs_sbol
def test_sbol3_document_structure_and_validation():
    import sbol3

    g = plasmid()
    doc = gio.genome_to_sbol(g)
    errors, _ = gio.validate_sbol(doc)
    assert errors == []
    comp = [o for o in doc if isinstance(o, sbol3.Component) and o.display_id == "pTEST"][0]
    assert sbol3.SBO_DNA in comp.types
    assert sbol3.SO_CIRCULAR in comp.roles
    seq = doc.find(comp.sequences[0])
    assert seq.encoding == sbol3.IUPAC_DNA_ENCODING and seq.elements == g.sequence
    subs = {f.name: f for f in comp.features}
    origin = subs["o"]
    assert len(origin.locations) == 2  # origin-crossing feature -> two ordered ranges
    assert sorted(loc.order for loc in origin.locations) == [1, 2]
    cds = subs["demo"]
    assert cds.orientation == sbol3.SBOL_INLINE
    assert "https://identifiers.org/SO:0000316" in cds.roles
    assert (cds.locations[0].start, cds.locations[0].end) == (21, 35)  # SBOL is 1-based inclusive
    linear = gio.genome_to_sbol(plasmid(circular=False))
    lcomp = [o for o in linear if isinstance(o, sbol3.Component) and o.display_id == "pTEST"][0]
    assert sbol3.SO_LINEAR in lcomp.roles


@needs_sbol
def test_sbol3_whole_circle_annotation(tmp_path):
    g = make_genome(
        "wc",
        "ACGTACGTAC",
        circular=True,
        annotations=[make_annotation("all", "engineered_region", 3, 3)],
    )
    path = tmp_path / "wc.ttl"
    errors, _ = gio.write_sbol(g, path)
    assert errors == []
    assert gio.read_sbol(path) == g


@needs_sbol
def test_sbol3_import_foreign_document_without_fabricabio_metadata(tmp_path):
    import sbol3

    sbol3.set_namespace("https://example.org/foreign")
    doc = sbol3.Document()
    seq = sbol3.Sequence("plasmid_seq", elements=SEQ, encoding=sbol3.IUPAC_DNA_ENCODING)
    comp = sbol3.Component("plasmid", sbol3.SBO_DNA, roles=[sbol3.SO_CIRCULAR], sequences=[seq])
    promoter = sbol3.Component("p_lac", sbol3.SBO_DNA, roles=[sbol3.SO_PROMOTER])
    comp.features.append(
        sbol3.SubComponent(
            promoter,
            locations=[sbol3.Range(seq, 4, 9)],
            orientation=sbol3.SBOL_REVERSE_COMPLEMENT,
            roles=[sbol3.SO_PROMOTER],
            name="plac",
        )
    )
    comp.features.append(
        sbol3.SequenceFeature(
            locations=[sbol3.Range(seq, 21, 35)], roles=[sbol3.SO_CDS], name="gene1"
        )
    )
    doc.add([seq, comp, promoter])
    path = tmp_path / "foreign.rdf"
    doc.write(str(path), "xml")
    sbol3.set_namespace(None)
    g = gio.read_sbol(path)
    assert g.circular and g.sequence == SEQ
    a = by_id(g)
    assert a["plac"].role == "promoter" and a["plac"].strand == -1
    assert (a["plac"].start, a["plac"].end) == (3, 9)
    assert a["gene1"].role == "cds" and (a["gene1"].start, a["gene1"].end) == (20, 35)


def test_sbol_missing_dependency_raises_clean_importerror(monkeypatch, tmp_path):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "sbol3":
            raise ImportError("no sbol3")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    assert gio.sbol_available() is False
    with pytest.raises(ImportError, match="fabricabio\\[sbol\\]"):
        gio.genome_to_sbol(plasmid())


def test_sbol_format_names():
    assert gio.normalize_sbol_format("turtle") == "ttl"
    assert gio.normalize_sbol_format("jsonld") == "json-ld"
    with pytest.raises(ValueError):
        gio.normalize_sbol_format("docx")


def test_example_script_runs(tmp_path):
    import runpy
    import sys
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts" / "run_m5_genome_sbol.py"
    argv = sys.argv
    sys.argv = [str(script), "--out", str(tmp_path)]
    try:
        runpy.run_path(str(script), run_name="__main__")
    finally:
        sys.argv = argv
    import json

    report = json.loads((tmp_path / "m5_genome_sbol.json").read_text())
    assert report["genbank_roundtrip_lossless"] is True
    if gio.sbol_available():
        for res in report["sbol3"].values():
            assert res["validation_errors"] == 0
            assert res["roundtrip_equal_including_history_free_fields"] is True
    assert report["cds_bridge"]["downstream_invalidated"] is True

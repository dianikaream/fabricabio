"""Milestone 5 example: genome-level edits on an expression plasmid, SBOL3 / GenBank round trips,
and the CDS -> protein SequenceData bridge.

Run:
    .venv/bin/python scripts/run_m5_genome_sbol.py [--out validation]

The plasmid is SYNTHETIC: its parts use standard, widely published sequences (T7 promoter,
Shine-Dalgarno RBS, T7 terminator, a short His/peptide-free demo CDS) but the backbone is
placeholder DNA, so it is not a real deposited plasmid. Results are written to
validation/m5_genome_sbol.{md,json}.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from dataclasses import replace
from pathlib import Path

from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqFeature import CompoundLocation, SeqFeature, SimpleLocation
from Bio.SeqRecord import SeqRecord

from fabricabio.engine import DiskCache
from fabricabio.features import genome_io as gio
from fabricabio.features.genome import (
    cds_to_sequence_feature,
    edited_genome_feature,
    extract_cds_protein,
    genome_feature,
)
from fabricabio.features.sequence import mutation_feature

T7_PROMOTER = "TAATACGACTCACTATAG"
LACUV5_PROMOTER = "TTTACACTTTATGCTTCCGGCTCGTATAATGTGTGG"
RBS = "AAGGAG"
CDS = "ATGGGCAGCAGCCATCATCATCATCATCACAGCAGCGGCCTGGTGCCGCGCGGCAGCCATATGGCTAGCAAAGGAGAAGAACTTTAA"
T7_TERMINATOR = "CTAGCATAACCCCTTGGGGCCTCTAAACGGGTCTTGAGGGGTTTTTTG"
CASSETTE = (
    "ATGGTGAGCAAGGGCGAGGAGCTGTTCACCGGGGTGGTGCCCATCCTGGTCGAGCTGGACGGCGACGTAAACGGCCACAA"
    "GTTCAGCGTGTCCGGCGAGGGCGAGGGCGATGCCACCTACGGCAAGCTGACCCTGAAGTTCATCTGCACCACCGGCAAGC"
    "TGCCCGTGCCCTGGCCCACCCTCGTGACCACCCTGACCTACGGCGTGCAGTGCTTCAGCCGCTACCCCGACCACATGAAG"
    "CAGCACGACTTCTTCAAGTCCGCCATGCCCGAAGGCTACGTCCAGGAGCGCACCATCTTCTTCAAGGACGACGGCAACTA"
    "CAAGACCCGCGCCGAGGTGAAGTTCGAGGGCGACACCCTGGTGAACCGCATCGAGCTGAAGGGCATCGACTTCAAGGAGG"
    "ACGGCAACATCCTGGGGCACAAGCTGGAGTACAACTACAACAGCCACAACGTCTATATCATGGCCGACAAGCAGAAGAAC"
    "GGCATCAAGGTGAACTTCAAGATCCGCCACAACATCGAGGACGGCAGCGTGCAGCTCGCCGACCACTACCAGCAGAACAC"
    "CCCCATCGGCGACGGCCCCGTGCTGCTGCCCGACAACCACTACCTGAGCACCCAGTCCGCCCTGAGCAAAGACCCCAACG"
    "AGAAGCGCGATCACATGGTCCTGCTGGAGTTCGTGACCGCCGCCGGGATCACTCTCGGCATGGACGAGCTGTACAAGTAA"
)


def build_synthetic_plasmid(path: Path) -> None:
    parts: list[tuple[str, str, str, int]] = []
    seq = ""

    def add(text: str) -> None:
        nonlocal seq
        seq += text

    add("GGATCC" + "ACGT" * 10)
    p0 = len(seq)
    add(T7_PROMOTER)
    parts.append(("promoter", "T7_promoter", p0, len(seq)))
    add("GGGAGA")
    r0 = len(seq)
    add(RBS)
    parts.append(("RBS", "RBS", r0, len(seq)))
    add("TTTAAGAAGGAGATA")
    c0 = len(seq)
    add(CDS)
    parts.append(("CDS", "demo_cds", c0, len(seq)))
    add("TCGA")
    t0 = len(seq)
    add(T7_TERMINATOR)
    parts.append(("terminator", "T7_terminator", t0, len(seq)))
    add("GCAT" * 12)
    o0 = len(seq)
    add("TTGAGATCCTTTTTTTCTGCGCGTAATCTGCTGCTTGCAAACAAAAAAACCACCGCT"[:40])
    parts.append(("rep_origin", "ori", o0, len(seq)))
    add("TTAA" * 8)
    # an origin-crossing scar/feature to exercise wrap-around: last 5 bp + first 4 bp
    rec = SeqRecord(
        Seq(seq),
        id="pFBDEM01",
        name="pFBDEM01",
        description="synthetic Fabricabio demo expression plasmid",
    )
    rec.annotations["molecule_type"] = "DNA"
    rec.annotations["topology"] = "circular"
    for ftype, label, a, b in parts:
        rec.features.append(
            SeqFeature(SimpleLocation(a, b, strand=1), type=ftype, qualifiers={"label": [label]})
        )
    rec.features.append(
        SeqFeature(
            CompoundLocation(
                [SimpleLocation(len(seq) - 5, len(seq), strand=1), SimpleLocation(0, 4, strand=1)]
            ),
            type="misc_feature",
            qualifiers={"label": ["origin_spanning_marker"]},
        )
    )
    SeqIO.write(rec, str(path), "genbank")


def annotations_equal(a, b) -> bool:
    def key(g):
        return sorted(
            (x.id, x.role, x.start, x.end, x.strand, x.name, x.qualifiers) for x in g.annotations
        )

    return a.sequence == b.sequence and a.circular == b.circular and key(a) == key(b)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="validation")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="m5-genome-"))

    gb_in = work / "pFBDEM01.gb"
    build_synthetic_plasmid(gb_in)
    genome = gio.read_genbank(gb_in)
    report: dict = {
        "input": {
            "name": genome.name,
            "length": len(genome),
            "circular": genome.circular,
            "annotations": [[a.id, a.role, a.start, a.end, a.strand] for a in genome.annotations],
        }
    }
    print(
        f"Loaded {genome.name}: {len(genome)} bp, circular={genome.circular}, "
        f"{len(genome.annotations)} annotations"
    )
    for a in genome.annotations:
        print(f"  {a.id:24s} {a.role:12s} [{a.start}, {a.end}) strand {a.strand:+d}")
    wt_protein = extract_cds_protein(genome, "demo_cds")
    print(f"demo_cds protein: {wt_protein.protein}  valid={wt_protein.valid}")

    edits = [
        {
            "op": "replace_feature",
            "feature": "T7_promoter",
            "sequence": LACUV5_PROMOTER,
            "name": "lacUV5_promoter",
        },
        {"op": "mutate_codon", "feature": "demo_cds", "codon": 5, "sequence": "GCG"},
        {
            "op": "insert_cassette",
            "feature": "T7_terminator",
            "where": "after",
            "sequence": "GAATTC" + CASSETTE,
            "annotations": [
                {"id": "ecorI_site", "role": "misc_feature", "start": 0, "end": 6},
                {"id": "egfp_cds", "role": "cds", "start": 6, "end": 6 + len(CASSETTE)},
            ],
        },
        {"op": "knockout_feature", "feature": "ori"},
    ]
    base = genome_feature("plasmid", genome)
    edited = edited_genome_feature("edited", base, edits)
    cache = DiskCache(work / "cache")
    res = edited.evaluate(cache)
    eg = res.value
    print(f"\nEdited: {len(eg)} bp, {len(eg.annotations)} annotations")
    steps = []
    for e in eg.edit_history:
        print(
            f"  {e.operation}: {e.detail}"
            + (f"  warnings={list(e.warnings)}" if e.warnings else "")
        )
        steps.append({"operation": e.operation, "detail": e.detail, "warnings": list(e.warnings)})
    for a in eg.annotations:
        print(f"  {a.id:24s} {a.role:12s} [{a.start}, {a.end}) strand {a.strand:+d}")
    report["edits"] = steps
    report["edited"] = {
        "length": len(eg),
        "annotations": [[a.id, a.role, a.start, a.end, a.strand] for a in eg.annotations],
        "warnings": res.meta["warnings"],
    }

    # a deliberate premature stop, to show detection
    stop = edited_genome_feature(
        "stop", base, [{"op": "mutate_codon", "feature": "demo_cds", "codon": 6, "sequence": "TAA"}]
    )
    stop_res = stop.evaluate(cache)
    print(f"\nPremature-stop demo: {stop_res.meta['warnings']}")
    report["premature_stop_demo"] = stop_res.meta["warnings"]
    fs = edited_genome_feature(
        "fs",
        base,
        [
            {
                "op": "substitute_bases",
                "position": genome.annotation("demo_cds").start + 4,
                "sequence": "A",
                "length": 0,
            }
        ],
    )
    fs_tr = extract_cds_protein(fs.evaluate(cache).value, "demo_cds")
    print(
        f"Frameshift demo (1 bp deletion): in_frame={fs_tr.in_frame}, "
        f"warnings={list(fs_tr.warnings)}"
    )
    report["frameshift_demo"] = {"in_frame": fs_tr.in_frame, "warnings": list(fs_tr.warnings)}

    # exports and round trips
    gio.write_genbank(eg, work / "edited.gb")
    gb_back = gio.read_genbank(work / "edited.gb")
    gb_ok = (
        annotations_equal(eg, gb_back)
        and gb_back.name == eg.name
        and gb_back.description == eg.description
    )
    print(f"\nGenBank round trip lossless (sequence, topology, annotations): {gb_ok}")
    report["genbank_roundtrip_lossless"] = gb_ok
    sbol_results = {}
    for fmt in gio.SBOL_FORMATS:
        path = work / f"edited.{fmt.replace('-', '')}"
        errors, warns = gio.write_sbol(eg, path, fmt)
        back = gio.read_sbol(path, file_format=fmt)
        ok = replace(back, edit_history=eg.edit_history) == eg
        sbol_results[fmt] = {
            "validation_errors": len(errors),
            "validation_warnings": len(warns),
            "roundtrip_equal_including_history_free_fields": ok and back.edit_history == (),
            "bytes": path.stat().st_size,
        }
        print(
            f"SBOL3 {fmt:8s}: doc.validate() errors={len(errors)} warnings={len(warns)}; "
            f"round trip equal={ok}"
        )
    report["sbol3"] = sbol_results
    orig_errors, _ = gio.write_sbol(genome, work / "original.ttl", "ttl")
    orig_back = gio.read_sbol(work / "original.ttl")
    print(
        f"SBOL3 original (with origin-crossing feature): errors={len(orig_errors)}; "
        f"round trip equal={orig_back == genome}"
    )
    report["sbol3_origin_spanning_roundtrip_equal"] = orig_back == genome

    # CDS -> protein bridge and DAG invalidation
    protein = cds_to_sequence_feature(edited, "demo_cds")
    egfp = cds_to_sequence_feature(edited, "egfp_cds")
    mut = mutation_feature("protein_mut", protein, ["G2A"])
    p1 = protein.evaluate(cache)
    print(f"\nCDS bridge demo_cds -> {p1.value.sequence} (valid={p1.meta['valid']})")
    print(
        f"CDS bridge egfp_cds  -> {egfp.evaluate(cache).value.sequence[:30]}... "
        f"({len(egfp.evaluate(cache).value)} aa)"
    )
    mut.evaluate(cache)
    edited.set_params(
        edits=edits[:1]
        + [{"op": "mutate_codon", "feature": "demo_cds", "codon": 5, "sequence": "TGG"}]
        + edits[2:]
    )
    invalidated = not protein.is_fresh and not mut.is_fresh
    p2 = protein.evaluate(cache)
    print(
        f"After changing the codon edit: protein node and its mutant invalidated={invalidated}; "
        f"new protein {p2.value.sequence}"
    )
    report["cds_bridge"] = {
        "protein_before": p1.value.sequence,
        "protein_after_edit_change": p2.value.sequence,
        "downstream_invalidated": invalidated,
    }

    (out / "m5_genome_sbol.json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"\nWrote {out / 'm5_genome_sbol.json'}")


if __name__ == "__main__":
    main()

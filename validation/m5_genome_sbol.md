# Milestone 5: Genome-level editing and SBOL3 interoperability

Reproduce: `.venv/bin/python scripts/run_m5_genome_sbol.py` (writes `validation/m5_genome_sbol.json`).
Numbers below are from that run (sbol3 1.2.0.post0, Biopython 1.89).

## Input

`pFBDEM01`, a **synthetic** 350 bp circular expression plasmid built by the script. Its parts use standard published sequences (T7 promoter, Shine-Dalgarno RBS, T7 terminator) but the backbone is placeholder DNA, so it is not a deposited plasmid. It is written as GenBank and read back with `read_genbank`, including one origin-crossing `join(346..350,1..4)` feature.

| Annotation | Role | Coordinates (0-based half-open) | Strand |
| --- | --- | --- | --- |
| T7_promoter | promoter | [46, 64) | +1 |
| RBS | rbs | [70, 76) | +1 |
| demo_cds | cds | [91, 178) | +1 |
| T7_terminator | terminator | [182, 230) | +1 |
| ori | origin | [278, 318) | +1 |
| origin_spanning_marker | misc_feature | [345, 4) (crosses origin) | +1 |

`demo_cds` translates to `MGSSHHHHHHSSGLVPRGSHMASKGEEL` (valid: ATG start, in frame, terminal stop, no internal stops).

## Edits

| # | Edit | Result |
| --- | --- | --- |
| 1 | `replace_feature` T7_promoter (18 bp) with lacUV5 promoter (36 bp) | downstream annotations shift by +18 bp; annotation kept with new name `lacUV5_promoter` |
| 2 | `mutate_codon` demo_cds codon 5 CAT -> GCG (H -> A) | no warnings |
| 3 | `insert_cassette` EcoRI site + EGFP CDS (726 bp) after T7_terminator | two new annotations added at the insertion |
| 4 | `knockout_feature` ori | ori removed, downstream coordinates shift by -40 bp |

Final plasmid: 1054 bp, 7 annotations. The origin-crossing marker is still origin-crossing ([1049, 4)).

Detection demos on the unedited plasmid:
- codon 6 of demo_cds -> TAA: warning `CDS demo_cds: edit introduces premature stop codon(s) at codon(s) [6]`.
- 1 bp insertion in demo_cds: `length 88 is not a multiple of 3 (frameshift)`, plus internal stop at codon 23 and no terminal stop.

## Round trips

| Format | `doc.validate()` errors / warnings | Round trip equal (sequence, topology, annotations, roles, strands, qualifiers) |
| --- | --- | --- |
| GenBank | n/a | yes |
| SBOL3 RDF/XML | 0 / 0 | yes |
| SBOL3 Turtle | 0 / 0 | yes |
| SBOL3 N-Triples | 0 / 0 | yes |
| SBOL3 JSON-LD | 0 / 0 | yes |
| SBOL3 Turtle, unedited plasmid with origin-crossing feature | 0 / - | yes |

"Equal" ignores edit history: history is written to GenBank COMMENT lines but not read back, and is not stored in SBOL3.

## CDS -> protein bridge

`cds_to_sequence_feature(edited_genome, "demo_cds")` gives `MGSSAHHHHHSSGLVPRGSHMASKGEEL`; the inserted `egfp_cds` gives a 239 aa protein. Changing the codon edit on the edited-genome node invalidates the protein node and a downstream protein `mutation` node, and re-evaluation gives `MGSSWHHHHHSSGLVPRGSHMASKGEEL`.

## Randomized checks (development, not committed)

Random circular/linear genomes with random annotations were edited (insert, delete, invert, replace, knockout) and each feature's bases were compared with the expected surviving bases: 3000 random edits with 0 mismatches after fixes. Those runs found and fixed four bugs: insertion inside the origin-side part of an origin-crossing feature, insertion at the origin just after a feature ending at coordinate 0, whole-circle annotations produced by deleting the complement of a feature, and replacements that dropped the first or last bases of an overlapping annotation.

## Honest limitations

- One contig per `GenomeData` (plasmid, linear construct, or one chromosome/locus). Multi-chromosome genomes need one object per contig.
- SBOL3 only, via the optional `sbol3` package. SBOL2 files are not read or written.
- Lossless SBOL3 round trip relies on Fabricabio metadata stored as JSON in each SubComponent `description`. Foreign SBOL3 files import from roles, names, orientations and locations, with generated ids. SequenceFeature and SubComponent features are read; ComponentReference and constraint-only designs are not interpreted.
- GenBank export adds `/label` (from the annotation name) when an annotation has a name but no `/label`, and adds `/fabricabio_id`, `/fabricabio_role`, `/fabricabio_name` (and `/fabricabio_strand` for strand 0) so ids, roles, names and unstranded features survive. Multi-part `join` locations other than a two-part origin wrap are imported as separate `part` annotations (no splicing model).
- Annotation ids on GenBank import come from `/fabricabio_id`, else the label/gene/locus_tag, else role + index.
- An inversion leaves partially overlapping annotations unchanged and warns; they no longer describe the inverted bases.
- Deleting an entire contig, or knocking out a feature that spans the whole contig, is refused.
- Coordinates are not rotated/normalized automatically; a deletion across the origin of a circular contig makes the base after the deletion the new origin.
- CDS checks are sequence-level only (start codon set of the NCBI table, frame, stops). No promoter strength, RBS strength, codon optimization, or expression prediction.
- Not wired into the design document or web UI.

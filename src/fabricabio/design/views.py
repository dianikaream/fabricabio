"""JSON payloads for the UI: node summaries, node views and the instant preview.

Nothing here computes: views read results that already exist (memory or disk
cache) and the preview only reads a stored prediction file or draws the
placeholder helix, with mutation markers. No MD, no rebuild, no rescoring.
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np

from ..backends.fake import FakeStructureBackend
from ..backends.folder import sequence_key
from ..engine import Result
from ..features.genome import (
    GenomeData,
    MultiGenomeData,
    extract_cds_protein,
    make_annotation,
    make_genome,
    make_multi_genome,
)
from ..features.genome_io import SBOL_FORMATS, sbol_available
from ..features.md import MDData
from ..features.md_region import RegionMDData
from ..features.metabolic import MetabolicData
from ..features.organism import OrganismData
from ..features.sequence import SequenceData, parse_mutation
from ..features.stability import StabilityData
from ..features.structure import StructureData


def jsonable(value: Any) -> Any:
    """Make meta dicts JSON-safe (numpy scalars/arrays, tuples, NaN -> None)."""
    return json.loads(json.dumps(value, default=_default, allow_nan=True).replace("NaN", "null"))


def _default(o: Any) -> Any:
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    return str(o)


def _f(x: float | None, digits: int = 2) -> float | None:
    if x is None or not math.isfinite(float(x)):
        return None
    return round(float(x), digits)


def summarize(kind: str, result: Result) -> dict[str, Any]:
    """One-line value + uncertainty for the feature tree."""
    v = result.value
    out: dict[str, Any] = {"uncertainty": _f(result.uncertainty, 3), "fidelity": result.fidelity}
    if isinstance(v, SequenceData):
        out["summary"] = f"{len(v.sequence)} residues"
    elif isinstance(v, StructureData):
        out["summary"] = f"mean pLDDT {v.mean_plddt:.1f}"
    elif isinstance(v, MDData):
        out["summary"] = (
            f"RMSF {v.mean_rmsf:.2f} A, RMSD {v.mean_rmsd:.2f} A over {v.production_ps:g} ps"
        )
    elif isinstance(v, StabilityData):
        unit = "kcal/mol" if v.calibrated else "raw units"
        out["summary"] = f"ddG {v.ddg_kcal:+.2f} +/- {v.sigma_kcal:.2f} {unit}"
    elif isinstance(v, RegionMDData):
        mean = float(np.mean(v.rmsf_angstrom)) if v.rmsf_angstrom else float("nan")
        fake = " · FAKE demo" if v.backend.startswith("fake") else ""
        out["summary"] = (
            f"region RMSF mean {mean:.2f} A over {len(v.residues)} residues, "
            f"{v.production_ps:g} ps ({v.executor}){fake}"
        )
    elif isinstance(v, MultiGenomeData):
        n_ann = sum(len(c.annotations) for c in v.contigs)
        out["summary"] = f"{len(v.contigs)} contigs, {len(v)} bp, {n_ann} annotations"
    elif isinstance(v, GenomeData):
        out["summary"] = f"{len(v)} bp, {len(v.annotations)} annotations"
    elif isinstance(v, MetabolicData):
        pct = 100.0 * v.relative_objective_mean
        out["summary"] = (
            f"{v.model_id} {v.objective_reaction} "
            f"{v.objective_mean:.3f} +/- {v.objective_std:.3f} ({pct:.0f}% WT)"
        )
    elif isinstance(v, OrganismData):
        out["summary"] = (
            f"{v.species} ({v.strain}) {v.sex} {v.age_months:g}mo: "
            f"{v.body_mass_g.mean:.1f} +/- {v.body_mass_g.std:.1f} g, "
            f"L={v.body_length_mm.mean:.0f} mm"
        )
    else:
        out["summary"] = type(v).__name__
    return out


def _mutated_positions(session, variant: str | None) -> list[int]:
    if variant is None:
        return []
    return [parse_mutation(m)[1] for m in session.doc.variant(variant).mutations]


# Approximate textbook orders of magnitude, in nanometres, for the Scale tab's ruler.
# "typical" is one representative size, "span" the usual range; both are rough and the
# UI says so. Naming follows docs/index.html (SPECIMEN_SCALES).
SCALE_REFERENCE = [
    {
        "id": "protein",
        "name": "Protein",
        "typical_nm": 3.0,
        "span_nm": [1.0, 10.0],
        "typical_text": "~3 nm (GB1, 56 aa)",
        "span_text": "~1-10 nm for a typical protein",
    },
    {
        "id": "cell",
        "name": "Cell",
        "typical_nm": 1e4,
        "span_nm": [1e3, 1e5],
        "typical_text": "~10 µm",
        "span_text": "~1 µm (bacteria) to ~100 µm (large eukaryotic cells)",
    },
    {
        "id": "tissue",
        "name": "Tissue",
        "typical_nm": 1e6,
        "span_nm": [1e5, 1e7],
        "typical_text": "~1 mm (representative)",
        "span_text": "~0.1-10 mm; varies widely by tissue",
    },
    {
        "id": "organism",
        "name": "Organism",
        "typical_nm": 1e9,
        "span_nm": [1e6, 1e10],
        "typical_text": "~1 m (representative)",
        "span_text": "~1 mm to tens of metres; varies widely by species",
    },
]
_PLANNED = {
    "cell": "Pathway and logical-network models are planned for Milestones 3 and 6.",
    "tissue": "Concept only: no model in the current plan. The level is here so a design can "
    "record its tissue context.",
    "organism": "Optional parametric allometric organism models: Mus musculus (C57BL/6J, model='mouse') "
    "and Oryctolagus cuniculus (New Zealand White / European rabbit, model='rabbit'), "
    "with age scrubbing, published trait loci, and +/- 1sigma uncertainty envelopes.",
}


def scale_overview(session) -> dict[str, Any]:
    """Data for the Scale tab. Reads existing results only; computes nothing.

    Protein levels carry real node statuses and values. Cell, tissue and organism carry
    the user's context text and a "not modeled yet" status, and never any numbers.
    """
    doc = session.doc
    nodes = {n["name"]: n for n in session.status()}
    protein_nodes = [
        n
        for n in nodes.values()
        if not n["name"].startswith("scale/") and n.get("group") != "genome"
    ]
    done = [n for n in protein_nodes if n["status"] in ("computed", "cached")]
    levels = []
    for ref in SCALE_REFERENCE:
        entry: dict[str, Any] = dict(ref)
        if ref["id"] == "protein":
            wanted = [
                ("structure", "Structure"),
                ("md", "Flexibility (MD)"),
                ("stability", "Stability (ΔΔG)"),
            ]
            items = []
            for kind, label in wanted:
                for n in protein_nodes:
                    folded = kind == "structure" and n["kind"] == "mutant_structure"
                    if n["kind"] == kind or folded:
                        items.append(
                            {
                                "node": n["name"],
                                "what": label,
                                "group": n["group"],
                                "status": n["status"],
                                "summary": n.get("summary"),
                                "uncertainty": n.get("uncertainty"),
                                "fidelity": n.get("fidelity"),
                            }
                        )
            entry.update(
                status="modeled",
                target=doc.target.name,
                length=len(doc.target.sequence),
                molecule=doc.target.molecule,
                items=items,
                up_to_date=len(done),
                total=len(protein_nodes),
            )
        else:
            spec = doc.scales.level(ref["id"])
            node = nodes[f"scale/{ref['id']}"]
            entry.update(
                status=node["status"],
                node=node["name"],
                context=spec.context,
                model=spec.model,
                notes=spec.notes,
                planned=_PLANNED[ref["id"]],
                note="Not modeled yet: no numbers are produced at this level."
                if node["status"] == "not_modeled"
                else "",
            )
        levels.append(entry)
    return {
        "levels": levels,
        "disclaimer": (
            "Length scales are approximate textbook orders of magnitude, "
            + "for orientation only."
        ),
    }


def node_view(session, name: str) -> dict[str, Any]:
    """Everything the viewer needs for one node, from results that already exist."""
    info = session.node(name)
    status = session.node_status(name)
    out: dict[str, Any] = {
        "name": name,
        "kind": info.kind,
        "label": info.label,
        "status": status,
        "variant": info.variant,
        "mutated": _mutated_positions(session, info.variant),
    }
    result = session.result(name) if status in ("computed", "cached") else None
    if result is None:
        if status == "not_modeled":
            out["note"] = "Not modeled yet: no model exists for this level."
        if status in ("error", "blocked"):
            out["error"] = session._errors[name][1]
        return out
    v = result.value
    out.update(summarize(info.kind, result))
    out["meta"] = jsonable(result.meta)
    if isinstance(v, SequenceData):
        out["sequence"] = v.sequence
    elif isinstance(v, StructureData):
        out["pdb"] = v.pdb
        out["per_residue"] = {"plddt": list(v.plddt)}
    elif isinstance(v, MDData):
        structure = session.result(info.inputs[0])
        out["frames"] = list(v.snapshots or ())
        if structure is not None:
            out["pdb"] = structure.value.pdb
            out["per_residue"] = {"plddt": list(structure.value.plddt)}
        else:
            out["per_residue"] = {}
        out["per_residue"]["rmsf"] = list(v.rmsf_angstrom)
        if v.s2_nh is not None:
            out["per_residue"]["s2"] = [None if s is None else float(s) for s in v.s2_nh]
        out["series"] = {"time_ps": list(v.time_ps), "rmsd": list(v.rmsd_angstrom)}
    elif isinstance(v, RegionMDData):
        structure = session.result(f"{info.group}/structure")
        out["per_residue"] = {}
        if structure is not None and hasattr(structure.value, "pdb"):
            out["pdb"] = structure.value.pdb
            out["per_residue"]["plddt"] = list(structure.value.plddt)
        n = v.n_residues
        rmsf: list[float | None] = [None] * n
        for i, x in zip(v.residues, v.rmsf_angstrom, strict=True):
            if 0 <= i < n:
                rmsf[i] = float(x)
        out["per_residue"]["rmsf"] = rmsf
        out["region"] = {
            "start": min(v.residues) + 1,
            "end": max(v.residues) + 1,
            "residues": [i + 1 for i in v.residues],
            "rmsf": [float(x) for x in v.rmsf_angstrom],
            "mean_rmsf": _f(float(np.mean(v.rmsf_angstrom)), 3),
            "executor": v.executor,
            "backend": v.backend,
            "fake": v.backend.startswith("fake"),
            "production_ps": v.production_ps,
        }
    elif isinstance(v, StabilityData):
        mut_structure = session.result(f"{info.variant}/structure")
        if mut_structure is not None:
            out["pdb"] = mut_structure.value.pdb
            out["per_residue"] = {"plddt": list(mut_structure.value.plddt)}
        out["stability"] = {
            "ddg": _f(v.ddg_kcal),
            "sigma": _f(v.sigma_kcal),
            "interval_95": [_f(x) for x in v.interval_95],
            "calibrated": v.calibrated,
            "sampling_sigma": _f(v.sampling_sigma_kcal),
            "model_sigma": _f(v.model_sigma_kcal),
            "estimator": v.estimator,
            "warning": result.meta.get("warning"),
        }
    return out


def preview(session) -> dict[str, Any]:
    """Instant, physics-free view of the design: a template structure + mutation markers.

    Uses, in order: the target structure if it is already computed or cached;
    the stored prediction file for the target sequence (folder backend, a file
    read); otherwise a placeholder helix (fake backend geometry), labelled as such.
    """
    doc = session.doc
    t = doc.target
    out: dict[str, Any] = {
        "sequence": t.sequence,
        "molecule": t.molecule,
        "target": t.name,
        "variants": {v.name: [parse_mutation(m)[1] for m in v.mutations] for v in doc.variants},
        "mutations": {v.name: list(v.mutations) for v in doc.variants},
    }
    if t.molecule != "protein":
        out["source"] = "none"
        return out
    name = f"{t.name}/structure"
    status = session.node_status(name)
    result = session.result(name) if status in ("computed", "cached") else None
    if result is not None:
        out.update(source="computed", pdb=result.value.pdb, plddt=list(result.value.plddt))
        return out
    if doc.structure.backend == "folder":
        root = session.registry._path(doc.structure.root)
        folder = root / sequence_key(t.sequence)
        pdb, plddt = folder / "model.pdb", folder / "plddt.json"
        if pdb.is_file() and plddt.is_file():
            out.update(
                source="stored-prediction",
                pdb=pdb.read_text(),
                plddt=[float(p) for p in json.loads(plddt.read_text())],
                note="stored Boltz prediction (not yet run through the graph)",
            )
            return out
        out["note"] = (
            f"no stored prediction for this sequence (key {sequence_key(t.sequence)}); "
            "showing a placeholder helix"
        )
    placeholder = FakeStructureBackend().predict(t.sequence, "protein")
    out.update(source="placeholder", pdb=placeholder.pdb, plddt=None)
    out.setdefault("note", "placeholder helix geometry, not a prediction")
    return out


def demo_multi_genome() -> MultiGenomeData:
    """Synthetic two-contig demo genome (circular chromosome + expression plasmid)."""
    t7_prom = "TAATACGACTCACTATAG"
    lac_prom = "TTTACACTTTATGCTTCCGGCTCGTATAATGTGTGG"
    rbs = "AAGGAG"
    demo_cds = (
        "ATGGGCAGCAGCCATCATCATCATCATCACAGCAGCGGCCTGGTGCCGCGCGGCAGCCATATGGCTAGCAAAGGAGAAGAACTTTAA"
    )
    term = "CTAGCATAACCCCTTGGGGCCTCTAAACGGGTCTTGAGGGGTTTTTTG"
    ori = "TTGAGATCCTTTTTTTCTGCGCGTAATCTGCTGCTTGCAAACAAAAAAACCACCGCT"[:40]
    egfp_cds = (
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
    # Contig 1: circular chromosome with T7 expression cassette + origin-crossing marker
    s1 = "GGATCC" + "ACGT" * 10
    p0 = len(s1)
    s1 += t7_prom
    p1 = len(s1)
    s1 += "GGGAGA"
    r0 = len(s1)
    s1 += rbs
    r1 = len(s1)
    s1 += "TTTAAGAAGGAGATA"
    c0 = len(s1)
    s1 += demo_cds
    c1 = len(s1)
    s1 += "TCGA"
    t0 = len(s1)
    s1 += term
    t1 = len(s1)
    s1 += "GCAT" * 12
    o0 = len(s1)
    s1 += ori
    o1 = len(s1)
    s1 += "TTAA" * 8
    chr1 = make_genome(
        "chr1",
        s1,
        circular=True,
        kind="chromosome",
        description="Synthetic main chromosome (demo)",
        annotations=[
            make_annotation("T7_promoter", "promoter", p0, p1, 1, "T7 promoter"),
            make_annotation("RBS_1", "rbs", r0, r1, 1, "Shine-Dalgarno RBS"),
            make_annotation("demo_cds", "cds", c0, c1, 1, "His-tagged demo peptide"),
            make_annotation("T7_terminator", "terminator", t0, t1, 1, "T7 terminator"),
            make_annotation("oriC", "origin", o0, o1, 1, "Replication origin"),
            make_annotation(
                "origin_marker", "misc_feature", len(s1) - 5, 4, 1, "Origin-spanning marker"
            ),
        ],
    )
    # Contig 2: circular expression plasmid carrying EGFP
    s2 = "GAATTC" + "TGCA" * 6
    lp0 = len(s2)
    s2 += lac_prom
    lp1 = len(s2)
    s2 += "AAAGGG"
    er0 = len(s2)
    s2 += rbs
    er1 = len(s2)
    s2 += "TTTAAGA"
    ec0 = len(s2)
    s2 += egfp_cds
    ec1 = len(s2)
    s2 += "CTCGAG"
    et0 = len(s2)
    s2 += term
    et1 = len(s2)
    s2 += "GATC" * 8
    po0 = len(s2)
    s2 += ori
    po1 = len(s2)
    s2 += "AATT" * 4
    plasmid = make_genome(
        "pExpression",
        s2,
        circular=True,
        kind="plasmid",
        description="Synthetic EGFP reporter plasmid (demo)",
        annotations=[
            make_annotation("lacUV5_promoter", "promoter", lp0, lp1, 1, "lacUV5 promoter"),
            make_annotation("RBS_egfp", "rbs", er0, er1, 1, "EGFP RBS"),
            make_annotation("egfp_cds", "cds", ec0, ec1, 1, "EGFP"),
            make_annotation("term_egfp", "terminator", et0, et1, 1, "T7 terminator"),
            make_annotation("pColE1_ori", "origin", po0, po1, 1, "Plasmid ori"),
        ],
    )
    return make_multi_genome(
        "DemoOrganism",
        (chr1, plasmid),
        description="Synthetic multi-contig demo genome (chromosome + plasmid)",
    )


def genome_view(session) -> dict[str, Any]:
    """JSON payload for the Genome tab. Never runs any simulation backend."""
    mg = session.doc.genome
    base: dict[str, Any] = {
        "has_genome": mg is not None,
        "sbol_available": sbol_available(),
        "sbol_formats": list(SBOL_FORMATS),
    }
    if mg is None:
        return base
    contigs_out = []
    for c in mg.contigs:
        n = len(c)
        anns_out = []
        for a in c.annotations:
            entry: dict[str, Any] = {
                "id": a.id,
                "name": a.name,
                "role": a.role,
                "start": a.start,
                "end": a.end,
                "length": a.length(n),
                "strand": a.strand,
                "wraps_origin": a.wraps_origin(),
                "qualifiers": [[k, list(v)] for k, v in a.qualifiers],
            }
            if a.role == "cds":
                try:
                    tr = extract_cds_protein(c, a.id)
                    entry["cds"] = {
                        "valid": tr.valid,
                        "protein_length": len(tr.protein),
                        "protein_preview": (
                            tr.protein[:40] + ("..." if len(tr.protein) > 40 else "")
                        ),
                        "in_frame": tr.in_frame,
                        "starts_with_start_codon": tr.starts_with_start_codon,
                        "has_terminal_stop": tr.has_terminal_stop,
                        "internal_stop_codons": list(tr.internal_stop_codons),
                        "warnings": list(tr.warnings),
                    }
                except Exception as error:
                    entry["cds"] = {"valid": False, "warnings": [str(error)]}
            anns_out.append(entry)
        contigs_out.append(
            {
                "name": c.name,
                "kind": c.kind,
                "length": n,
                "circular": c.circular,
                "description": c.description,
                "n_annotations": len(c.annotations),
                "sequence_preview": c.sequence[:120] + ("..." if n > 120 else ""),
                "annotations": anns_out,
            }
        )
    base.update(
        {
            "name": mg.name,
            "description": mg.description,
            "total_length": len(mg),
            "n_contigs": len(mg.contigs),
            "contigs": contigs_out,
            "edit_history": [
                {"operation": e.operation, "detail": e.detail, "warnings": list(e.warnings)}
                for e in mg.edit_history[-25:]
            ],
        }
    )
    return base

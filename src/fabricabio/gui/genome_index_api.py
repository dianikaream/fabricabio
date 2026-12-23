"""JSON REST API helpers for the Disk-Backed Indexed Reference Genome Tree."""

from __future__ import annotations

from typing import Any

from ..features.genome_index import GenomeIndexManager


def genome_ref_status(manager: GenomeIndexManager, species: str = "mouse") -> dict[str, Any]:
    idx = manager.get(species)
    return idx.status()


def genome_ref_load(manager: GenomeIndexManager, body: dict[str, Any]) -> dict[str, Any]:
    species = str(body.get("species") or "mouse").strip().lower()
    preset = str(body.get("preset") or "").strip().lower()
    if preset == "builtin":
        idx = manager.load_builtin(species)
        return {"ok": True, "status": idx.status()}

    gff_path = str(body.get("gff_path") or "").strip()
    fasta_path = str(body.get("fasta_path") or "").strip() or None
    assembly = str(body.get("assembly") or "").strip() or None
    if not gff_path:
        raise ValueError("Provide either preset='builtin' or a local gff_path")

    idx = manager.load_local(
        species=species,
        gff_path=gff_path,
        fasta_path=fasta_path,
        assembly=assembly,
    )
    return {"ok": True, "status": idx.status()}


def genome_ref_tree(
    manager: GenomeIndexManager, species: str = "mouse", node_id: str = "root"
) -> dict[str, Any]:
    idx = manager.get(species)
    res = idx.get_tree_children(node_id or "root")
    res["species"] = species.strip().lower() or "mouse"
    return res


def genome_ref_search(
    manager: GenomeIndexManager, species: str = "mouse", q: str = "", limit: int = 50
) -> dict[str, Any]:
    idx = manager.get(species)
    res = idx.search(q, limit=max(1, min(200, int(limit))))
    res["species"] = species.strip().lower() or "mouse"
    return res


def genome_ref_organ_loci(
    manager: GenomeIndexManager, species: str = "mouse", region: str = ""
) -> dict[str, Any]:
    if not region:
        raise ValueError("Missing required 'region' query parameter")
    idx = manager.get(species)
    res = idx.get_organ_loci(region)
    res["species"] = species.strip().lower() or "mouse"
    return res


def genome_ref_slice(
    manager: GenomeIndexManager,
    species: str = "mouse",
    contig: str = "",
    start: int = 1,
    end: int = 1000,
    max_bp: int = 20_000,
) -> dict[str, Any]:
    if not contig:
        raise ValueError("Missing required 'contig' query parameter")
    idx = manager.get(species)
    res = idx.get_slice(contig, int(start), int(end), max_bp=max(100, min(100_000, int(max_bp))))
    res["species"] = species.strip().lower() or "mouse"
    return res


def genome_ref_patch(manager: GenomeIndexManager, body: dict[str, Any]) -> dict[str, Any]:
    species = str(body.get("species") or "mouse").strip().lower()
    action = str(body.get("action") or "add").strip().lower()
    idx = manager.get(species)
    if action == "clear":
        removed = idx.clear_patches(body.get("patch_id") or None)
        return {"ok": True, "removed": removed, "status": idx.status()}

    contig = str(body.get("contig") or "").strip()
    if not contig:
        raise ValueError("Missing required 'contig' for patch")
    patch = idx.add_patch(
        contig=contig,
        start=int(body["start"]),
        end=int(body["end"]),
        ref_seq=str(body.get("ref_seq") or ""),
        alt_seq=str(body.get("alt_seq") or ""),
        gene_symbol=str(body.get("gene_symbol") or ""),
        note=str(body.get("note") or ""),
    )
    return {"ok": True, "patch": patch.to_dict(), "status": idx.status()}

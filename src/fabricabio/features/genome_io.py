"""GenBank, FASTA and SBOL3 interoperability for :class:`GenomeData` (Milestone 5, item 2).

* GenBank <-> GenomeData through Biopython, keeping topology, locus name,
  description, feature keys (mapped to Sequence Ontology role names), strand,
  coordinates, origin-crossing ``join`` locations and qualifiers.
* FASTA -> GenomeData (bare sequence, no annotations) and back.
* GenomeData <-> SBOL3 through the optional ``sbol3`` package
  (``pip install 'fabricabio[sbol]'``). SBOL2 documents are NOT supported.

SBOL3 mapping used here:

* the contig is an ``sbol3.Component`` of type ``SBO:0000251`` (DNA) with role
  ``SO:0000804`` (engineered region) plus ``SO:0000988`` (circular) or
  ``SO:0000987`` (linear), and one ``sbol3.Sequence`` (IUPAC DNA encoding);
* each annotation is an ``sbol3.SubComponent`` whose ``instanceOf`` is a part
  Component (one per annotation), with one ``Range`` (1-based, inclusive) or,
  for a feature crossing the origin, two ordered Ranges;
* orientation ``sbol:reverseComplement`` marks strand -1; strand 0 (unstranded)
  is recorded only in the Fabricabio metadata;
* the annotation id, role name, strand and qualifiers are stored as JSON in the
  SubComponent's ``description`` so a Fabricabio -> SBOL3 -> Fabricabio round trip
  is lossless. Foreign SBOL3 files without that metadata are imported from their
  roles, names and locations, with generated ids.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .genome import (
    GENBANK_TYPE_TO_ROLE,
    ROLE_TO_GENBANK_TYPE,
    SO_CIRCULAR,
    SO_IDS,
    GenomeData,
    GenomicAnnotation,
    _unique_id,
    make_annotation,
    make_genome,
    so_uri,
)

SBOL_FORMATS = ("xml", "ttl", "nt", "json-ld")
_FORMAT_ALIASES = {
    "xml": "xml",
    "rdf": "xml",
    "rdfxml": "xml",
    "ttl": "ttl",
    "turtle": "ttl",
    "nt": "nt",
    "ntriples": "nt",
    "n-triples": "nt",
    "json-ld": "json-ld",
    "jsonld": "json-ld",
    "json": "json-ld",
}
_EXT_FORMAT = {
    ".xml": "xml",
    ".rdf": "xml",
    ".ttl": "ttl",
    ".nt": "nt",
    ".jsonld": "json-ld",
    ".json": "json-ld",
}
DEFAULT_NAMESPACE = "https://fabricabio.local/sbol"
_META_KEY = "fabricabio"


# -- FASTA -------------------------------------------------------------------------


def read_fasta_genome(path: str | Path, *, circular: bool = False, index: int = 0) -> GenomeData:
    """Load one FASTA record as an unannotated genome."""
    from Bio import SeqIO

    records = list(SeqIO.parse(str(path), "fasta"))
    if not records:
        raise ValueError(f"no FASTA records found in {path}")
    rec = records[index]
    desc = (
        rec.description[len(rec.id) :].strip()
        if rec.description.startswith(rec.id)
        else rec.description
    )
    return make_genome(rec.id, str(rec.seq), circular=circular, description=desc)


def write_fasta_genome(genome: GenomeData, path: str | Path, width: int = 70) -> None:
    header = f">{genome.name}" + (f" {genome.description}" if genome.description else "")
    lines = [header]
    lines += [genome.sequence[i : i + width] for i in range(0, len(genome), width)]
    Path(path).write_text("\n".join(lines) + "\n")


# -- GenBank -----------------------------------------------------------------------

_LABEL_KEYS = ("label", "gene", "locus_tag", "standard_name", "product")


def _annotation_name(qualifiers: dict[str, list[str]]) -> str:
    for key in _LABEL_KEYS:
        if qualifiers.get(key):
            return str(qualifiers[key][0])
    return ""


def _genbank_strand(strand: int | None) -> int:
    return 0 if strand is None else (1 if strand >= 0 else -1)


def read_genbank(path: str | Path, *, index: int = 0) -> GenomeData:
    """Load one GenBank record as a GenomeData.

    ``source`` features are skipped. A two-part ``join`` that crosses the origin of a
    circular record becomes one origin-crossing annotation; other multi-part joins
    (e.g. spliced CDS) become one annotation per part, named ``<id>.partN``, and a
    warning is stored in the edit history-free description is NOT changed; instead
    the parts carry qualifier ``fabricabio_join_part``.
    """
    from Bio import SeqIO
    from Bio.SeqFeature import CompoundLocation

    records = list(SeqIO.parse(str(path), "genbank"))
    if not records:
        raise ValueError(f"no GenBank records found in {path}")
    rec = records[index]
    seq = str(rec.seq)
    n = len(seq)
    circular = str(rec.annotations.get("topology", "")).lower() == "circular"
    anns: list[GenomicAnnotation] = []
    taken: set[str] = set()
    for feat in rec.features:
        if feat.type == "source":
            continue
        quals = {k: [str(v) for v in vs] for k, vs in feat.qualifiers.items()}
        role = (quals.pop("fabricabio_role", [None])[0]) or GENBANK_TYPE_TO_ROLE.get(
            feat.type, feat.type.lower()
        )
        stored_id = quals.pop("fabricabio_id", [None])[0]
        stored_strand = quals.pop("fabricabio_strand", [None])[0]
        stored_name = quals.pop("fabricabio_name", [None])[0]
        name = _annotation_name(quals) if stored_name is None else stored_name
        strand = _genbank_strand(feat.location.strand)
        if stored_strand == "0":
            strand = 0
        loc = feat.location
        parts = list(loc.parts) if isinstance(loc, CompoundLocation) else [loc]
        base_id = _unique_id(stored_id or name or f"{role}_{len(anns) + 1}", taken)
        if len(parts) == 2 and circular:
            (a0, a1), (b0, b1) = [(int(p.start), int(p.end)) for p in parts]
            if a1 == n and b0 == 0:
                taken.add(base_id)
                q = dict(quals)
                if (
                    feat.type != ROLE_TO_GENBANK_TYPE.get(role, role)
                    and GENBANK_TYPE_TO_ROLE.get(feat.type) != role
                ):
                    q.setdefault("fabricabio_genbank_type", [feat.type])
                anns.append(make_annotation(base_id, role, a0, b1, strand, name, q))
                continue
        if len(parts) > 1:
            for k, part in enumerate(parts, start=1):
                pid = _unique_id(f"{base_id}.part{k}", taken)
                taken.add(pid)
                q = dict(quals)
                q["fabricabio_join_part"] = [f"{k}/{len(parts)}"]
                q.setdefault("fabricabio_genbank_type", [feat.type])
                anns.append(
                    make_annotation(
                        pid,
                        role,
                        int(part.start),
                        int(part.end),
                        _genbank_strand(part.strand),
                        name,
                        q,
                    )
                )
            continue
        taken.add(base_id)
        q = dict(quals)
        if (
            feat.type != ROLE_TO_GENBANK_TYPE.get(role, role)
            and GENBANK_TYPE_TO_ROLE.get(feat.type) != role
        ):
            q.setdefault("fabricabio_genbank_type", [feat.type])
        anns.append(make_annotation(base_id, role, int(loc.start), int(loc.end), strand, name, q))
    desc = rec.description if rec.description != "<unknown description>" else ""
    return make_genome(
        rec.name if rec.name and rec.name != "<unknown name>" else rec.id,
        seq,
        circular=circular,
        annotations=anns,
        description=desc,
    )


def write_genbank(genome: GenomeData, path: str | Path) -> None:
    """Write a GenomeData as GenBank. Edit history is written as COMMENT lines."""
    from Bio import SeqIO
    from Bio.Seq import Seq
    from Bio.SeqFeature import CompoundLocation, SeqFeature, SimpleLocation
    from Bio.SeqRecord import SeqRecord

    locus = re.sub(r"[^A-Za-z0-9_.]", "_", genome.name)[:16] or "genome"
    rec = SeqRecord(
        Seq(genome.sequence),
        id=genome.name[:16] if genome.name else "genome",
        name=locus,
        description=genome.description or ".",
    )
    rec.annotations["molecule_type"] = "DNA"
    rec.annotations["topology"] = "circular" if genome.circular else "linear"
    n = len(genome)
    for ann in genome.annotations:
        strand = None if ann.strand == 0 else ann.strand
        if ann.start > ann.end or (ann.start == ann.end):
            pieces = [SimpleLocation(ann.start, n, strand=strand)]
            if ann.end > 0 or ann.start == ann.end:
                end2 = ann.end if ann.start != ann.end else ann.start
                if end2 > 0:
                    pieces.append(SimpleLocation(0, end2, strand=strand))
            if ann.strand == -1:
                pieces = pieces[::-1]
            loc = CompoundLocation(pieces) if len(pieces) > 1 else pieces[0]
        else:
            loc = SimpleLocation(ann.start, ann.end, strand=strand)
        quals = {k: list(v) for k, v in ann.qualifiers}
        ftype = quals.pop("fabricabio_genbank_type", [None])[0] or ROLE_TO_GENBANK_TYPE.get(
            ann.role, ann.role
        )
        if "label" not in quals and ann.name:
            quals["label"] = [ann.name]
        quals["fabricabio_name"] = [ann.name]
        # Bookkeeping so a Fabricabio -> GenBank -> Fabricabio round trip keeps the
        # annotation id, role and unstranded state (GenBank has no strand 0).
        quals["fabricabio_id"] = [ann.id]
        quals["fabricabio_role"] = [ann.role]
        if ann.strand == 0:
            quals["fabricabio_strand"] = ["0"]
        rec.features.append(SeqFeature(loc, type=ftype, qualifiers=quals))
    if genome.edit_history:
        rec.annotations["comment"] = "Fabricabio edit history:\n" + "\n".join(
            f"{i}. {e.operation}: {e.detail}"
            + (f" [{'; '.join(e.warnings)}]" if e.warnings else "")
            for i, e in enumerate(genome.edit_history, start=1)
        )
    SeqIO.write(rec, str(path), "genbank")


# -- SBOL3 -------------------------------------------------------------------------


def sbol_available() -> bool:
    """True if the optional ``sbol3`` package can be imported."""
    try:
        import sbol3  # noqa: F401
    except ImportError:
        return False
    return True


def _require_sbol3():
    try:
        import sbol3
    except ImportError as error:
        raise ImportError(
            "SBOL3 support needs the optional 'sbol3' package: "
            "install it with  pip install 'fabricabio[sbol]'"
        ) from error
    return sbol3


def _display_id(text: str, fallback: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", text)
    if not cleaned or not (cleaned[0].isalpha() or cleaned[0] == "_"):
        cleaned = f"{fallback}_{cleaned}" if cleaned else fallback
    return cleaned


def normalize_sbol_format(fmt: str) -> str:
    key = fmt.lower().lstrip(".")
    if key not in _FORMAT_ALIASES:
        raise ValueError(f"unsupported SBOL format {fmt!r}; use one of {SBOL_FORMATS}")
    return _FORMAT_ALIASES[key]


def genome_to_sbol(genome: GenomeData, *, namespace: str = DEFAULT_NAMESPACE) -> Any:
    """Build an ``sbol3.Document`` for a genome. Raises ImportError if sbol3 is missing."""
    sbol3 = _require_sbol3()
    previous = sbol3.get_namespace() if hasattr(sbol3, "get_namespace") else None
    sbol3.set_namespace(namespace)
    try:
        doc = sbol3.Document()
        gid = _display_id(genome.name, "genome")
        seq = sbol3.Sequence(
            f"{gid}_sequence", elements=genome.sequence, encoding=sbol3.IUPAC_DNA_ENCODING
        )
        roles = [
            sbol3.SO_ENGINEERED_REGION,
            sbol3.SO_CIRCULAR if genome.circular else sbol3.SO_LINEAR,
        ]
        comp = sbol3.Component(
            gid,
            sbol3.SBO_DNA,
            roles=roles,
            sequences=[seq],
            name=genome.name,
            description=genome.description or None,
        )
        doc.add([seq, comp])
        n = len(genome)
        used_parts: set[str] = set()
        for index, ann in enumerate(genome.annotations):
            pid = _unique_id(_display_id(f"{gid}_{ann.id}", "part"), used_parts)
            used_parts.add(pid)
            role_uri = so_uri(ann.role)
            part = sbol3.Component(
                pid, sbol3.SBO_DNA, roles=[role_uri] if role_uri else None, name=ann.name or ann.id
            )
            doc.add(part)
            ranges = []
            if ann.start == ann.end:  # whole circle
                ranges = [(ann.start, n)] + ([(0, ann.start)] if ann.start > 0 else [])
            elif ann.start > ann.end:
                ranges = [(ann.start, n)] + ([(0, ann.end)] if ann.end > 0 else [])
            else:
                ranges = [(ann.start, ann.end)]
            locations = [
                sbol3.Range(seq, a + 1, b, order=(i + 1) if len(ranges) > 1 else None)
                for i, (a, b) in enumerate(ranges)
            ]
            orientation = sbol3.SBOL_REVERSE_COMPLEMENT if ann.strand == -1 else sbol3.SBOL_INLINE
            meta = {
                _META_KEY: {
                    "id": ann.id,
                    "role": ann.role,
                    "strand": ann.strand,
                    "name": ann.name,
                    "qualifiers": [[k, list(v)] for k, v in ann.qualifiers],
                    "index": index,
                }
            }
            sub = sbol3.SubComponent(
                part,
                locations=locations,
                orientation=orientation,
                roles=[role_uri] if role_uri else None,
                name=ann.name or ann.id,
                description=json.dumps(meta, sort_keys=True),
            )
            comp.features.append(sub)
        if genome.edit_history:
            comp.derived_from = comp.derived_from or []
        return doc
    finally:
        sbol3.set_namespace(previous)


def validate_sbol(doc: Any) -> tuple[list[str], list[str]]:
    """Run ``doc.validate()``; returns (errors, warnings) as message strings."""
    report = doc.validate()
    fmt = lambda items: [f"{getattr(i, 'object_id', '')}: {i.message}" for i in items]  # noqa: E731
    return fmt(report.errors), fmt(report.warnings)


def write_sbol(
    genome: GenomeData,
    path: str | Path,
    file_format: str | None = None,
    *,
    namespace: str = DEFAULT_NAMESPACE,
    validate: bool = True,
) -> tuple[list[str], list[str]]:
    """Export to SBOL3. Format from ``file_format`` or the file extension (default xml).

    Returns (errors, warnings) from ``doc.validate()``. Raises ValueError if validation
    finds errors and ``validate`` is True.
    """
    fmt = normalize_sbol_format(file_format or _EXT_FORMAT.get(Path(path).suffix.lower(), "xml"))
    doc = genome_to_sbol(genome, namespace=namespace)
    errors, warnings = validate_sbol(doc)
    if validate and errors:
        raise ValueError(f"SBOL3 validation failed: {errors}")
    doc.write(str(path), fmt)
    return errors, warnings


def sbol_to_string(
    genome: GenomeData, file_format: str = "turtle", *, namespace: str = DEFAULT_NAMESPACE
) -> str:
    doc = genome_to_sbol(genome, namespace=namespace)
    return doc.write_string(normalize_sbol_format(file_format))


def _meta_of(feat: Any) -> dict[str, Any] | None:
    if not getattr(feat, "description", None):
        return None
    try:
        parsed = json.loads(feat.description)
    except ValueError:
        return None
    meta = parsed.get(_META_KEY) if isinstance(parsed, dict) else None
    return meta if isinstance(meta, dict) else None


def _role_from_uris(roles: list[str] | None) -> str:
    reverse = {f"https://identifiers.org/{v}": k for k, v in SO_IDS.items()}
    reverse.update({f"http://identifiers.org/{v}": k for k, v in SO_IDS.items()})
    for uri in roles or []:
        if uri in reverse and reverse[uri] != "rep_origin":
            return reverse[uri]
    for uri in roles or []:
        if "SO:" in uri:
            return uri.rsplit("/", 1)[-1]
    return "misc_feature"


def _component_sequence(doc: Any, comp: Any, sbol3: Any) -> Any:
    for ref in comp.sequences or []:
        seq = doc.find(ref) if isinstance(ref, str) else ref
        if seq is not None:
            return seq
    return None


def read_sbol(
    source: str | Path | Any,
    *,
    file_format: str | None = None,
    component: str | None = None,
) -> GenomeData:
    """Import a genome from an SBOL3 file (or an ``sbol3.Document``).

    Picks ``component`` (display id or identity) or else the single DNA Component that
    has a sequence. Raises ValueError if the choice is ambiguous.
    """
    sbol3 = _require_sbol3()
    if isinstance(source, sbol3.Document):
        doc = source
    else:
        doc = sbol3.Document()
        fmt = file_format or _EXT_FORMAT.get(Path(str(source)).suffix.lower())
        doc.read(str(source), normalize_sbol_format(fmt) if fmt else None)
    comps = [o for o in doc if isinstance(o, sbol3.Component)]
    if component is not None:
        chosen = [c for c in comps if component in (c.display_id, c.identity)]
        if not chosen:
            raise ValueError(f"no SBOL Component {component!r}")
        comp = chosen[0]
    else:
        with_seq = [c for c in comps if c.sequences and sbol3.SBO_DNA in (c.types or [])]
        if len(with_seq) != 1:
            raise ValueError(
                f"expected exactly one DNA Component with a sequence, found {len(with_seq)}; "
                "pass component="
            )
        comp = with_seq[0]
    seq = _component_sequence(doc, comp, sbol3)
    if seq is None or not seq.elements:
        raise ValueError(f"Component {comp.display_id} has no sequence elements")
    roles = list(comp.roles or [])
    circular = any(r.endswith(SO_CIRCULAR) for r in roles)
    n = len(seq.elements)
    anns: list[GenomicAnnotation] = []
    taken: set[str] = set()
    feats = list(comp.features or [])

    def first_start(f: Any) -> int:
        locs = list(f.locations or [])
        starts = [int(loc.start) for loc in locs if getattr(loc, "start", None) is not None]
        return min(starts) if starts else 0

    def order_key(f: Any) -> tuple[int, int]:
        meta = _meta_of(f)
        if meta is not None and "index" in meta:
            return (0, int(meta["index"]))
        return (1, first_start(f))

    ordered = (
        sorted(feats, key=order_key)
        if all((_meta_of(f) or {}).get("index") is not None for f in feats if f.locations) and feats
        else sorted(feats, key=first_start)
    )
    for feat in ordered:
        locs = [loc for loc in (feat.locations or []) if isinstance(loc, sbol3.Range)]
        if not locs:
            continue
        locs.sort(key=lambda loc: loc.order or 0)
        ranges = [(int(loc.start) - 1, int(loc.end)) for loc in locs]
        if len(ranges) == 1:
            start, end = ranges[0]
        elif len(ranges) == 2 and ranges[0][1] == n and ranges[1][0] == 0:
            start, end = ranges[0][0], ranges[1][1]
            if start == end:
                end = start  # whole circle
        else:
            # multi-part feature that is not an origin wrap: import each piece
            for k, (a, b) in enumerate(ranges, start=1):
                pid = _unique_id(f"{_display_id(feat.display_id, 'feature')}.part{k}", taken)
                taken.add(pid)
                anns.append(
                    make_annotation(pid, _role_from_uris(feat.roles), a, b, 1, feat.name or "")
                )
            continue
        orientation = feat.orientation
        if orientation is None:
            orientation = locs[0].orientation
        strand = -1 if orientation == sbol3.SBOL_REVERSE_COMPLEMENT else 1
        meta = None
        if feat.description:
            try:
                parsed = json.loads(feat.description)
                meta = parsed.get(_META_KEY) if isinstance(parsed, dict) else None
            except ValueError:
                meta = None
        if meta:
            fid = meta["id"]
            if fid in taken:
                fid = _unique_id(fid, taken)
            taken.add(fid)
            anns.append(
                make_annotation(
                    fid,
                    meta["role"],
                    start,
                    end,
                    int(meta["strand"]),
                    meta.get("name", ""),
                    meta.get("qualifiers", []),
                )
            )
        else:
            fid = _unique_id(_display_id(feat.name or feat.display_id, "feature"), taken)
            taken.add(fid)
            anns.append(
                make_annotation(
                    fid, _role_from_uris(feat.roles), start, end, strand, feat.name or ""
                )
            )
    name = comp.name or comp.display_id
    return make_genome(
        name,
        seq.elements,
        circular=circular,
        annotations=anns,
        description=comp.description or "",
    )


__all__ = [
    "SBOL_FORMATS",
    "genome_to_sbol",
    "normalize_sbol_format",
    "read_fasta_genome",
    "read_genbank",
    "read_sbol",
    "sbol_available",
    "sbol_to_string",
    "validate_sbol",
    "write_fasta_genome",
    "write_genbank",
    "write_sbol",
]

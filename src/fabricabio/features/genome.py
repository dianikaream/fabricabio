"""Genome-level representation and editing (Milestone 5, item 2).

A :class:`GenomeData` is ONE DNA contig: a plasmid, a linear construct, or a
single chromosome / genomic locus. Coordinates are 0-based, half-open
``[start, end)`` on the forward (top) strand, like Biopython. A feature that
crosses the origin of a circular contig is stored with ``start > end`` and
covers ``[start, len) + [0, end)``.

Everything here is plain, frozen, pickle-free data (tuples instead of dicts) so
results round-trip through the pickle-free :class:`DiskCache`.

Edit operations are pure functions ``GenomeData -> EditResult`` returning a new
genome with an appended :class:`GenomeEdit` history entry and any warnings
(for example "insertion inside CDS x"). They never modify their input.
:func:`apply_edit` replays an edit described by a plain dict, which is how the
DAG node :func:`edited_genome_feature` stores edits in its parameters.

:func:`cds_to_sequence_feature` bridges a CDS on a genome node into the existing
protein :class:`~fabricabio.features.sequence.SequenceData` pipeline, so a
genome edit invalidates downstream protein / structure / stability nodes
through the normal DAG.

Limits: one contig per GenomeData; translation uses Biopython's NCBI tables;
no splicing (multi-part ``join`` locations are imported as separate pieces).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from ..engine import Feature, Result
from .sequence import SequenceData

DNA_ALPHABET = frozenset("ACGTRYSWKMBDHVN")
CONTIG_KINDS = ("chromosome", "plasmid", "contig")
_COMPLEMENT = str.maketrans("ACGTRYSWKMBDHVN", "TGCAYRSWMKVHDBN")

# Sequence Ontology accessions for the roles used here (identifiers.org/SO:...).
SO_IDS: dict[str, str] = {
    "promoter": "SO:0000167",
    "rbs": "SO:0000139",
    "cds": "SO:0000316",
    "terminator": "SO:0000141",
    "origin": "SO:0000296",  # origin_of_replication
    "rep_origin": "SO:0000296",
    "engineered_region": "SO:0000804",
    "scar": "SO:0001953",  # restriction_enzyme_assembly_scar
    "gene": "SO:0000704",
    "operator": "SO:0000057",
    "misc_feature": "SO:0000001",  # region
    "primer_bind": "SO:0005850",
    "protein_bind": "SO:0000410",  # protein_binding_site
    "regulatory": "SO:0005836",  # regulatory_region
    "stem_loop": "SO:0000313",
    "polya_signal": "SO:0000551",
    "sig_peptide": "SO:0000418",
    "mobile_element": "SO:0001037",
    "repeat_region": "SO:0000657",
    "misc_binding": "SO:0000409",  # binding_site
}
SO_CIRCULAR = "SO:0000988"
SO_LINEAR = "SO:0000987"

# INSDC (GenBank) feature keys -> role names. Unknown keys are kept lower-cased.
GENBANK_TYPE_TO_ROLE: dict[str, str] = {
    "promoter": "promoter",
    "RBS": "rbs",
    "CDS": "cds",
    "terminator": "terminator",
    "rep_origin": "origin",
    "oriT": "origin",
    "gene": "gene",
    "misc_feature": "misc_feature",
    "primer_bind": "primer_bind",
    "protein_bind": "protein_bind",
    "regulatory": "regulatory",
    "operator": "operator",
    "stem_loop": "stem_loop",
    "polyA_signal": "polya_signal",
    "sig_peptide": "sig_peptide",
    "mobile_element": "mobile_element",
    "repeat_region": "repeat_region",
    "misc_binding": "misc_binding",
}
ROLE_TO_GENBANK_TYPE: dict[str, str] = {
    "promoter": "promoter",
    "rbs": "RBS",
    "cds": "CDS",
    "terminator": "terminator",
    "origin": "rep_origin",
    "engineered_region": "misc_feature",
    "scar": "misc_feature",
    "gene": "gene",
}

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]*$")
_CODON_RE = re.compile(r"^[ACGT]{3}$")
_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

Qualifiers = tuple[tuple[str, tuple[str, ...]], ...]


def reverse_complement(dna: str) -> str:
    return dna.translate(_COMPLEMENT)[::-1]


def normalize_dna(sequence: str) -> str:
    cleaned = "".join(str(sequence).split()).upper().replace("U", "T")
    if not cleaned:
        raise ValueError("DNA sequence is empty")
    bad = sorted(set(cleaned) - DNA_ALPHABET)
    if bad:
        raise ValueError(f"invalid DNA characters: {''.join(bad)}")
    return cleaned


def so_uri(role: str) -> str | None:
    """Full identifiers.org URI for a role name, or None if the role has no mapping."""
    so = SO_IDS.get(role)
    return f"https://identifiers.org/{so}" if so else None


# -- data model ----------------------------------------------------------------


@dataclass(frozen=True)
class GenomicAnnotation:
    """One annotated interval. ``start``/``end`` are 0-based half-open.

    ``start > end`` means the feature crosses the origin of a circular contig.
    ``strand`` is +1 (forward), -1 (reverse) or 0 (unstranded / unknown).
    """

    id: str
    role: str
    start: int
    end: int
    strand: int = 1
    name: str = ""
    qualifiers: Qualifiers = ()

    def qualifier(self, key: str, default: tuple[str, ...] = ()) -> tuple[str, ...]:
        for k, v in self.qualifiers:
            if k == key:
                return v
        return default

    def wraps_origin(self) -> bool:
        return self.start > self.end or (self.start == self.end and self.start > 0)

    def spans_whole_circle(self) -> bool:
        return self.start == self.end

    def length(self, genome_length: int) -> int:
        if self.start == self.end:
            return genome_length
        if self.start > self.end:
            return genome_length - self.start + self.end
        return self.end - self.start


@dataclass(frozen=True)
class GenomeEdit:
    """One recorded edit."""

    operation: str
    detail: str
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class GenomeData:
    name: str
    sequence: str
    circular: bool = False
    annotations: tuple[GenomicAnnotation, ...] = ()
    description: str = ""
    edit_history: tuple[GenomeEdit, ...] = ()
    kind: str = "contig"

    def __len__(self) -> int:
        return len(self.sequence)

    def annotation(self, feature_id: str) -> GenomicAnnotation:
        for ann in self.annotations:
            if ann.id == feature_id:
                return ann
        known = ", ".join(a.id for a in self.annotations) or "(none)"
        raise KeyError(f"no annotation {feature_id!r} in genome {self.name!r}; have: {known}")

    def feature_sequence(self, feature_id: str) -> str:
        """Bases of a feature in its own 5'->3' direction (reverse-complemented if strand -1)."""
        ann = self.annotation(feature_id)
        seq = _slice(self.sequence, ann.start, ann.end)
        return reverse_complement(seq) if ann.strand == -1 else seq

    def to_params(self) -> dict[str, Any]:
        """JSON-serializable form (used as DAG node parameters)."""
        return {
            "name": self.name,
            "sequence": self.sequence,
            "circular": self.circular,
            "description": self.description,
            "kind": self.kind,
            "annotations": [
                {
                    "id": a.id,
                    "role": a.role,
                    "start": a.start,
                    "end": a.end,
                    "strand": a.strand,
                    "name": a.name,
                    "qualifiers": [[k, list(v)] for k, v in a.qualifiers],
                }
                for a in self.annotations
            ],
            "edit_history": [
                {"operation": e.operation, "detail": e.detail, "warnings": list(e.warnings)}
                for e in self.edit_history
            ],
        }

    @classmethod
    def from_params(cls, data: Mapping[str, Any]) -> GenomeData:
        anns = tuple(
            GenomicAnnotation(
                id=a["id"],
                role=a["role"],
                start=int(a["start"]),
                end=int(a["end"]),
                strand=int(a.get("strand", 1)),
                name=a.get("name", ""),
                qualifiers=freeze_qualifiers(a.get("qualifiers", [])),
            )
            for a in data.get("annotations", [])
        )
        history = tuple(
            GenomeEdit(e["operation"], e["detail"], tuple(e.get("warnings", [])))
            for e in data.get("edit_history", [])
        )
        return make_genome(
            data["name"],
            data["sequence"],
            circular=bool(data.get("circular", False)),
            annotations=anns,
            description=data.get("description", ""),
            edit_history=history,
            kind=str(data.get("kind", "contig")),
        )


ContigData = GenomeData


@dataclass(frozen=True)
class MultiGenomeData:
    name: str
    contigs: tuple[GenomeData, ...]
    description: str = ""
    edit_history: tuple[GenomeEdit, ...] = ()

    def __len__(self) -> int:
        return sum(len(c) for c in self.contigs)

    @property
    def total_length(self) -> int:
        return len(self)

    @property
    def contig_ids(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.contigs)

    def contig(self, contig_id: str | None = None) -> GenomeData:
        if contig_id is None:
            if len(self.contigs) == 1:
                return self.contigs[0]
            known = ", ".join(self.contig_ids) or "(none)"
            raise ValueError(
                f"genome {self.name!r} has {len(self.contigs)} contigs ({known}); pass contig_id="
            )
        for c in self.contigs:
            if c.name == contig_id:
                return c
        known = ", ".join(self.contig_ids) or "(none)"
        raise KeyError(f"no contig {contig_id!r} in genome {self.name!r}; have: {known}")

    def find_feature(self, feature_id: str) -> tuple[str, GenomicAnnotation]:
        matches = [(c.name, a) for c in self.contigs for a in c.annotations if a.id == feature_id]
        if not matches:
            raise KeyError(f"no annotation {feature_id!r} in genome {self.name!r}")
        if len(matches) > 1:
            where = ", ".join(cid for cid, _ in matches)
            raise ValueError(
                f"annotation {feature_id!r} exists on multiple contigs ({where}); pass contig_id="
            )
        return matches[0]

    def annotation(self, feature_id: str, contig_id: str | None = None) -> GenomicAnnotation:
        if contig_id is not None:
            return self.contig(contig_id).annotation(feature_id)
        if len(self.contigs) == 1:
            return self.contigs[0].annotation(feature_id)
        _, ann = self.find_feature(feature_id)
        return ann

    def feature_sequence(self, feature_id: str, contig_id: str | None = None) -> str:
        if contig_id is not None:
            return self.contig(contig_id).feature_sequence(feature_id)
        if len(self.contigs) == 1:
            return self.contigs[0].feature_sequence(feature_id)
        cid, _ = self.find_feature(feature_id)
        return self.contig(cid).feature_sequence(feature_id)

    def to_params(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "contigs": [c.to_params() for c in self.contigs],
            "edit_history": [
                {"operation": e.operation, "detail": e.detail, "warnings": list(e.warnings)}
                for e in self.edit_history
            ],
        }

    @classmethod
    def from_params(cls, data: Mapping[str, Any]) -> MultiGenomeData:
        if "contigs" not in data and "sequence" in data:
            single = GenomeData.from_params(data)
            return make_multi_genome(
                single.name,
                (single,),
                description=single.description,
                edit_history=single.edit_history,
            )
        contigs = tuple(GenomeData.from_params(c) for c in data.get("contigs", ()))
        history = tuple(
            GenomeEdit(e["operation"], e["detail"], tuple(e.get("warnings", [])))
            for e in data.get("edit_history", [])
        )
        return make_multi_genome(
            data["name"],
            contigs,
            description=data.get("description", ""),
            edit_history=history,
        )


@dataclass(frozen=True)
class EditResult:
    genome: Any
    warnings: tuple[str, ...] = ()


def freeze_qualifiers(qualifiers: Any) -> Qualifiers:
    if not qualifiers:
        return ()
    items = qualifiers.items() if isinstance(qualifiers, Mapping) else qualifiers
    out = []
    for key, values in items:
        if isinstance(values, str):
            values = [values]
        out.append((str(key), tuple(str(v) for v in values)))
    return tuple(out)


def make_annotation(
    id: str,
    role: str,
    start: int,
    end: int,
    strand: int = 1,
    name: str = "",
    qualifiers: Any = (),
) -> GenomicAnnotation:
    return GenomicAnnotation(
        id, role, int(start), int(end), int(strand), name, freeze_qualifiers(qualifiers)
    )


def _validate_annotation(ann: GenomicAnnotation, n: int, circular: bool) -> None:
    if not _ID_RE.match(ann.id):
        raise ValueError(f"annotation id {ann.id!r} must match {_ID_RE.pattern}")
    if ann.strand not in (-1, 0, 1):
        raise ValueError(f"annotation {ann.id}: strand must be -1, 0 or 1, got {ann.strand}")
    s, e = ann.start, ann.end
    if not (0 <= s <= n and 0 <= e <= n):
        raise ValueError(f"annotation {ann.id}: [{s}, {e}) is outside the sequence (length {n})")
    if s == e and not circular:
        raise ValueError(f"annotation {ann.id}: empty interval [{s}, {e})")
    if s == e and s >= n:
        raise ValueError(f"annotation {ann.id}: start {s} is outside the sequence")
    if s > e and not circular:
        raise ValueError(
            f"annotation {ann.id}: start {s} > end {e} (origin wrap) is only valid "
            "on a circular genome"
        )
    if s == n:
        raise ValueError(f"annotation {ann.id}: start {s} is at the sequence end")


def make_genome(
    name: str,
    sequence: str,
    *,
    circular: bool = False,
    annotations: Iterable[GenomicAnnotation] = (),
    description: str = "",
    edit_history: Iterable[GenomeEdit] = (),
    kind: str = "contig",
) -> GenomeData:
    """Build and validate a single-contig genome. Raises ValueError on bad coordinates or ids."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("genome/contig name is empty")
    if kind not in CONTIG_KINDS:
        raise ValueError(f"contig kind must be one of {CONTIG_KINDS}, got {kind!r}")
    seq = normalize_dna(sequence)
    anns = tuple(annotations)
    ids = [a.id for a in anns]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        raise ValueError(f"duplicate annotation ids: {dup}")
    for ann in anns:
        _validate_annotation(ann, len(seq), bool(circular))
    return GenomeData(
        name=name.strip(),
        sequence=seq,
        circular=bool(circular),
        annotations=anns,
        description=description,
        edit_history=tuple(edit_history),
        kind=kind,
    )


def make_multi_genome(
    name: str,
    contigs: Iterable[GenomeData],
    *,
    description: str = "",
    edit_history: Iterable[GenomeEdit] = (),
) -> MultiGenomeData:
    """Build and validate a multi-chromosome / multi-plasmid genome."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("genome name is empty")
    items = tuple(contigs)
    if not items:
        raise ValueError("a genome must contain at least one contig")
    names = [c.name for c in items]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        raise ValueError(f"duplicate contig names: {dup}")
    validated = tuple(
        make_genome(
            c.name,
            c.sequence,
            circular=c.circular,
            annotations=c.annotations,
            description=c.description,
            edit_history=c.edit_history,
            kind=c.kind,
        )
        for c in items
    )
    return MultiGenomeData(
        name=name.strip(),
        contigs=validated,
        description=description,
        edit_history=tuple(edit_history),
    )


def as_multi_genome(genome: GenomeData | MultiGenomeData) -> MultiGenomeData:
    """Ensure a genome is a MultiGenomeData (wrapping a single contig if needed)."""
    if isinstance(genome, MultiGenomeData):
        return genome
    return make_multi_genome(
        genome.name,
        (genome,),
        description=genome.description,
        edit_history=genome.edit_history,
    )


def add_contig(genome: MultiGenomeData | GenomeData, contig: GenomeData) -> EditResult:
    """Add a chromosome or plasmid to a genome (promoting a single-contig genome if needed)."""
    mg = as_multi_genome(genome)
    if contig.name in mg.contig_ids:
        raise ValueError(f"contig {contig.name!r} already exists in genome {mg.name!r}")
    edit = GenomeEdit(
        "add_contig",
        f"{contig.kind} {contig.name} ({len(contig)} bp, "
        f"{'circular' if contig.circular else 'linear'})",
    )
    new = make_multi_genome(
        mg.name,
        mg.contigs + (contig,),
        description=mg.description,
        edit_history=mg.edit_history + (edit,),
    )
    return EditResult(new, ())


def remove_contig(genome: MultiGenomeData, contig_id: str) -> EditResult:
    """Remove a chromosome or plasmid from a multi-contig genome."""
    if not isinstance(genome, MultiGenomeData):
        raise TypeError("remove_contig requires a MultiGenomeData")
    target = genome.contig(contig_id)
    if len(genome.contigs) <= 1:
        raise ValueError("refusing to remove the last contig in the genome")
    remaining = tuple(c for c in genome.contigs if c.name != target.name)
    edit = GenomeEdit("remove_contig", f"{target.kind} {target.name}")
    new = make_multi_genome(
        genome.name,
        remaining,
        description=genome.description,
        edit_history=genome.edit_history + (edit,),
    )
    return EditResult(new, ())


def rename_contig(genome: MultiGenomeData, contig_id: str, new_name: str) -> EditResult:
    """Rename a chromosome or plasmid in a multi-contig genome."""
    if not isinstance(genome, MultiGenomeData):
        raise TypeError("rename_contig requires a MultiGenomeData")
    cleaned = new_name.strip() if isinstance(new_name, str) else ""
    if not cleaned:
        raise ValueError("new contig name is empty")
    target = genome.contig(contig_id)
    if cleaned != target.name and cleaned in genome.contig_ids:
        raise ValueError(f"contig {cleaned!r} already exists in genome {genome.name!r}")
    updated = tuple(
        replace(c, name=cleaned) if c.name == target.name else c for c in genome.contigs
    )
    edit = GenomeEdit("rename_contig", f"{target.name} -> {cleaned}")
    new = make_multi_genome(
        genome.name,
        updated,
        description=genome.description,
        edit_history=genome.edit_history + (edit,),
    )
    return EditResult(new, ())


def _apply_on_contig(
    genome: GenomeData | MultiGenomeData,
    contig_id: str | None,
    fn,
    *,
    feature_hint: str | None = None,
) -> EditResult:
    if isinstance(genome, GenomeData):
        if contig_id is not None and contig_id != genome.name:
            raise KeyError(f"no contig {contig_id!r} in single-contig genome {genome.name!r}")
        return fn(genome)
    if contig_id is None and feature_hint is not None and len(genome.contigs) > 1:
        contig_id, _ = genome.find_feature(feature_hint)
    target = genome.contig(contig_id)
    res = fn(target)
    updated_contig: GenomeData = res.genome
    new_contigs = tuple(updated_contig if c.name == target.name else c for c in genome.contigs)
    last = updated_contig.edit_history[-1]
    record = GenomeEdit(last.operation, f"[{target.name}] {last.detail}", last.warnings)
    new_mg = make_multi_genome(
        genome.name,
        new_contigs,
        description=genome.description,
        edit_history=genome.edit_history + (record,),
    )
    return EditResult(new_mg, res.warnings)


# -- interval helpers ------------------------------------------------------------


def _segments(start: int, end: int, n: int) -> list[tuple[int, int]]:
    """Linear pieces of [start, end), splitting an origin-crossing interval."""
    if start > end:
        return [(start, n)] + ([(0, end)] if end > 0 else [])
    if start == end:  # full circle, starting at `start`
        return [(start, n)] + ([(0, start)] if start > 0 else [])
    return [(start, end)]


def _slice(seq: str, start: int, end: int) -> str:
    return "".join(seq[a:b] for a, b in _segments(start, end, len(seq)))


def _length(start: int, end: int, n: int) -> int:
    if start == end:
        return n
    return n - start + end if start > end else end - start


def _unique_id(base: str, taken: set[str]) -> str:
    base = re.sub(r"[^A-Za-z0-9_.:-]", "_", base) or "feature"
    if not base[0].isalnum():
        base = "f" + base
    if base not in taken:
        return base
    k = 2
    while f"{base}_{k}" in taken:
        k += 1
    return f"{base}_{k}"


def _coerce_annotations(
    annotations: Iterable[GenomicAnnotation | Mapping[str, Any]] | None,
    insert_len: int,
    taken: set[str],
) -> list[GenomicAnnotation]:
    out: list[GenomicAnnotation] = []
    for item in annotations or ():
        if isinstance(item, GenomicAnnotation):
            ann = item
        else:
            d = dict(item)
            ann = make_annotation(
                d.get("id") or d.get("name") or d["role"],
                d["role"],
                d["start"],
                d["end"],
                d.get("strand", 1),
                d.get("name", ""),
                d.get("qualifiers", ()),
            )
        if (
            not (0 <= ann.start <= insert_len and 0 <= ann.end <= insert_len)
            or ann.start >= ann.end
        ):
            raise ValueError(
                f"inserted annotation {ann.id}: [{ann.start}, {ann.end}) must be a non-empty "
                f"interval inside the inserted {insert_len} bp"
            )
        if ann.strand not in (-1, 0, 1):
            raise ValueError(f"inserted annotation {ann.id}: strand must be -1, 0 or 1")
        if not _ID_RE.match(ann.id):
            raise ValueError(f"inserted annotation id {ann.id!r} must match {_ID_RE.pattern}")
        if ann.id in taken:
            raise ValueError(f"inserted annotation id {ann.id!r} already exists in the genome")
        taken.add(ann.id)
        out.append(ann)
    return out


def _record(
    genome: GenomeData,
    operation: str,
    detail: str,
    warnings: list[str],
    *,
    sequence: str,
    annotations: tuple[GenomicAnnotation, ...],
) -> EditResult:
    edit = GenomeEdit(operation, detail, tuple(warnings))
    new = make_genome(
        genome.name,
        sequence,
        circular=genome.circular,
        annotations=annotations,
        description=genome.description,
        edit_history=genome.edit_history + (edit,),
        kind=genome.kind,
    )
    return EditResult(new, tuple(warnings))


def _inside_warning(ann: GenomicAnnotation, warnings: list[str], what: str) -> None:
    if ann.role == "cds":
        warnings.append(
            f"{what} inside CDS {ann.id} [{ann.start}, {ann.end}): coding sequence disrupted"
        )
    else:
        warnings.append(f"{what} inside {ann.role} {ann.id} [{ann.start}, {ann.end})")


# -- insertion -------------------------------------------------------------------


def _resolve_position(
    genome: GenomeData, position: int | None, feature: str | None, where: str
) -> int:
    n = len(genome)
    if (position is None) == (feature is None):
        raise ValueError("give exactly one of position= or feature=")
    if feature is not None:
        ann = genome.annotation(feature)
        if where == "before":
            return ann.start
        if where == "after":
            return ann.end % n if genome.circular else ann.end
        raise ValueError("where must be 'before' or 'after'")
    assert position is not None
    if not (0 <= position <= n):
        raise ValueError(f"position {position} is outside [0, {n}]")
    if position == n and genome.circular:
        return 0  # the end of a circular contig is its origin
    return position


def insert_sequence(
    genome: GenomeData | MultiGenomeData,
    inserted: str,
    *,
    position: int | None = None,
    feature: str | None = None,
    where: str = "before",
    annotations: Iterable[GenomicAnnotation | Mapping[str, Any]] | None = None,
    operation: str = "insert",
    contig_id: str | None = None,
) -> EditResult:
    """Insert DNA (plus optional annotations in coordinates relative to the insert) at a
    coordinate, or just before/after an existing feature.

    A feature boundary exactly at the insertion point stays with its feature, so
    inserting "before" or "after" a feature leaves that feature's bases unchanged.
    """
    if isinstance(genome, MultiGenomeData) or contig_id is not None:
        return _apply_on_contig(
            genome,
            contig_id,
            lambda c: insert_sequence(
                c,
                inserted,
                position=position,
                feature=feature,
                where=where,
                annotations=annotations,
                operation=operation,
            ),
            feature_hint=feature,
        )
    ins = normalize_dna(inserted)
    n = len(genome)
    p = _resolve_position(genome, position, feature, where)
    big = len(ins)
    warnings: list[str] = []
    new_anns: list[GenomicAnnotation] = []
    for ann in genome.annotations:
        s, e = ann.start, ann.end
        if ann.spans_whole_circle():
            # every insertion is inside; the start boundary shifts if it is at/after p
            s2 = s + big if s >= p else s
            if p == 0:
                s2 = s + big
            e2 = s2
            _inside_warning(ann, warnings, "insertion")
        elif not ann.wraps_origin():
            if p <= s:
                s2, e2 = s + big, e + big
            elif p >= e:
                s2, e2 = s, e
            else:
                s2, e2 = s, e + big
                _inside_warning(ann, warnings, "insertion")
        else:
            # covers [s, n) + [0, e); the origin (p == 0) lies inside the wrap
            if (p == 0 and e > 0) or p > s or p < e:
                # boundaries at coordinates >= p shift by the insert length
                s2 = s + big if s >= p else s
                e2 = e + big if e >= p else e
                _inside_warning(ann, warnings, "insertion")
            else:  # e <= p <= s: in the gap outside the feature
                s2, e2 = s + big, e
        new_anns.append(replace(ann, start=s2, end=e2))

    taken = {a.id for a in genome.annotations}
    for ann in _coerce_annotations(annotations, big, taken):
        s2, e2 = ann.start + p, ann.end + p
        m = n + big
        if genome.circular:
            s2 %= m
            if e2 > m or (e2 == m and s2 != 0):
                e2 -= m
        new_anns.append(replace(ann, start=s2, end=e2))

    seq = genome.sequence[:p] + ins + genome.sequence[p:]
    detail = f"{big} bp at {p}" + (f" ({where} {feature})" if feature else "")
    return _record(genome, operation, detail, warnings, sequence=seq, annotations=tuple(new_anns))


insert_part = insert_sequence


def insert_cassette(
    genome: GenomeData | MultiGenomeData,
    cassette: str | GenomeData,
    *,
    position: int | None = None,
    feature: str | None = None,
    where: str = "before",
    annotations: Iterable[GenomicAnnotation | Mapping[str, Any]] | None = None,
    prefix: str = "",
    contig_id: str | None = None,
) -> EditResult:
    """Insert a cassette: raw DNA plus annotations, or another GenomeData whose
    annotations are carried along (optionally prefixed, and made unique)."""
    if isinstance(genome, MultiGenomeData) or contig_id is not None:
        return _apply_on_contig(
            genome,
            contig_id,
            lambda c: insert_cassette(
                c,
                cassette,
                position=position,
                feature=feature,
                where=where,
                annotations=annotations,
                prefix=prefix,
            ),
            feature_hint=feature,
        )
    if isinstance(cassette, GenomeData):
        if annotations is not None:
            raise ValueError("pass annotations inside the cassette GenomeData or via annotations=")
        taken = {a.id for a in genome.annotations}
        carried = []
        for ann in cassette.annotations:
            if ann.wraps_origin():
                raise ValueError(f"cassette annotation {ann.id} wraps the origin; cannot insert it")
            new_id = _unique_id(prefix + ann.id, taken)
            taken.add(new_id)
            carried.append(replace(ann, id=new_id))
        seq: str = cassette.sequence
        annotations = carried
    else:
        seq = cassette
    return insert_sequence(
        genome,
        seq,
        position=position,
        feature=feature,
        where=where,
        annotations=annotations,
        operation="insert_cassette",
    )


# -- deletion --------------------------------------------------------------------


def _subtract(pieces: list[tuple[int, int]], cuts: list[tuple[int, int]]) -> list[tuple[int, int]]:
    for c0, c1 in cuts:
        out: list[tuple[int, int]] = []
        for x, y in pieces:
            if c1 <= x or c0 >= y:
                out.append((x, y))
                continue
            if x < c0:
                out.append((x, c0))
            if c1 < y:
                out.append((c1, y))
        pieces = out
    return pieces


class _Deletion:
    """Coordinate mapping for deleting ``d`` bases forward from ``a``."""

    def __init__(self, n: int, circular: bool, a: int, d: int) -> None:
        self.n, self.circular, self.a, self.d = n, circular, a, d
        self.wrap = a + d > n
        self.new_n = n - d
        if self.wrap:
            self.cuts = [(a, n)] + ([(0, a + d - n)] if a + d - n > 0 else [])
            self.origin = (a + d) % n  # old coordinate that becomes new 0
        else:
            self.cuts = [(a, a + d)]
            self.origin = 0

    def new_sequence(self, seq: str) -> str:
        if self.wrap:
            return _slice(seq, self.origin, self.a)
        return seq[: self.a] + seq[self.a + self.d :]

    def map_base(self, x: int) -> int:
        if self.wrap:
            return (x - self.origin) % self.n
        return x if x < self.a else x - self.d

    def surviving_pieces(self, ann_start: int, ann_end: int) -> list[tuple[int, int]]:
        """Surviving pieces as (new_start, length), in the annotation's own forward order."""
        pieces = _subtract(_segments(ann_start, ann_end, self.n), self.cuts)
        mapped = [(self.map_base(x), y - x) for x, y in pieces]
        if not mapped:
            return []
        # merge consecutive pieces (in feature order) that are contiguous in new coords
        merged = [list(mapped[0])]
        for m0, ln in mapped[1:]:
            prev0, prev_len = merged[-1]
            if (prev0 + prev_len) % self.new_n == m0:
                merged[-1][1] = prev_len + ln
            else:
                merged.append([m0, ln])
        if len(merged) > 1:
            first0, first_len = merged[0]
            last0, last_len = merged[-1]
            if (last0 + last_len) % self.new_n == first0:
                merged.pop(0)
                merged[-1][1] = last_len + first_len
        return [(m[0], m[1]) for m in merged]


def _delete_span(
    genome: GenomeData,
    a: int,
    d: int,
    operation: str,
    detail: str,
    *,
    removed_ids: frozenset[str] = frozenset(),
    extra_warnings: Sequence[str] = (),
) -> EditResult:
    n = len(genome)
    if d <= 0:
        raise ValueError("nothing to delete")
    if d >= n:
        raise ValueError("refusing to delete the whole sequence")
    if a + d > n and not genome.circular:
        raise ValueError("deletion crosses the end of a linear genome")
    dele = _Deletion(n, genome.circular, a, d)
    warnings: list[str] = list(extra_warnings)
    kept: list[GenomicAnnotation] = []
    for ann in genome.annotations:
        if ann.id in removed_ids:
            continue
        pieces = dele.surviving_pieces(ann.start, ann.end)
        if not pieces:
            warnings.append(f"{ann.role} {ann.id} removed: fully inside deleted region")
            continue
        if len(pieces) > 1:
            # cannot happen for a single contiguous deletion; keep the longest piece honestly
            warnings.append(f"{ann.role} {ann.id} split by deletion; kept longest piece")
            pieces = [max(pieces, key=lambda p: p[1] - p[0])]
        m0, new_len = pieces[0]
        L = ann.length(n)
        # did the deletion overlap the annotation's interior?
        if new_len != L:
            bases = _bases(ann.start, ann.end, n, genome.circular)
            deleted = {(a + i) % n for i in range(d)} if genome.circular else set(range(a, a + d))
            first = ann.start
            last = (ann.start + L - 1) % n if genome.circular else ann.start + L - 1
            del bases
            if first not in deleted and last not in deleted:
                _inside_warning(ann, warnings, "deletion")
            else:
                warnings.append(f"{ann.role} {ann.id} trimmed: overlaps deleted region")
        s2 = m0 % dele.new_n
        if new_len == dele.new_n and genome.circular:
            e2 = s2  # whole remaining circle, starting at s2
        else:
            e2 = s2 + new_len
            if genome.circular:
                e2 %= dele.new_n
                if e2 == 0:
                    e2 = dele.new_n
        kept.append(replace(ann, start=s2, end=e2))
    return _record(
        genome,
        operation,
        detail,
        warnings,
        sequence=dele.new_sequence(genome.sequence),
        annotations=tuple(kept),
    )


def _bases(start: int, end: int, n: int, circular: bool) -> set[int]:
    out: set[int] = set()
    for x, y in _segments(start, end, n):
        out.update(range(x, y))
    return out


def _region_start_length(genome: GenomeData, start: int, end: int) -> tuple[int, int]:
    n = len(genome)
    if not (0 <= start <= n and 0 <= end <= n):
        raise ValueError(f"region [{start}, {end}) is outside the sequence (length {n})")
    if start == end and not genome.circular:
        raise ValueError("region is empty")
    if start > end and not genome.circular:
        raise ValueError("region wraps the origin but the genome is linear")
    if start == n:
        start = 0 if genome.circular else start
    return start, _length(start, end, n)


def _rotate_to_origin(genome: GenomeData, a: int, operation: str, detail: str) -> GenomeData:
    """Rotate a circular genome so that old coordinate ``a`` becomes 0."""
    n = len(genome)
    a %= n
    if a == 0:
        return genome
    anns = []
    for ann in genome.annotations:
        L = ann.length(n)
        s2 = (ann.start - a) % n
        e2 = s2 + L
        if e2 > n:
            e2 -= n
        anns.append(replace(ann, start=s2, end=e2))
    return replace(
        genome, sequence=genome.sequence[a:] + genome.sequence[:a], annotations=tuple(anns)
    )


def delete_region(
    genome: GenomeData | MultiGenomeData,
    start: int,
    end: int,
    *,
    contig_id: str | None = None,
) -> EditResult:
    """Delete [start, end) (start > end: across the origin of a circular genome)."""
    if isinstance(genome, MultiGenomeData) or contig_id is not None:
        return _apply_on_contig(genome, contig_id, lambda c: delete_region(c, start, end))
    a, d = _region_start_length(genome, start, end)
    return _delete_span(genome, a, d, "delete_region", f"[{start}, {end})")


def knockout_feature(
    genome: GenomeData | MultiGenomeData,
    feature_id: str,
    *,
    contig_id: str | None = None,
) -> EditResult:
    """Delete the bases of a feature (and the feature itself). Overlapping annotations
    are trimmed; annotations fully inside it are removed."""
    if isinstance(genome, MultiGenomeData) or contig_id is not None:
        return _apply_on_contig(
            genome,
            contig_id,
            lambda c: knockout_feature(c, feature_id),
            feature_hint=feature_id,
        )
    ann = genome.annotation(feature_id)
    d = ann.length(len(genome))
    return _delete_span(
        genome,
        ann.start,
        d,
        "knockout_feature",
        f"{ann.role} {feature_id} [{ann.start}, {ann.end})",
        removed_ids=frozenset({feature_id}),
    )


# -- replacement -----------------------------------------------------------------


def replace_region(
    genome: GenomeData | MultiGenomeData,
    start: int,
    end: int,
    new_sequence: str,
    *,
    annotations: Iterable[GenomicAnnotation | Mapping[str, Any]] | None = None,
    operation: str = "replace_region",
    detail: str | None = None,
    removed_ids: frozenset[str] = frozenset(),
    extra_warnings: Sequence[str] = (),
    contig_id: str | None = None,
) -> EditResult:
    """Replace [start, end) with ``new_sequence`` (any length, including empty = deletion).

    Annotations strictly inside the replaced span are removed; annotations that
    overlap it partially are trimmed; an annotation that contains the whole span is
    resized. New ``annotations`` are in coordinates relative to ``new_sequence``.
    """
    if isinstance(genome, MultiGenomeData) or contig_id is not None:
        return _apply_on_contig(
            genome,
            contig_id,
            lambda c: replace_region(
                c,
                start,
                end,
                new_sequence,
                annotations=annotations,
                operation=operation,
                detail=detail,
                removed_ids=removed_ids,
                extra_warnings=extra_warnings,
            ),
        )
    a, d = _region_start_length(genome, start, end)
    new = "".join(str(new_sequence).split()).upper()
    if new:
        new = normalize_dna(new)
    if not new and d >= len(genome):
        raise ValueError("refusing to delete the whole sequence")
    n = len(genome)
    # which annotations are strictly inside / overlap: classify before deletion for warnings
    warnings: list[str] = list(extra_warnings)
    inside: set[str] = set(removed_ids)
    span_bases = {(a + i) % n for i in range(d)} if genome.circular else set(range(a, a + d))
    for ann in genome.annotations:
        if ann.id in removed_ids:
            continue
        bases = set()
        for x, y in _segments(ann.start, ann.end, n):
            bases.update(range(x, y))
        if bases <= span_bases:
            inside.add(ann.id)
            warnings.append(
                f"{ann.role} {ann.id} removed: lies inside replaced region [{start}, {end})"
            )
    if d == n:
        rot = _rotate_to_origin(genome, a, operation, "")
        kept = tuple(
            x
            for x in rot.annotations
            if x.id not in inside
            and x.id in {y.id for y in genome.annotations}
            and not x.spans_whole_circle()
        )
        # annotations other than whole-circle ones cannot survive replacing everything
        for x in rot.annotations:
            if x.id not in inside and not x.spans_whole_circle():
                warnings.append(
                    f"{x.role} {x.id} removed: lies inside replaced region [{start}, {end})"
                )
        base = replace(rot, sequence=new, annotations=(), edit_history=genome.edit_history)
        extra = _coerce_annotations(annotations, len(new), set()) if annotations else []
        final = make_genome(
            genome.name,
            new,
            circular=True,
            annotations=tuple(extra),
            description=genome.description,
            edit_history=genome.edit_history
            + (
                GenomeEdit(
                    operation, detail or f"[{start}, {end}) <- {len(new)} bp", tuple(warnings)
                ),
            ),
            kind=genome.kind,
        )
        del kept
        return EditResult(final, tuple(warnings))
    if d < n:
        tmp = _delete_span(genome, a, d, operation, detail or "", removed_ids=frozenset(inside))
        del_warnings = [w for w in tmp.warnings if "fully inside deleted region" not in w]
        base = tmp.genome
        history_before = genome.edit_history
        base = replace(base, edit_history=history_before)
    else:
        base = replace(genome, sequence="", annotations=())
        del_warnings = []
    warnings += del_warnings
    if new:
        # insertion point in the post-deletion coordinates
        if a + d > n:  # wrapped deletion: new coordinate 0 is old (a+d) % n
            p = 0
        else:
            p = a
        # remember which surviving annotations overlapped the replaced span
        overlapped = set()
        for ann in genome.annotations:
            if ann.id in inside:
                continue
            if _bases(ann.start, ann.end, n, genome.circular) & span_bases:
                overlapped.add(ann.id)
        before_ids = {x.id: x for x in base.annotations}
        ins = insert_sequence(base, new, position=p, annotations=annotations, operation=operation)
        result_genome = ins.genome
        warnings += list(ins.warnings)
        # An annotation that overlapped the replaced span and started or ended inside it
        # now borders the inserted bases; extend it over them (the replacement stands in
        # for the bases it lost).
        m = len(result_genome)
        fixed = []
        for x in result_genome.annotations:
            if x.id in overlapped:
                b = before_ids.get(x.id)
                if b is not None:
                    s2, e2 = x.start, x.end
                    if b.start == p and s2 != p:
                        s2 = p
                    end_of_insert = p + len(new)
                    b_end = (
                        b.end
                        if not (genome.circular and b.end == 0 and b.start != 0)
                        else len(base)
                    )
                    if (
                        b_end == p
                        and x.end != (end_of_insert % m if genome.circular else end_of_insert)
                        and not (b.start == b.end)
                    ):
                        e2 = end_of_insert
                        if genome.circular:
                            e2 = e2 % m
                            if e2 == 0:
                                e2 = m
                    if (s2, e2) != (x.start, x.end) and s2 != e2:
                        x = replace(x, start=s2, end=e2)
            fixed.append(x)
        result_genome = replace(result_genome, annotations=tuple(fixed))
    else:
        if annotations:
            raise ValueError("cannot place annotations: replacement sequence is empty")
        result_genome = base
    text = detail or f"[{start}, {end}) <- {len(new)} bp"
    final = replace(
        result_genome,
        edit_history=genome.edit_history + (GenomeEdit(operation, text, tuple(warnings)),),
    )
    return EditResult(final, tuple(warnings))


def replace_feature(
    genome: GenomeData | MultiGenomeData,
    feature_id: str,
    new_sequence: str,
    *,
    annotations: Iterable[GenomicAnnotation | Mapping[str, Any]] | None = None,
    role: str | None = None,
    name: str | None = None,
    keep_annotation: bool = True,
    contig_id: str | None = None,
) -> EditResult:
    """Swap a promoter, RBS, CDS, terminator, ... in place.

    ``new_sequence`` is given in the feature's own 5'->3' direction; for a reverse-strand
    feature it is reverse-complemented before being written onto the top strand.
    Extra ``annotations`` are in top-strand coordinates relative to the inserted bases.

    By default the replaced feature's own annotation is kept (same id, role, strand),
    resized to the new sequence, unless ``keep_annotation=False`` or the new sequence is
    empty. ``annotations`` (relative to the new sequence) may add parts inside it.
    """
    if isinstance(genome, MultiGenomeData) or contig_id is not None:
        return _apply_on_contig(
            genome,
            contig_id,
            lambda c: replace_feature(
                c,
                feature_id,
                new_sequence,
                annotations=annotations,
                role=role,
                name=name,
                keep_annotation=keep_annotation,
            ),
            feature_hint=feature_id,
        )
    ann = genome.annotation(feature_id)
    new = "".join(str(new_sequence).split()).upper()
    if ann.strand == -1 and new:
        new = reverse_complement(normalize_dna(new))
    anns = list(annotations or ())
    if keep_annotation and new:
        own = {
            "id": ann.id,
            "role": role or ann.role,
            "start": 0,
            "end": len(normalize_dna(new)),
            "strand": ann.strand,
            "name": ann.name if name is None else name,
            "qualifiers": ann.qualifiers,
        }
        anns = [own] + anns
    return replace_region(
        genome,
        ann.start,
        ann.end,
        new,
        annotations=anns,
        operation="replace_feature",
        detail=f"{ann.role} {feature_id} [{ann.start}, {ann.end}) <- {len(new)} bp",
        removed_ids=frozenset({feature_id}),
    )


# -- substitutions ---------------------------------------------------------------


def substitute_bases(
    genome: GenomeData | MultiGenomeData,
    position: int,
    new_bases: str,
    *,
    length: int | None = None,
    contig_id: str | None = None,
) -> EditResult:
    """Replace the bases starting at ``position`` with ``new_bases``.

    ``length`` is how many old bases are replaced (default: len(new_bases), i.e. a
    same-length substitution). A different length is an indel and shifts downstream
    coordinates.
    """
    if isinstance(genome, MultiGenomeData) or contig_id is not None:
        return _apply_on_contig(
            genome,
            contig_id,
            lambda c: substitute_bases(c, position, new_bases, length=length),
        )
    new = normalize_dna(new_bases)
    span = len(new) if length is None else int(length)
    n = len(genome)
    if not (0 <= position < n):
        raise ValueError(f"position {position} is outside [0, {n})")
    if span < 0 or position + span > n and not genome.circular:
        raise ValueError("substituted span runs past the end of a linear genome")
    if span == 0:  # pure insertion
        res = insert_sequence(genome, new, position=position, operation="substitute_bases")
        return res
    end = (position + span) % n if genome.circular else position + span
    if end == position and genome.circular and span == n:
        raise ValueError("substitution span covers the whole circular genome")
    old = _slice(genome.sequence, position, end) if span else ""
    return replace_region(
        genome,
        position,
        end,
        new,
        operation="substitute_bases",
        detail=f"{old}->{new} at {position}",
    )


def mutate_codon(
    genome: GenomeData | MultiGenomeData,
    feature_id: str,
    codon_index: int,
    new_codon: str,
    *,
    translation_table: int = 11,
    contig_id: str | None = None,
) -> EditResult:
    """Replace codon ``codon_index`` (1-based, counted along the CDS in its own direction).

    Reports a warning if the edit introduces a premature stop, removes the terminal
    stop, or (never for a 3 bp replacement) changes the reading frame.
    """
    if isinstance(genome, MultiGenomeData) or contig_id is not None:
        return _apply_on_contig(
            genome,
            contig_id,
            lambda c: mutate_codon(
                c, feature_id, codon_index, new_codon, translation_table=translation_table
            ),
            feature_hint=feature_id,
        )
    ann = genome.annotation(feature_id)
    if ann.role != "cds":
        raise ValueError(f"{feature_id} is a {ann.role}, not a CDS")
    codon = normalize_dna(new_codon)
    if not _CODON_RE.match(codon):
        raise ValueError(f"new codon must be exactly 3 A/C/G/T bases, got {new_codon!r}")
    cds = genome.feature_sequence(feature_id)
    n_codons = len(cds) // 3
    if not (1 <= codon_index <= n_codons):
        raise ValueError(f"codon {codon_index} is outside CDS {feature_id} ({n_codons} codons)")
    if ann.strand == -1:
        # codon k occupies forward coordinates ending at ... compute from the feature end
        g_end_offset = 3 * codon_index  # distance from the feature's reverse-strand 5' end
        start = _backward_position(genome, ann, g_end_offset)
    else:
        start = _forward_position(genome, ann, 3 * (codon_index - 1))
    old = cds[3 * (codon_index - 1) : 3 * codon_index]
    placed = reverse_complement(codon) if ann.strand == -1 else codon
    n = len(genome)
    end = (start + 3) % n if genome.circular else start + 3
    before = translate_cds(cds, translation_table)
    edited = replace_region(
        genome,
        start,
        end,
        placed,
        operation="mutate_codon",
        detail=f"{feature_id} codon {codon_index} {old}->{codon}",
    )
    # the delete+insert implementation reports "inside CDS" noise; keep only other warnings
    warnings = [
        w
        for w in edited.warnings
        if not w.startswith(("deletion inside", "insertion inside"))
        and not w.endswith("trimmed: overlaps deleted region")
    ]
    after = translate_cds(edited.genome.feature_sequence(feature_id), translation_table)
    warnings += _cds_change_warnings(feature_id, before, after)
    final = replace(
        edited.genome,
        edit_history=edited.genome.edit_history[:-1]
        + (replace(edited.genome.edit_history[-1], warnings=tuple(warnings)),),
    )
    return EditResult(final, tuple(warnings))


def _forward_position(genome: GenomeData, ann: GenomicAnnotation, offset: int) -> int:
    n = len(genome)
    return (ann.start + offset) % n if genome.circular else ann.start + offset


def _backward_position(genome: GenomeData, ann: GenomicAnnotation, distance_from_5p: int) -> int:
    """For a reverse-strand feature, the forward-strand start of the 3 bases ending
    ``distance_from_5p`` bases after the feature's 5' end (its high coordinate)."""
    n = len(genome)
    high = ann.end  # exclusive end on the forward strand = 5' end of reverse strand
    pos = high - distance_from_5p
    if genome.circular:
        return pos % n
    return pos


# -- inversion -------------------------------------------------------------------


def invert_region(
    genome: GenomeData | MultiGenomeData,
    start: int,
    end: int,
    *,
    contig_id: str | None = None,
) -> EditResult:
    """Reverse-complement [start, end) (start > end: across the origin of a circular genome).

    Annotations fully contained in the region flip strand and are mirrored; annotations
    that overlap it only partially are left unchanged and reported in the warnings."""
    if isinstance(genome, MultiGenomeData) or contig_id is not None:
        return _apply_on_contig(genome, contig_id, lambda c: invert_region(c, start, end))
    a, d = _region_start_length(genome, start, end)
    n = len(genome)
    circ = genome.circular
    region = _bases(start, end, n, circ)
    seq = genome.sequence
    region_seq = _slice(seq, a, (a + d) % n if circ and a + d > n else a + d)
    rc = reverse_complement(region_seq)
    if circ and a + d > n:
        b = a + d - n  # region = [a, n) + [0, b)
        new_seq = rc[n - a :] + seq[b:a] + rc[: n - a]
    else:
        new_seq = seq[:a] + rc + seq[a + d :]

    def mirror(x: int) -> int:
        """Image of boundary x under reversal of the region (forward offsets)."""
        if circ:
            return (2 * a + d - x) % n
        return 2 * a + d - x

    warnings: list[str] = []
    new_anns: list[GenomicAnnotation] = []
    for ann in genome.annotations:
        bases = _bases(ann.start, ann.end, n, circ)
        if bases <= region:
            L = ann.length(n)
            s2 = mirror(ann.end) % n if circ else mirror(ann.end)
            if s2 == n and not circ:
                s2 = n  # cannot happen for a contained non-empty annotation
            e2 = s2 + L
            if circ:
                e2 %= n
                if e2 == 0:
                    e2 = n
            elif e2 > n:
                raise AssertionError("inverted annotation out of range")
            new_anns.append(replace(ann, start=s2, end=e2, strand=-ann.strand if ann.strand else 0))
        elif bases & region:
            warnings.append(
                f"{ann.role} {ann.id} partially overlaps inverted region [{start}, {end}); "
                "annotation left unchanged (its coordinates no longer describe it)"
            )
            new_anns.append(ann)
        else:
            new_anns.append(ann)
    return _record(
        genome,
        "invert_region",
        f"[{start}, {end})",
        warnings,
        sequence=new_seq,
        annotations=tuple(new_anns),
    )


# -- translation and validation ---------------------------------------------------


@dataclass(frozen=True)
class CDSTranslation:
    feature_id: str
    protein: str  # translated residues, terminal stop removed, internal stops as '*'
    coding_dna: str  # CDS bases in coding direction
    translation_table: int
    starts_with_start_codon: bool
    in_frame: bool
    has_terminal_stop: bool
    internal_stop_codons: tuple[int, ...]  # 1-based codon indices
    start_codon: str
    warnings: tuple[str, ...]

    @property
    def valid(self) -> bool:
        return (
            self.starts_with_start_codon
            and self.in_frame
            and self.has_terminal_stop
            and not self.internal_stop_codons
        )


def _codon_table(translation_table: int):
    try:
        from Bio.Data import CodonTable
    except ImportError as error:  # pragma: no cover
        raise ImportError("CDS translation needs Biopython") from error
    return CodonTable.unambiguous_dna_by_id[translation_table]


def translate_cds(coding_dna: str, translation_table: int = 11) -> str:
    """Translate complete codons; unknown/ambiguous codons become 'X'; stops are '*'."""
    table = _codon_table(translation_table)
    out = []
    for i in range(0, len(coding_dna) - 2, 3):
        codon = coding_dna[i : i + 3]
        if codon in table.stop_codons:
            out.append("*")
        else:
            out.append(table.forward_table.get(codon, "X"))
    return "".join(out)


def extract_cds_protein(
    genome: GenomeData | MultiGenomeData,
    feature_id: str,
    translation_table: int = 11,
    *,
    contig_id: str | None = None,
) -> CDSTranslation:
    """Translate a CDS and check start codon, frame, internal stops and terminal stop."""
    if isinstance(genome, MultiGenomeData):
        if contig_id is None and len(genome.contigs) > 1:
            contig_id, _ = genome.find_feature(feature_id)
        genome = genome.contig(contig_id)
    elif contig_id is not None and contig_id != genome.name:
        raise KeyError(f"no contig {contig_id!r} in single-contig genome {genome.name!r}")
    ann = genome.annotation(feature_id)
    if ann.role != "cds":
        raise ValueError(f"{feature_id} is a {ann.role}, not a CDS")
    table = _codon_table(translation_table)
    cds = genome.feature_sequence(feature_id)
    warnings: list[str] = []
    in_frame = len(cds) % 3 == 0
    if not in_frame:
        warnings.append(f"CDS {feature_id} length {len(cds)} is not a multiple of 3 (frameshift)")
    aa = translate_cds(cds, translation_table)
    n_codons = len(aa)
    has_terminal = n_codons > 0 and aa.endswith("*") and in_frame
    body = aa[:-1] if has_terminal else aa
    internal = tuple(i + 1 for i, r in enumerate(body) if r == "*")
    if internal:
        warnings.append(f"CDS {feature_id} has internal stop codon(s) at codon(s) {list(internal)}")
    if not has_terminal:
        warnings.append(f"CDS {feature_id} has no terminal stop codon")
    start_codon = cds[:3]
    starts = start_codon in table.start_codons
    if not starts:
        warnings.append(f"CDS {feature_id} starts with {start_codon}, not a start codon")
    if "X" in body:
        warnings.append(f"CDS {feature_id} contains codons with ambiguous bases (translated as X)")
    return CDSTranslation(
        feature_id=feature_id,
        protein=body,
        coding_dna=cds,
        translation_table=translation_table,
        starts_with_start_codon=starts,
        in_frame=in_frame,
        has_terminal_stop=has_terminal,
        internal_stop_codons=internal,
        start_codon=start_codon,
        warnings=tuple(warnings),
    )


def _cds_change_warnings(feature_id: str, before: str, after: str) -> list[str]:
    out: list[str] = []
    b_body = before[:-1] if before.endswith("*") else before
    a_body = after[:-1] if after.endswith("*") else after
    new_internal = [i + 1 for i, r in enumerate(a_body) if r == "*"]
    old_internal = {i + 1 for i, r in enumerate(b_body) if r == "*"}
    added = [i for i in new_internal if i not in old_internal]
    if added:
        out.append(f"CDS {feature_id}: edit introduces premature stop codon(s) at codon(s) {added}")
    if before.endswith("*") and not after.endswith("*"):
        out.append(f"CDS {feature_id}: edit removes the terminal stop codon")
    if len(before) != len(after):
        out.append(f"CDS {feature_id}: coding length changed")
    return out


# -- edit replay (plain dicts, used by DAG nodes) ----------------------------------

_EDIT_KEYS = {
    "insert": {"sequence", "position", "feature", "where", "annotations", "contig_id"},
    "insert_cassette": {
        "sequence",
        "position",
        "feature",
        "where",
        "annotations",
        "prefix",
        "contig_id",
    },
    "delete_region": {"start", "end", "contig_id"},
    "knockout_feature": {"feature", "contig_id"},
    "replace_region": {"start", "end", "sequence", "annotations", "contig_id"},
    "replace_feature": {
        "feature",
        "sequence",
        "annotations",
        "role",
        "name",
        "keep_annotation",
        "contig_id",
    },
    "substitute_bases": {"position", "sequence", "length", "contig_id"},
    "mutate_codon": {"feature", "codon", "sequence", "translation_table", "contig_id"},
    "invert_region": {"start", "end", "contig_id"},
    "add_contig": {"name", "sequence", "circular", "kind", "description", "annotations", "contig"},
    "remove_contig": {"contig_id"},
    "rename_contig": {"contig_id", "new_name"},
}


def apply_edit(genome: GenomeData | MultiGenomeData, edit: Mapping[str, Any]) -> EditResult:
    """Apply one edit given as a dict, e.g. {"op": "knockout_feature", "feature": "gfp"}."""
    spec = dict(edit)
    op = spec.pop("op", None)
    if op not in _EDIT_KEYS:
        raise ValueError(f"unknown edit op {op!r}; known: {sorted(_EDIT_KEYS)}")
    unknown = set(spec) - _EDIT_KEYS[op]
    if unknown:
        raise ValueError(f"edit {op}: unknown keys {sorted(unknown)}")
    cid = spec.get("contig_id")
    if op == "add_contig":
        if "contig" in spec:
            c = spec["contig"]
            contig = GenomeData.from_params(c) if isinstance(c, Mapping) else c
        else:
            anns = [
                make_annotation(
                    a.get("id") or a.get("name") or a["role"],
                    a["role"],
                    a["start"],
                    a["end"],
                    a.get("strand", 1),
                    a.get("name", ""),
                    a.get("qualifiers", ()),
                )
                if isinstance(a, Mapping)
                else a
                for a in spec.get("annotations", ())
            ]
            contig = make_genome(
                spec["name"],
                spec["sequence"],
                circular=bool(spec.get("circular", False)),
                annotations=anns,
                description=spec.get("description", ""),
                kind=spec.get("kind", "contig"),
            )
        return add_contig(genome, contig)
    if op == "remove_contig":
        return remove_contig(as_multi_genome(genome), spec["contig_id"])
    if op == "rename_contig":
        return rename_contig(as_multi_genome(genome), spec["contig_id"], spec["new_name"])
    if op in ("insert", "insert_cassette"):
        fn = insert_sequence if op == "insert" else insert_cassette
        return fn(
            genome,
            spec["sequence"],
            position=spec.get("position"),
            feature=spec.get("feature"),
            where=spec.get("where", "before"),
            annotations=spec.get("annotations"),
            contig_id=cid,
            **({"prefix": spec.get("prefix", "")} if op == "insert_cassette" else {}),
        )
    if op == "delete_region":
        return delete_region(genome, spec["start"], spec["end"], contig_id=cid)
    if op == "knockout_feature":
        return knockout_feature(genome, spec["feature"], contig_id=cid)
    if op == "replace_region":
        return replace_region(
            genome,
            spec["start"],
            spec["end"],
            spec["sequence"],
            annotations=spec.get("annotations"),
            contig_id=cid,
        )
    if op == "replace_feature":
        return replace_feature(
            genome,
            spec["feature"],
            spec["sequence"],
            annotations=spec.get("annotations"),
            role=spec.get("role"),
            name=spec.get("name"),
            keep_annotation=spec.get("keep_annotation", True),
            contig_id=cid,
        )
    if op == "substitute_bases":
        return substitute_bases(
            genome,
            spec["position"],
            spec["sequence"],
            length=spec.get("length"),
            contig_id=cid,
        )
    if op == "mutate_codon":
        return mutate_codon(
            genome,
            spec["feature"],
            spec["codon"],
            spec["sequence"],
            translation_table=spec.get("translation_table", 11),
            contig_id=cid,
        )
    return invert_region(genome, spec["start"], spec["end"], contig_id=cid)


def apply_edits(
    genome: GenomeData | MultiGenomeData, edits: Iterable[Mapping[str, Any]]
) -> EditResult:
    warnings: list[str] = []
    for edit in edits:
        result = apply_edit(genome, edit)
        genome = result.genome
        warnings += list(result.warnings)
    return EditResult(genome, tuple(warnings))


def _canonical_edit(edit: Mapping[str, Any]) -> dict[str, Any]:
    spec = dict(edit)
    if "annotations" in spec and spec["annotations"] is not None:
        spec["annotations"] = [
            a if isinstance(a, Mapping) else _annotation_dict(a) for a in spec["annotations"]
        ]
    if isinstance(spec.get("sequence"), GenomeData):
        spec["sequence"] = spec["sequence"].to_params()
    if isinstance(spec.get("contig"), GenomeData):
        spec["contig"] = spec["contig"].to_params()
    return spec


def _annotation_dict(a: GenomicAnnotation) -> dict[str, Any]:
    return {
        "id": a.id,
        "role": a.role,
        "start": a.start,
        "end": a.end,
        "strand": a.strand,
        "name": a.name,
        "qualifiers": [[k, list(v)] for k, v in a.qualifiers],
    }


# -- DAG nodes -------------------------------------------------------------------


def _compute_genome(params: dict[str, Any], upstream: list[Result]) -> Result:
    raw = params["genome"]
    if "contigs" in raw:
        mg = MultiGenomeData.from_params(raw)
        return Result(
            value=mg,
            uncertainty=0.0,
            fidelity="exact",
            meta={
                "length": len(mg),
                "n_contigs": len(mg.contigs),
                "n_annotations": sum(len(c.annotations) for c in mg.contigs),
            },
        )
    genome = GenomeData.from_params(raw)
    return Result(
        value=genome,
        uncertainty=0.0,
        fidelity="exact",
        meta={
            "length": len(genome),
            "circular": genome.circular,
            "n_annotations": len(genome.annotations),
        },
    )


def genome_feature(name: str, genome: GenomeData | MultiGenomeData) -> Feature:
    """A node holding a single- or multi-contig genome (validated now, not at evaluation)."""
    checked = (
        MultiGenomeData.from_params(genome.to_params())
        if isinstance(genome, MultiGenomeData)
        else GenomeData.from_params(genome.to_params())
    )
    return Feature(name, "genome", _compute_genome, params={"genome": checked.to_params()})


def _compute_edited(params: dict[str, Any], upstream: list[Result]) -> Result:
    parent = upstream[0].value
    if not isinstance(parent, (GenomeData, MultiGenomeData)):
        raise TypeError("edited genome input must be a genome node")
    edits = []
    for spec in params["edits"]:
        spec = dict(spec)
        if "annotations" in spec and spec["annotations"] is not None:
            spec["annotations"] = [
                make_annotation(
                    a.get("id") or a.get("name") or a["role"],
                    a["role"],
                    a["start"],
                    a["end"],
                    a.get("strand", 1),
                    a.get("name", ""),
                    a.get("qualifiers", []),
                )
                if isinstance(a, Mapping)
                else a
                for a in spec["annotations"]
            ]
        if isinstance(spec.get("sequence"), Mapping):
            spec["sequence"] = GenomeData.from_params(spec["sequence"])
        edits.append(spec)
    result = apply_edits(parent, edits)
    return Result(
        value=result.genome,
        uncertainty=0.0,
        fidelity="exact",
        meta={
            "edits": [dict(e) for e in params["edits"]],
            "warnings": list(result.warnings),
            "length": len(result.genome),
        },
    )


def edited_genome_feature(
    name: str, parent: Feature, edits: Sequence[Mapping[str, Any]]
) -> Feature:
    """A node applying genome edits (plain dicts, see :func:`apply_edit`) to a parent genome."""
    if not edits:
        raise ValueError("at least one edit is required")
    specs = [_canonical_edit(e) for e in edits]
    for spec in specs:
        if spec.get("op") not in _EDIT_KEYS:
            raise ValueError(f"unknown edit op {spec.get('op')!r}")
    return Feature(name, "edited_genome", _compute_edited, params={"edits": specs}, inputs=[parent])


def _compute_cds(params: dict[str, Any], upstream: list[Result]) -> Result:
    genome = upstream[0].value
    if not isinstance(genome, (GenomeData, MultiGenomeData)):
        raise TypeError("CDS input must be a genome node")
    cid = params.get("contig_id")
    tr = extract_cds_protein(
        genome, params["feature_id"], params["translation_table"], contig_id=cid
    )
    protein = tr.protein  # internal stops stay as "*"
    if not protein:
        raise ValueError(f"CDS {params['feature_id']} translates to an empty protein")
    prefix = f"{genome.name}:{cid}" if cid else genome.name
    data = SequenceData(id=f"{prefix}:{params['feature_id']}", molecule="protein", sequence=protein)
    return Result(
        value=data,
        uncertainty=0.0,
        fidelity="exact",
        meta={
            "cds": params["feature_id"],
            "contig_id": cid,
            "translation_table": params["translation_table"],
            "valid": tr.valid,
            "warnings": list(tr.warnings),
            "internal_stop_codons": list(tr.internal_stop_codons),
        },
    )


def cds_to_sequence_feature(
    genome_feat: Feature,
    feature_id: str,
    *,
    contig_id: str | None = None,
    translation_table: int = 11,
    node_name: str | None = None,
) -> Feature:
    """Protein sequence node translated from a CDS on an upstream genome node.

    Internal stop codons stay in the sequence as '*', so downstream checks see them.
    """
    params: dict[str, Any] = {
        "feature_id": feature_id,
        "translation_table": int(translation_table),
    }
    if contig_id is not None:
        params["contig_id"] = contig_id
    return Feature(
        node_name or f"cds_{feature_id}",
        "cds_translation",
        _compute_cds,
        params=params,
        inputs=[genome_feat],
    )

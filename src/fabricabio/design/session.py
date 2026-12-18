"""DesignSession: a design document, its lazy feature graph, edit history and runs.

* Edits (apply / undo / redo / load) only replace the document and rebuild the
  graph's Feature objects. Building a Feature computes nothing: no backend is
  called, so editing is instant and side-effect free.
* status() reports every node as one of
      computed      result held in this session for the node's current key
      cached        a result for the current key is in the disk cache
      stale         was computed before, but an edit changed the node's key
      not_computed  never computed with any key
      error         the last execute() failed at this node
      blocked       an upstream node failed
* run_adaptive(...) is the controller-driven alternative to execute(): it computes
  the cheap tiers (structure, GNM) for the wild type and every variant, then spends
  MD only where the fidelity policy says RUN_MD, keeps surrogate predictions where it
  accepts them, flags what it calls unreliable, and returns a counts-only report
  (fabricabio.fidelity.adaptive). A variant's ddG is only computed when MD exists for
  it and for the wild type.
* execute(targets) evaluates the requested nodes (default: all) and only the
  ancestors they actually need: a node whose result is already in memory or on
  disk is reused and its inputs are not touched.
"""

from __future__ import annotations

import threading
import time
import traceback
from dataclasses import dataclass, field, replace
from typing import Any

from ..engine import DiskCache, Feature, Result
from ..engine.control import RunCancelled, RunControl, current_control, use_control
from ..features.genome import (
    GenomeData,
    MultiGenomeData,
    add_contig,
    as_multi_genome,
    extract_cds_protein,
    genome_feature,
    make_genome,
    make_multi_genome,
    remove_contig,
    rename_contig,
)
from ..features.genome import apply_edit as apply_genome_edit_op
from ..features.md import md_feature
from ..features.mutant_structure import mutant_structure_feature
from ..features.sequence import mutation_feature, sequence_feature
from ..features.stability import stability_feature
from ..features.structure import structure_feature
from .document import (
    SCALE_LEVELS,
    DesignDocument,
    DesignError,
    MDSpec,
    ScaleLevelSpec,
    StabilitySpec,
    StructureSpec,
    Target,
    Variant,
)
from .registry import BackendRegistry

HISTORY_LIMIT = 200


@dataclass
class NodeInfo:
    """One node of the design graph, as shown in the feature tree."""

    name: str  # unique path, e.g. "gb1/structure" or "T25A/stability"
    kind: str  # sequence, mutation, structure, mutant_structure, md, stability
    label: str
    group: str  # target name or variant name
    inputs: list[str]
    feature: Feature | None  # None: a scale level with no model yet (never computes)
    variant: str | None = None


class _SessionCache:
    """In-memory layer over an optional DiskCache; records hits and stores."""

    def __init__(self, memory: dict[str, Result], disk: DiskCache | None) -> None:
        self.memory, self.disk = memory, disk
        self.hits: set[str] = set()
        self.stored: set[str] = set()

    def get(self, key: str) -> Result | None:
        result = self.memory.get(key)
        if result is None and self.disk is not None:
            result = self.disk.get(key)
            if result is not None:
                self.memory[key] = result
        if result is not None:
            self.hits.add(key)
        return result

    def put(self, key: str, result: Result) -> None:
        self.memory[key] = result
        self.stored.add(key)
        if self.disk is not None:
            self.disk.put(key, result)


@dataclass
class RunState:
    running: bool = False
    started: float | None = None
    finished: float | None = None
    targets: list[str] = field(default_factory=list)
    current: str | None = None
    computed: list[str] = field(default_factory=list)
    reused: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    skipped: dict[str, str] = field(default_factory=dict)  # requested but not modeled
    cancelled: bool = False
    log: list[str] = field(default_factory=list)
    mode: str = "run"  # "run" (execute) or "adaptive" (run_adaptive)
    adaptive: dict[str, Any] | None = None  # the adaptive report, once the run finished

    def to_dict(self) -> dict[str, Any]:
        return {
            "running": self.running,
            "started": self.started,
            "finished": self.finished,
            "targets": self.targets,
            "current": self.current,
            "computed": self.computed,
            "reused": self.reused,
            "failed": self.failed,
            "skipped": self.skipped,
            "cancelled": self.cancelled,
            "mode": self.mode,
            "adaptive": self.adaptive,
            "log": self.log[-80:],
        }


def build_graph(doc: DesignDocument, registry: BackendRegistry) -> dict[str, NodeInfo]:
    """Feature objects for a (validated) design. Calls no backend."""
    t = doc.target
    nodes: dict[str, NodeInfo] = {}

    def add(name, kind, label, group, feature, inputs=(), variant=None):
        nodes[name] = NodeInfo(name, kind, label, group, list(inputs), feature, variant)
        return feature

    seq = add(
        f"{t.name}/sequence",
        "sequence",
        f"Sequence ({len(t.sequence)} aa)",
        t.name,
        sequence_feature(t.name, t.sequence, t.molecule),
    )
    if t.molecule != "protein":
        _add_genome_node(doc, nodes)
        _add_scale_nodes(doc, registry, nodes)
        return nodes
    structure_backend = registry.structure(doc.structure)
    fold = add(
        f"{t.name}/structure",
        "structure",
        "Structure",
        t.name,
        structure_feature(f"{t.name}/structure", seq, structure_backend),
        [f"{t.name}/sequence"],
    )
    md_backend = settings = None
    wt_md = None
    if doc.md.enabled:
        md_backend, settings = registry.md(doc.md), doc.md.settings()
        wt_md = add(
            f"{t.name}/md",
            "md",
            "Dynamics (MD)",
            t.name,
            md_feature(f"{t.name}/md", fold, md_backend, settings),
            [f"{t.name}/structure"],
        )
    builder = registry.mutant_builder(doc.structure) if doc.variants else None
    estimator = calibration = None
    if doc.stability.enabled and doc.variants:
        estimator = registry.stability(doc.stability)
        calibration = registry.calibration(doc.stability)
    for v in doc.variants:
        g = v.name
        mut = add(
            f"{g}/sequence",
            "mutation",
            " + ".join(v.mutations),
            g,
            mutation_feature(g, seq, list(v.mutations)),
            [f"{t.name}/sequence"],
            g,
        )
        mfold = add(
            f"{g}/structure",
            "mutant_structure",
            "Mutant structure",
            g,
            mutant_structure_feature(f"{g}/structure", mut, fold, builder),
            [f"{g}/sequence", f"{t.name}/structure"],
            g,
        )
        if wt_md is not None:
            mmd = add(
                f"{g}/md",
                "md",
                "Dynamics (MD)",
                g,
                md_feature(f"{g}/md", mfold, md_backend, settings),
                [f"{g}/structure"],
                g,
            )
            if estimator is not None:
                add(
                    f"{g}/stability",
                    "stability",
                    "Stability (ddG)",
                    g,
                    stability_feature(
                        f"{g}/stability", wt_md, mmd, list(v.mutations), estimator, calibration
                    ),
                    [f"{t.name}/md", f"{g}/md"],
                    g,
                )
    _add_refinement_nodes(doc, registry, nodes)
    _add_genome_node(doc, nodes)
    _add_scale_nodes(doc, registry, nodes)
    return nodes


def _add_refinement_nodes(
    doc: DesignDocument, registry: BackendRegistry, nodes: dict[str, NodeInfo]
) -> None:
    """Click-to-refine studies stored in the document (doc.refinements).

    Each is an "md_region" node under its structure's group. region_md simulates only
    the region plus a buffer shell (registry.region_md); full_md takes the region's
    RMSF from the structure's full MD node. Both depend on the structure (or its MD),
    so an edit of the sequence, variant or MD settings changes their key and they
    become stale. Building them computes nothing.
    """
    if not doc.refinements:
        return
    from ..features.md_region import region_md_feature, region_only_md_feature

    region_backend = settings = None
    for r in doc.refinements:
        structure = nodes.get(f"{r.group}/structure")
        if structure is None or structure.feature is None:
            continue
        residues = tuple(range(r.start - 1, r.end))
        label = f"Refinement res {r.start}–{r.end} " + (
            "(region MD)" if r.method == "region_md" else "(full MD)"
        )
        if r.method == "region_md":
            if region_backend is None:
                region_backend, settings = registry.region_md(doc.md), doc.md.settings()
            feature = region_only_md_feature(
                r.name, structure.feature, residues, region_backend, settings
            )
            inputs = [structure.name]
        else:
            md = nodes.get(f"{r.group}/md")
            if md is None or md.feature is None:
                continue
            feature = region_md_feature(r.name, md.feature, residues)
            inputs = [md.name]
        nodes[r.name] = NodeInfo(
            r.name, "md_region", label, r.group, inputs, feature, structure.variant
        )


SCALE_LABELS = {"cell": "Cell", "tissue": "Tissue", "organism": "Organism"}


def _add_genome_node(doc: DesignDocument, nodes: dict) -> None:
    if doc.genome is None:
        return
    n_c = len(doc.genome.contigs)
    plural = "" if n_c == 1 else "s"
    label = f"Genome ({n_c} contig{plural}, {len(doc.genome)} bp)"
    nodes["genome"] = NodeInfo(
        "genome", "genome", label, "genome", [], genome_feature("genome", doc.genome)
    )


def _add_scale_nodes(doc: DesignDocument, registry: BackendRegistry, nodes: dict) -> None:
    """Cell / tissue / organism nodes. With model "none" they hold no Feature, so
    nothing can ever be computed (or invented) for them."""
    previous = None
    for level in SCALE_LEVELS:
        spec: ScaleLevelSpec = doc.scales.level(level)
        name = f"scale/{level}"
        label = SCALE_LABELS[level] + (f": {spec.context}" if spec.context else "")
        feature, inputs = None, [] if previous is None else [previous]
        if spec.model != "none":
            feature, inputs = registry.scale_feature(level, doc, spec, nodes)
        nodes[name] = NodeInfo(name, f"scale_{level}", label, "scales", list(inputs), feature)
        previous = name


class DesignSession:
    def __init__(
        self,
        doc: DesignDocument,
        registry: BackendRegistry | None = None,
        cache: DiskCache | None = None,
    ) -> None:
        self.registry = registry or BackendRegistry()
        self.cache = cache
        self._memory: dict[str, Result] = {}  # key -> result, for this session
        self._ever: dict[str, str] = {}  # node name -> last key it was computed with
        self._errors: dict[str, tuple[str, str]] = {}  # node name -> (key, message)
        self._lock = threading.RLock()
        self._cancel = threading.Event()
        self.run = RunState()
        self.adaptive_report: Any = None  # AdaptiveReport of the last run_adaptive, if any
        self.revision = 0
        self.doc = doc.validated()
        self.nodes = build_graph(self.doc, self.registry)
        self._history: list[tuple[str, DesignDocument]] = [("Open design", self.doc)]
        self._position = 0

    # -- editing (never computes) ------------------------------------------------

    def _commit(self, label: str, doc: DesignDocument, allow_running: bool = False) -> None:
        with self._lock:
            if self.run.running and not allow_running:
                raise DesignError("a run is in progress; wait for it (or cancel) before editing")
            doc = doc.validated()
            nodes = build_graph(doc, self.registry)
            self.doc, self.nodes = doc, nodes
            self._history = self._history[: self._position + 1] + [(label, doc)]
            self._history = self._history[-HISTORY_LIMIT:]
            self._position = len(self._history) - 1
            self.revision += 1

    def _restore(self, position: int) -> None:
        with self._lock:
            if self.run.running:
                raise DesignError("a run is in progress; wait for it before undoing")
            self._position = position
            self.doc = self._history[position][1]
            self.nodes = build_graph(self.doc, self.registry)
            self.revision += 1

    def undo(self) -> bool:
        if self._position == 0:
            return False
        self._restore(self._position - 1)
        return True

    def redo(self) -> bool:
        if self._position >= len(self._history) - 1:
            return False
        self._restore(self._position + 1)
        return True

    def history(self) -> list[dict[str, Any]]:
        return [
            {
                "index": i,
                "label": label,
                "current": i == self._position,
                "undone": i > self._position,
            }
            for i, (label, _) in enumerate(self._history)
        ]

    def replace_document(self, doc: DesignDocument, label: str = "Load design") -> None:
        self._commit(label, doc)

    def apply(self, op: dict[str, Any]) -> str:
        """Apply one edit operation (the UI's command pattern). Returns its label.

        ops: set_name, set_target, add_variant, update_variant, remove_variant,
             set_structure, set_md, set_stability
        """
        kind = op.get("op")
        d = self.doc
        if kind == "set_name":
            label, doc = (
                f"Rename design to {op['name']}",
                replace(d, name=op["name"], description=op.get("description", d.description)),
            )
        elif kind == "set_target":
            target = Target(
                name=op.get("name", d.target.name),
                sequence=op.get("sequence", d.target.sequence),
                molecule=op.get("molecule", d.target.molecule),
            )
            doc = replace(d, target=target)
            if target.name != d.target.name:
                doc = replace(
                    doc,
                    refinements=tuple(
                        replace(r, group=target.name) if r.group == d.target.name else r
                        for r in d.refinements
                    ),
                )
            label = "Edit target"
        elif kind == "add_variant":
            v = Variant(op["name"], tuple(op.get("mutations", ())))
            label, doc = (
                f"Add variant {v.name} ({' + '.join(v.mutations)})",
                replace(d, variants=d.variants + (v,)),
            )
        elif kind == "update_variant":
            old = d.variant(op["name"])
            new = Variant(op.get("new_name", old.name), tuple(op.get("mutations", old.mutations)))
            variants = tuple(new if v.name == old.name else v for v in d.variants)
            if new.name != old.name:
                d = replace(
                    d,
                    refinements=tuple(
                        replace(r, group=new.name) if r.group == old.name else r
                        for r in d.refinements
                    ),
                )
            label, doc = (
                f"Edit variant {new.name} ({' + '.join(new.mutations)})",
                replace(d, variants=variants),
            )
        elif kind == "remove_variant":
            d.variant(op["name"])
            label, doc = (
                f"Remove variant {op['name']}",
                replace(
                    d,
                    variants=tuple(v for v in d.variants if v.name != op["name"]),
                    refinements=tuple(r for r in d.refinements if r.group != op["name"]),
                ),
            )
        elif kind == "add_refinement":
            from .document import RefinementSpec

            try:
                spec = RefinementSpec(
                    group=str(op.get("group") or d.target.name),
                    start=int(op["start"]),
                    end=int(op["end"]),
                    method=str(op.get("method") or "region_md"),
                )
            except (KeyError, TypeError, ValueError):
                raise DesignError("add_refinement needs whole numbers start and end") from None
            if any(r.name == spec.name for r in d.refinements):
                raise DesignError(f"refinement {spec.name} already exists")
            label = f"Refine {spec.group} residues {spec.start}–{spec.end} ({spec.method})"
            doc = replace(d, refinements=d.refinements + (spec,))
        elif kind == "remove_refinement":
            name = op["name"]
            if not any(r.name == name for r in d.refinements):
                raise DesignError(f"no refinement named {name!r}")
            label, doc = (
                f"Remove refinement {name}",
                replace(d, refinements=tuple(r for r in d.refinements if r.name != name)),
            )
        elif kind == "set_scale":
            level = op.get("level")
            fields = {k: v for k, v in op.items() if k not in ("op", "level")}
            unknown = set(fields) - set(ScaleLevelSpec.__dataclass_fields__)
            if unknown:
                raise DesignError(f"unknown scale settings: {', '.join(sorted(unknown))}")
            spec = replace(d.scales.level(level), **fields)
            changed = ", ".join(f"{k}={v!r}" for k, v in fields.items() if k != "notes")
            label = f"Set {level} scale: {changed or 'notes'}"
            doc = replace(d, scales=replace(d.scales, **{level: spec}))
        elif kind in ("set_structure", "set_md", "set_stability"):
            section = kind[4:]
            cls = {"structure": StructureSpec, "md": MDSpec, "stability": StabilitySpec}[section]
            fields = {k: v for k, v in op.items() if k != "op"}
            unknown = set(fields) - set(cls.__dataclass_fields__)
            if unknown:
                raise DesignError(f"unknown {section} settings: {', '.join(sorted(unknown))}")
            try:
                spec = replace(getattr(d, section), **fields)
            except TypeError as error:
                raise DesignError(str(error)) from None
            changed = ", ".join(f"{k}={v}" for k, v in fields.items())
            label, doc = f"Set {section}: {changed}", replace(d, **{section: spec})
        else:
            raise DesignError(f"unknown edit op {kind!r}")
        self._commit(label, doc)
        return label

    def add_refinement(
        self, group: str | None, start: int, end: int, method: str = "region_md"
    ) -> tuple[str, bool]:
        """Register a click-to-refine study (an undoable edit). Computes nothing.

        Allowed while a run is in progress: it only adds a node, and a running job
        works on the node set it started with. Returns (node name, newly added).
        """
        from .document import RefinementSpec

        d = self.doc
        try:
            spec = RefinementSpec(
                group=str(group or d.target.name),
                start=int(start),
                end=int(end),
                method=str(method or "region_md"),
            )
        except (TypeError, ValueError):
            raise DesignError("refinement start and end must be whole residue numbers") from None
        spec = spec.validated(d)
        if spec.method == "full_md":
            if f"{spec.group}/md" not in self.nodes:
                raise DesignError("full_md refinement needs the structure's MD node")
        if any(r.name == spec.name for r in d.refinements):
            return spec.name, False
        if spec.method == "region_md":
            self.registry.region_md(d.md)  # fail early if no region backend fits the MD settings
        label = f"Refine {spec.group} residues {spec.start}–{spec.end} ({spec.method})"
        self._commit(label, replace(d, refinements=d.refinements + (spec,)), allow_running=True)
        return spec.name, True

    # -- genome editing (undoable, never computes) --------------------------------

    def set_genome(
        self,
        genome: MultiGenomeData | GenomeData | None,
        label: str = "Set genome",
    ) -> str:
        mg = None if genome is None else as_multi_genome(genome)
        self._commit(label, replace(self.doc, genome=mg))
        return label

    def add_genome_contig(
        self,
        name: str,
        sequence: str,
        *,
        circular: bool = False,
        kind: str = "chromosome",
        description: str = "",
        annotations: Any = (),
    ) -> str:
        try:
            contig = make_genome(
                name,
                sequence,
                circular=circular,
                description=description,
                annotations=annotations,
                kind=kind,
            )
            if self.doc.genome is None:
                mg = make_multi_genome(self.doc.name, (contig,))
            else:
                mg = add_contig(self.doc.genome, contig).genome
        except (ValueError, KeyError, TypeError) as error:
            raise DesignError(str(error)) from None
        label = f"Add {kind} {contig.name} ({len(contig)} bp)"
        self._commit(label, replace(self.doc, genome=mg))
        return label

    def remove_genome_contig(self, contig_id: str) -> str:
        if self.doc.genome is None:
            raise DesignError("no genome attached to this design")
        try:
            mg = remove_contig(self.doc.genome, contig_id).genome
        except (ValueError, KeyError, TypeError) as error:
            raise DesignError(str(error)) from None
        label = f"Remove contig {contig_id}"
        self._commit(label, replace(self.doc, genome=mg))
        return label

    def rename_genome_contig(self, contig_id: str, new_name: str) -> str:
        if self.doc.genome is None:
            raise DesignError("no genome attached to this design")
        try:
            mg = rename_contig(self.doc.genome, contig_id, new_name).genome
        except (ValueError, KeyError, TypeError) as error:
            raise DesignError(str(error)) from None
        label = f"Rename contig {contig_id} -> {new_name.strip()}"
        self._commit(label, replace(self.doc, genome=mg))
        return label

    def apply_genome_edit(self, edit: dict[str, Any]) -> tuple[str, tuple[str, ...]]:
        if self.doc.genome is None:
            raise DesignError("no genome attached to this design")
        try:
            res = apply_genome_edit_op(self.doc.genome, edit)
        except (ValueError, KeyError, TypeError) as error:
            raise DesignError(str(error)) from None
        last = res.genome.edit_history[-1]
        label = f"Genome {last.operation}: {last.detail}"
        self._commit(label, replace(self.doc, genome=res.genome))
        return label, res.warnings

    def sync_cds_to_target(
        self,
        feature_id: str,
        *,
        contig_id: str | None = None,
        translation_table: int = 11,
        target_name: str | None = None,
    ) -> tuple[str, tuple[str, ...]]:
        """Translate a CDS from the attached genome and set it as the design's protein target."""
        if self.doc.genome is None:
            raise DesignError("no genome attached to this design")
        try:
            tr = extract_cds_protein(
                self.doc.genome,
                feature_id,
                translation_table=int(translation_table),
                contig_id=contig_id,
            )
        except (ValueError, KeyError, TypeError) as error:
            raise DesignError(str(error)) from None
        if not tr.protein:
            raise DesignError(f"CDS {feature_id!r} translates to an empty protein")
        if "*" in tr.protein:
            raise DesignError(
                f"CDS {feature_id!r} has internal stop codon(s) at "
                + f"{list(tr.internal_stop_codons)}; fix the CDS before syncing to target"
            )
        import re as _re

        raw_name = target_name or feature_id
        clean_name = _re.sub(r"[^A-Za-z0-9_.+-]", "_", raw_name)[:64]
        if not clean_name or not clean_name[0].isalnum():
            clean_name = "cds_" + clean_name
        new_target = Target(name=clean_name, sequence=tr.protein, molecule="protein")
        # Clear variants/refinements if the sequence changed so the document stays valid.
        same_seq = tr.protein == self.doc.target.sequence and self.doc.target.molecule == "protein"
        new_doc = replace(
            self.doc,
            target=new_target,
            variants=self.doc.variants if same_seq else (),
            refinements=self.doc.refinements if same_seq else (),
        )
        where = f"{contig_id}:{feature_id}" if contig_id else feature_id
        label = f"Extract CDS {where} -> target {clean_name} ({len(tr.protein)} aa)"
        self._commit(label, new_doc)
        return label, tr.warnings

    # -- status (never computes) ---------------------------------------------------

    def node(self, name: str) -> NodeInfo:
        try:
            return self.nodes[name]
        except KeyError:
            raise DesignError(f"no node named {name!r}") from None

    def result(self, name: str, load_from_disk: bool = True) -> Result | None:
        """The node's result for its current key, if available without computing."""
        feature = self.node(name).feature
        if feature is None:
            return None
        key = feature.key()
        result = self._memory.get(key)
        if result is None and load_from_disk and self.cache is not None:
            result = self.cache.get(key)
            if result is not None:
                self._memory[key] = result
        return result

    def node_status(self, name: str) -> str:
        info = self.node(name)
        if info.feature is None:
            return "not_modeled"
        key = info.feature.key()
        if name in self._errors and self._errors[name][0] == key:
            return "blocked" if self._errors[name][1].startswith("blocked:") else "error"
        if key in self._memory:
            return "computed"
        if self.cache is not None and key in self.cache:
            return "cached"
        if name in self._ever:
            return "stale"
        return "not_computed"

    def status(self) -> list[dict[str, Any]]:
        out = []
        for name, info in self.nodes.items():
            state = self.node_status(name)
            entry: dict[str, Any] = {
                "name": name,
                "kind": info.kind,
                "label": info.label,
                "group": info.group,
                "variant": info.variant,
                "inputs": info.inputs,
                "status": state,
                "key": "" if info.feature is None else info.feature.key()[:12],
            }
            if state in ("error", "blocked"):
                entry["error"] = self._errors[name][1]
            if state in ("computed", "cached"):
                result = self.result(name)
                if result is not None:
                    from .views import summarize

                    entry.update(summarize(info.kind, result))
            out.append(entry)
        return out

    # -- execution --------------------------------------------------------------

    def fidelity_decisions(self, policy: Any = None) -> list[Any]:
        """Adaptive-fidelity controller decisions for every computed node.

        Reads results from this session's memory and the disk cache; never
        computes. Returns fabricabio.fidelity.Decision objects (placeholder policy
        unless one is given).
        """
        from ..fidelity import assess

        names = {id(i.feature): n for n, i in self.nodes.items() if i.feature is not None}
        features = [i.feature for i in self.nodes.values() if i.feature is not None]

        def lookup(feature: Feature) -> Result | None:
            name = names.get(id(feature))
            return self.result(name) if name is not None else feature.peek()

        return assess(features, policy, lookup)

    def cancel(self) -> None:
        """Request cancellation: takes effect at the next node boundary, or inside a
        running MD simulation at its next frame / equilibration slice (engine.control)."""
        self._cancel.set()
        control = getattr(self, "_control", None)
        if control is not None and self.run.running:
            control.cancel()

    def execute(self, targets: list[str] | None = None) -> RunState:
        """Compute the requested nodes (default: every node) and what they need."""
        with self._lock:
            if self.run.running:
                raise DesignError("a run is already in progress")
            names = [n for n, i in self.nodes.items() if i.feature is not None]
            skipped: dict[str, str] = {}
            if targets:
                names = []
                for n in targets:
                    if self.node(n).feature is None:
                        skipped[n] = "not modeled yet: nothing to run"
                    else:
                        names.append(n)
            nodes = dict(self.nodes)
            self.run = RunState(running=True, started=time.time(), targets=names, skipped=skipped)
            self._cancel.clear()
            outer = current_control()
            control = outer if outer is not None else RunControl(cancel_event=self._cancel)
            self._control = control
        run = self.run
        cache = _SessionCache(self._memory, self.cache)
        outcome: dict[str, bool] = {}

        def ensure(name: str) -> bool:
            if name in outcome:
                return outcome[name]
            info = nodes[name]
            key = info.feature.key()
            if cache.get(key) is not None:
                run.reused.append(name)
                self._ever[name] = key
                self._errors.pop(name, None)
                outcome[name] = True
                return True
            for upstream in info.inputs:
                if not ensure(upstream):
                    self._errors[name] = (key, f"blocked: upstream {upstream} did not compute")
                    outcome[name] = False
                    return False
            if self._cancel.is_set() or control.cancelled:
                run.cancelled = True
                outcome[name] = False
                return False
            run.current = name
            run.log.append(f"computing {name}")
            t0 = time.time()
            try:
                info.feature.evaluate(cache)
            except Exception as error:  # report per node, keep going with other branches
                message = f"{type(error).__name__}: {error}"
                self._errors[name] = (key, message)
                run.failed[name] = message
                run.log.append(f"FAILED {name}: {message}")
                run.log.append(traceback.format_exc(limit=3))
                outcome[name] = False
                return False
            finally:
                run.current = None
            self._ever[name] = key
            self._errors.pop(name, None)
            run.computed.append(name)
            run.log.append(f"computed {name} in {time.time() - t0:.1f}s")
            outcome[name] = True
            return True

        try:
            with use_control(control):
                for name in names:
                    ensure(name)
        except RunCancelled as stop:
            run.cancelled = True
            run.log.append(f"cancelled during {run.current or 'a node'}: {stop}")
        finally:
            run.current = None
            run.running = False
            run.finished = time.time()
        return run

    # -- adaptive execution ------------------------------------------------------

    def _adaptive_groups(self) -> list[str]:
        """Names of the structures an adaptive run may spend MD on: the target, then variants."""
        groups = [
            g
            for g in [self.doc.target.name, *(v.name for v in self.doc.variants)]
            if f"{g}/md" in self.nodes and self.nodes[f"{g}/md"].feature is not None
        ]
        if not groups:
            raise DesignError("an adaptive run needs a protein target with MD enabled")
        return groups

    def _lookup(self, feature: Feature) -> Result | None:
        """A result held in memory or the disk cache for the feature's current key."""
        key = feature.key()
        result = self._memory.get(key)
        if result is None and self.cache is not None:
            result = self.cache.get(key)
            if result is not None:
                self._memory[key] = result
        return result

    def _adaptive_prepare(self, options: dict[str, Any]) -> list[str]:
        for key in ("seed_count", "md_per_round", "max_rounds"):
            value = options.get(key, 1)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise DesignError(f"{key} must be a whole number of at least 1")
        budget = options.get("max_md_calls")
        if budget is not None and (
            not isinstance(budget, int) or isinstance(budget, bool) or budget < 0
        ):
            raise DesignError("max_md_calls must be a whole number >= 0, or empty for no limit")
        allocation = options.get("allocation", "structure")
        if allocation not in ("structure", "residue"):
            raise DesignError("allocation must be 'structure' or 'residue'")
        size = options.get("region_size", 8)
        if not isinstance(size, int) or isinstance(size, bool) or size < 1:
            raise DesignError("region_size must be a whole number of at least 1")
        residues = options.get("max_md_residues")
        if residues is not None and (
            not isinstance(residues, int) or isinstance(residues, bool) or residues < 0
        ):
            raise DesignError("max_md_residues must be a whole number >= 0, or empty")
        thr = options.get("residue_threshold")
        if thr is not None and (
            isinstance(thr, bool) or not isinstance(thr, (int, float)) or thr < 0
        ):
            raise DesignError("residue_threshold must be a number >= 0 (angstroms), or empty")
        executor = options.get("region_executor", "masked")
        if executor not in ("masked", "region-only"):
            raise DesignError("region_executor must be 'masked' or 'region-only'")
        if allocation == "structure" and executor != "masked":
            raise DesignError("region_executor needs allocation 'residue'")
        if allocation == "structure" and (residues is not None or thr is not None):
            raise DesignError("max_md_residues and residue_threshold need allocation 'residue'")
        return self._adaptive_groups()

    def run_adaptive(
        self,
        policy: Any = None,
        *,
        seed_count: int = 1,
        max_md_calls: int | None = None,
        md_per_round: int = 1,
        max_rounds: int = 20,
        stability: bool = True,
        surrogate_factory: Any = None,
        on_retrain: Any = None,
        ml_potential: Any = None,
        allocation: str = "structure",
        region_size: int = 8,
        max_md_residues: int | None = None,
        residue_threshold: float | None = None,
        region_executor: str = "masked",
    ) -> Any:
        """Run the design the way the fidelity controller decides, not everything at once.

        Cheap tiers first (structure, GNM) for the target and every variant; then MD
        only where the policy says RUN_MD (seed_count structures first, so a surrogate
        has data), most uncertain first, md_per_round at a time, within max_md_calls
        new MD runs; new MD retrains the surrogate. Candidates the policy accepts keep
        their surrogate prediction (no MD, so no ddG), flagged ones are recorded as
        unreliable. stability=True then computes the ddG of every variant that has MD
        for both itself and the wild type. Returns the AdaptiveReport (counts only);
        it is also kept in self.adaptive_report and self.run.adaptive.

        ml_potential: an optional MLPotentialBackend (e.g. backends.mlpotential_mace.
        MACEBackend()). Each structure then also gets an ML-potential node focused on
        its mutated sites, used as the intermediate fidelity that orders the MD queue
        (see fidelity/adaptive.py). If the backend is unavailable the run goes on
        without it and the report says why.

        policy: None = fidelity.default_policy(): calibrated thresholds from
        validation/calibrated_thresholds.json (or FABRICABIO_THRESHOLDS) where the
        calibration produced them, the placeholders otherwise.

        allocation: "structure" (default) spends MD on whole structures; "residue"
        spends it on residue regions of region_size residues, budget max_md_residues
        residues (fidelity/peresidue.py). With the only region executor that exists
        (masked full MD) the residue mode saves no compute; see validation/m2_peresidue.md
        for whether it places MD better.

        region_executor (residue mode): "masked" (default) reads a region's RMSF out of
        the structure's full MD run; "region-only" simulates only the region plus a
        buffer shell (registry.region_md: backends/md_region_openmm.py), which costs
        less than a full run but is an approximation of it (validation/m2_region_md.md).
        """
        from ..features.gnm import gnm_feature
        from ..features.ml_potential import ml_potential_feature
        from ..features.sequence import parse_mutation
        from ..fidelity import Candidate
        from ..fidelity import run_adaptive as run_adaptive_engine
        from ..fidelity.thresholds import default_policy

        options = {
            "seed_count": seed_count,
            "max_md_calls": max_md_calls,
            "md_per_round": md_per_round,
            "max_rounds": max_rounds,
            "allocation": allocation,
            "region_size": region_size,
            "max_md_residues": max_md_residues,
            "residue_threshold": residue_threshold,
            "region_executor": region_executor,
        }
        with self._lock:
            if self.run.running:
                raise DesignError("a run is already in progress")
            groups = self._adaptive_prepare(options)
            if policy is None:
                try:
                    policy = default_policy()
                except (OSError, ValueError) as error:
                    raise DesignError(f"cannot load calibrated thresholds: {error}") from None
            nodes = dict(self.nodes)
            self.run = RunState(
                running=True,
                started=time.time(),
                mode="adaptive",
                targets=[f"{g}/md" for g in groups],
            )
            self._cancel.clear()
            outer = current_control()
            control = outer if outer is not None else RunControl(cancel_event=self._cancel)
            self._control = control
        run = self.run
        cache = _SessionCache(self._memory, self.cache)
        names = {id(i.feature): n for n, i in nodes.items() if i.feature is not None}

        def evaluate(feature: Feature) -> Result:
            name = names.get(id(feature))
            key = feature.key()
            held = cache.get(key)
            if held is not None:
                if name is not None:
                    run.reused.append(name)
                    self._ever[name] = key
                    self._errors.pop(name, None)
                return held
            run.current = name or feature.name
            t0 = time.time()
            try:
                result = feature.evaluate(cache)
            except Exception as error:
                message = f"{type(error).__name__}: {error}"
                if name is not None:
                    self._errors[name] = (key, message)
                    run.failed[name] = message
                run.log.append(f"FAILED {feature.name}: {message}")
                raise
            finally:
                run.current = None
            if name is not None:
                self._ever[name] = key
                self._errors.pop(name, None)
                run.computed.append(name)
                run.log.append(f"computed {name} in {time.time() - t0:.1f}s")
            return result

        report = None
        try:
            with use_control(control):
                sites = {
                    v.name: [parse_mutation(m)[1] for m in v.mutations] for v in self.doc.variants
                }

                def ml_node(g: str) -> Any:
                    if ml_potential is None:
                        return None
                    return ml_potential_feature(
                        f"{g}/ml",
                        nodes[f"{g}/structure"].feature,
                        ml_potential,
                        focus_residues=sites.get(g, []),
                    )

                region_factory: Any = None
                if allocation == "residue" and region_executor == "region-only":
                    from ..features.md_region import region_label, region_only_md_feature

                    region_backend = self.registry.region_md(self.doc.md)
                    md_settings = self.doc.md.settings()

                    def region_factory(g: str) -> Any:
                        def make(residues: tuple[int, ...]) -> Feature:
                            return region_only_md_feature(
                                f"{g}/md[{region_label(residues)}]",
                                nodes[f"{g}/structure"].feature,
                                residues,
                                region_backend,
                                md_settings,
                            )

                        return make

                candidates = [
                    Candidate(
                        g,
                        gnm_feature(f"{g}/gnm", nodes[f"{g}/structure"].feature),
                        nodes[f"{g}/md"].feature,
                        ml_node(g),
                        region_md=None if region_factory is None else region_factory(g),
                    )
                    for g in groups
                ]
                report = run_adaptive_engine(
                    candidates,
                    policy=policy,
                    evaluate=evaluate,
                    lookup=self._lookup,
                    seed_count=seed_count,
                    max_md_calls=max_md_calls,
                    md_per_round=md_per_round,
                    max_rounds=max_rounds,
                    surrogate_factory=surrogate_factory,
                    on_retrain=on_retrain,
                    on_event=run.log.append,
                    should_cancel=self._cancel.is_set,
                    **(
                        {
                            "allocation": "residue",
                            "region_size": region_size,
                            "max_md_residues": max_md_residues,
                            "residue_threshold": residue_threshold,
                        }
                        if allocation == "residue"
                        else {}
                    ),
                )
                run.cancelled = report.cancelled
                if stability:
                    self._adaptive_stability(report, nodes, evaluate, run)
                report.node_decisions = [
                    {
                        "node": d.node,
                        "action": d.action.value,
                        "reason": d.reason,
                        "driver": None if d.driver is None else d.driver.value,
                        "score": d.score,
                    }
                    for d in self.fidelity_decisions(policy)
                ]
                run.log.append("adaptive run: " + report.summary())
                self.adaptive_report = report
                run.adaptive = report.to_dict()
        except RunCancelled as stop:
            run.cancelled = True
            run.log.append(f"adaptive run cancelled: {stop}")
        finally:
            run.running = False
            run.finished = time.time()
        return report

    def _adaptive_stability(
        self, report: Any, nodes: dict[str, NodeInfo], evaluate: Any, run: RunState
    ) -> None:
        """ddG only where both MD results exist; the reason is recorded where they do not."""
        wt = self.doc.target.name
        for v in self.doc.variants:
            name = f"{v.name}/stability"
            info = nodes.get(name)
            if info is None or info.feature is None:
                continue
            missing = [
                g
                for g in (wt, v.name)
                if f"{g}/md" not in nodes or self._lookup(nodes[f"{g}/md"].feature) is None
            ]
            if missing:
                reason = (
                    f"not computed: no MD for {', '.join(missing)} (the adaptive run kept "
                    "the surrogate, deferred or flagged it); run MD there to get a ddG"
                )
                run.skipped[name] = reason
                report.stability[name] = reason
            elif self._cancel.is_set():
                report.stability[name] = "not computed: run cancelled"
            else:
                try:
                    already = self._lookup(info.feature) is not None
                    evaluate(info.feature)
                    report.stability[name] = "reused" if already else "computed"
                except Exception as error:
                    report.stability[name] = f"failed: {type(error).__name__}: {error}"

    def run_adaptive_async(self, policy: Any = None, **options: Any) -> threading.Thread:
        with self._lock:
            if self.run.running:
                raise DesignError("a run is already in progress")
            self._adaptive_prepare(options)
        thread = threading.Thread(
            target=self.run_adaptive, args=(policy,), kwargs=options, daemon=True
        )
        thread.start()
        return thread

    def execute_async(self, targets: list[str] | None = None) -> threading.Thread:
        with self._lock:
            if self.run.running:
                raise DesignError("a run is already in progress")
            for n in targets or []:
                self.node(n)
        thread = threading.Thread(target=self.execute, args=(targets,), daemon=True)
        thread.start()
        return thread

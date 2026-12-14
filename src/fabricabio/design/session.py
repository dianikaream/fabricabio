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

    def to_dict(self) -> dict[str, Any]:
        return {
            "running": self.running, "started": self.started, "finished": self.finished,
            "targets": self.targets, "current": self.current, "computed": self.computed,
            "reused": self.reused, "failed": self.failed, "skipped": self.skipped,
            "cancelled": self.cancelled,
            "log": self.log[-50:],
        }


def build_graph(doc: DesignDocument, registry: BackendRegistry) -> dict[str, NodeInfo]:
    """Feature objects for a (validated) design. Calls no backend."""
    t = doc.target
    nodes: dict[str, NodeInfo] = {}

    def add(name, kind, label, group, feature, inputs=(), variant=None):
        nodes[name] = NodeInfo(name, kind, label, group, list(inputs), feature, variant)
        return feature

    seq = add(f"{t.name}/sequence", "sequence", f"Sequence ({len(t.sequence)} aa)", t.name,
              sequence_feature(t.name, t.sequence, t.molecule))
    if t.molecule != "protein":
        _add_scale_nodes(doc, registry, nodes)
        return nodes
    structure_backend = registry.structure(doc.structure)
    fold = add(f"{t.name}/structure", "structure", "Structure", t.name,
               structure_feature(f"{t.name}/structure", seq, structure_backend),
               [f"{t.name}/sequence"])
    md_backend = settings = None
    wt_md = None
    if doc.md.enabled:
        md_backend, settings = registry.md(doc.md), doc.md.settings()
        wt_md = add(f"{t.name}/md", "md", "Dynamics (MD)", t.name,
                    md_feature(f"{t.name}/md", fold, md_backend, settings), [f"{t.name}/structure"])
    builder = registry.mutant_builder(doc.structure) if doc.variants else None
    estimator = calibration = None
    if doc.stability.enabled and doc.variants:
        estimator = registry.stability(doc.stability)
        calibration = registry.calibration(doc.stability)
    for v in doc.variants:
        g = v.name
        mut = add(f"{g}/sequence", "mutation", " + ".join(v.mutations), g,
                  mutation_feature(g, seq, list(v.mutations)), [f"{t.name}/sequence"], g)
        mfold = add(f"{g}/structure", "mutant_structure", "Mutant structure", g,
                    mutant_structure_feature(f"{g}/structure", mut, fold, builder),
                    [f"{g}/sequence", f"{t.name}/structure"], g)
        if wt_md is not None:
            mmd = add(f"{g}/md", "md", "Dynamics (MD)", g,
                      md_feature(f"{g}/md", mfold, md_backend, settings), [f"{g}/structure"], g)
            if estimator is not None:
                add(f"{g}/stability", "stability", "Stability (ddG)", g,
                    stability_feature(f"{g}/stability", wt_md, mmd, list(v.mutations), estimator,
                                      calibration),
                    [f"{t.name}/md", f"{g}/md"], g)
    _add_scale_nodes(doc, registry, nodes)
    return nodes


SCALE_LABELS = {"cell": "Cell", "tissue": "Tissue", "organism": "Organism"}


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
        self.revision = 0
        self.doc = doc.validated()
        self.nodes = build_graph(self.doc, self.registry)
        self._history: list[tuple[str, DesignDocument]] = [("Open design", self.doc)]
        self._position = 0

    # -- editing (never computes) ------------------------------------------------

    def _commit(self, label: str, doc: DesignDocument) -> None:
        with self._lock:
            if self.run.running:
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
            {"index": i, "label": label, "current": i == self._position,
             "undone": i > self._position}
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
            label, doc = f"Rename design to {op['name']}", replace(
                d, name=op["name"], description=op.get("description", d.description))
        elif kind == "set_target":
            target = Target(
                name=op.get("name", d.target.name),
                sequence=op.get("sequence", d.target.sequence),
                molecule=op.get("molecule", d.target.molecule),
            )
            label, doc = "Edit target", replace(d, target=target)
        elif kind == "add_variant":
            v = Variant(op["name"], tuple(op.get("mutations", ())))
            label, doc = f"Add variant {v.name} ({' + '.join(v.mutations)})", replace(
                d, variants=d.variants + (v,))
        elif kind == "update_variant":
            old = d.variant(op["name"])
            new = Variant(op.get("new_name", old.name), tuple(op.get("mutations", old.mutations)))
            variants = tuple(new if v.name == old.name else v for v in d.variants)
            label, doc = f"Edit variant {new.name} ({' + '.join(new.mutations)})", replace(
                d, variants=variants)
        elif kind == "remove_variant":
            d.variant(op["name"])
            label, doc = f"Remove variant {op['name']}", replace(
                d, variants=tuple(v for v in d.variants if v.name != op["name"]))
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
                "name": name, "kind": info.kind, "label": info.label, "group": info.group,
                "variant": info.variant, "inputs": info.inputs, "status": state,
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
        """Stop after the node currently computing (a running node cannot be interrupted)."""
        self._cancel.set()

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
            if self._cancel.is_set():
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
            for name in names:
                ensure(name)
        finally:
            run.running = False
            run.finished = time.time()
        return run

    def execute_async(self, targets: list[str] | None = None) -> threading.Thread:
        with self._lock:
            if self.run.running:
                raise DesignError("a run is already in progress")
            for n in targets or []:
                self.node(n)
        thread = threading.Thread(target=self.execute, args=(targets,), daemon=True)
        thread.start()
        return thread

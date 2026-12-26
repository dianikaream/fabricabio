"""Local web server for the design workspace (standard library only).

    python -m fabricabio.gui designs/gb1_demo.json        # then open http://127.0.0.1:8765

The page is a CAD-style workspace: feature tree + history on the left, a 3D
viewport in the middle, properties on the right. Edits go to /api/edit and
never compute; only the Run buttons (/api/execute) evaluate nodes. "Run adaptive"
({"adaptive": {...}}) lets the fidelity controller decide where MD is spent.

The server binds to 127.0.0.1 by default and only reads or writes design files
inside its designs folder.
"""

from __future__ import annotations

import json
import mimetypes
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from ..design.document import DesignDocument, DesignError
from ..design.jobs import JobManager
from ..design.session import DesignSession
from ..design.views import (
    demo_multi_genome,
    genome_view,
    jsonable,
    node_view,
    preview,
    scale_overview,
)
from ..features.genome import MultiGenomeData
from ..features.genome_index import GenomeIndexManager
from ..features.genome_io import export_genome_text, import_genome_text

STATIC = Path(__file__).parent / "static"


class Workspace:
    """The server's state: one session plus where its design file lives."""

    def __init__(self, session: DesignSession, path: Path | None, designs_dir: Path) -> None:
        self.session = session
        self.path = path
        self.designs_dir = designs_dir.resolve()
        self.lifespan_dir = (self.designs_dir.parent / "lifespan_runs").resolve()
        self.genome_index_dir = (self.designs_dir.parent / "cache" / "genome_index").resolve()
        self.genome_index = GenomeIndexManager(self.genome_index_dir)
        self.saved_revision = session.revision
        self._thread: threading.Thread | None = None
        self.jobs = JobManager(session)

    def design_path(self, name: str) -> Path:
        candidate = (self.designs_dir / name).resolve()
        if candidate.suffix != ".json" or self.designs_dir not in candidate.parents:
            raise DesignError("design files must be .json files inside the designs folder")
        return candidate

    def state(self) -> dict[str, Any]:
        s = self.session
        return {
            "document": s.doc.to_dict(),
            "file": None if self.path is None else self.path.name,
            "dirty_file": s.revision != self.saved_revision,
            "revision": s.revision,
            "history": s.history(),
            "nodes": s.status(),
            "run": s.run.to_dict(),
            "jobs": self.jobs.list()[:20],
            "refine_methods": self.refine_methods(),
            "designs": sorted(p.name for p in self.designs_dir.glob("*.json")),
        }

    def busy(self) -> bool:
        return bool(self.session.run.running or (self._thread and self._thread.is_alive())
                    or self.jobs.active())

    def refine_methods(self) -> list[dict[str, Any]]:
        """Higher-fidelity choices offered by click-to-refine, labelled honestly."""
        md = self.session.doc.md
        fake = md.backend == "fake"
        region_ok = fake or (md.backend == "openmm" and md.solvent == "implicit")
        return [
            {"id": "region_md", "available": region_ok,
             "label": ("Region-only MD (FAKE demo backend, no physics)" if fake
                        else "Region-only MD (region + buffer shell)"),
             "note": ("" if region_ok else
                      "region-only MD needs the openmm backend with implicit solvent")},
            {"id": "full_md", "available": bool(md.enabled),
             "label": ("Full-structure MD, region read out (FAKE demo backend, no physics)"
                        if fake else "Full-structure MD, region read out"),
             "note": "costs a full MD run of the structure (reused if already cached)"},
        ]

    def refine(self, body: dict[str, Any]) -> dict[str, Any]:
        """Register a refinement study and submit it as a job."""
        try:
            start, end = int(body["start"]), int(body["end"])
        except (KeyError, TypeError, ValueError):
            raise DesignError("refine needs whole residue numbers start and end") from None
        if start > end:
            start, end = end, start
        method = body.get("method") or "region_md"
        group = body.get("group") or None
        node, added = self.session.add_refinement(group, start, end, method)
        job = self.jobs.submit("refine", [node], {"group": group, "start": start, "end": end,
                                                  "method": method})
        return {"ok": True, "node": node, "added": added, "job": self.jobs.snapshot(job.id),
                "state": self.state()}

    def execute(
        self, targets: list[str] | None, wait: bool, adaptive: dict[str, Any] | None = None
    ) -> None:
        """Run nodes. With adaptive (a dict of options, possibly empty) the fidelity
        controller decides where MD is spent (DesignSession.run_adaptive) instead of
        computing every requested node."""
        if self.busy():
            raise DesignError("a run is already in progress")
        if adaptive is not None:
            policy, options = adaptive_options(adaptive)
            if wait:
                self.session.run_adaptive(policy, **options)
            else:
                self._thread = self.session.run_adaptive_async(policy, **options)
        elif wait:
            self.session.execute(targets)
        else:
            self._thread = self.session.execute_async(targets)


ADAPTIVE_INT_OPTIONS = ("seed_count", "max_md_calls", "md_per_round", "max_rounds")


def adaptive_options(body: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """Validated run_adaptive keyword options (and policy) from a request's adaptive object.

    Unknown keys are rejected. accept / refine, if given, replace the thresholds of the
    default policy (both must be given together); without them the session uses
    fidelity.default_policy() (calibrated thresholds where a calibration file exists).
    allocation "residue" spends MD per residue region (region_size residues, budget
    max_md_residues, residue_threshold in angstroms); the default is "structure".
    """
    allowed = {*ADAPTIVE_INT_OPTIONS, "stability", "accept", "refine", "ml_potential",
               "allocation", "region_size", "max_md_residues", "residue_threshold",
               "region_executor"}
    unknown = set(body) - allowed
    if unknown:
        raise DesignError(f"unknown adaptive options: {', '.join(sorted(unknown))}")
    options = {k: body[k] for k in ADAPTIVE_INT_OPTIONS if body.get(k) is not None}
    if "stability" in body:
        options["stability"] = bool(body["stability"])
    allocation = body.get("allocation")
    if allocation:
        if allocation not in ("structure", "residue"):
            raise DesignError("allocation must be 'structure' or 'residue'")
        options["allocation"] = allocation
    executor = body.get("region_executor")
    if executor:
        if executor not in ("masked", "region-only"):
            raise DesignError("region_executor must be 'masked' or 'region-only'")
        options["region_executor"] = executor
    for key in ("region_size", "max_md_residues"):
        if body.get(key) is not None:
            options[key] = body[key]
    if body.get("residue_threshold") is not None:
        try:
            options["residue_threshold"] = float(body["residue_threshold"])
        except (TypeError, ValueError):
            raise DesignError("residue_threshold must be a number (angstroms)") from None
    ml = body.get("ml_potential")
    if ml:
        sizes = {f"mace-off23-{size}": size for size in ("small", "medium", "large")}
        if ml not in sizes:
            raise DesignError(f"ml_potential must be one of {', '.join(sizes)} (or empty)")
        from ..backends.mlpotential_mace import MACEBackend

        options["ml_potential"] = MACEBackend(model=sizes[ml])
    policy = None
    if ("accept" in body) != ("refine" in body):
        raise DesignError("give accept and refine together")
    if "accept" in body:
        from ..fidelity import ThresholdPolicy

        try:
            policy = ThresholdPolicy(accept=float(body["accept"]), refine=float(body["refine"]))
        except (TypeError, ValueError) as error:
            raise DesignError(f"bad thresholds: {error}") from None
    return policy, options


def make_handler(ws: Workspace) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "fabricabio-design/1"

        def log_message(self, format: str, *args: Any) -> None:  # quiet
            pass

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, payload: Any, status: int = 200) -> None:
            body = json.dumps(jsonable(payload)).encode()
            self._send(status, body, "application/json")

        def _error(self, message: str, status: int = 400) -> None:
            self._json({"error": message}, status)

        def _body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or 0)
            if not length:
                return {}
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                raise DesignError("request body must be a JSON object")
            return data

        def do_GET(self) -> None:
            url = urlparse(self.path)
            query = {k: v[0] for k, v in parse_qs(url.query).items()}
            try:
                if url.path in ("/", "/index.html"):
                    return self._static("index.html")
                if url.path.startswith("/static/"):
                    return self._static(url.path[len("/static/"):])
                if url.path == "/api/state":
                    return self._json(ws.state())
                if url.path == "/api/preview":
                    return self._json(preview(ws.session))
                if url.path == "/api/scales":
                    return self._json(scale_overview(ws.session))
                if url.path == "/api/logical/meta":
                    from .logical_api import logical_meta

                    return self._json(logical_meta(ws.session.registry.root))
                if url.path == "/api/organism/meta":
                    from .organism_api import organism_meta

                    try:
                        return self._json(organism_meta(species=query.get("species", "mouse")))
                    except ValueError as error:
                        raise DesignError(str(error)) from None
                if url.path == "/api/organism/lifespan/list":
                    from .organism_api import list_organism_lifespan_runs

                    return self._json({
                        "ok": True,
                        "save_dir": str(ws.lifespan_dir),
                        "runs": list_organism_lifespan_runs(ws.lifespan_dir),
                    })
                if url.path == "/api/organism/lifespan/load":
                    from .organism_api import load_organism_lifespan_run

                    sim_id = query.get("id", "")
                    try:
                        return self._json({"ok": True, "result": load_organism_lifespan_run(sim_id, ws.lifespan_dir)})
                    except (ValueError, FileNotFoundError) as error:
                        raise DesignError(str(error)) from None
                if url.path == "/api/organism/lifespan/anatomy":
                    from .organism_api import load_organism_lifespan_anatomy

                    sim_id = query.get("id", "")
                    frame_idx = int(query.get("frame", "0"))
                    try:
                        anat_res = load_organism_lifespan_anatomy(
                            sim_id, frame_idx, ws.lifespan_dir
                        )
                        return self._json({"ok": True, "result": anat_res})
                    except (ValueError, FileNotFoundError) as error:
                        raise DesignError(str(error)) from None
                if url.path == "/api/organism/lifespan/export_obj":
                    from .organism_api import export_organism_lifespan_obj

                    sim_id = query.get("id", "")
                    frame_idx = int(query.get("frame", "0"))
                    try:
                        fname, obj_text = export_organism_lifespan_obj(sim_id, frame_idx, ws.lifespan_dir)
                    except (ValueError, FileNotFoundError) as error:
                        raise DesignError(str(error)) from None
                    data = obj_text.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; charset=utf-8")
                    self.send_header("Content-Disposition", f'attachment; filename="{fname}"')
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                if url.path == "/api/organism/oncology/presets":
                    from ..features.organism_oncology import oncology_presets

                    try:
                        return self._json(
                            {"ok": True, "result": oncology_presets(query.get("species", "mouse"))}
                        )
                    except (ValueError, TypeError) as error:
                        raise DesignError(str(error)) from None
                if url.path == "/api/logical/apl-audit":
                    from ..features.logical import run_apl_benchmark_audit

                    try:
                        sc = int(query.get("sample_count", "1200"))
                        return self._json({"ok": True, "result": run_apl_benchmark_audit(sample_count=sc)})
                    except (ValueError, TypeError, FileNotFoundError) as error:
                        raise DesignError(str(error)) from None
                if url.path == "/api/genome/ref/status":
                    from .genome_index_api import genome_ref_status

                    try:
                        return self._json(
                            genome_ref_status(ws.genome_index, query.get("species", "mouse"))
                        )
                    except ValueError as error:
                        raise DesignError(str(error)) from None
                if url.path == "/api/genome/ref/tree":
                    from .genome_index_api import genome_ref_tree

                    try:
                        return self._json(
                            genome_ref_tree(
                                ws.genome_index,
                                query.get("species", "mouse"),
                                query.get("node_id", "root"),
                            )
                        )
                    except ValueError as error:
                        raise DesignError(str(error)) from None
                if url.path == "/api/genome/ref/search":
                    from .genome_index_api import genome_ref_search

                    try:
                        return self._json(
                            genome_ref_search(
                                ws.genome_index,
                                query.get("species", "mouse"),
                                query.get("q", ""),
                                int(query.get("limit", "50")),
                            )
                        )
                    except ValueError as error:
                        raise DesignError(str(error)) from None
                if url.path == "/api/genome/ref/organ_loci":
                    from .genome_index_api import genome_ref_organ_loci

                    try:
                        return self._json(
                            genome_ref_organ_loci(
                                ws.genome_index,
                                query.get("species", "mouse"),
                                query.get("region", ""),
                            )
                        )
                    except ValueError as error:
                        raise DesignError(str(error)) from None
                if url.path == "/api/genome/ref/slice":
                    from .genome_index_api import genome_ref_slice

                    try:
                        return self._json(
                            genome_ref_slice(
                                ws.genome_index,
                                query.get("species", "mouse"),
                                query.get("contig", ""),
                                int(query.get("start", "1")),
                                int(query.get("end", "1000")),
                                int(query.get("max_bp", "20000")),
                            )
                        )
                    except (ValueError, KeyError, FileNotFoundError) as error:
                        raise DesignError(str(error)) from None
                if url.path == "/api/genome":
                    return self._json(genome_view(ws.session))
                if url.path == "/api/genome/export":
                    mg = ws.session.doc.genome
                    if mg is None:
                        raise DesignError("no genome attached to this design")
                    fmt = query.get("format", "genbank")
                    try:
                        content, errs, warns = export_genome_text(mg, fmt)
                    except (ValueError, ImportError) as error:
                        raise DesignError(str(error)) from None
                    ext_map = {
                        "genbank": "gb", "gb": "gb", "gbk": "gb",
                        "fasta": "fasta", "fa": "fasta", "fna": "fasta",
                        "xml": "xml", "ttl": "ttl", "nt": "nt", "json-ld": "jsonld",
                    }
                    ext = ext_map.get(fmt.lower().lstrip("."), "txt")
                    safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in mg.name)
                    return self._json({
                        "format": fmt,
                        "filename": f"{safe or 'genome'}.{ext}",
                        "content": content,
                        "validation_errors": errs,
                        "validation_warnings": warns,
                    })
                if url.path == "/api/adaptive":
                    report = ws.session.adaptive_report
                    return self._json({"report": None if report is None else report.to_dict()})
                if url.path == "/api/jobs":
                    return self._json({"jobs": ws.jobs.list()})
                if url.path.startswith("/api/jobs/"):
                    return self._json({"job": ws.jobs.snapshot(url.path[len("/api/jobs/"):])})
                if url.path == "/api/node":
                    return self._json(node_view(ws.session, query.get("name", "")))
                if url.path == "/api/design":
                    return self._send(200, ws.session.doc.to_json().encode(), "application/json")
                return self._error("not found", 404)
            except DesignError as error:
                return self._error(str(error))

        def do_POST(self) -> None:
            url = urlparse(self.path)
            try:
                body = self._body()
                s = ws.session
                if url.path == "/api/edit":
                    label = s.apply(body)
                    return self._json({"ok": True, "label": label, "state": ws.state()})
                if url.path == "/api/undo":
                    return self._json({"ok": s.undo(), "state": ws.state()})
                if url.path == "/api/redo":
                    return self._json({"ok": s.redo(), "state": ws.state()})
                if url.path == "/api/jobs":
                    kind = body.get("kind") or ("adaptive" if body.get("adaptive") else "run")
                    targets = body.get("targets") or None
                    params: dict[str, Any] = {}
                    if kind == "adaptive":
                        adaptive = body.get("adaptive")
                        adaptive = {} if adaptive in (None, True) else adaptive
                        if not isinstance(adaptive, dict):
                            raise DesignError("adaptive must be true or an object of options")
                        policy, options = adaptive_options(adaptive)
                        params = dict(options)
                        if policy is not None:
                            params["_policy"] = policy
                    elif kind != "run":
                        raise DesignError("job kind must be 'run' or 'adaptive' "
                                          "(use /api/refine for refinements)")
                    job = ws.jobs.submit(kind, targets, params)
                    if body.get("wait"):
                        ws.jobs.wait(job.id)
                    return self._json({"ok": True, "job": ws.jobs.snapshot(job.id),
                                       "state": ws.state()})
                if url.path.startswith("/api/jobs/") and url.path.endswith("/cancel"):
                    job_id = url.path[len("/api/jobs/"):-len("/cancel")]
                    return self._json({"ok": True, "job": ws.jobs.cancel(job_id)})
                if url.path == "/api/refine":
                    return self._json(ws.refine(body))
                if url.path == "/api/organism/run":
                    from .organism_api import run_organism_query
                    try:
                        res = run_organism_query(dict(body), genome=s.doc.genome)
                        return self._json({"ok": True, "result": res})
                    except (ValueError, TypeError) as error:
                        raise DesignError(str(error)) from None
                if url.path == "/api/organism/oncology/simulate":
                    from ..features.organism_oncology import simulate_oncology

                    try:
                        return self._json({"ok": True, "result": simulate_oncology(dict(body))})
                    except (ValueError, TypeError, KeyError) as error:
                        raise DesignError(str(error)) from None
                if url.path == "/api/oncology/synergy":
                    from ..features.oncology_research import compute_drug_synergy_matrix

                    try:
                        return self._json({"ok": True, "result": compute_drug_synergy_matrix(dict(body))})
                    except (ValueError, TypeError, KeyError) as error:
                        raise DesignError(str(error)) from None
                if url.path == "/api/oncology/synthetic-lethality":
                    from ..features.oncology_research import run_synthetic_lethality_scan

                    try:
                        return self._json({"ok": True, "result": run_synthetic_lethality_scan(dict(body))})
                    except (ValueError, TypeError, KeyError) as error:
                        raise DesignError(str(error)) from None
                if url.path == "/api/oncology/mutation-sweep":
                    from ..features.oncology_research import run_mutation_family_sweep

                    try:
                        return self._json({"ok": True, "result": run_mutation_family_sweep(dict(body))})
                    except (ValueError, TypeError, KeyError) as error:
                        raise DesignError(str(error)) from None
                if url.path == "/api/oncology/personalize":
                    from ..features.oncology_research import run_omics_personalization

                    try:
                        return self._json({"ok": True, "result": run_omics_personalization(dict(body))})
                    except (ValueError, TypeError, KeyError) as error:
                        raise DesignError(str(error)) from None
                if url.path == "/api/oncology/plasticity":
                    from ..features.oncology_research import run_plasticity_simulation

                    try:
                        return self._json({"ok": True, "result": run_plasticity_simulation(dict(body))})
                    except (ValueError, TypeError, KeyError) as error:
                        raise DesignError(str(error)) from None
                if url.path == "/api/oncology/ddg-propagate":
                    from ..features.oncology_research import run_ddg_phenotype_propagation

                    try:
                        return self._json({"ok": True, "result": run_ddg_phenotype_propagation(dict(body))})
                    except (ValueError, TypeError, KeyError) as error:
                        raise DesignError(str(error)) from None
                if url.path == "/api/logical/apl-audit":
                    from ..features.logical import run_apl_benchmark_audit

                    try:
                        sc = int(body.get("sample_count", 1200))
                        return self._json({"ok": True, "result": run_apl_benchmark_audit(sample_count=sc)})
                    except (ValueError, TypeError, FileNotFoundError) as error:
                        raise DesignError(str(error)) from None
                if url.path == "/api/logical/interop/export":
                    from ..backends.logical_base import parse_sbml_qual
                    from ..features.logical import (
                        APL_PHENOTYPE_OUTPUTS,
                        apl_background_inputs,
                        apl_gmp_initial_state,
                    )
                    from ..features.logical_interop import export_model_bundle
                    from ..features.oncology_research import (
                        _build_pancancer_logical_model,
                        _resolve_apl_sbml,
                    )

                    try:
                        model_key = str(body.get("model") or "apl").strip().lower()
                        fmt = str(body.get("format") or "sbml").strip().lower()
                        if model_key == "pancancer":
                            m = _build_pancancer_logical_model()
                            res = export_model_bundle(m, fmt, output_nodes=("Proliferation", "Apoptosis", "Quiescence"))
                        else:
                            sbml_p = _resolve_apl_sbml()
                            m = parse_sbml_qual(sbml_p)
                            bg = str(body.get("background") or "PLZF::RARA")
                            dose = int(body.get("ra_dose", 2))
                            res = export_model_bundle(
                                m,
                                fmt,
                                inputs=apl_background_inputs(bg, dose),
                                initial_state=apl_gmp_initial_state(bg, dose),
                                output_nodes=APL_PHENOTYPE_OUTPUTS,
                            )
                        return self._json({"ok": True, "result": res})
                    except (ValueError, TypeError, KeyError, FileNotFoundError) as error:
                        raise DesignError(str(error)) from None
                if url.path == "/api/logical/interop/import":
                    from ..backends.logical_python import PythonLogicalBackend
                    from ..features.logical_interop import import_maboss_text, import_sbml_qual_text

                    try:
                        fmt = str(body.get("format") or "sbml").strip().lower()
                        model_id = str(body.get("model_id") or "imported_model")
                        if fmt in ("sbml", "sbml-qual", "xml"):
                            m = import_sbml_qual_text(str(body.get("content") or ""), model_id=model_id)
                            cfg_info: dict = {}
                        elif fmt == "maboss":
                            m, cfg_info = import_maboss_text(
                                str(body.get("bnd") or body.get("content") or ""),
                                str(body.get("cfg") or "") or None,
                                model_id=model_id,
                            )
                        else:
                            raise ValueError(f"Unsupported import format {fmt!r}; use 'sbml' or 'maboss'")
                        be = PythonLogicalBackend()
                        att = be.find_attractors(m)
                        return self._json({
                            "ok": True,
                            "result": {
                                "model_id": m.model_id,
                                "format": fmt,
                                "n_species": len(m.species),
                                "species": [s.id for s in m.species],
                                "n_rules": len(m.boolean_rules),
                                "n_fixed_points": att.n_fixed_points,
                                "fixed_points_preview": att.fixed_point_dicts()[:6],
                                "cfg": cfg_info,
                            },
                        })
                    except (ValueError, TypeError, KeyError) as error:
                        raise DesignError(str(error)) from None
                if url.path == "/api/organism/lifespan/run":
                    try:
                        params = dict(body)
                        params["_save_dir"] = str(ws.lifespan_dir)
                        job = ws.jobs.submit("lifespan", None, params)
                        if body.get("wait", True):
                            ws.jobs.wait(job.id)
                        snap = ws.jobs.snapshot(job.id)
                        if snap.get("status") == "failed":
                            raise DesignError(snap.get("error") or "lifespan simulation failed")
                        return self._json({
                            "ok": True,
                            "job": snap,
                            "result": (snap.get("result_summary") or {}).get("lifespan"),
                        })
                    except (ValueError, TypeError) as error:
                        raise DesignError(str(error)) from None
                if url.path == "/api/logical/run":
                    try:
                        job = ws.jobs.submit("logical", None, dict(body))
                        if body.get("wait", True):
                            ws.jobs.wait(job.id)
                        snap = ws.jobs.snapshot(job.id)
                        if snap.get("status") == "failed":
                            raise DesignError(snap.get("error") or "logical run failed")
                        return self._json({
                            "ok": True,
                            "job": snap,
                            "result": (snap.get("result_summary") or {}).get("logical"),
                        })
                    except ValueError as error:
                        raise DesignError(str(error)) from None
                if url.path == "/api/execute":
                    targets = body.get("targets") or None
                    adaptive = body.get("adaptive")
                    if adaptive is not None and adaptive is not False:
                        adaptive = {} if adaptive is True else adaptive
                        if not isinstance(adaptive, dict):
                            raise DesignError("adaptive must be true or an object of options")
                    else:
                        adaptive = None
                    ws.execute(targets, bool(body.get("wait", False)), adaptive)
                    return self._json({"ok": True, "state": ws.state()})
                if url.path == "/api/cancel":
                    s.cancel()
                    ws.jobs.cancel_all()
                    return self._json({"ok": True})
                if url.path == "/api/save":
                    name = body.get("file") or (ws.path.name if ws.path else None)
                    if not name:
                        raise DesignError("give a file name to save to")
                    ws.path = s.doc.save(ws.design_path(name))
                    ws.saved_revision = s.revision
                    return self._json({"ok": True, "file": ws.path.name, "state": ws.state()})
                if url.path == "/api/genome/ref/load":
                    from .genome_index_api import genome_ref_load

                    try:
                        return self._json(genome_ref_load(ws.genome_index, dict(body)))
                    except (ValueError, FileNotFoundError) as error:
                        raise DesignError(str(error)) from None
                if url.path == "/api/genome/ref/patch":
                    from .genome_index_api import genome_ref_patch

                    try:
                        return self._json(genome_ref_patch(ws.genome_index, dict(body)))
                    except (ValueError, KeyError, TypeError) as error:
                        raise DesignError(str(error)) from None
                if url.path == "/api/genome/load":
                    if body.get("demo"):
                        label = s.set_genome(
                            demo_multi_genome(), "Load demo multi-chromosome genome"
                        )
                    elif body.get("clear"):
                        label = s.set_genome(None, "Clear genome")
                    else:
                        try:
                            mg = MultiGenomeData.from_params(body)
                        except (ValueError, KeyError, TypeError) as error:
                            raise DesignError(str(error)) from None
                        label = s.set_genome(mg, f"Load genome {mg.name}")
                    return self._json({
                        "ok": True,
                        "label": label,
                        "genome": genome_view(s),
                        "state": ws.state(),
                    })
                if url.path == "/api/genome/import":
                    fmt = str(body.get("format", "genbank"))
                    content = body.get("content", "")
                    if not isinstance(content, str) or not content.strip():
                        raise DesignError("import needs non-empty file content")
                    try:
                        mg = import_genome_text(
                            content,
                            fmt,
                            name=body.get("name") or None,
                            circular=bool(body.get("circular", False)),
                            kind=str(body.get("kind", "contig")),
                        )
                    except (ValueError, ImportError, KeyError) as error:
                        raise DesignError(str(error)) from None
                    label = s.set_genome(mg, f"Import genome {mg.name} ({fmt})")
                    return self._json({
                        "ok": True,
                        "label": label,
                        "genome": genome_view(s),
                        "state": ws.state(),
                    })
                if url.path == "/api/genome/contig/add":
                    label = s.add_genome_contig(
                        str(body.get("name", "")),
                        str(body.get("sequence", "")),
                        circular=bool(body.get("circular", False)),
                        kind=str(body.get("kind", "chromosome")),
                        description=str(body.get("description", "")),
                        annotations=body.get("annotations", ()),
                    )
                    return self._json({
                        "ok": True,
                        "label": label,
                        "genome": genome_view(s),
                        "state": ws.state(),
                    })
                if url.path == "/api/genome/contig/remove":
                    label = s.remove_genome_contig(str(body["contig_id"]))
                    return self._json({
                        "ok": True,
                        "label": label,
                        "genome": genome_view(s),
                        "state": ws.state(),
                    })
                if url.path == "/api/genome/contig/rename":
                    label = s.rename_genome_contig(
                        str(body["contig_id"]), str(body["new_name"])
                    )
                    return self._json({
                        "ok": True,
                        "label": label,
                        "genome": genome_view(s),
                        "state": ws.state(),
                    })
                if url.path == "/api/genome/edit":
                    label, warns = s.apply_genome_edit(body)
                    return self._json({
                        "ok": True,
                        "label": label,
                        "warnings": list(warns),
                        "genome": genome_view(s),
                        "state": ws.state(),
                    })
                if url.path == "/api/genome/extract_cds":
                    label, warns = s.sync_cds_to_target(
                        str(body["feature_id"]),
                        contig_id=body.get("contig_id"),
                        translation_table=int(body.get("translation_table", 11)),
                        target_name=body.get("target_name") or None,
                    )
                    return self._json({
                        "ok": True,
                        "label": label,
                        "warnings": list(warns),
                        "genome": genome_view(s),
                        "state": ws.state(),
                    })
                if url.path == "/api/load":
                    path = ws.design_path(body["file"])
                    s.replace_document(DesignDocument.load(path), f"Load {path.name}")
                    ws.path, ws.saved_revision = path, s.revision
                    return self._json({"ok": True, "state": ws.state()})
                return self._error("not found", 404)
            except (DesignError, KeyError, json.JSONDecodeError, FileNotFoundError) as error:
                return self._error(str(error))

        def _static(self, rel: str) -> None:
            path = (STATIC / rel).resolve()
            if STATIC.resolve() not in path.parents or not path.is_file():
                return self._error("not found", 404)
            ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            if ctype.startswith("text/") or ctype.endswith("javascript"):
                ctype += "; charset=utf-8"
            self._send(200, path.read_bytes(), ctype)

    return Handler


def make_server(ws: Workspace, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), make_handler(ws))
    server.daemon_threads = True
    return server

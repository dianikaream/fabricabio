"""Reproducible benchmark and profiling suite (Milestone 5).

Measures real wall-clock time, per-stage breakdowns, peak memory and throughput
for every implemented Fabricabio layer on the machine it runs on:

1. DAG + disk-cache overhead on the GB1 demo design (fake physics backends).
2. Multi-chromosome genome editing + SBOL3 / GenBank round trips.
3. COBRApy FBA on e_coli_core: one solve, single-gene knockout scan, Monte Carlo.
4. Coarse-grained assembly / membrane MD (1AY7, 1AFO).
5. All-atom OpenMM MD (1PGB GB1, Amber14/GBn2) and surrogate train/predict.

Every stage runs in its own subprocess, so its peak RSS
(``resource.getrusage(RUSAGE_SELF).ru_maxrss``) belongs to that stage alone and
includes the libraries it imports. Wall times use ``time.perf_counter``.
Nothing here is estimated: every number in the reports is measured by this run.

CLI: ``python scripts/benchmark_suite.py [--quick | --full] [--output-dir validation]``
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import shutil
import subprocess
import sys
import tempfile
import time
import tracemalloc
from collections.abc import Callable
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

SCHEMA = "fabricabio.benchmarks/1"
REPO_ROOT = Path(__file__).resolve().parents[2]

STAGE_IDS = ("dag_cache", "genome_io", "metabolic", "cg_assembly", "all_atom_md")
STAGE_TITLES = {
    "dag_cache": "DAG + disk-cache overhead (GB1 demo design, fake physics backends)",
    "genome_io": "Genome editing + SBOL3 / GenBank I/O (DemoOrganism, 2 contigs)",
    "metabolic": "Metabolic FBA (COBRApy e_coli_core)",
    "cg_assembly": "Coarse-grained assembly and membrane MD (OpenMM, C-alpha)",
    "all_atom_md": "All-atom OpenMM MD (1PGB GB1, Amber14/GBn2) + surrogate",
}

# Per-mode sizes. "quick" is for tests/CI: no MD at all, tiny Monte Carlo.
MODES: dict[str, dict[str, Any]] = {
    "quick": {
        "dag_repeats": 3,
        "genome_repeats": 2,
        "mc_samples": 20,
        "run_md": False,
        "cg_equilibration_ps": 0.0,
        "cg_production_ps": 0.0,
        "md_equilibration_ps": 0.0,
        "md_production_ps": 0.0,
        "threads": 1,
    },
    "full": {
        "dag_repeats": 5,
        "genome_repeats": 3,
        "mc_samples": 200,
        "run_md": True,
        "cg_equilibration_ps": 10.0,
        "cg_production_ps": 100.0,
        "md_equilibration_ps": 0.2,
        "md_production_ps": 2.0,
        "threads": 4,
    },
}


def _peak_rss_mib() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports KiB, macOS bytes.
    return rss / (1024 * 1024) if sys.platform == "darwin" else rss / 1024


def _median(values: list[float]) -> float:
    s = sorted(values)
    n = len(s)
    if n == 0:
        return float("nan")
    mid = n // 2
    return s[mid] if n % 2 else 0.5 * (s[mid - 1] + s[mid])


def _r(x: float | None, digits: int = 4) -> float | None:
    return None if x is None else round(float(x), digits)


def _timed(store: dict[str, list[float]], name: str, fn: Callable[[], Any]) -> Any:
    t0 = time.perf_counter()
    out = fn()
    store.setdefault(name, []).append(time.perf_counter() - t0)
    return out


# -- stage 1: DAG + cache -----------------------------------------------------------------


def bench_dag_cache(cfg: dict[str, Any], root: Path) -> dict[str, Any]:
    from fabricabio.design.document import DesignDocument
    from fabricabio.design.registry import BackendRegistry
    from fabricabio.design.session import DesignSession
    from fabricabio.engine import DiskCache

    design = root / "designs" / "gb1_demo.json"
    repeats = int(cfg["dag_repeats"])
    cold: list[float] = []
    warm: list[float] = []
    memory: list[float] = []
    nodes_total = computed_cold = reused_warm = 0
    tmp = Path(tempfile.mkdtemp(prefix="fbbench-cache-"))
    try:
        for i in range(repeats):
            cache_dir = tmp / f"rep{i}"
            s1 = DesignSession(DesignDocument.load(design), BackendRegistry(root),
                               DiskCache(cache_dir))
            t0 = time.perf_counter()
            run = s1.execute()
            cold.append(time.perf_counter() - t0)
            if run.failed:
                raise RuntimeError(f"demo run failed: {run.failed}")
            computed_cold = len(run.computed)
            nodes_total = len([n for n in s1.nodes.values() if n.feature is not None])

            s2 = DesignSession(DesignDocument.load(design), BackendRegistry(root),
                               DiskCache(cache_dir))
            t0 = time.perf_counter()
            run2 = s2.execute()
            warm.append(time.perf_counter() - t0)
            reused_warm = len(run2.reused)
            if run2.computed:
                raise RuntimeError(f"warm run recomputed nodes: {run2.computed}")

            t0 = time.perf_counter()
            s2.execute()
            memory.append(time.perf_counter() - t0)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return {
        "design": "designs/gb1_demo.json",
        "note": "The demo design uses fake mutant/MD/stability backends, so this measures "
                "graph, serialization and cache overhead, not physics.",
        "repeats": repeats,
        "nodes_with_feature": nodes_total,
        "nodes_computed_cold": computed_cold,
        "nodes_reused_from_disk": reused_warm,
        "cold_seconds": {"median": _r(_median(cold), 5), "runs": [_r(x, 5) for x in cold]},
        "warm_disk_seconds": {"median": _r(_median(warm), 5), "runs": [_r(x, 5) for x in warm]},
        "memory_hit_seconds": {"median": _r(_median(memory), 5),
                               "runs": [_r(x, 5) for x in memory]},
    }


# -- stage 2: genome + I/O ----------------------------------------------------------------


def _ann_key(a: Any) -> tuple[Any, ...]:
    return (a.id, a.role, a.start, a.end, a.strand)


def _same_genome(a: Any, b: Any) -> bool:
    """Compare multi-contig genomes ignoring edit history (not restored on import)."""
    from fabricabio.features.genome import as_multi_genome

    ma, mb = as_multi_genome(a), as_multi_genome(b)
    if ma.contig_ids != mb.contig_ids:
        return False
    for cid in ma.contig_ids:
        ca, cb = ma.contig(cid), mb.contig(cid)
        if ca.sequence != cb.sequence or ca.circular != cb.circular:
            return False
        if sorted(map(_ann_key, ca.annotations)) != sorted(map(_ann_key, cb.annotations)):
            return False
    return True


def bench_genome_io(cfg: dict[str, Any], root: Path) -> dict[str, Any]:
    from fabricabio.design.views import demo_multi_genome
    from fabricabio.features import genome_io as gio
    from fabricabio.features.genome import apply_edits

    edits = [
        {"op": "replace_feature", "contig_id": "chr1", "feature": "T7_promoter",
         "sequence": "TTTACACTTTATGCTTCCGGCTCGTATAATGTGTGG", "name": "lacUV5_promoter"},
        {"op": "mutate_codon", "contig_id": "chr1", "feature": "demo_cds", "codon": 5,
         "sequence": "GCG"},
        {"op": "substitute_bases", "contig_id": "pExpression", "position": 0,
         "sequence": "GGATCC"},
        {"op": "invert_region", "contig_id": "pExpression", "start": 0, "end": 6},
    ]
    repeats = int(cfg["genome_repeats"])
    per: dict[str, list[float]] = {}
    checks: dict[str, Any] = {}
    for _ in range(repeats):
        base = demo_multi_genome()
        edited = _timed(per, "edit batch (4 edits on 2 contigs)",
                        lambda b=base: apply_edits(b, edits)).genome
        gbk = _timed(per, "GenBank export (multi-record)",
                     lambda e=edited: gio.genbank_to_string(e))
        back = _timed(per, "GenBank import (multi-record)",
                      lambda g=gbk: gio.read_genbank_text(g))
        checks["genbank_round_trip_equal"] = _same_genome(edited, back)
        checks["genbank_bytes"] = len(gbk.encode())
        if gio.sbol_available():
            for fmt in ("ttl", "xml"):
                text = _timed(per, f"SBOL3 {fmt} export",
                              lambda e=edited, f=fmt: gio.sbol_to_string(e, f))
                doc = _timed(per, f"SBOL3 {fmt} parse", lambda t=text, f=fmt: _parse_sbol(t, f))
                errs, warns = _timed(per, f"SBOL3 {fmt} doc.validate()",
                                     lambda d=doc: gio.validate_sbol(d))
                imported = _timed(per, f"SBOL3 {fmt} import", lambda d=doc: gio.read_sbol_multi(d))
                checks[f"sbol3_{fmt}_round_trip_equal"] = _same_genome(edited, imported)
                checks[f"sbol3_{fmt}_validation_errors"] = len(errs)
                checks[f"sbol3_{fmt}_validation_warnings"] = len(warns)
                checks[f"sbol3_{fmt}_bytes"] = len(text.encode())
    base = demo_multi_genome()
    stages = {k: _r(_median(v), 5) for k, v in per.items()}
    return {
        "genome": "design.views.demo_multi_genome (synthetic DemoOrganism: chr1 + pExpression)",
        "contigs": list(base.contig_ids),
        "total_bp_before_edits": len(base),
        "edits": edits,
        "repeats": repeats,
        "sbol3_available": gio.sbol_available(),
        "checks": checks,
        "stages": stages,
        "total_seconds_median_sum": _r(sum(stages.values()), 5),
    }


def _parse_sbol(text: str, fmt: str) -> Any:
    import sbol3

    from fabricabio.features.genome_io import normalize_sbol_format

    doc = sbol3.Document()
    doc.read_string(text, normalize_sbol_format(fmt))
    return doc


# -- stage 3: metabolic -------------------------------------------------------------------

SIX_ENZYMES = [
    ("gapA", "GAPD"), ("nuoA", "NADH16"), ("atpA", "ATPS4r"),
    ("pgk", "PGK"), ("gltA", "CS"), ("icd", "ICDHyr"),
]


def bench_metabolic(cfg: dict[str, Any], root: Path) -> dict[str, Any]:
    from fabricabio.backends.metabolic_cobra import CobraMetabolicBackend, cobra_available

    if not cobra_available():
        return {"skipped": "COBRApy not installed (pip install 'fabricabio[metabolic]')"}
    from fabricabio.features.metabolic import EnzymePerturbation, metabolic_feature

    backend = CobraMetabolicBackend()
    per: dict[str, list[float]] = {}
    info = _timed(per, "load model + inspect", lambda: backend.inspect_model("e_coli_core"))
    wt = _timed(per, "single FBA solve (wild type)", lambda: backend.solve("e_coli_core"))
    genes = tuple(sorted(g for g in info.gene_reaction_map if g != "s0001"))
    ko = _timed(per, f"single-gene knockout scan ({len(genes)} genes)",
                lambda: backend.single_gene_deletions("e_coli_core", gene_ids=genes))
    n = int(cfg["mc_samples"])
    perts = [
        EnzymePerturbation(name=g, gene_id=g, reactions=(r,), mode="stability_ddg",
                           mean=4.8, sigma=0.8)
        for g, r in SIX_ENZYMES
    ]
    node = metabolic_feature("bench_metabolic", "e_coli_core", backend,
                             perturbations=perts, n_samples=n, seed=0,
                             compute_sensitivity=True)
    res = _timed(per, f"Monte Carlo uncertainty + sensitivity ({n} samples, 6 enzymes)",
                 lambda: node.evaluate())
    stages = {k: _r(_median(v), 5) for k, v in per.items()}
    return {
        "model": "e_coli_core (COBRApy textbook model)",
        "n_reactions": info.n_reactions,
        "n_genes": info.n_genes,
        "wt_objective": _r(wt.objective_value, 6),
        "knockouts_scanned": len(ko),
        "knockouts_lethal": sum(1 for v in ko.values() if v < 0.01 * wt.objective_value),
        "mc_samples": n,
        "mc_objective_mean": _r(getattr(res.value, "objective_mean", None), 4),
        "mc_objective_std": _r(getattr(res.value, "objective_std", None), 4),
        "mc_node_uncertainty": _r(res.uncertainty, 4),
        "stages": stages,
        "total_seconds": _r(sum(stages.values()), 5),
    }


# -- stage 4: coarse-grained --------------------------------------------------------------


def bench_cg_assembly(cfg: dict[str, Any], root: Path) -> dict[str, Any]:
    if not cfg["run_md"]:
        return {"skipped": "MD benchmarks are skipped in --quick mode"}
    from fabricabio.backends.cg_base import CGSettings
    from fabricabio.backends.cg_openmm import OpenMMCoarseGrainedBackend
    from fabricabio.features.assembly import MembraneSpec, load_assembly

    threads = int(cfg["threads"])
    backend = OpenMMCoarseGrainedBackend(threads=threads)
    settings = CGSettings(
        equilibration_ps=float(cfg["cg_equilibration_ps"]),
        production_ps=float(cfg["cg_production_ps"]),
        report_interval_ps=5.0,
        seed=0,
    )
    mem = MembraneSpec(half_thickness_angstrom=15.0, transition_width_angstrom=2.5,
                       auto_orient=True, auto_center=True)
    systems = [
        ("1AY7", root / "data" / "structures" / "1AY7.pdb", None),
        ("1AFO", root / "data" / "structures" / "1AFO.pdb", mem),
    ]
    out: dict[str, Any] = {
        "threads": threads,
        "settings": {
            "equilibration_ps": settings.equilibration_ps,
            "production_ps": settings.production_ps,
            "timestep_fs": settings.timestep_fs,
            "seed": 0,
        },
        "systems": {},
    }
    stages: dict[str, float] = {}
    for name, path, membrane in systems:
        assembly = (load_assembly(path, name=name, membrane=membrane) if membrane
                    else load_assembly(path, name=name))
        t0 = time.perf_counter()
        run = backend.run(assembly, settings, membrane=membrane)
        wall = time.perf_counter() - t0
        prod = float(run.meta.get("production_wall_seconds", wall))
        out["systems"][name] = {
            "residues": assembly.n_residues,
            "chains": assembly.n_chains,
            "membrane": membrane is not None,
            "wall_seconds": _r(wall, 3),
            "production_wall_seconds": _r(prod, 3),
            "ns_per_day_production": _r(run.ns_per_day, 1),
            "platform": run.meta.get("platform"),
        }
        stages[f"{name} CG run (wall)"] = _r(wall, 3)
    out["stages"] = stages
    return out


# -- stage 5: all-atom MD + surrogate -----------------------------------------------------


def bench_all_atom_md(cfg: dict[str, Any], root: Path) -> dict[str, Any]:
    import numpy as np

    from fabricabio.features.surrogate import SurrogateModel

    out: dict[str, Any] = {}
    stages: dict[str, float] = {}
    if cfg["run_md"]:
        from fabricabio.backends.md_base import MDSettings
        from fabricabio.backends.md_openmm import OpenMMBackend

        pdb = root / "data" / "reference" / "gb1_crystal_1pgb.pdb"
        pdb_text = "\n".join(
            line for line in pdb.read_text(encoding="utf-8").splitlines()
            if line.startswith(("ATOM  ", "TER", "END"))
        ) + "\n"
        md = MDSettings.implicit_defaults(
            equilibration_ps=float(cfg["md_equilibration_ps"]),
            production_ps=float(cfg["md_production_ps"]),
            report_interval_ps=0.5,
            seed=0,
        )
        backend = OpenMMBackend(threads=int(cfg["threads"]))
        t0 = time.perf_counter()
        traj = backend.run(pdb_text, md)
        wall = time.perf_counter() - t0
        prod = float(traj.meta.get("production_seconds", wall))
        out["all_atom"] = {
            "pdb_id": "1PGB",
            "residues": 56,
            "force_field": "amber14/GBn2 implicit",
            "threads": int(cfg["threads"]),
            "equilibration_ps": md.equilibration_ps,
            "production_ps": md.production_ps,
            "wall_seconds": _r(wall, 3),
            "production_wall_seconds": _r(prod, 3),
            "ns_per_day_production": _r(
                (md.production_ps / 1000.0) / (max(prod, 1e-9) / 86400.0), 3),
            "platform": traj.meta.get("platform"),
        }
        stages["1PGB all-atom MD (wall)"] = _r(wall, 3)
    else:
        out["all_atom"] = {"skipped": "MD benchmarks are skipped in --quick mode"}

    # Surrogate: timing workload only. Synthetic features/targets sized like the GB1
    # calibration (11 training structures x 56 residues); no accuracy is implied.
    rng = np.random.default_rng(0)
    n_train, n_feat = 11 * 56, 6
    x = rng.normal(size=(n_train, n_feat))
    y = np.abs(x[:, 0]) + 0.1 * rng.normal(size=n_train)
    xt = rng.normal(size=(56, n_feat))
    model = SurrogateModel(seed=0)
    t0 = time.perf_counter()
    model.fit(x, y)
    fit_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(10):
        model.predict(xt)
    pred_s = (time.perf_counter() - t0) / 10
    out["surrogate"] = {
        "workload": "synthetic timing workload (616 training rows x 6 features, 56 prediction "
                    "rows), default SurrogateModel (8 boosted members); timing only, no accuracy "
                    "claim",
        "fit_seconds": _r(fit_s, 4),
        "predict_seconds_mean_of_10": _r(pred_s, 5),
    }
    stages["surrogate fit"] = _r(fit_s, 4)
    stages["surrogate predict (56 rows)"] = _r(pred_s, 5)
    out["stages"] = stages
    return out


STAGE_FUNCS: dict[str, Callable[[dict[str, Any], Path], dict[str, Any]]] = {
    "dag_cache": bench_dag_cache,
    "genome_io": bench_genome_io,
    "metabolic": bench_metabolic,
    "cg_assembly": bench_cg_assembly,
    "all_atom_md": bench_all_atom_md,
}


# -- metadata -----------------------------------------------------------------------------


def _version(dist: str) -> str | None:
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return None


def _git_sha(root: Path) -> dict[str, Any]:
    def run(*args: str) -> str | None:
        try:
            p = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True,
                               timeout=10)
            return p.stdout.strip() if p.returncode == 0 else None
        except (OSError, subprocess.SubprocessError):
            return None

    dirty = run("status", "--porcelain", "--untracked-files=no")
    return {
        "sha": run("rev-parse", "HEAD"),
        "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
        "tracked_changes_uncommitted": bool(dirty) if dirty is not None else None,
    }


def machine_metadata(root: Path = REPO_ROOT) -> dict[str, Any]:
    cpu = platform.processor()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    ram_gib = None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                ram_gib = round(int(line.split()[1]) / (1024 * 1024), 2)
    except OSError:
        pass
    gpu = False
    try:
        import openmm

        gpu = any(openmm.Platform.getPlatform(i).getName() in ("CUDA", "OpenCL", "HIP")
                  for i in range(openmm.Platform.getNumPlatforms()))
    except Exception:
        pass
    return {
        "cpu": cpu,
        "machine": platform.machine(),
        "logical_cpus": os.cpu_count(),
        "ram_gib": ram_gib,
        "gpu_platform_available": gpu,
        "os": platform.platform(),
        "python": platform.python_version(),
        "packages": {d: _version(d) for d in (
            "fabricabio", "numpy", "scipy", "openmm", "pdbfixer", "biopython", "cobra",
            "sbol3", "torch", "mace-torch")},
        "git": _git_sha(root),
        "load_average_start": [round(v, 2) for v in os.getloadavg()],
    }


# -- orchestration ------------------------------------------------------------------------


def run_stage_subprocess(stage: str, mode: str, root: Path) -> dict[str, Any]:
    env = dict(os.environ)
    src = str(root / "src")
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    cmd = [sys.executable, "-m", "fabricabio.benchmarks", "--stage", stage, "--mode", mode,
           "--root", str(root)]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True)
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        return {"status": "failed", "error": proc.stderr[-2000:],
                "subprocess_wall_seconds": _r(elapsed, 3)}
    data = json.loads(proc.stdout)
    data["subprocess_wall_seconds"] = _r(elapsed, 3)
    return data


def run_stage_inprocess(stage: str, mode: str, root: Path) -> dict[str, Any]:
    tracemalloc.start()
    t0 = time.perf_counter()
    try:
        result = STAGE_FUNCS[stage](MODES[mode], root)
        status = "skipped" if "skipped" in result else "ok"
    except Exception as error:  # report, do not hide
        import traceback

        result = {"error": f"{type(error).__name__}: {error}",
                  "traceback": traceback.format_exc(limit=5)}
        status = "failed"
    wall = time.perf_counter() - t0
    _, traced_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {
        "status": status,
        "stage_wall_seconds": _r(wall, 4),
        "peak_rss_mib": _r(_peak_rss_mib(), 1),
        "tracemalloc_peak_mib": _r(traced_peak / (1024 * 1024), 2),
        "result": result,
    }


def run_suite(mode: str = "full", root: Path = REPO_ROOT,
              stages: tuple[str, ...] = STAGE_IDS) -> dict[str, Any]:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {sorted(MODES)}, got {mode!r}")
    meta = machine_metadata(root)
    meta["timestamp_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "mode": mode,
        "mode_settings": MODES[mode],
        "machine": meta,
        "stages": {},
    }
    t0 = time.perf_counter()
    for stage in stages:
        report["stages"][stage] = run_stage_subprocess(stage, mode, root)
    report["suite_wall_seconds"] = _r(time.perf_counter() - t0, 3)
    return report


def _fmt(x: Any) -> str:
    if x is None:
        return "-"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, float):
        if x == 0:
            return "0"
        return f"{x:.3g}" if abs(x) < 0.1 else f"{x:.4f}".rstrip("0").rstrip(".")
    return str(x)


def render_markdown(report: dict[str, Any]) -> str:
    m = report["machine"]
    pk = m["packages"]
    sha = (m["git"].get("sha") or "?")[:7]
    lines = [
        "# Milestone 5: Reproducible benchmark and profiling suite",
        "",
        f"Generated by `scripts/benchmark_suite.py --{report['mode']}` "
        "(module `src/fabricabio/benchmarks.py`). Every number below was measured by this "
        "run on the machine described here; nothing is estimated or copied from other reports.",
        "",
        "## Machine",
        "",
        f"- CPU: {m['cpu']} ({m['machine']}), {m['logical_cpus']} logical CPUs; "
        f"RAM {m['ram_gib']} GiB; GPU OpenMM platform available: "
        f"{'yes' if m['gpu_platform_available'] else 'no'}",
        f"- OS: {m['os']}; Python {m['python']}",
        "- Packages: " + ", ".join(f"{k} {v}" for k, v in pk.items() if v),
        f"- Git: {m['git'].get('branch')} @ {sha}"
        + (" (uncommitted tracked changes present)"
           if m["git"].get("tracked_changes_uncommitted") else ""),
        f"- Mode: `{report['mode']}`; suite wall time {report['suite_wall_seconds']} s; "
        f"load average at start {m['load_average_start']}",
        "",
        "Each stage runs in its own subprocess. Peak RSS is that process's high-water mark "
        "(`ru_maxrss`), including imported libraries; the tracemalloc peak counts Python "
        "allocations only.",
        "",
        "## Stage summary",
        "",
        "| Stage | Status | Stage wall (s) | Peak RSS (MiB) | tracemalloc peak (MiB) |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for sid in STAGE_IDS:
        s = report["stages"].get(sid)
        if s is None:
            continue
        lines.append(f"| {STAGE_TITLES[sid]} | {s['status']} | {_fmt(s.get('stage_wall_seconds'))} "
                     f"| {_fmt(s.get('peak_rss_mib'))} | {_fmt(s.get('tracemalloc_peak_mib'))} |")
    for sid in STAGE_IDS:
        s = report["stages"].get(sid)
        if s is None:
            continue
        lines += ["", f"## {STAGE_TITLES[sid]}", ""]
        res = s.get("result", {})
        if s["status"] == "failed":
            lines.append(f"*failed: {res.get('error') or s.get('error')}*")
            continue
        if "skipped" in res:
            lines.append(f"*skipped: {res['skipped']}*")
            continue
        for key in ("note", "genome", "model"):
            if key in res:
                lines += [f"- {res[key]}"]
        if sid == "dag_cache":
            lines += [
                f"- Design `{res['design']}`, {res['nodes_with_feature']} runnable nodes, "
                f"{res['repeats']} repeats (medians shown).",
                "",
                "| Case | Median (s) | Runs (s) |",
                "| --- | ---: | --- |",
            ]
            for label, key in (("Cold (empty disk cache)", "cold_seconds"),
                               ("Warm (new session, disk-cache hits)", "warm_disk_seconds"),
                               ("Memory hit (same session rerun)", "memory_hit_seconds")):
                runs = ", ".join(_fmt(v) for v in res[key]["runs"])
                lines.append(f"| {label} | {_fmt(res[key]['median'])} | {runs} |")
            lines += ["", f"Cold run computed {res['nodes_computed_cold']} nodes; warm run "
                      f"reused {res['nodes_reused_from_disk']} nodes from disk."]
            continue
        if sid == "genome_io":
            lines.append(f"- Contigs {', '.join(res['contigs'])}, "
                         f"{res['total_bp_before_edits']} bp before edits; "
                         f"{len(res['edits'])} edits; {res['repeats']} repeats.")
            lines.append("- Checks: " + ", ".join(
                f"`{k}` = {_fmt(v)}" for k, v in res["checks"].items()))
        if sid == "metabolic":
            lines.append(
                f"- {res['n_reactions']} reactions, {res['n_genes']} genes; wild-type objective "
                f"{res['wt_objective']} 1/h; {res['knockouts_scanned']} single-gene knockouts "
                f"({res['knockouts_lethal']} with <1% of WT growth); Monte Carlo samples "
                f"{res['mc_samples']} (objective mean {_fmt(res['mc_objective_mean'])}, std "
                f"{_fmt(res['mc_objective_std'])}).")
        if sid == "cg_assembly":
            st = res["settings"]
            lines += [
                f"- {res['threads']} CPU threads, {st['equilibration_ps']} ps equilibration + "
                f"{st['production_ps']} ps production, {st['timestep_fs']} fs step, seed 0.",
                "",
                "| System | Residues | Membrane | Wall (s) | Production wall (s) | "
                "ns/day (production) |",
                "| --- | ---: | --- | ---: | ---: | ---: |",
            ]
            for name, d in res["systems"].items():
                lines.append(
                    f"| {name} | {d['residues']} | {'yes' if d['membrane'] else 'no'} | "
                    f"{d['wall_seconds']} | {d['production_wall_seconds']} | "
                    f"{d['ns_per_day_production']} |")
            continue
        if sid == "all_atom_md":
            aa = res.get("all_atom", {})
            if "skipped" in aa:
                lines.append(f"- All-atom MD: *{aa['skipped']}*")
            elif aa:
                lines.append(
                    f"- {aa['pdb_id']} ({aa['residues']} residues, {aa['force_field']}), "
                    f"{aa['threads']} threads, {aa['equilibration_ps']} ps equilibration + "
                    f"{aa['production_ps']} ps production: wall {aa['wall_seconds']} s, "
                    f"production {aa['production_wall_seconds']} s, "
                    f"**{aa['ns_per_day_production']} ns/day** (production only).")
            su = res.get("surrogate")
            if su:
                lines.append(
                    f"- Surrogate: fit {su['fit_seconds']} s, predict "
                    f"{su['predict_seconds_mean_of_10']} s per call. Workload: {su['workload']}.")
        if res.get("stages"):
            lines += ["", "| Sub-stage | Time (s) |", "| --- | ---: |"]
            for k, v in res["stages"].items():
                lines.append(f"| {k} | {_fmt(v)} |")
    lines += [
        "",
        "## Caveats",
        "",
        "- Timings are single-machine wall-clock measurements on a shared virtual CPU; "
        "repeats are reported where cheap so run-to-run spread is visible.",
        "- ns/day figures use production time only (setup, minimization and equilibration "
        "excluded), matching `validation/m5_assemblies.md`. Short runs make ns/day noisy.",
        "- The DAG benchmark uses the demo design with fake physics backends, so it "
        "measures overhead only.",
        "- `--quick` skips all MD and uses a small Monte Carlo sample; it exists so tests "
        "can exercise the runner quickly.",
        "",
    ]
    return "\n".join(lines)


def write_reports(report: dict[str, Any], output_dir: Path, stem: str = "m5_benchmarks"
                  ) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    jp = output_dir / f"{stem}.json"
    mp = output_dir / f"{stem}.md"
    jp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    mp.write_text(render_markdown(report), encoding="utf-8")
    return jp, mp


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Fabricabio reproducible benchmark suite")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--quick", action="store_true", help="fast smoke run without MD")
    g.add_argument("--full", action="store_true", help="full suite including short MD (default)")
    p.add_argument("--output-dir", default="validation")
    p.add_argument("--stem", default=None,
                   help="report file stem (default m5_benchmarks; m5_benchmarks_quick for "
                        "--quick, so a quick run never overwrites the full report)")
    p.add_argument("--stage", choices=STAGE_IDS, help=argparse.SUPPRESS)
    p.add_argument("--mode", choices=sorted(MODES), help=argparse.SUPPRESS)
    p.add_argument("--root", default=str(REPO_ROOT), help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.stage:
        print(json.dumps(run_stage_inprocess(args.stage, args.mode or "quick", Path(args.root))))
        return 0
    mode = "quick" if args.quick else "full"
    report = run_suite(mode, Path(args.root))
    stem = args.stem or ("m5_benchmarks_quick" if mode == "quick" else "m5_benchmarks")
    jp, mp = write_reports(report, Path(args.output_dir), stem)
    print(f"wrote {jp} and {mp}")
    failed = [s for s, d in report["stages"].items() if d["status"] == "failed"]
    if failed:
        print(f"failed stages: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

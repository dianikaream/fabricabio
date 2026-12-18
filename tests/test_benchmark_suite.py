"""Milestone 5 benchmark suite: quick mode, reports, schema and documentation links."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from fabricabio import benchmarks as bm

ROOT = Path(__file__).resolve().parents[1]
DOCS = ["docs/README.md", "docs/user-guide.md", "docs/architecture.md",
        "docs/performance-and-scaling.md", "docs/biosecurity-review.md"]


@pytest.fixture(scope="module")
def quick_report() -> dict:
    return bm.run_suite("quick", ROOT)


def test_quick_suite_runs_every_stage(quick_report: dict) -> None:
    assert quick_report["schema"] == bm.SCHEMA
    assert quick_report["mode"] == "quick"
    assert set(quick_report["stages"]) == set(bm.STAGE_IDS)
    for sid, stage in quick_report["stages"].items():
        assert stage["status"] in ("ok", "skipped"), (sid, stage)
        assert stage["stage_wall_seconds"] >= 0
        assert stage["peak_rss_mib"] > 0
        assert stage["tracemalloc_peak_mib"] >= 0
    assert quick_report["stages"]["cg_assembly"]["status"] == "skipped"
    aa = quick_report["stages"]["all_atom_md"]["result"]
    assert "skipped" in aa["all_atom"]
    assert aa["surrogate"]["fit_seconds"] > 0


def test_machine_metadata_fields(quick_report: dict) -> None:
    m = quick_report["machine"]
    for key in ("cpu", "logical_cpus", "ram_gib", "python", "packages", "git",
                "gpu_platform_available", "timestamp_utc"):
        assert key in m, key
    assert m["logical_cpus"] >= 1
    for dist in ("numpy", "openmm", "cobra", "sbol3"):
        assert dist in m["packages"]
    assert "sha" in m["git"]


def test_quick_checks_round_trips(quick_report: dict) -> None:
    dag = quick_report["stages"]["dag_cache"]["result"]
    assert dag["nodes_reused_from_disk"] == dag["nodes_with_feature"]
    assert dag["cold_seconds"]["median"] > 0
    genome = quick_report["stages"]["genome_io"]["result"]
    assert genome["checks"]["genbank_round_trip_equal"] is True
    if genome["sbol3_available"]:
        for fmt in ("ttl", "xml"):
            assert genome["checks"][f"sbol3_{fmt}_round_trip_equal"] is True
            assert genome["checks"][f"sbol3_{fmt}_validation_errors"] == 0
    meta = quick_report["stages"]["metabolic"]
    if meta["status"] == "ok":
        assert meta["result"]["knockouts_scanned"] == 136
        assert meta["result"]["wt_objective"] == pytest.approx(0.8739, abs=1e-3)


def test_reports_written_by_cli(tmp_path: Path) -> None:
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "benchmark_suite.py"), "--quick",
         "--output-dir", str(tmp_path)],
        cwd=ROOT, capture_output=True, text=True, timeout=600,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    jp = tmp_path / "m5_benchmarks_quick.json"
    mp = tmp_path / "m5_benchmarks_quick.md"
    assert jp.is_file() and mp.is_file()
    assert not (tmp_path / "m5_benchmarks.json").exists()  # quick never overwrites full
    data = json.loads(jp.read_text())
    assert data["schema"] == bm.SCHEMA and data["mode"] == "quick"
    text = mp.read_text()
    assert text.startswith("# Milestone 5: Reproducible benchmark")
    assert "## Stage summary" in text and "## Machine" in text


def test_markdown_renderer_handles_failed_stage(quick_report: dict) -> None:
    report = json.loads(json.dumps(quick_report))
    report["stages"]["metabolic"] = {"status": "failed", "error": "boom"}
    text = bm.render_markdown(report)
    assert "failed: boom" in text


def test_unknown_mode_rejected() -> None:
    with pytest.raises(ValueError):
        bm.run_suite("medium", ROOT)


def test_docs_exist_and_links_resolve() -> None:
    for rel in DOCS:
        assert (ROOT / rel).is_file(), rel
    link = re.compile(r"\]\(([^)#\s]+)(?:#[^)]*)?\)")
    for rel in DOCS + ["README.md"]:
        path = ROOT / rel
        for target in link.findall(path.read_text(encoding="utf-8")):
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            assert (path.parent / target).exists(), f"{rel}: broken link {target}"


def test_committed_benchmark_report_if_present() -> None:
    jp = ROOT / "validation" / "m5_benchmarks.json"
    if not jp.is_file():
        pytest.skip("full benchmark report not generated")
    data = json.loads(jp.read_text())
    assert data["schema"] == bm.SCHEMA
    assert data["mode"] == "full"
    assert set(data["stages"]) == set(bm.STAGE_IDS)

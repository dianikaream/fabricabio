"""Tests for HD 3D organism surface meshes & saved birth-to-death lifespan simulations."""

from __future__ import annotations

import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from fabricabio.design.document import DesignDocument, Target
from fabricabio.design.registry import BackendRegistry
from fabricabio.design.session import DesignSession
from fabricabio.engine import DiskCache
from fabricabio.engine.control import RunCancelled, RunControl
from fabricabio.features.organism import compute_mouse_morphology
from fabricabio.features.organism_lifespan import (
    export_lifespan_frame_obj,
    list_lifespan_simulations,
    load_lifespan_simulation,
    save_lifespan_simulation,
    simulate_organism_lifespan,
)
from fabricabio.features.organism_mesh import NEONATE_SKIN_RGB, build_organism_mesh
from fabricabio.features.organism_rabbit import compute_rabbit_morphology
from fabricabio.gui.server import Workspace, make_handler


# ---------------------------------------------------------------------------
# Part 1: 3D Surface Mesh Generator Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("species", ["mouse", "rabbit"])
def test_mesh_geometry_invariants_and_obj_export(species: str) -> None:
    if species == "mouse":
        data = compute_mouse_morphology(age_months=12.0, n_samples=40, seed=7)
    else:
        data = compute_rabbit_morphology(age_months=48.0, n_samples=40, seed=7)

    mesh_mean = build_organism_mesh(data.geometry_mean, detail="high")
    mesh_env = build_organism_mesh(data.geometry_plus_1sigma, detail="medium")

    assert mesh_mean.species_id == species
    assert mesh_mean.vertex_count > 500
    assert mesh_mean.face_count > 1000
    assert np.all(np.isfinite(mesh_mean.vertices))
    assert np.all(np.isfinite(mesh_mean.normals))
    assert np.all(np.isfinite(mesh_mean.vertex_colors))
    assert mesh_mean.faces.min() >= 0
    assert mesh_mean.faces.max() < mesh_mean.vertex_count

    # Normals are approximately unit length
    n_lens = np.linalg.norm(mesh_mean.normals, axis=1)
    assert np.all((n_lens > 0.95) & (n_lens < 1.05))

    # Positive surface area, and +1sigma uncertainty shell is strictly larger
    area_mean = mesh_mean.surface_area_mm2()
    area_env = mesh_env.surface_area_mm2()
    assert area_mean > 0.0
    assert area_env > area_mean

    # Compact JSON serialization matches vertex/face counts
    d = mesh_mean.to_dict()
    assert len(d["positions"]) == mesh_mean.vertex_count * 3
    assert len(d["normals"]) == mesh_mean.vertex_count * 3
    assert len(d["colors"]) == mesh_mean.vertex_count * 3
    assert len(d["indices"]) == mesh_mean.face_count * 3
    assert len(d["whiskers"]) > 0

    # Wavefront .obj export round-trip check
    obj = mesh_mean.to_obj()
    v_lines = [ln for ln in obj.splitlines() if ln.startswith("v ")]
    vn_lines = [ln for ln in obj.splitlines() if ln.startswith("vn ")]
    f_lines = [ln for ln in obj.splitlines() if ln.startswith("f ")]
    assert len(v_lines) == mesh_mean.vertex_count
    assert len(vn_lines) == mesh_mean.vertex_count
    assert len(f_lines) == mesh_mean.face_count


def test_mesh_coat_loci_and_neonate_color_modulation() -> None:
    # Albino vs WT mouse
    wt_m = compute_mouse_morphology(age_months=12.0, n_samples=30, seed=1)
    alb_m = compute_mouse_morphology(age_months=12.0, genotype={"Tyr": "hom_lof"}, n_samples=30, seed=1)
    wt_mesh = build_organism_mesh(wt_m.geometry_mean, detail="medium")
    alb_mesh = build_organism_mesh(alb_m.geometry_mean, detail="medium")
    assert float(alb_mesh.vertex_colors.mean()) > float(wt_mesh.vertex_colors.mean()) + 0.35

    # Himalayan rabbit has bright white body + dark extremity vertices (nose/ears/paws/tail)
    him_r = compute_rabbit_morphology(age_months=48.0, genotype={"TYR": "himalayan"}, n_samples=30, seed=1)
    him_mesh = build_organism_mesh(him_r.geometry_mean, detail="medium")
    luma = him_mesh.vertex_colors.mean(axis=1)
    assert float(np.percentile(luma, 90)) > 0.78  # white body
    assert float(np.percentile(luma, 5)) < 0.45   # dark Himalayan points

    # Neonatal hairless mesh shifts toward warm pink skin
    neo_mesh = build_organism_mesh(wt_m.geometry_mean, detail="medium", fur_coverage=0.0, eye_open_fraction=0.0)
    dist_to_skin = float(np.linalg.norm(neo_mesh.vertex_colors.mean(axis=0) - NEONATE_SKIN_RGB))
    assert dist_to_skin < 0.12


# ---------------------------------------------------------------------------
# Part 2: Birth-to-Death Lifespan Simulation Invariants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("species,birth_lo,birth_hi", [("mouse", 1.1, 1.7), ("rabbit", 48.0, 68.0)])
def test_lifespan_birth_to_death_biological_invariants(
    species: str, birth_lo: float, birth_hi: float
) -> None:
    res = simulate_organism_lifespan(species=species, n_steps=32, n_mc_samples=40, seed=42)

    assert res.species_id == species
    assert len(res.frames) == 32
    assert len(res.keyframes) == 32

    f0 = res.frames[0]
    f_end = res.frames[-1]

    # Starts at birth (day 0, hairless neonate, eyes closed)
    assert f0.age_days == 0.0
    assert f0.age_months == 0.0
    assert f0.fur_coverage == 0.0
    assert f0.eye_open_fraction == 0.0
    assert birth_lo <= f0.body_mass_g <= birth_hi

    # Ends at simulated natural death with full coat and open eyes
    assert abs(f_end.age_months - res.simulated_lifespan_months) < 1e-3
    assert f_end.fur_coverage > 0.95
    assert f_end.eye_open_fraction > 0.95
    assert res.peak_mass_g > f0.body_mass_g * 10.0

    # Developmental milestones in chronological order
    ms_days = [m.age_days for m in res.milestones]
    assert ms_days == sorted(ms_days)
    assert res.milestones[0].id == "birth"
    assert res.milestones[-1].id == "natural_death"

    # Survival probability S(t) monotonically non-increasing from 1.0
    s_vals = [f.survival_probability for f in res.frames]
    assert abs(s_vals[0] - 1.0) < 1e-6
    assert all(s_vals[i] >= s_vals[i + 1] - 1e-9 for i in range(len(s_vals) - 1))
    assert s_vals[-1] < 0.90

    # Compartment closure & positive Kleiber BMR at every frame
    for f in res.frames:
        comp_sum = f.lean_muscle_mass_g + f.adipose_mass_g + f.bone_mass_g + f.visceral_organs_mass_g
        assert abs(comp_sum - f.body_mass_g) < 1e-3
        visc_sum = f.brain_mass_g + f.heart_mass_g + f.liver_mass_g + f.kidneys_mass_g + f.other_viscera_g
        assert abs(visc_sum - f.visceral_organs_mass_g) < 1e-3
        assert f.bmr_watts > 0.0

    # Adult BMR is much higher than neonatal BMR (Kleiber scaling)
    mid_frame = res.frames[len(res.frames) // 2]
    assert mid_frame.bmr_watts > f0.bmr_watts * 3.0


def test_lifespan_hazard_modulation_loci_and_environment() -> None:
    wt = simulate_organism_lifespan(species="mouse", n_steps=16, n_mc_samples=30, seed=11)
    ghr = simulate_organism_lifespan(species="mouse", genotype={"Ghr": "hom_lof"}, n_steps=16, n_mc_samples=30, seed=11)
    cr = simulate_organism_lifespan(species="mouse", environment="caloric_restriction", n_steps=16, n_mc_samples=30, seed=11)
    lep = simulate_organism_lifespan(species="mouse", genotype={"Lep": "hom_lof"}, n_steps=16, n_mc_samples=30, seed=11)

    assert ghr.median_lifespan_months > wt.median_lifespan_months * 1.25
    assert cr.median_lifespan_months > wt.median_lifespan_months * 1.12
    assert lep.median_lifespan_months < wt.median_lifespan_months * 0.80

    r_wt = simulate_organism_lifespan(species="rabbit", n_steps=16, n_mc_samples=30, seed=11)
    r_dw = simulate_organism_lifespan(species="rabbit", genotype={"HMGA2": "dw_het"}, n_steps=16, n_mc_samples=30, seed=11)
    assert r_dw.median_lifespan_months > r_wt.median_lifespan_months * 1.05


def test_lifespan_save_load_roundtrip_and_cancellation(tmp_path: Path) -> None:
    res = simulate_organism_lifespan(species="mouse", n_steps=16, n_mc_samples=30, seed=5)
    saved = save_lifespan_simulation(res, tmp_path)
    assert saved.exists()
    assert saved.name.endswith(".lifespan.json.gz")
    assert saved.stat().st_size > 1000

    reloaded = load_lifespan_simulation(saved)
    assert reloaded.id == res.id
    assert reloaded.species_id == res.species_id
    assert len(reloaded.frames) == len(res.frames)
    assert len(reloaded.keyframes) == len(res.keyframes)
    assert abs(reloaded.simulated_lifespan_months - res.simulated_lifespan_months) < 1e-3

    listed = list_lifespan_simulations(tmp_path)
    assert len(listed) == 1
    assert listed[0]["id"] == res.id

    obj = export_lifespan_frame_obj(reloaded, 8)
    assert "v " in obj and "vn " in obj and "f " in obj

    # Cooperative cancellation raises RunCancelled
    ctrl = RunControl()
    ctrl.cancel()
    with pytest.raises(RunCancelled):
        simulate_organism_lifespan(species="mouse", n_steps=16, control=ctrl)


# ---------------------------------------------------------------------------
# Part 3: HTTP API Integration Tests
# ---------------------------------------------------------------------------


def _http_json(url: str, payload: dict | None = None) -> dict:
    if payload is None:
        req = urllib.request.Request(url, method="GET")
    else:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def test_organism_hd_and_lifespan_http_endpoints(tmp_path: Path) -> None:
    designs_dir = tmp_path / "designs"
    designs_dir.mkdir()
    doc = DesignDocument(
        name="LifespanHTTPTest",
        target=Target(name="gb1", sequence="MTYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNGVDGEWTYDDATKTFTVTE"),
    )
    session = DesignSession(doc, cache=DiskCache(tmp_path / "cache"), registry=BackendRegistry(tmp_path))
    ws = Workspace(session, None, designs_dir)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(ws))
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        # 1. /api/organism/run returns HD mesh_mean & mesh_plus_1sigma
        r_run = _http_json(f"{base}/api/organism/run", {"species": "rabbit", "age_months": 48, "n_samples": 30})
        assert r_run["ok"] is True
        assert r_run["result"]["mesh_mean"]["face_count"] > 1000
        assert r_run["result"]["mesh_plus_1sigma"]["face_count"] > 500

        # 2. /api/organism/lifespan/run executes via JobManager and saves to disk
        r_ls = _http_json(
            f"{base}/api/organism/lifespan/run",
            {"species": "mouse", "n_steps": 16, "n_mc_samples": 30, "seed": 9, "wait": True},
        )
        assert r_ls["ok"] is True
        assert r_ls["job"]["status"] == "completed"
        sim_id = r_ls["result"]["id"]
        assert Path(r_ls["result"]["saved_path"]).exists()

        # 3. /api/organism/lifespan/list finds the saved simulation
        r_list = _http_json(f"{base}/api/organism/lifespan/list")
        assert r_list["ok"] is True
        assert any(item["id"] == sim_id for item in r_list["runs"])

        # 4. /api/organism/lifespan/load reloads it from disk
        r_load = _http_json(f"{base}/api/organism/lifespan/load?id={sim_id}")
        assert r_load["ok"] is True
        assert r_load["result"]["id"] == sim_id
        assert len(r_load["result"]["frames"]) == 16

        # 5. /api/organism/lifespan/export_obj returns valid Wavefront OBJ text
        with urllib.request.urlopen(f"{base}/api/organism/lifespan/export_obj?id={sim_id}&frame=8", timeout=15) as resp:
            obj_txt = resp.read().decode("utf-8")
        assert obj_txt.startswith("# FabricaBio Parametric Organism 3D Mesh")
        assert "\nf " in obj_txt
    finally:
        srv.shutdown()
        srv.server_close()
        ws.jobs.shutdown()

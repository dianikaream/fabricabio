"""Tests for Mouse & Rabbit physiology, biomechanics, 3D internal organs, and API integration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from fabricabio.features.organism import compute_mouse_morphology
from fabricabio.features.organism_anatomy import build_organism_anatomy
from fabricabio.features.organism_lifespan import (
    LifespanFrame,
    build_lifespan_frame_anatomy,
    load_lifespan_simulation,
    save_lifespan_simulation,
    simulate_organism_lifespan,
)
from fabricabio.features.organism_mesh import build_organism_mesh
from fabricabio.features.organism_physiology import (
    PHYSIOLOGY_SCOPE_CAVEAT,
    build_physiology_signals,
    compute_organism_physiology,
)
from fabricabio.features.organism_rabbit import compute_rabbit_morphology
from fabricabio.gui.organism_api import (
    load_organism_lifespan_anatomy,
    run_organism_lifespan_query,
    run_organism_query,
)


def _mouse_phys(
    age_months: float = 12.0,
    genotype: dict[str, str] | None = None,
    environment: str = "standard_chow",
):
    data = compute_mouse_morphology(
        sex="male",
        age_months=age_months,
        environment=environment,
        genotype=genotype,
        n_samples=40,
        seed=42,
    )
    mesh = build_organism_mesh(data.geometry_mean, detail="medium")
    phys = compute_organism_physiology(
        data.geometry_mean,
        species_id="mouse",
        age_months=data.age_months,
        sex=data.sex,
        environment=data.environment,
        genotype=data.genotype_dict(),
        adiposity_fraction=data.adiposity_fraction.mean,
        body_mass_std_g=data.body_mass_g.std,
        mesh_surface_area_mm2=mesh.surface_area_mm2(),
    )
    return data, mesh, phys


def _rabbit_phys(
    age_months: float = 18.0,
    genotype: dict[str, str] | None = None,
    environment: str = "standard_pellet_hay",
):
    data = compute_rabbit_morphology(
        sex="female",
        age_months=age_months,
        environment=environment,
        genotype=genotype,
        n_samples=40,
        seed=42,
    )
    mesh = build_organism_mesh(data.geometry_mean, detail="medium")
    phys = compute_organism_physiology(
        data.geometry_mean,
        species_id="rabbit",
        age_months=data.age_months,
        sex=data.sex,
        environment=data.environment,
        genotype=data.genotype_dict(),
        adiposity_fraction=data.adiposity_fraction.mean,
        body_mass_std_g=data.body_mass_g.std,
        mesh_surface_area_mm2=mesh.surface_area_mm2(),
    )
    return data, mesh, phys


class TestPhysiologyAndBiomechanics:
    def test_mouse_vs_rabbit_allometric_plausibility(self) -> None:
        _, _, m = _mouse_phys(age_months=12.0)
        _, _, r = _rabbit_phys(age_months=18.0)

        # Mouse heart rate & respiratory rate substantially exceed Rabbit
        assert 460.0 <= m.heart_rate_bpm.value <= 660.0
        assert 160.0 <= r.heart_rate_bpm.value <= 260.0
        assert m.heart_rate_bpm.value > r.heart_rate_bpm.value * 2.0

        assert 120.0 <= m.respiratory_rate_bpm.value <= 210.0
        assert 30.0 <= r.respiratory_rate_bpm.value <= 65.0
        assert m.respiratory_rate_bpm.value > r.respiratory_rate_bpm.value * 2.5

        # Cardiac output, blood volume, tidal volume, BMR all scale up dramatically in Rabbit
        assert r.cardiac_output_ml_min.value > m.cardiac_output_ml_min.value * 10.0
        assert r.blood_volume_ml.value > m.blood_volume_ml.value * 30.0
        assert r.tidal_volume_ml.value > m.tidal_volume_ml.value * 40.0
        assert r.bmr_watts.value > m.bmr_watts.value * 15.0

        # Surface-area-to-volume ratio is much higher in the small Mouse than Rabbit
        assert m.surface_area_to_volume_per_cm.value > r.surface_area_to_volume_per_cm.value * 3.0
        assert m.bsa_source == "3d_mesh"
        assert r.bsa_source == "3d_mesh"

        # Rabbit ear vascular radiator area is much larger than Mouse
        assert r.ear_surface_area_cm2.value > m.ear_surface_area_cm2.value * 10.0

        # Rabbit hop height & peak GRF exceed Mouse
        assert r.estimated_jump_height_cm.value > m.estimated_jump_height_cm.value
        assert r.peak_ground_reaction_force_n.value > m.peak_ground_reaction_force_n.value * 20.0
        assert 2.0 <= m.skeletal_safety_factor.value <= 6.0
        assert 2.0 <= r.skeletal_safety_factor.value <= 6.0

        # Scope caveats & uncertainty signals present
        assert m.scope_caveat == PHYSIOLOGY_SCOPE_CAVEAT
        assert m.heart_rate_bpm.std > 0.0
        assert r.estimated_jump_height_cm.std > 0.0
        sigs = build_physiology_signals(r)
        assert len(sigs) >= 1
        assert sigs[0].details["scope_caveat"] == PHYSIOLOGY_SCOPE_CAVEAT

    def test_mstn_knockout_increases_pcsa_and_force(self) -> None:
        _, _, m_wt = _mouse_phys(age_months=12.0)
        _, _, m_ko = _mouse_phys(age_months=12.0, genotype={"Mstn": "hom_lof"})
        assert m_ko.hindlimb_pcsa_cm2.value > m_wt.hindlimb_pcsa_cm2.value * 1.3
        assert m_ko.peak_isometric_force_n.value > m_wt.peak_isometric_force_n.value * 1.3
        assert (
            m_ko.peak_ground_reaction_force_n.value > m_wt.peak_ground_reaction_force_n.value * 1.3
        )

        _, _, r_wt = _rabbit_phys(age_months=18.0)
        _, _, r_ko = _rabbit_phys(age_months=18.0, genotype={"MSTN": "hom_lof"})
        assert r_ko.hindlimb_pcsa_cm2.value > r_wt.hindlimb_pcsa_cm2.value * 1.3
        assert r_ko.peak_isometric_force_n.value > r_wt.peak_isometric_force_n.value * 1.3

    def test_hmga2_dwarf_and_fgf5_angora_effects(self) -> None:
        _, _, r_wt = _rabbit_phys(age_months=18.0)
        _, _, r_dw = _rabbit_phys(age_months=18.0, genotype={"HMGA2": "het"})
        _, _, r_ang = _rabbit_phys(age_months=18.0, genotype={"FGF5": "hom_lof"})
        _, _, r_rex = _rabbit_phys(age_months=18.0, genotype={"LIPH": "hom_lof"})

        # HMGA2 dwarf reduces body mass & skeletal segment lengths and raises allometric HR
        assert r_dw.body_mass_g < r_wt.body_mass_g * 0.75
        assert r_dw.femur_length_mm < r_wt.femur_length_mm
        assert r_dw.tibia_length_mm < r_wt.tibia_length_mm
        assert r_dw.heart_rate_bpm.value > r_wt.heart_rate_bpm.value

        # FGF5 Angora increases coat thermal insulation; LIPH Rex decreases it
        assert r_ang.coat_insulation_index.value > r_wt.coat_insulation_index.value * 1.4
        assert r_rex.coat_insulation_index.value < r_wt.coat_insulation_index.value

    def test_age_progression_trends(self) -> None:
        _, _, m_juv = _mouse_phys(age_months=1.0)
        _, _, m_mid = _mouse_phys(age_months=12.0)
        _, _, m_old = _mouse_phys(age_months=24.0)

        # Aged mouse has reduced skeletal safety factor and lower jump height than middle-aged
        assert m_old.skeletal_safety_factor.value < m_mid.skeletal_safety_factor.value
        assert m_old.estimated_jump_height_cm.value < m_mid.estimated_jump_height_cm.value
        # Juvenile mouse has higher SA:V and smaller blood volume than middle-aged
        assert m_juv.blood_volume_ml.value < m_mid.blood_volume_ml.value
        assert m_juv.surface_area_to_volume_per_cm.value > m_mid.surface_area_to_volume_per_cm.value

    def test_organ_mass_breakdown_consistency(self) -> None:
        _, _, m = _mouse_phys(age_months=12.0)
        _, _, r = _rabbit_phys(age_months=18.0)

        expected_ids = {"brain", "heart", "lungs", "liver", "gi_tract", "kidneys", "skeleton"}
        for phys in (m, r):
            omap = phys.organ_map()
            assert set(omap.keys()) == expected_ids
            for o in phys.organs:
                assert o.mass_g > 0.0
                assert o.volume_cm3 > 0.0
                assert o.mass_std_g > 0.0
            visc_sub = sum(
                omap[k].mass_g for k in ("brain", "heart", "lungs", "liver", "gi_tract", "kidneys")
            )
            assert visc_sub <= phys.visceral_organs_mass_g * 1.01
            assert abs(omap["skeleton"].mass_g - phys.bone_mass_g) < 1e-4

        # Rabbit has prominent hindgut cecum (higher GI fraction of viscera)
        assert "Cecum" in r.organ_map()["gi_tract"].label


class TestAnatomyMeshes:
    @pytest.mark.parametrize(
        "species,age,geno",
        [
            ("mouse", 1.0, None),
            ("mouse", 12.0, None),
            ("mouse", 24.0, {"Mstn": "hom_lof"}),
            ("rabbit", 2.0, None),
            ("rabbit", 18.0, None),
            ("rabbit", 18.0, {"HMGA2": "het"}),
            ("rabbit", 60.0, {"MSTN": "hom_lof"}),
        ],
    )
    def test_anatomy_mesh_integrity_and_containment(
        self,
        species: str,
        age: float,
        geno: dict[str, str] | None,
    ) -> None:
        if species == "mouse":
            data, mesh, phys = _mouse_phys(age_months=age, genotype=geno)
        else:
            data, mesh, phys = _rabbit_phys(age_months=age, genotype=geno)

        anat = build_organism_anatomy(data.geometry_mean, phys, detail="high")
        gmap = anat.group_map()
        expected = {
            "skeleton",
            "ribcage",
            "brain",
            "heart",
            "lungs",
            "liver",
            "gi_tract",
            "kidneys",
        }
        assert set(gmap.keys()) == expected
        assert gmap["heart"].anim_role == "heart"
        assert gmap["lungs"].anim_role == "lungs"
        assert gmap["ribcage"].anim_role == "lungs"

        b = mesh.bounds()
        bmin = np.asarray(b["min"], dtype=np.float64)
        bmax = np.asarray(b["max"], dtype=np.float64)

        for g in anat.groups:
            assert g.vertex_count > 10
            assert g.face_count > 10
            assert np.all(np.isfinite(g.verts))
            assert np.all(np.isfinite(g.normals))
            assert int(g.tris.min()) >= 0
            assert int(g.tris.max()) < g.vertex_count
            # Normals should be unit-length
            norms = np.linalg.norm(g.normals, axis=1)
            assert np.allclose(norms, 1.0, atol=1e-2)
            # Every internal vertex must stay cleanly inside the outer mesh bounding envelope
            assert np.all(g.verts >= bmin - 0.5), f"{g.id} min {g.verts.min(axis=0)} outside {bmin}"
            assert np.all(g.verts <= bmax + 0.5), f"{g.id} max {g.verts.max(axis=0)} outside {bmax}"


class TestAPIAndLifespanIntegration:
    def test_run_organism_query_includes_physiology_and_anatomy(self) -> None:
        for sp in ("mouse", "rabbit"):
            out = run_organism_query({"species": sp, "n_samples": 30, "mesh_detail": "medium"})
            assert "physiology" in out
            assert "anatomy" in out
            assert out["physiology"]["species_id"] == sp
            assert out["physiology"]["scope_caveat"] == PHYSIOLOGY_SCOPE_CAVEAT
            assert len(out["anatomy"]["groups"]) == 8
            # Verify serialized schema keys on each anatomy group
            for g in out["anatomy"]["groups"]:
                for key in (
                    "id",
                    "label",
                    "category",
                    "mass_g",
                    "volume_cm3",
                    "color",
                    "anim_role",
                    "verts",
                    "tris",
                    "normals",
                ):
                    assert key in g

    def test_lifespan_physiology_and_on_demand_anatomy_and_backcompat(self, tmp_path: Path) -> None:
        res = simulate_organism_lifespan(
            species="mouse",
            n_steps=12,
            n_mc_samples=20,
            keyframe_stride=3,
            mesh_detail="medium",
            seed=7,
        )
        assert len(res.frames) == 12
        for fr in res.frames:
            assert fr.physiology is not None
            assert fr.physiology["cardiovascular"]["heart_rate_bpm"]["value"] > 250.0

        saved = save_lifespan_simulation(res, tmp_path)
        loaded = load_lifespan_simulation(saved)
        assert loaded.frames[0].physiology is not None

        # On-demand anatomy for a lifespan frame
        anat_payload = build_lifespan_frame_anatomy(loaded, frame_index=6, detail="medium")
        assert anat_payload["frame_index"] == 6
        assert len(anat_payload["anatomy"]["groups"]) == 8

        # API roundtrip for lifespan + anatomy endpoint helper
        api_res = run_organism_lifespan_query(
            {
                "species": "rabbit",
                "n_steps": 10,
                "n_mc_samples": 20,
                "keyframe_stride": 3,
                "mesh_detail": "medium",
            },
            save_dir=tmp_path,
        )
        api_anat = load_organism_lifespan_anatomy(api_res["id"], 5, tmp_path)
        assert api_anat["frame_index"] == 5
        assert len(api_anat["anatomy"]["groups"]) == 8

        # Backward compatibility: older LifespanFrame dict without "physiology" key loads cleanly
        legacy_frame_dict = res.frames[0].to_dict()
        legacy_frame_dict.pop("physiology", None)
        legacy_fr = LifespanFrame.from_dict(legacy_frame_dict)
        assert legacy_fr.physiology is None

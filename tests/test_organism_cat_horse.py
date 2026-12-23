"""Comprehensive tests for Cat (Felis catus), Horse (Equus caballus), and Human (Homo sapiens) models."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from fabricabio.design.document import SCALE_MODELS
from fabricabio.features.genome_index import GenomeIndexManager, build_builtin_preset_db
from fabricabio.features.organism import compute_mouse_morphology
from fabricabio.features.organism_anatomy import build_organism_anatomy
from fabricabio.features.organism_cat import compute_cat_morphology
from fabricabio.features.organism_horse import compute_horse_morphology
from fabricabio.features.organism_human import compute_human_morphology
from fabricabio.features.organism_lifespan import simulate_organism_lifespan
from fabricabio.features.organism_mesh import build_organism_mesh
from fabricabio.features.organism_physiology import compute_organism_physiology
from fabricabio.features.organism_rabbit import compute_rabbit_morphology
from fabricabio.gui.organism_api import organism_meta, run_organism_query


def test_scale_models_registered():
    for sp in ("mouse", "rabbit", "cat", "horse", "human"):
        assert sp in SCALE_MODELS["organism"]


# ---------------------------------------------------------------------------
# Cat (Felis catus)
# ---------------------------------------------------------------------------


def test_cat_morphology_environments_and_genetics():
    wt = compute_cat_morphology(sex="male", age_months=84.0, environment="indoor_maintenance")
    assert 3800.0 <= wt.body_mass_g.mean <= 5400.0
    assert wt.life_stage == "middle_aged"
    assert "Tabby" in wt.coat_phenotype

    # Environments
    hc = compute_cat_morphology(sex="male", age_months=84.0, environment="high_calorie_indoor")
    ao = compute_cat_morphology(sex="male", age_months=84.0, environment="active_outdoor")
    assert hc.body_mass_g.mean > wt.body_mass_g.mean > ao.body_mass_g.mean
    assert hc.adiposity_fraction.mean > wt.adiposity_fraction.mean > ao.adiposity_fraction.mean

    # Coat epistasis: Siamese, Albino, Sphynx, Manx
    siam = compute_cat_morphology(genotype={"TYR": "cs/cs"})
    assert "Siamese" in siam.coat_phenotype
    assert siam.geometry_mean.coat_pattern == "siamese"

    alb = compute_cat_morphology(genotype={"TYR": "c/c", "MC1R": "e/e"})
    assert "Albino" in alb.coat_phenotype

    sphynx = compute_cat_morphology(genotype={"KRT71": "hr/hr"})
    assert sphynx.geometry_mean.fur_style == "hairless"
    assert sphynx.fur_length_mm.mean < 3.0

    manx = compute_cat_morphology(genotype={"TBXT": "M/+"})
    assert manx.tail_length_mm.mean < wt.tail_length_mm.mean * 0.35

    # Embryonic lethality rejection for TBXT M/M
    with pytest.raises(ValueError, match="embryonic-lethal"):
        compute_cat_morphology(genotype={"TBXT": "M/M"})


# ---------------------------------------------------------------------------
# Horse (Equus caballus)
# ---------------------------------------------------------------------------


def test_horse_morphology_stature_and_coat_epistasis():
    wt = compute_horse_morphology(sex="male", age_months=144.0, environment="pasture_forage")
    assert 460_000.0 <= wt.body_mass_g.mean <= 590_000.0
    assert 1520.0 <= wt.withers_height_mm.mean <= 1720.0
    assert "Bay" in wt.coat_phenotype

    # Stature: HMGA2 miniature vs LCORL draft
    mini = compute_horse_morphology(genotype={"HMGA2": "p/p"})
    draft = compute_horse_morphology(genotype={"LCORL": "T/T"})
    assert mini.withers_height_mm.mean < 1050.0
    assert draft.withers_height_mm.mean > 1750.0
    assert draft.body_mass_g.mean > wt.body_mass_g.mean > mini.body_mass_g.mean

    # Coat epistasis
    black = compute_horse_morphology(genotype={"MC1R": "E/-", "ASIP": "a/a"})
    assert "Solid Black" in black.coat_phenotype
    chestnut = compute_horse_morphology(genotype={"MC1R": "e/e", "ASIP": "a/a"})
    assert "Chestnut" in chestnut.coat_phenotype
    palomino = compute_horse_morphology(genotype={"MC1R": "e/e", "SLC45A2": "Cr/n"})
    assert "Palomino" in palomino.coat_phenotype
    buckskin = compute_horse_morphology(genotype={"MC1R": "E/-", "ASIP": "A/-", "SLC45A2": "Cr/n"})
    assert "Buckskin" in buckskin.coat_phenotype
    cremello = compute_horse_morphology(genotype={"MC1R": "e/e", "SLC45A2": "Cr/Cr"})
    assert "Cremello" in cremello.coat_phenotype
    tobiano = compute_horse_morphology(genotype={"KIT": "To/+"})
    assert tobiano.geometry_mean.is_tobiano is True

    # MSTN speed gene muscle effect
    stayer = compute_horse_morphology(genotype={"MSTN": "T/T"})
    sprinter = compute_horse_morphology(genotype={"MSTN": "C/C"})
    assert sprinter.lean_mass_g.mean > stayer.lean_mass_g.mean


# ---------------------------------------------------------------------------
# Human (Homo sapiens)
# ---------------------------------------------------------------------------


def test_human_morphology_genetics_and_lethality():
    male = compute_human_morphology(sex="male", age_months=480.0, environment="balanced_active")
    female = compute_human_morphology(sex="female", age_months=480.0, environment="balanced_active")
    assert 68_000.0 <= male.body_mass_g.mean <= 88_000.0
    assert 1680.0 <= male.body_length_mm.mean <= 1840.0
    assert male.body_mass_g.mean > female.body_mass_g.mean
    assert male.body_length_mm.mean > female.body_length_mm.mean

    achondro = compute_human_morphology(genotype={"FGFR3": "G380R/+"})
    marfan = compute_human_morphology(genotype={"FBN1": "het"})
    assert achondro.body_length_mm.mean < male.body_length_mm.mean * 0.80
    assert marfan.body_length_mm.mean > male.body_length_mm.mean * 1.05

    alb = compute_human_morphology(genotype={"TYR": "c/c", "SLC24A5": "G/G"})
    assert "Albinism" in alb.coat_phenotype
    red = compute_human_morphology(genotype={"MC1R": "R/R"})
    assert "Red/auburn" in red.coat_phenotype

    # Neonatal lethality rejection for FGFR3 G380R/G380R
    with pytest.raises(ValueError, match="neonatal-lethal"):
        compute_human_morphology(genotype={"FGFR3": "G380R/G380R"})


# ---------------------------------------------------------------------------
# Cross-species Physiology, Biomechanics & 3D Containment
# ---------------------------------------------------------------------------


def test_five_species_allometric_physiology_and_biomechanics():
    m = compute_mouse_morphology(sex="male", age_months=12.0)
    r = compute_rabbit_morphology(sex="female", age_months=48.0)
    c = compute_cat_morphology(sex="male", age_months=84.0)
    h = compute_horse_morphology(sex="male", age_months=144.0)
    hu = compute_human_morphology(sex="male", age_months=480.0)

    pm = compute_organism_physiology(m.geometry_mean, species_id="mouse", age_months=12.0)
    pr = compute_organism_physiology(r.geometry_mean, species_id="rabbit", age_months=48.0)
    pc = compute_organism_physiology(c.geometry_mean, species_id="cat", age_months=84.0)
    ph = compute_organism_physiology(h.geometry_mean, species_id="horse", age_months=144.0)
    phu = compute_organism_physiology(hu.geometry_mean, species_id="human", age_months=480.0)

    # Allometric heart rate ordering: Mouse > Rabbit > Cat > Human > Horse
    assert pm.heart_rate_bpm.value > pr.heart_rate_bpm.value > pc.heart_rate_bpm.value
    assert pc.heart_rate_bpm.value > phu.heart_rate_bpm.value > ph.heart_rate_bpm.value

    # Literature-grounded adult envelopes
    assert 135.0 <= pc.heart_rate_bpm.value <= 200.0
    assert 20.0 <= pc.respiratory_rate_bpm.value <= 36.0
    assert 115.0 <= pc.estimated_jump_height_cm.value <= 210.0

    assert 30.0 <= ph.heart_rate_bpm.value <= 48.0
    assert 9.0 <= ph.respiratory_rate_bpm.value <= 18.0
    assert 25_000.0 <= ph.cardiac_output_ml_min.value <= 50_000.0
    assert 32_000.0 <= ph.blood_volume_ml.value <= 48_000.0

    assert 58.0 <= phu.heart_rate_bpm.value <= 82.0
    assert 11.0 <= phu.respiratory_rate_bpm.value <= 18.0
    assert 3_800.0 <= phu.cardiac_output_ml_min.value <= 6_500.0
    assert 28.0 <= phu.estimated_jump_height_cm.value <= 70.0

    # Coat insulation: Cat Sphynx << Cat WT < Cat Longhair
    sph = compute_cat_morphology(genotype={"KRT71": "hr/hr"})
    lng = compute_cat_morphology(genotype={"FGF5": "l/l"})
    psph = compute_organism_physiology(sph.geometry_mean, species_id="cat", age_months=84.0)
    plng = compute_organism_physiology(lng.geometry_mean, species_id="cat", age_months=84.0)
    assert psph.coat_insulation_index.value < pc.coat_insulation_index.value < plng.coat_insulation_index.value

    # Human ACTN3 R/R vs X/X vertical jump modulation
    hu_rr = compute_human_morphology(genotype={"ACTN3": "R/R"})
    hu_xx = compute_human_morphology(genotype={"ACTN3": "X/X"})
    p_rr = compute_organism_physiology(hu_rr.geometry_mean, species_id="human", age_months=300.0, genotype=hu_rr.genotype_dict())
    p_xx = compute_organism_physiology(hu_xx.geometry_mean, species_id="human", age_months=300.0, genotype=hu_xx.genotype_dict())
    assert p_rr.estimated_jump_height_cm.value > p_xx.estimated_jump_height_cm.value


@pytest.mark.parametrize("sp", ["cat", "horse", "human"])
def test_mesh_and_internal_anatomy_containment(sp: str):
    if sp == "cat":
        data = compute_cat_morphology()
    elif sp == "horse":
        data = compute_horse_morphology()
    else:
        data = compute_human_morphology()

    mesh = build_organism_mesh(data.geometry_mean, detail="medium")
    phys = compute_organism_physiology(data.geometry_mean, species_id=sp, age_months=data.age_months)
    anat = build_organism_anatomy(data.geometry_mean, phys, detail="medium")

    assert mesh.species_id == sp
    assert mesh.vertex_count > 300
    assert len(anat.groups) == 8

    # Verify every internal organ & skeleton vertex sits within the outer mesh bounding box (+small margin)
    outer_min = mesh.vertices.min(axis=0)
    outer_max = mesh.vertices.max(axis=0)
    pad = (outer_max - outer_min) * 0.04
    for g in anat.groups:
        gmin = g.verts.min(axis=0)
        gmax = g.verts.max(axis=0)
        assert (gmin >= outer_min - pad).all(), f"{sp} {g.id} min {gmin} outside {outer_min}"
        assert (gmax <= outer_max + pad).all(), f"{sp} {g.id} max {gmax} outside {outer_max}"


@pytest.mark.parametrize("sp", ["cat", "horse", "human"])
def test_api_lifespan_and_genome_presets(sp: str):
    meta = organism_meta(sp)
    assert meta["species_id"] == sp
    assert len(meta["loci"]) == 8

    run_res = run_organism_query({"species": sp, "mesh_detail": "medium", "n_samples": 40})
    assert run_res["species_id"] == sp
    assert "mesh_mean" in run_res
    assert "anatomy" in run_res
    assert "physiology" in run_res

    life = simulate_organism_lifespan(species=sp, n_steps=16, n_mc_samples=25, mesh_detail="medium")
    assert life.species_id == sp
    assert len(life.frames) == 16

    with tempfile.TemporaryDirectory() as td:
        db = build_builtin_preset_db(sp, Path(td) / f"{sp}.sqlite")
        assert db.exists()
        mgr = GenomeIndexManager(Path(td))
        idx = mgr.get(sp)
        st = idx.status()
        expected_asm = {"cat": "F.catus_Fca126_mat1.0", "horse": "EquCab3.0", "human": "GRCh38"}[sp]
        assert st["assembly"] == expected_asm
        assert st["coupled_gene_count"] == 8
        assert st["gene_count"] >= 36
        heart_loci = idx.get_organ_loci("heart")["loci"]
        assert len(heart_loci) >= 3

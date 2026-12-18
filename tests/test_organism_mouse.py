"""Comprehensive tests for the Mus musculus (C57BL/6J) Organism-level 3D model."""

from __future__ import annotations

import json
import threading
import urllib.request
from http.server import HTTPServer
from pathlib import Path

import pytest

from fabricabio.design.document import SCALE_MODELS, DesignDocument, ScaleLevelSpec, ScalesSpec, Target
from fabricabio.design.registry import BackendRegistry
from fabricabio.design.session import DesignSession
from fabricabio.engine import DiskCache, Feature, Result
from fabricabio.features.genome import make_annotation, make_genome, make_multi_genome
from fabricabio.features.organism import (
    ENVIRONMENTS,
    MOUSE_LOCI,
    OrganismData,
    compute_mouse_morphology,
    extract_mouse_loci_from_genome,
    mouse_organism_feature,
    parse_organism_context,
)
from fabricabio.fidelity.signals import SIGNALS_META_KEY, SignalKind
from fabricabio.gui.organism_api import organism_meta, run_organism_query
from fabricabio.gui.server import Workspace, make_handler


# ---------------------------------------------------------------------------
# 1. C57BL/6J growth & aging curve sanity checks
# ---------------------------------------------------------------------------


def test_c57bl6j_middle_aged_reference_ranges():
    male = compute_mouse_morphology(sex="male", age_months=12.0)
    female = compute_mouse_morphology(sex="female", age_months=12.0)

    assert male.species == "Mus musculus"
    assert male.strain == "C57BL/6J"
    assert male.life_stage == "middle_aged"
    assert female.life_stage == "middle_aged"

    # Realistic JAX C57BL/6J 12-month adult body mass ranges
    assert 30.0 <= male.body_mass_g.mean <= 40.0
    assert 25.0 <= female.body_mass_g.mean <= 33.0
    assert male.body_mass_g.mean > female.body_mass_g.mean
    assert male.body_length_mm.mean > female.body_length_mm.mean


def test_growth_trajectory_and_aging_kyphosis():
    juv = compute_mouse_morphology(sex="male", age_months=1.0)
    young = compute_mouse_morphology(sex="male", age_months=3.0)
    mid = compute_mouse_morphology(sex="male", age_months=12.0)
    aged = compute_mouse_morphology(sex="male", age_months=24.0)

    assert juv.life_stage == "juvenile"
    assert young.life_stage == "young_adult"
    assert mid.life_stage == "middle_aged"
    assert aged.life_stage == "aged"

    # Monotonic juvenile -> young adult -> middle-aged growth
    assert juv.body_mass_g.mean < young.body_mass_g.mean < mid.body_mass_g.mean
    assert juv.body_length_mm.mean < young.body_length_mm.mean < mid.body_length_mm.mean

    # Aged mice show increased spinal kyphosis and senescent mass decline
    assert aged.kyphosis_index.mean > mid.kyphosis_index.mean * 2.0
    assert aged.body_mass_g.mean < mid.body_mass_g.mean


# ---------------------------------------------------------------------------
# 2. Single-gene MGI/JAX trait loci & coat-color epistasis
# ---------------------------------------------------------------------------


def test_morphological_loci_effects():
    wt = compute_mouse_morphology(sex="male", age_months=12.0)
    ghr = compute_mouse_morphology(sex="male", age_months=12.0, genotype={"Ghr": "hom_lof"})
    mstn = compute_mouse_morphology(sex="male", age_months=12.0, genotype={"Mstn": "hom_lof"})
    lep = compute_mouse_morphology(sex="male", age_months=12.0, genotype={"Lep": "hom_lof"})
    brach = compute_mouse_morphology(sex="male", age_months=12.0, genotype={"T": "het"})
    fgf5 = compute_mouse_morphology(sex="male", age_months=12.0, genotype={"Fgf5": "hom_lof"})

    # Ghr-/- Laron dwarf: ~45-50% mass reduction, ~25% length reduction
    assert 0.42 <= ghr.body_mass_g.mean / wt.body_mass_g.mean <= 0.62
    assert 0.68 <= ghr.body_length_mm.mean / wt.body_length_mm.mean <= 0.82

    # Mstn-/- mighty mouse: ~25-35% higher lean & body mass, larger trunk girth
    assert mstn.lean_mass_g.mean > wt.lean_mass_g.mean * 1.25
    assert mstn.trunk_girth_mm.mean > wt.trunk_girth_mm.mean * 1.08

    # Lep-/- ob/ob: ~2x mass, higher adiposity and trunk girth
    assert 1.75 <= lep.body_mass_g.mean / wt.body_mass_g.mean <= 2.35
    assert lep.adiposity_fraction.mean > wt.adiposity_fraction.mean + 0.20
    assert lep.trunk_girth_mm.mean > wt.trunk_girth_mm.mean * 1.30

    # T/+ Brachyury: ~50% shorter tail
    assert 0.35 <= brach.tail_length_mm.mean / wt.tail_length_mm.mean <= 0.62

    # Fgf5 go/go angora: ~50% longer pelage
    assert 1.35 <= fgf5.fur_length_mm.mean / wt.fur_length_mm.mean <= 1.65

    # T/T is embryonic lethal and rejected
    with pytest.raises(ValueError):
        compute_mouse_morphology(genotype={"T": "hom_lof"})


def test_coat_color_loci_and_epistasis():
    wt = compute_mouse_morphology()
    albino = compute_mouse_morphology(genotype={"Tyr": "hom_lof"})
    yellow = compute_mouse_morphology(genotype={"Mc1r": "hom_lof"})
    agouti = compute_mouse_morphology(genotype={"Asip": "gof"})
    epistatic = compute_mouse_morphology(genotype={"Tyr": "hom_lof", "Mc1r": "hom_lof", "Asip": "gof"})

    # C57BL/6J WT is dark black coat & dark eyes
    assert max(wt.geometry_mean.coat_rgb) < 80
    assert max(wt.geometry_mean.eye_rgb) < 40

    # Tyr c/c albino: white coat and pink/red eyes
    assert min(albino.geometry_mean.coat_rgb) > 220
    assert albino.geometry_mean.eye_rgb[0] > 180 and albino.geometry_mean.eye_rgb[1] < 120

    # Epistasis: Tyr c/c masks Mc1r e/e and Asip A/A
    assert epistatic.geometry_mean.coat_rgb == albino.geometry_mean.coat_rgb
    assert epistatic.geometry_mean.eye_rgb == albino.geometry_mean.eye_rgb

    # Mc1r e/e yellow/tan
    assert yellow.geometry_mean.coat_rgb[0] > 180 and yellow.geometry_mean.coat_rgb[2] < 120

    # Asip A/A agouti brown (distinct from black)
    assert agouti.geometry_mean.coat_rgb[0] > 100
    assert agouti.geometry_mean.coat_rgb != wt.geometry_mean.coat_rgb


# ---------------------------------------------------------------------------
# 3. Environment DAG input effects
# ---------------------------------------------------------------------------


def test_environment_effects():
    cr = compute_mouse_morphology(sex="male", age_months=12.0, environment="caloric_restriction")
    chow = compute_mouse_morphology(sex="male", age_months=12.0, environment="standard_chow")
    hfd = compute_mouse_morphology(sex="male", age_months=12.0, environment="high_fat_diet")

    assert cr.body_mass_g.mean < chow.body_mass_g.mean < hfd.body_mass_g.mean
    assert hfd.adiposity_fraction.mean > chow.adiposity_fraction.mean > cr.adiposity_fraction.mean
    assert hfd.environmental_cv_floor > chow.environmental_cv_floor

    # CR slows age-related kyphosis at 24 months
    aged_chow = compute_mouse_morphology(sex="male", age_months=24.0, environment="standard_chow")
    aged_cr = compute_mouse_morphology(sex="male", age_months=24.0, environment="caloric_restriction")
    assert aged_cr.kyphosis_index.mean < aged_chow.kyphosis_index.mean


# ---------------------------------------------------------------------------
# 4. Uncertainty envelopes, signals, MultiGenomeData coupling & DAG cache
# ---------------------------------------------------------------------------


def test_uncertainty_envelope_and_signals():
    feat = mouse_organism_feature(sex="male", age_months=12.0)
    res = feat.evaluate()
    data: OrganismData = res.value

    # Even WT has a positive irreducible environmental variance floor
    assert data.environmental_cv_floor >= 0.08
    assert data.body_mass_g.std > 0.0
    assert data.body_mass_g.p05 < data.body_mass_g.mean < data.body_mass_g.p95

    # 3D geometry envelope ordering: minus_1sigma < mean < plus_1sigma
    assert data.geometry_minus_1sigma.body_mass_g < data.geometry_mean.body_mass_g < data.geometry_plus_1sigma.body_mass_g
    assert data.geometry_minus_1sigma.body_length_mm < data.geometry_mean.body_length_mm < data.geometry_plus_1sigma.body_length_mm
    assert data.geometry_minus_1sigma.torso_radius_z_mm < data.geometry_mean.torso_radius_z_mm < data.geometry_plus_1sigma.torso_radius_z_mm
    assert len(data.geometry_mean.segments) >= 18

    # Structured UncertaintySignals stored in Result.meta
    sigs = res.meta[SIGNALS_META_KEY]
    kinds = {s["kind"] for s in sigs}
    assert SignalKind.ENVIRONMENTAL_VARIANCE.value in kinds
    assert SignalKind.GENETIC_EFFECT_UNCERTAINTY.value in kinds
    assert SignalKind.ENSEMBLE_DISAGREEMENT.value in kinds
    assert SignalKind.MODEL_SCOPE_CAVEAT.value in kinds


def test_multigenome_coupling_and_dag_cache_invalidation(tmp_path: Path):
    cache = DiskCache(tmp_path / "cache")
    seq = "ATG" + "GCT" * 30 + "TAA"

    # Genome 1: WT Lep
    g_wt = make_multi_genome(
        "mouse_panel",
        [make_genome("chr6", seq, annotations=[make_annotation("Lep", "cds", 0, len(seq), name="Lep", qualifiers={"gene": "Lep", "allele": "wt"})])],
    )
    # Genome 2: Lep knockout (ob/ob)
    g_ob = make_multi_genome(
        "mouse_panel",
        [make_genome("chr6", seq, annotations=[make_annotation("Lep_ko", "cds", 0, len(seq), name="Lep_ko", qualifiers={"gene": "Lep", "note": "knockout ob/ob"})])],
    )

    inferred_ob, prov = extract_mouse_loci_from_genome(g_ob)
    assert inferred_ob["Lep"] == "hom_lof"
    assert len(prov) == 1

    calls = {"n": 0}

    def make_dag(genome_obj, age):
        gf = Feature(
            name="genome",
            kind="genome",
            compute=lambda _p, _u: Result(value=genome_obj, uncertainty=0.0, fidelity="exact"),
            params={"version": "ob" if genome_obj is g_ob else "wt"},
        )
        of = mouse_organism_feature(age_months=age, genome_feature=gf)
        orig_compute = of._compute

        def wrapped(p, up):
            calls["n"] += 1
            return orig_compute(p, up)

        return Feature(name=of.name, kind="organism", compute=wrapped, inputs=of.inputs, params=of.params)

    # Run 1: WT genome, 12 mo -> computes
    r1 = make_dag(g_wt, 12.0).evaluate(cache=cache).value
    assert calls["n"] == 1
    # Run 2: same inputs -> cache hit
    r2 = make_dag(g_wt, 12.0).evaluate(cache=cache).value
    assert calls["n"] == 1
    assert r2.body_mass_g.mean == pytest.approx(r1.body_mass_g.mean)
    # Run 3: edit genome to Lep knockout -> cache miss, obese phenotype
    r3 = make_dag(g_ob, 12.0).evaluate(cache=cache).value
    assert calls["n"] == 2
    assert r3.body_mass_g.mean > r1.body_mass_g.mean * 1.7
    # Run 4: change age -> cache miss
    r4 = make_dag(g_ob, 3.0).evaluate(cache=cache).value
    assert calls["n"] == 3
    assert r4.age_months == 3.0


# ---------------------------------------------------------------------------
# 5. SCALE_MODELS registration, DesignSession, and HTTP API endpoints
# ---------------------------------------------------------------------------


def test_scale_models_registration_and_session(tmp_path: Path):
    assert "mouse" in SCALE_MODELS["organism"]
    parsed = parse_organism_context("female, 24mo, high_fat_diet, Tyr=hom_lof")
    assert parsed["sex"] == "female"
    assert parsed["age_months"] == 24.0
    assert parsed["environment"] == "high_fat_diet"
    assert parsed["genotype"]["Tyr"] == "hom_lof"

    doc = DesignDocument(
        name="MouseScaleTest",
        target=Target(name="gb1", sequence="MTYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNGVDGEWTYDDATKTFTVTE"),
        scales=ScalesSpec(
            organism=ScaleLevelSpec(
                model="mouse",
                context="male, 12mo, standard_chow, Mstn=hom_lof",
            )
        ),
    )
    session = DesignSession(doc, cache=DiskCache(tmp_path / "c"), registry=BackendRegistry(tmp_path))
    run = session.execute(["scale/organism"])
    assert "scale/organism" in run.computed
    res = session.result("scale/organism")
    assert res is not None and isinstance(res.value, OrganismData)
    assert res.value.genotype_dict()["Mstn"] == "hom_lof"


def test_organism_api_direct_and_http(tmp_path: Path):
    meta = organism_meta()
    assert meta["species"] == "Mus musculus"
    assert len(meta["loci"]) == len(MOUSE_LOCI)
    assert len(meta["environments"]) == len(ENVIRONMENTS)

    direct = run_organism_query({"sex": "female", "age_months": 12.0, "genotype": {"Lep": "hom_lof"}})
    assert direct["measurements"]["body_mass_g"]["mean"] > 50.0
    assert len(direct["growth_curve"]) >= 10
    assert len(direct["uncertainty_signals"]) >= 4

    # Live HTTP round-trip against GUI server
    doc = DesignDocument(name="HTTPTest", target=Target(name="gb1", sequence="MTYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNGVDGEWTYDDATKTFTVTE"))
    ws = Workspace(DesignSession(doc, cache=DiskCache(tmp_path / "cache"), registry=BackendRegistry(tmp_path)), None, tmp_path)
    server = HTTPServer(("127.0.0.1", 0), make_handler(ws))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/organism/meta") as resp:
            m = json.loads(resp.read().decode())
            assert m["strain"] == "C57BL/6J"
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/organism/run",
            data=json.dumps({"sex": "male", "age_months": 12.0, "genotype": {"Tyr": "hom_lof", "T": "het"}}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            out = json.loads(resp.read().decode())
            assert out["ok"] is True
            assert out["result"]["measurements"]["tail_length_mm"]["mean"] < 55.0
            assert "Albino" in out["result"]["coat_phenotype"]
    finally:
        server.shutdown()
        server.server_close()

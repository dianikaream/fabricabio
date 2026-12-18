"""Comprehensive tests for the Oryctolagus cuniculus (Rabbit) Organism-level 3D model."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import HTTPServer
from pathlib import Path

import pytest

from fabricabio.design.document import (
    SCALE_MODELS,
    DesignDocument,
    ScaleLevelSpec,
    ScalesSpec,
    Target,
)
from fabricabio.design.registry import BackendRegistry
from fabricabio.design.session import DesignSession
from fabricabio.engine import DiskCache, Feature, Result
from fabricabio.features.genome import make_annotation, make_genome, make_multi_genome
from fabricabio.features.organism_rabbit import (
    RABBIT_ENVIRONMENTS,
    RABBIT_LOCI,
    RabbitOrganismData,
    compute_rabbit_morphology,
    extract_rabbit_loci_from_genome,
    parse_rabbit_organism_context,
    rabbit_organism_feature,
)
from fabricabio.fidelity.signals import SIGNALS_META_KEY, SignalKind
from fabricabio.gui.organism_api import organism_meta, run_organism_query
from fabricabio.gui.server import Workspace, make_handler


# ---------------------------------------------------------------------------
# 1. Oryctolagus cuniculus growth & aging curve sanity checks
# ---------------------------------------------------------------------------


def test_rabbit_middle_aged_reference_ranges():
    female = compute_rabbit_morphology(sex="female", age_months=48.0)
    male = compute_rabbit_morphology(sex="male", age_months=48.0)

    assert female.species == "Oryctolagus cuniculus"
    assert female.life_stage == "middle_aged"
    assert male.life_stage == "middle_aged"

    # New Zealand White / O. cuniculus adult mass ~3.8-4.5 kg; does >= bucks at maturity
    assert 3800.0 <= male.body_mass_g.mean <= 4500.0
    assert 3800.0 <= female.body_mass_g.mean <= 4600.0
    assert female.body_mass_g.mean >= male.body_mass_g.mean
    assert female.body_length_mm.mean >= male.body_length_mm.mean

    # Iconic lagomorph ear length (~105-120 mm adult)
    assert 105.0 <= male.ear_length_mm.mean <= 120.0
    assert 105.0 <= female.ear_length_mm.mean <= 122.0


def test_rabbit_growth_trajectory_and_aging_kyphosis():
    kit = compute_rabbit_morphology(sex="female", age_months=1.0)
    juv = compute_rabbit_morphology(sex="female", age_months=3.0)
    young = compute_rabbit_morphology(sex="female", age_months=8.0)
    mid = compute_rabbit_morphology(sex="female", age_months=48.0)
    aged = compute_rabbit_morphology(sex="female", age_months=96.0)

    assert kit.life_stage == "kit"
    assert juv.life_stage == "juvenile"
    assert young.life_stage == "young_adult"
    assert mid.life_stage == "middle_aged"
    assert aged.life_stage == "aged"

    # Monotonic growth from kit -> juvenile -> young adult -> prime middle-aged
    assert kit.body_mass_g.mean < juv.body_mass_g.mean < young.body_mass_g.mean < mid.body_mass_g.mean
    assert kit.body_length_mm.mean < juv.body_length_mm.mean < young.body_length_mm.mean < mid.body_length_mm.mean
    assert kit.ear_length_mm.mean < juv.ear_length_mm.mean < young.ear_length_mm.mean

    # Aged rabbits (96 mo / 8 yr) show spinal osteoarthritis/kyphosis & sarcopenia mass drift
    assert aged.kyphosis_index.mean > mid.kyphosis_index.mean * 2.5
    assert aged.body_mass_g.mean < mid.body_mass_g.mean


# ---------------------------------------------------------------------------
# 2. Published single-gene rabbit loci, coat epistasis & polygenic ear carriage
# ---------------------------------------------------------------------------


def test_rabbit_morphological_loci_and_lethality():
    wt = compute_rabbit_morphology(sex="female", age_months=48.0)
    dw = compute_rabbit_morphology(sex="female", age_months=48.0, genotype={"HMGA2": "dw_het"})
    mstn = compute_rabbit_morphology(sex="female", age_months=48.0, genotype={"MSTN": "hom_lof"})

    # HMGA2 dw/+ (Netherland Dwarf): ~45-50% reduced adult mass & ~40-45% shorter ears
    assert 0.48 <= dw.body_mass_g.mean / wt.body_mass_g.mean <= 0.62
    assert 0.50 <= dw.ear_length_mm.mean / wt.ear_length_mm.mean <= 0.65

    # HMGA2 dw/dw ('peanut') is neonatal lethal and must be rejected
    for lethal_allele in ("dw/dw", "dw_hom", "hom_lof", "peanut"):
        with pytest.raises(ValueError, match="neonatal lethal"):
            compute_rabbit_morphology(sex="female", age_months=48.0, genotype={"HMGA2": lethal_allele})

    # MSTN-/-: ~20-30% higher lean/body mass & wider trunk girth
    assert 1.18 <= mstn.body_mass_g.mean / wt.body_mass_g.mean <= 1.35
    assert mstn.lean_mass_g.mean > wt.lean_mass_g.mean * 1.20
    assert mstn.trunk_girth_mm.mean > wt.trunk_girth_mm.mean * 1.05


def test_rabbit_coat_color_epistasis_and_fur_loci():
    wt = compute_rabbit_morphology(sex="female", age_months=48.0)
    albino = compute_rabbit_morphology(
        sex="female", age_months=48.0, genotype={"TYR": "albino", "MC1R": "dominant_black"}
    )
    himalayan = compute_rabbit_morphology(sex="female", age_months=48.0, genotype={"TYR": "himalayan"})
    fawn = compute_rabbit_morphology(sex="female", age_months=48.0, genotype={"MC1R": "recessive_red"})
    black = compute_rabbit_morphology(sex="female", age_months=48.0, genotype={"MC1R": "dominant_black"})
    self_dark = compute_rabbit_morphology(sex="female", age_months=48.0, genotype={"ASIP": "self_nonagouti"})
    angora = compute_rabbit_morphology(sex="female", age_months=48.0, genotype={"FGF5": "hom_lof"})
    rex = compute_rabbit_morphology(sex="female", age_months=48.0, genotype={"LIPH": "hom_lof"})

    # TYR c/c albino is epistatic: white coat & pink eyes
    assert min(albino.geometry_mean.coat_rgb) > 235
    assert albino.geometry_mean.eye_rgb[0] > 180

    # TYR c^h/c^h Himalayan: white body with dark ears, nose/snout, paws, and tail!
    assert min(himalayan.geometry_mean.coat_rgb) > 235
    assert max(himalayan.geometry_mean.point_rgb) < 80
    assert max(himalayan.geometry_mean.tail_rgb) < 90
    ear_segs = [s for s in himalayan.geometry_mean.segments if s.name.startswith("ear_l_")]
    assert ear_segs and max(ear_segs[0].color_rgb) < 80

    # MC1R e/e fawn/red-orange vs E^D/- dominant black vs ASIP a/a self
    assert fawn.geometry_mean.coat_rgb[0] > fawn.geometry_mean.coat_rgb[2] + 80
    assert max(black.geometry_mean.coat_rgb) < 60
    assert sum(self_dark.geometry_mean.coat_rgb) < sum(wt.geometry_mean.coat_rgb)

    # FGF5 l/l Angora (~3x fur length) & LIPH r/r Rex (~0.5x fur length)
    assert angora.fur_length_mm.mean > wt.fur_length_mm.mean * 2.5
    assert angora.geometry_mean.fur_style == "angora"
    assert rex.fur_length_mm.mean < wt.fur_length_mm.mean * 0.6
    assert rex.geometry_mean.fur_style == "rex"


def test_rabbit_polygenic_ear_carriage():
    assert RABBIT_LOCI["EAR_CARRIAGE"].category == "polygenic"
    erect = compute_rabbit_morphology(sex="female", age_months=48.0, genotype={"EAR_CARRIAGE": "erect"})
    half_lop = compute_rabbit_morphology(sex="female", age_months=48.0, genotype={"EAR_CARRIAGE": "half_lop"})
    full_lop = compute_rabbit_morphology(sex="female", age_months=48.0, genotype={"EAR_CARRIAGE": "full_lop"})

    assert erect.ear_lop_angle_deg.mean < half_lop.ear_lop_angle_deg.mean < full_lop.ear_lop_angle_deg.mean
    # Ear tip Y coordinate drops significantly from erect to full lop
    erect_tip_y = erect.geometry_mean.ear_left_points[-1][1]
    lop_tip_y = full_lop.geometry_mean.ear_left_points[-1][1]
    assert lop_tip_y < erect_tip_y - 80.0


# ---------------------------------------------------------------------------
# 3. Environments, uncertainty envelopes & UncertaintySignals
# ---------------------------------------------------------------------------


def test_rabbit_environments_and_uncertainty_envelopes():
    std = compute_rabbit_morphology(sex="female", age_months=48.0, environment="standard_pellet_hay")
    he = compute_rabbit_morphology(sex="female", age_months=48.0, environment="high_energy_diet")
    rf = compute_rabbit_morphology(sex="female", age_months=48.0, environment="restricted_forage")

    assert he.body_mass_g.mean > std.body_mass_g.mean * 1.15
    assert he.environmental_cv_floor > std.environmental_cv_floor
    assert rf.body_mass_g.mean < std.body_mass_g.mean * 0.90

    # Uncertainty envelope ordering invariant
    for d in (std, he, rf):
        assert d.geometry_minus_1sigma.body_mass_g < d.geometry_mean.body_mass_g < d.geometry_plus_1sigma.body_mass_g
        assert d.geometry_minus_1sigma.body_length_mm < d.geometry_mean.body_length_mm < d.geometry_plus_1sigma.body_length_mm
        assert d.geometry_minus_1sigma.ear_length_mm < d.geometry_mean.ear_length_mm < d.geometry_plus_1sigma.ear_length_mm


# ---------------------------------------------------------------------------
# 4. MultiGenomeData coupling, Feature DAG caching & Scale Registry
# ---------------------------------------------------------------------------


def test_rabbit_genome_coupling_and_dag_cache(tmp_path: Path):
    cache = DiskCache(tmp_path / "cache")
    seq = "ATG" + "GCT" * 30 + "TAA"

    g_wt = make_multi_genome(
        "oryctolagus_wt",
        [
            make_genome(
                "chr4",
                seq,
                annotations=[
                    make_annotation("HMGA2", "cds", 0, 60, name="HMGA2", qualifiers={"gene": "HMGA2", "allele": "wt"})
                ],
            )
        ],
    )
    g_mut = make_multi_genome(
        "oryctolagus_mut",
        [
            make_genome(
                "chr4",
                seq,
                annotations=[
                    make_annotation("HMGA2_dw", "cds", 0, 60, name="HMGA2_dw", qualifiers={"gene": "HMGA2", "allele": "dw/+"}),
                    make_annotation("TYR_him", "cds", 60, len(seq), name="TYR_him", qualifiers={"gene": "TYR", "note": "Himalayan c^h/c^h"}),
                ],
            )
        ],
    )

    inferred, prov = extract_rabbit_loci_from_genome(g_mut)
    assert inferred["HMGA2"] == "dw_het"
    assert inferred["TYR"] == "himalayan"
    assert len(prov) == 2

    calls = {"n": 0}

    def make_dag(mg, age=48.0):
        gf = Feature(
            name="genome",
            kind="genome",
            compute=lambda _p, _u: Result(value=mg, uncertainty=0.0, fidelity="exact"),
            params={"name": mg.name},
        )
        of = rabbit_organism_feature("scale/organism", sex="female", age_months=age, genome_feature=gf)
        orig_compute = of._compute

        def wrapped(p, up):
            calls["n"] += 1
            return orig_compute(p, up)

        return Feature(name=of.name, kind="organism", compute=wrapped, inputs=of.inputs, params=of.params)

    r1 = make_dag(g_wt).evaluate(cache=cache)
    r2 = make_dag(g_wt).evaluate(cache=cache)  # cache hit
    r3 = make_dag(g_mut).evaluate(cache=cache)  # invalidated by genome change!

    assert calls["n"] == 2
    assert isinstance(r1.value, RabbitOrganismData)
    assert r2.value.body_mass_g.mean == pytest.approx(r1.value.body_mass_g.mean)
    assert r3.value.body_mass_g.mean < r1.value.body_mass_g.mean * 0.65
    assert r3.value.genotype_dict()["TYR"] == "himalayan"

    # UncertaintySignals present in Result.meta
    sigs = r3.meta[SIGNALS_META_KEY]
    kinds = {s["kind"] for s in sigs}
    assert SignalKind.ENVIRONMENTAL_VARIANCE.value in kinds
    assert SignalKind.GENETIC_EFFECT_UNCERTAINTY.value in kinds
    assert SignalKind.ENSEMBLE_DISAGREEMENT.value in kinds
    assert SignalKind.MODEL_SCOPE_CAVEAT.value in kinds


def test_scale_registry_and_session_rabbit(tmp_path: Path):
    assert "rabbit" in SCALE_MODELS["organism"]
    assert "mouse" in SCALE_MODELS["organism"]

    parsed = parse_rabbit_organism_context("male, 96mo, high_energy_diet, HMGA2=dw_het, TYR=himalayan")
    assert parsed == {
        "sex": "male",
        "age_months": 96.0,
        "environment": "high_energy_diet",
        "genotype": {"HMGA2": "dw_het", "TYR": "himalayan"},
    }

    doc = DesignDocument(
        name="RabbitScaleTest",
        target=Target(name="gb1", sequence="MTYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNGVDGEWTYDDATKTFTVTE"),
        scales=ScalesSpec(
            organism=ScaleLevelSpec(
                model="rabbit",
                context="female, 48mo, standard_pellet_hay, TYR=himalayan, EAR_CARRIAGE=full_lop",
            )
        ),
    )
    session = DesignSession(doc, cache=DiskCache(tmp_path / "c"), registry=BackendRegistry(tmp_path))
    run = session.execute(["scale/organism"])
    assert "scale/organism" in run.computed
    res = session.result("scale/organism")
    assert res is not None and isinstance(res.value, RabbitOrganismData)
    assert res.value.genotype_dict()["TYR"] == "himalayan"
    assert res.value.genotype_dict()["EAR_CARRIAGE"] == "full_lop"


# ---------------------------------------------------------------------------
# 5. HTTP & Python API endpoints for species="rabbit" (and mouse default)
# ---------------------------------------------------------------------------


def test_organism_api_rabbit_and_http(tmp_path: Path):
    meta_default = organism_meta()
    assert meta_default["species_id"] == "mouse"

    meta_rabbit = organism_meta(species="rabbit")
    assert meta_rabbit["species_id"] == "rabbit"
    assert meta_rabbit["species"] == "Oryctolagus cuniculus"
    assert meta_rabbit["age_range"]["max"] == 120.0
    assert meta_rabbit["age_range"]["default"] == 48.0
    assert len(meta_rabbit["loci"]) == len(RABBIT_LOCI)

    run_res = run_organism_query(
        {
            "species": "rabbit",
            "sex": "female",
            "age_months": 48.0,
            "environment": "standard_pellet_hay",
            "genotype": {"HMGA2": "dw_het", "TYR": "himalayan"},
            "n_samples": 100,
        }
    )
    assert run_res["species_id"] == "rabbit"
    assert run_res["species"] == "Oryctolagus cuniculus"
    assert run_res["genotype"]["HMGA2"] == "dw_het"
    assert run_res["genotype"]["TYR"] == "himalayan"
    assert len(run_res["uncertainty_signals"]) >= 4

    # Live HTTP server check
    doc = DesignDocument(
        name="RabbitHTTPTest",
        target=Target(name="gb1", sequence="MTYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNGVDGEWTYDDATKTFTVTE"),
    )
    ws = Workspace(
        DesignSession(doc, cache=DiskCache(tmp_path / "cache"), registry=BackendRegistry(tmp_path)),
        None,
        tmp_path,
    )
    srv = HTTPServer(("127.0.0.1", 0), make_handler(ws))
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/organism/meta?species=rabbit") as resp:
            meta_http = json.loads(resp.read().decode())
            assert meta_http["species_id"] == "rabbit"
            assert meta_http["age_range"]["default"] == 48.0

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/organism/run",
            data=json.dumps(
                {
                    "species": "rabbit",
                    "sex": "male",
                    "age_months": 48.0,
                    "genotype": {"MSTN": "hom_lof", "EAR_CARRIAGE": "half_lop"},
                }
            ).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            body = json.loads(resp.read().decode())
            assert body["ok"] is True
            assert body["result"]["species_id"] == "rabbit"
            assert body["result"]["measurements"]["body_mass_g"]["mean"] > 4500.0

        # Lethal dw/dw returns 400
        bad_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/organism/run",
            data=json.dumps({"species": "rabbit", "genotype": {"HMGA2": "dw/dw"}}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(bad_req)
        assert exc_info.value.code == 400
    finally:
        srv.shutdown()

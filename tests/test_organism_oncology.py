"""Tests for the educational in-silico computational oncology & PK/PD layer."""

from __future__ import annotations

import json
import tempfile
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest

from fabricabio.design.document import DesignDocument
from fabricabio.design.session import DesignSession
from fabricabio.features.genome_index import GenomeIndexManager
from fabricabio.features.organism_oncology import (
    ANATOMY_ORGAN_IDS,
    CANCER_PRESETS,
    DRUG_PRESETS,
    MATCHED_DRUG_FOR_CANCER,
    SUPPORTED_SPECIES,
    build_species_context,
    oncology_presets,
    scale_pk,
    simulate_oncology,
)
from fabricabio.gui.server import Workspace, make_handler

DRIVERS = {"EGFR", "BRAF", "KRAS", "TP53", "EZH2", "BCL2"}


@pytest.fixture(scope="module")
def contexts():
    return {sp: build_species_context(sp) for sp in SUPPORTED_SPECIES}


def _mismatch_drug(cancer_id: str) -> str:
    drivers = set(CANCER_PRESETS[cancer_id].drivers)
    for did, d in DRUG_PRESETS.items():
        if did in ("none", "cytotoxic_chemo"):
            continue
        if not (set(d.targets) & drivers):
            return did
    raise AssertionError("no mismatched drug")


def test_presets_cover_organs_and_drivers(contexts):
    assert len(CANCER_PRESETS) >= 5
    for c in CANCER_PRESETS.values():
        assert c.target_organ in ANATOMY_ORGAN_IDS
        for sp in SUPPORTED_SPECIES:
            assert c.target_organ in contexts[sp].organs
    for did in ("egfr_tki", "braf_inhibitor", "kras_g12c_inhibitor", "bcl2_inhibitor",
                "ezh2_inhibitor", "cytotoxic_chemo", "none"):
        assert did in DRUG_PRESETS
    for sp in SUPPORTED_SPECIES:
        p = oncology_presets(sp, context=contexts[sp])
        assert p["species"] == sp
        assert len(p["cancer_presets"]) == len(CANCER_PRESETS)
        assert "educational" in p["scope_caveat"].lower()
        assert p["allometric_exponents"] == {
            "clearance": 0.75, "volume_of_distribution": 1.0, "half_life": 0.25
        }


@pytest.mark.parametrize("species", SUPPORTED_SPECIES)
@pytest.mark.parametrize("cancer_id", sorted(CANCER_PRESETS))
def test_grid_species_cancer_drugs(contexts, species, cancer_id):
    ctx = contexts[species]
    runs = {}
    for drug_id in DRUG_PRESETS:
        r = simulate_oncology(
            {"species": species, "cancer_id": cancer_id, "drug_id": drug_id}, context=ctx
        )
        runs[drug_id] = r
        s = r["summary"]
        assert r["species"] == species
        assert s["recist_category"] in ("CR", "PR", "SD", "PD")
        assert "RECIST-like" in s["recist_note"]
        assert len(r["series"]) >= 6
        for key in ("day", "total_volume_mm3", "sensitive_volume_mm3", "resistant_volume_mm3",
                    "plasma_conc_uM", "immune_activity", "tumor_diameter_mm", "burden_fraction"):
            assert key in r["series"][0]
        for p in r["series"]:
            assert p["total_volume_mm3"] >= 0
            assert np.isfinite(p["total_volume_mm3"])
        assert r["untreated"] is not None
        assert "educational" in r["scope_caveat"].lower()
        json.dumps(r)  # serializable

    untreated = runs["none"]["summary"]
    matched_id = MATCHED_DRUG_FOR_CANCER[cancer_id]
    matched = runs[matched_id]["summary"]
    mismatch = runs[_mismatch_drug(cancer_id)]["summary"]
    # Matched therapy / comparator reduces final burden more than untreated and off-target drug
    assert matched["final_volume_mm3"] < untreated["final_volume_mm3"]
    assert matched["final_volume_mm3"] < mismatch["final_volume_mm3"]
    if matched_id != "cytotoxic_chemo":
        assert matched["driver_match"] is True
    assert mismatch["driver_match"] is False
    assert runs["none"]["summary"]["cmax_uM"] == 0.0


def test_allometric_half_life_monotonicity():
    drug = DRUG_PRESETS["egfr_tki"]
    masses = [0.025, 4.0, 4.5, 70.0, 500.0]
    halves = [scale_pk(drug, m)["half_life_h"] for m in masses]
    assert halves == sorted(halves)
    # t1/2 ratio equals mass ratio ^ 0.25
    assert halves[-1] / halves[0] == pytest.approx((500.0 / 0.025) ** 0.25, rel=1e-6)
    cls = [scale_pk(drug, m)["cl_l_h"] for m in masses]
    assert cls[-1] / cls[0] == pytest.approx((500.0 / 0.025) ** 0.75, rel=1e-6)


def test_species_half_life_mouse_shorter_than_human_and_horse(contexts):
    hl = {}
    for sp in ("mouse", "human", "horse"):
        r = simulate_oncology(
            {"species": sp, "cancer_id": "nsclc_egfr", "drug_id": "egfr_tki"},
            context=contexts[sp],
        )
        hl[sp] = r["summary"]["half_life_h"]
    assert hl["mouse"] < hl["human"] < hl["horse"]


@pytest.mark.parametrize("species", SUPPORTED_SPECIES)
def test_resistant_subclone_outgrowth(contexts, species):
    base = {"species": species, "cancer_id": "melanoma_braf", "drug_id": "braf_inhibitor",
            "horizon_days": 150}
    treated = simulate_oncology({**base, "resistant_fraction": 0.05}, context=contexts[species])
    start_frac = treated["series"][0]["resistant_volume_mm3"] / treated["series"][0]["total_volume_mm3"]
    assert start_frac == pytest.approx(0.05, rel=1e-3)
    # Pre-existing resistant subclone expands as a share of the treated tumor
    assert treated["summary"]["resistant_fraction_final"] > start_frac + 0.05



def test_toxicity_flag(contexts):
    mtd = DRUG_PRESETS["egfr_tki"].mtd_mg_kg
    ok = simulate_oncology(
        {"species": "human", "cancer_id": "nsclc_egfr", "drug_id": "egfr_tki", "dose_mg_kg": mtd / 2},
        context=contexts["human"],
    )
    hi = simulate_oncology(
        {"species": "human", "cancer_id": "nsclc_egfr", "drug_id": "egfr_tki", "dose_mg_kg": mtd * 2},
        context=contexts["human"],
    )
    assert ok["summary"]["toxicity_warning"] is False
    assert hi["summary"]["toxicity_warning"] is True
    assert hi["summary"]["toxicity_ratio"] == pytest.approx(2.0)
    assert hi["summary"]["toxicity_flags"]


def test_combination_runs(contexts):
    r = simulate_oncology(
        {"species": "human", "cancer_id": "dlbcl_ezh2_bcl2",
         "drug_ids": ["bcl2_inhibitor", "ezh2_inhibitor"]},
        context=contexts["human"],
    )
    assert r["drug_ids"] == ["bcl2_inhibitor", "ezh2_inhibitor"]
    assert len(r["drugs"]) == 2
    assert r["summary"]["driver_match"] is True


@pytest.mark.parametrize("species", SUPPORTED_SPECIES)
def test_lesion_inside_organ_bounds(contexts, species):
    for cancer_id, c in CANCER_PRESETS.items():
        r = simulate_oncology(
            {"species": species, "cancer_id": cancer_id,
             "drug_id": MATCHED_DRUG_FOR_CANCER[cancer_id]},
            context=contexts[species],
        )
        L = r["lesion_3d"]
        assert L["target_organ"] == c.target_organ
        ctr = np.array(L["center_mm"])
        bmin = np.array(L["organ_bbox_min_mm"])
        bmax = np.array(L["organ_bbox_max_mm"])
        rr = max(L["baseline_radius_mm"], L["nadir_radius_mm"], L["final_radius_mm"]) * max(L["axes_ratio"])
        assert np.all(ctr - rr >= bmin - 1e-6)
        assert np.all(ctr + rr <= bmax + 1e-6)
        assert L["baseline_radius_mm"] > 0


def test_genome_presets_include_oncology_drivers():
    mgr = GenomeIndexManager(Path(tempfile.mkdtemp()))
    for sp in SUPPORTED_SPECIES:
        idx = mgr.get(sp)
        for gene in sorted(DRIVERS | {"CTNNB1"}):
            res = idx.search(gene)["results"]
            labels = {str(x.get("label", "")).upper() for x in res}
            expected = {"TP53": "TRP53"}.get(gene, gene) if sp == "mouse" else gene
            assert expected in labels, (sp, gene, labels)


def test_invalid_inputs(contexts):
    with pytest.raises(ValueError):
        simulate_oncology({"species": "dog"}, context=contexts["mouse"])
    with pytest.raises(ValueError):
        simulate_oncology({"species": "mouse", "cancer_id": "nope"}, context=contexts["mouse"])
    with pytest.raises(ValueError):
        simulate_oncology({"species": "mouse", "drug_id": "nope"}, context=contexts["mouse"])
    with pytest.raises(ValueError):
        simulate_oncology({"species": "mouse", "horizon_days": 2}, context=contexts["mouse"])
    with pytest.raises(ValueError):
        simulate_oncology({"species": "mouse", "resistant_fraction": 1.5}, context=contexts["mouse"])
    with pytest.raises(ValueError):
        simulate_oncology({"species": "mouse", "dose_mg_kg": "abc"}, context=contexts["mouse"])
    with pytest.raises(ValueError):
        oncology_presets("dog")


def test_oncology_http_api(tmp_path: Path):
    designs_dir = tmp_path / "designs"
    designs_dir.mkdir()
    doc = DesignDocument.load(Path(__file__).resolve().parent.parent / "designs" / "gb1_demo.json")
    session = DesignSession(doc)
    ws = Workspace(session, None, designs_dir)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(ws))
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        for sp in SUPPORTED_SPECIES:
            with urlopen(f"http://127.0.0.1:{port}/api/organism/oncology/presets?species={sp}", timeout=60) as resp:
                data = json.loads(resp.read().decode())
            assert data["ok"] is True
            assert data["result"]["species"] == sp
            assert len(data["result"]["drug_presets"]) == len(DRUG_PRESETS)

        req = Request(
            f"http://127.0.0.1:{port}/api/organism/oncology/simulate",
            data=json.dumps({"species": "human", "cancer_id": "nsclc_egfr", "drug_id": "egfr_tki",
                             "dose_mg_kg": 1.1, "dosing_interval_h": 24}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode())
        assert data["ok"] is True
        assert data["result"]["lesion_3d"]["target_organ"] == "lungs"
        assert data["result"]["summary"]["driver_match"] is True

        for path, payload, method in (
            ("/api/organism/oncology/presets?species=dog", None, "GET"),
            ("/api/organism/oncology/simulate", {"species": "human", "cancer_id": "bad"}, "POST"),
            ("/api/organism/oncology/simulate", {"species": "human", "horizon_days": "x"}, "POST"),
        ):
            if method == "GET":
                r = Request(f"http://127.0.0.1:{port}{path}")
            else:
                r = Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(payload).encode(),
                            headers={"Content-Type": "application/json"})
            with pytest.raises(HTTPError) as ei:
                urlopen(r, timeout=60)
            assert ei.value.code == 400
            err = json.loads(ei.value.read().decode())
            assert err.get("error")
    finally:
        srv.shutdown()
        srv.server_close()

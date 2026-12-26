"""Comprehensive tests for the 5 PhD-aligned computational oncology & systems-biology features.

Covers:
1. APL/EZH2 benchmark audit (E2F1 OE / SPI1 OE root cause & protocol reconciliation)
2. Pairwise drug-combination synergy matrix (Bliss, Loewe, HSA) & synthetic-lethality scanner
3. Mutation-family sweeps (EGFR & KRAS) & PROFILE-style multi-omics personalization
4. Adaptive resistance & single-cell plasticity Monte Carlo simulator
5. Cross-scale ddG -> Phenotype uncertainty propagation & SBML-qual / MaBoSS / GINsim interop
6. Live HTTP API endpoints for all 9 new routes
"""

from __future__ import annotations

import base64
import io
import json
import threading
import zipfile
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from fabricabio.backends.logical_base import parse_sbml_qual
from fabricabio.backends.logical_python import PythonLogicalBackend
from fabricabio.design.document import DesignDocument
from fabricabio.design.session import DesignSession
from fabricabio.features.logical import (
    APL_MODEL_RELATIVE_PATH,
    APL_PUBLISHED_REFERENCES,
    apl_background_inputs,
    logical_model_feature,
    perturbation_scan_feature,
    run_apl_benchmark_audit,
)
from fabricabio.features.logical_interop import (
    export_ginsim_zginml,
    export_maboss,
    export_model_bundle,
    export_sbml_qual,
    import_maboss_text,
    import_sbml_qual_text,
)
from fabricabio.features.oncology_research import (
    CURATED_SL_PANEL,
    compute_drug_synergy_matrix,
    run_ddg_phenotype_propagation,
    run_mutation_family_sweep,
    run_omics_personalization,
    run_plasticity_simulation,
    run_synthetic_lethality_scan,
)
from fabricabio.gui.server import Workspace, make_handler

REPO_ROOT = Path(__file__).resolve().parents[1]
APL_SBML = REPO_ROOT / APL_MODEL_RELATIVE_PATH


# ---------------------------------------------------------------------------
# 1. APL/EZH2 Benchmark Audit (E2F1 / SPI1)
# ---------------------------------------------------------------------------


def test_apl_benchmark_audit_reconciles_e2f1_spi1_discrepancy():
    audit = run_apl_benchmark_audit(APL_SBML, sample_count=800, seed=42)
    exc = audit["exclusive_protocol"]
    pub = audit["published_marginal_protocol"]

    # Exclusive protocol flags E2F1 OE and SPI1 OE as extra due to hybrid E2F1=1 & SPI1=1 states
    assert exc["exact_match_published"] is False
    assert exc["extra_blocking_differentiation"] == ["E2F1 OE"]
    assert exc["extra_blocking_proliferation"] == ["SPI1 OE"]
    assert exc["missing_blocking_differentiation"] == []
    assert exc["missing_blocking_proliferation"] == []

    # Published marginal protocol matches 100% (3/3 differentiation, 10/10 proliferation)
    assert pub["exact_match_published"] is True
    assert pub["extra_blocking_differentiation"] == []
    assert pub["missing_blocking_differentiation"] == []
    assert pub["extra_blocking_proliferation"] == []
    assert pub["missing_blocking_proliferation"] == []
    assert set(pub["blocking_differentiation"]) == set(
        APL_PUBLISHED_REFERENCES["plzf_ra2_blocking_differentiation"]
    )
    assert set(pub["blocking_proliferation"]) == set(
        APL_PUBLISHED_REFERENCES["plzf_ra2_blocking_proliferation"]
    )

    # Spotlight numbers confirm hybrid states
    e2f1_oe = audit["spotlight_perturbations"]["E2F1 OE"]
    spi1_oe = audit["spotlight_perturbations"]["SPI1 OE"]
    assert e2f1_oe["exclusive_differentiated_prob"] == 0.0
    assert e2f1_oe["exclusive_other_hybrid_prob"] > 0.5
    assert e2f1_oe["marginal_spi1_prob"] > 0.5
    assert spi1_oe["exclusive_proliferative_prob"] == 0.0
    assert spi1_oe["exclusive_other_hybrid_prob"] > 0.05
    assert spi1_oe["marginal_e2f1_prob"] > 0.05


def test_perturbation_scan_feature_supports_published_protocol():
    be = PythonLogicalBackend()
    mf = logical_model_feature("apl_m", APL_SBML, genetic_background="PLZF::RARA", ra_dose=2)

    scan_exc = perturbation_scan_feature(
        "scan_exc", mf, be, nodes=("E2F1", "SPI1"), modes=("OE",), sample_count=600, protocol="exclusive"
    ).evaluate().value
    by_exc = {e.label: e for e in scan_exc.entries}
    assert by_exc["E2F1 OE"].blocks_differentiation is True
    assert by_exc["SPI1 OE"].blocks_proliferation is True

    scan_pub = perturbation_scan_feature(
        "scan_pub", mf, be, nodes=("E2F1", "SPI1"), modes=("OE",), sample_count=600, protocol="published"
    ).evaluate().value
    by_pub = {e.label: e for e in scan_pub.entries}
    assert by_pub["E2F1 OE"].blocks_differentiation is False
    assert by_pub["SPI1 OE"].blocks_proliferation is False


# ---------------------------------------------------------------------------
# 2. Drug-Combination Synergy & Synthetic-Lethality Scanner
# ---------------------------------------------------------------------------


def test_drug_synergy_matrix_bliss_loewe_hsa():
    res = compute_drug_synergy_matrix({
        "cancer": "dlbcl_ezh2_bcl2",
        "drug_a": "bcl2_inhibitor",
        "drug_b": "ezh2_inhibitor",
        "species": "human",
        "grid_size": 5,
    })
    assert len(res["response_matrix"]) == 5
    assert len(res["bliss_matrix"]) == 5
    assert len(res["loewe_matrix"]) == 5
    assert len(res["hsa_matrix"]) == 5
    assert res["response_matrix"][0][0] == 0.0
    assert res["summary"]["classification"] in ("synergistic", "additive", "antagonistic")
    assert res["response_matrix"][4][4] >= res["response_matrix"][4][0]


def test_synthetic_lethality_curated_and_logical_network():
    cur = run_synthetic_lethality_scan({"mode": "curated_panel"})
    assert cur["n_pairs"] == len(CURATED_SL_PANEL)
    ids = {p["id"] for p in cur["pairs"]}
    assert {"mtap_prmt5", "prmt5_ras", "mmr_wrn", "cdk46_pi3k_mapk", "cin_kif18a"} <= ids
    # Sorted most negative (strongest SL) first
    scores = [p["sl_score"] for p in cur["pairs"]]
    assert scores == sorted(scores)
    assert scores[0] < -0.5

    log_sl = run_synthetic_lethality_scan({
        "mode": "logical_network",
        "nodes": ["EZH2", "PRC2", "USP37", "CDK2"],
        "sample_count": 300,
    })
    assert log_sl["n_pairs"] == 6  # C(4,2)
    for p in log_sl["pairs"]:
        assert abs(p["sl_score"] - round(p["viability_ab"] - p["viability_a"] * p["viability_b"], 3)) <= 0.002


# ---------------------------------------------------------------------------
# 3. Mutation-Family Sweeps & Multi-Omics Personalization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("family", ["EGFR", "KRAS"])
def test_mutation_family_sweeps(family: str):
    res = run_mutation_family_sweep({"family": family, "species": "human", "horizon_days": 45})
    assert res["family"] == family
    assert len(res["variants"]) == 6
    assert len(res["drugs"]) == 3
    for d in res["drugs"]:
        assert len(d["cells"]) == 6
        for c in d["cells"]:
            assert c["recist"] in ("CR", "PR", "SD", "PD")
            assert c["ec50_fold_shift"] > 0

    if family == "EGFR":
        by_drug = {d["drug_id"]: {c["variant"]: c for c in d["cells"]} for d in res["drugs"]}
        assert by_drug["egfr_tki"]["C797S"]["ec50_fold_shift"] > by_drug["egfr_masterkey"]["C797S"]["ec50_fold_shift"]
    else:
        by_drug = {d["drug_id"]: {c["variant"]: c for c in d["cells"]} for d in res["drugs"]}
        assert by_drug["kras_g12c_inhibitor"]["G12D"]["ec50_fold_shift"] > by_drug["pan_kras_inhibitor"]["G12D"]["ec50_fold_shift"]


def test_omics_personalization_cohorts_and_custom_csv():
    res = run_omics_personalization({"cohort": "pdac_kras_g12d", "sample_count": 400})
    assert res["selected"]["profile_id"] == "pdac_kras_g12d"
    assert res["selected"]["phenotypes"]["proliferation"] > 0.8
    assert len(res["cohort_comparison"]) == 5

    # Sensitive TP53-intact cohort should have much lower proliferation than PDAC
    sens = run_omics_personalization({"cohort": "tp53_intact_responder", "sample_count": 400})
    assert sens["selected"]["phenotypes"]["proliferation"] < res["selected"]["phenotypes"]["proliferation"]

    # Custom CSV parsing
    csv_text = "gene,zscore,mutation\nKRAS,2.2,GoF\nTP53,-2.0,LoF\nMYC,1.5,\n"
    cust = run_omics_personalization({"custom_csv": csv_text, "sample_count": 300})
    assert cust["selected"]["profile_id"] == "custom_profile"
    assert "KRAS OE" in cust["selected"]["mutations_applied"]
    assert "TP53 KO" in cust["selected"]["mutations_applied"]


# ---------------------------------------------------------------------------
# 4. Adaptive Resistance & Single-Cell Plasticity
# ---------------------------------------------------------------------------


def test_plasticity_simulation_deterministic_and_physically_consistent():
    r1 = run_plasticity_simulation({"drug": "braf_inhibitor", "n_cells": 200, "seed": 123})
    r2 = run_plasticity_simulation({"drug": "braf_inhibitor", "n_cells": 200, "seed": 123})
    assert r1 == r2  # deterministic seed

    tr = r1["trajectories"]
    for s, d, a in zip(tr["sensitive_fraction"], tr["dtp_fraction"], tr["adapted_fraction"], strict=True):
        assert abs((s + d + a) - 1.0) < 0.01
    assert r1["dose_response"]["ic50_fold_shift"] > 1.0
    assert r1["summary"]["peak_shannon_entropy"] > 0.0
    assert len(r1["histograms"]["baseline"]) == 12


# ---------------------------------------------------------------------------
# 5. Cross-Scale ddG -> Phenotype & SBML-qual / MaBoSS / GINsim Interop
# ---------------------------------------------------------------------------


def test_ddg_phenotype_uncertainty_propagation():
    res = run_ddg_phenotype_propagation({
        "ddg_kcal": 1.5,
        "ddg_sigma": 0.6,
        "n_draws": 40,
        "species": "human",
        "include_logical": True,
    })
    assert res["boltzmann_kd_ratio"]["p05"] < res["boltzmann_kd_ratio"]["median"] < res["boltzmann_kd_ratio"]["p95"]
    pk = res["organism_pkpd"]
    assert len(pk["days"]) == len(pk["volume_median"])
    assert all(p05 <= med <= p95 for p05, med, p95 in zip(pk["volume_p05"], pk["volume_median"], pk["volume_p95"], strict=True))
    assert abs(sum(pk["recist_probabilities"].values()) - 1.0) < 0.02
    assert res["logical_network"] is not None
    lp = res["logical_network"]["proliferative"]
    assert lp["p05"] <= lp["median"] <= lp["p95"]


def test_sbml_maboss_ginsim_round_trip_interop():
    m = parse_sbml_qual(APL_SBML)
    be = PythonLogicalBackend()
    inp = apl_background_inputs("PLZF::RARA", 2)
    base_att = be.find_attractors(m, inputs=inp)

    # SBML-qual round-trip
    xml = export_sbml_qual(m)
    m_sbml = import_sbml_qual_text(xml, model_id="apl_rt")
    att_sbml = be.find_attractors(m_sbml, inputs=inp)
    assert len(m_sbml.species) == len(m.species)
    assert att_sbml.n_fixed_points == base_att.n_fixed_points

    # MaBoSS round-trip
    mb = export_maboss(m, inputs=inp, output_nodes=("E2F1", "SPI1", "CDKN1A"))
    m_mb, cfg = import_maboss_text(mb["bnd"], mb["cfg"], model_id="apl_mb")
    att_mb = be.find_attractors(m_mb)
    assert att_mb.n_fixed_points == base_att.n_fixed_points
    assert set(cfg["output_nodes"]) == {"E2F1", "SPI1", "CDKN1A"}

    # GINsim .zginml export
    zbytes = export_ginsim_zginml(m)
    with zipfile.ZipFile(io.BytesIO(zbytes), "r") as zf:
        assert "regulatoryGraph.ginml" in zf.namelist()
        xml_in = zf.read("regulatoryGraph.ginml").decode("utf-8")
        assert "EZH2" in xml_in and "SPI1" in xml_in

    # Bundle helper
    bundle = export_model_bundle(m, "zginml")
    assert len(base64.b64decode(bundle["base64"])) == len(zbytes)


# ---------------------------------------------------------------------------
# 6. HTTP API Endpoints
# ---------------------------------------------------------------------------


def test_phd_oncology_http_endpoints(tmp_path: Path):
    designs_dir = tmp_path / "designs"
    designs_dir.mkdir()
    doc = DesignDocument.load(REPO_ROOT / "designs" / "gb1_demo.json")
    ws = Workspace(DesignSession(doc), None, designs_dir)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(ws))
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"

    def _call(path: str, payload: dict | None = None) -> dict:
        if payload is None:
            req = Request(f"{base}{path}")
        else:
            req = Request(
                f"{base}{path}",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
        with urlopen(req, timeout=60) as resp:
            return json.loads(resp.read().decode("utf-8"))

    try:
        r_syn = _call("/api/oncology/synergy", {"cancer": "nsclc_egfr", "drug_a": "egfr_tki", "drug_b": "cytotoxic_chemo", "grid_size": 4})
        assert r_syn["ok"] is True and len(r_syn["result"]["bliss_matrix"]) == 4

        r_sl = _call("/api/oncology/synthetic-lethality", {"mode": "curated_panel"})
        assert r_sl["ok"] is True and r_sl["result"]["n_pairs"] == len(CURATED_SL_PANEL)

        r_mut = _call("/api/oncology/mutation-sweep", {"family": "KRAS", "horizon_days": 30})
        assert r_mut["ok"] is True and r_mut["result"]["family"] == "KRAS"

        r_om = _call("/api/oncology/personalize", {"cohort": "melanoma_braf_v600e", "sample_count": 300})
        assert r_om["ok"] is True and r_om["result"]["selected"]["profile_id"] == "melanoma_braf_v600e"

        r_pl = _call("/api/oncology/plasticity", {"drug": "braf_inhibitor", "n_cells": 150})
        assert r_pl["ok"] is True and r_pl["result"]["n_cells"] == 150

        r_ddg = _call("/api/oncology/ddg-propagate", {"ddg_kcal": 1.2, "ddg_sigma": 0.4, "n_draws": 25, "include_logical": False})
        assert r_ddg["ok"] is True and r_ddg["result"]["boltzmann_kd_ratio"]["median"] > 1.0

        r_exp = _call("/api/logical/interop/export", {"model": "pancancer", "format": "maboss"})
        assert r_exp["ok"] is True and "Node Proliferation" in r_exp["result"]["bnd"]

        r_imp = _call("/api/logical/interop/import", {"format": "maboss", "bnd": r_exp["result"]["bnd"], "cfg": r_exp["result"]["cfg"]})
        assert r_imp["ok"] is True and r_imp["result"]["n_species"] == 15

        r_aud = _call("/api/logical/apl-audit?sample_count=400")
        assert r_aud["ok"] is True and r_aud["result"]["published_marginal_protocol"]["exact_match_published"] is True

        # Invalid input returns HTTP 400
        with pytest.raises(HTTPError) as ei:
            _call("/api/oncology/mutation-sweep", {"family": "INVALID_FAMILY"})
        assert ei.value.code == 400
    finally:
        srv.shutdown()
        srv.server_close()

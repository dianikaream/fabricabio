"""Unit and integration tests for Milestone 6 (APL logical network case study)."""

from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path

import pytest

from fabricabio.backends.logical_base import (
    LogicalPerturbation,
    compile_perturbed_rules,
    parse_sbml_qual,
)
from fabricabio.backends.logical_colomoto import ColomotoLogicalBackend, toolchain_status
from fabricabio.backends.logical_python import PythonLogicalBackend
from fabricabio.design.document import SCALE_MODELS, DesignDocument, ScaleLevelSpec
from fabricabio.design.registry import BackendRegistry
from fabricabio.design.session import DesignSession
from fabricabio.engine import DiskCache, Feature, Result
from fabricabio.features.logical import (
    APL_MODEL_RELATIVE_PATH,
    APL_PUBLISHED_REFERENCES,
    attractor_search_feature,
    classify_apl_phenotype,
    ezh2_comparison_feature,
    logical_model_feature,
    logical_uncertainty_feature,
    molecular_to_logical_feature,
    perturbation_scan_feature,
    ra_dose_scenario_feature,
)
from fabricabio.features.metabolic import enzyme_activity_feature
from fabricabio.features.stability import StabilityData
from fabricabio.fidelity.signals import SIGNALS_META_KEY
from fabricabio.gui.server import Workspace, make_server

REPO_ROOT = Path(__file__).resolve().parent.parent
APL_SBML = REPO_ROOT / APL_MODEL_RELATIVE_PATH


def _stability_node(name: str, ddg: float, sigma: float) -> Feature:
    def compute(params, upstream):
        return Result(
            value=StabilityData(
                mutations=("test",),
                ddg_kcal=float(params["ddg"]),
                sigma_kcal=float(params["sigma"]),
                sampling_sigma_kcal=float(params["sigma"]),
                model_sigma_kcal=None,
                raw_ddg=float(params["ddg"]),
                calibrated=True,
                estimator="test",
            ),
            uncertainty=min(1.0, float(params["sigma"]) / 3.0),
            fidelity="test",
        )

    return Feature(
        name=name,
        kind="stability",
        compute=compute,
        params={"ddg": ddg, "sigma": sigma},
        inputs=[],
        version="1",
    )


def test_parse_sbml_qual_apl_structure() -> None:
    model = parse_sbml_qual(APL_SBML)
    assert len(model.species) == 36
    assert set(model.input_nodes) == {"RA", "PML_RARAg", "PLZF_RARAg"}
    assert model.multivalued_nodes == ("RA",)
    assert model.species_map["RA"].max_level == 2
    assert len(model.boolean_nodes) == 37  # RA splits into RA_b1, RA_b2
    # Monotonicity filter rejects RA_b1=0, RA_b2=1
    assert model.is_valid_boolean_state({"RA_b1": 0, "RA_b2": 0})
    assert model.is_valid_boolean_state({"RA_b1": 1, "RA_b2": 0})
    assert model.is_valid_boolean_state({"RA_b1": 1, "RA_b2": 1})
    assert not model.is_valid_boolean_state({"RA_b1": 0, "RA_b2": 1})
    # Edgetic perturbation modifies PRC2 rule without fixing EZH2 globally
    ctx = compile_perturbed_rules(
        model,
        perturbations=(LogicalPerturbation(node="EZH2", mode="edgetic", target="PRC2", value=0),),
    )
    assert ctx.rules["EZH2"] != "0"
    assert "0" in ctx.rules["PRC2"] and "EZH2" not in ctx.rules["PRC2"]


def test_python_backend_exact_fixed_points_match_published() -> None:
    model = parse_sbml_qual(APL_SBML)
    be = PythonLogicalBackend()
    att_none = be.find_attractors(model)
    att_edg = be.find_attractors(
        model,
        perturbations=(LogicalPerturbation(node="EZH2", mode="edgetic", target="PRC2", value=0),),
    )
    att_ko = be.find_attractors(model, perturbations=(LogicalPerturbation(node="EZH2", mode="KO"),))
    assert att_none.n_fixed_points == 21
    assert att_edg.n_fixed_points == 21
    assert att_ko.n_fixed_points == 12


def test_python_backend_ctmc_stochastic_ezh2_ko() -> None:
    model = parse_sbml_qual(APL_SBML)
    be = PythonLogicalBackend()
    res = be.simulate_stochastic(
        model,
        inputs={"PML_RARAg": 0, "PLZF_RARAg": 1, "RA": 2},
        perturbations=(LogicalPerturbation(node="EZH2", mode="KO"),),
        output_nodes=("E2F1", "SPI1", "CDKN1A"),
        max_time=30.0,
        sample_count=50,
        seed=7,
    )
    assert res.backend_name == "python-ctmc"
    probs = res.state_prob_dict()
    assert abs(sum(probs.values()) - 1.0) < 1e-6
    # EZH2 KO eliminates E2F1 (proliferative) attractor
    assert all("E2F1" not in k for k, p in probs.items() if p > 0)


@pytest.mark.skipif(
    not ColomotoLogicalBackend.is_available(), reason="mpbn/cmaboss not installed"
)
def test_colomoto_backend_exact_attractors_and_9_scenarios() -> None:
    be = ColomotoLogicalBackend(threads=2)
    ra_f = ra_dose_scenario_feature(
        "ra_sweep", APL_SBML, be, max_time=30.0, sample_count=2000, seed=42
    )
    data = ra_f.evaluate().value
    assert len(data.entries) == 9
    for entry in data.entries:
        pub = APL_PUBLISHED_REFERENCES["scenario_attractors"][
            (entry.genetic_background, entry.ra_dose)
        ]
        assert entry.n_fixed_points == pub["n_fixed_points"]
        assert entry.phenotypes == pub["phenotypes"]
        assert not entry.cyclic_attractors


def test_genetic_background_dag_invalidation_and_disk_cache(tmp_path: Path) -> None:
    cache = DiskCache(tmp_path / "cache")
    be = PythonLogicalBackend()

    # Build PML::RARA RA=2 -> 1 fixed point (differentiated)
    m_pml = logical_model_feature("apl_model", APL_SBML, genetic_background="PML::RARA", ra_dose=2)
    a_pml = attractor_search_feature("apl_att", m_pml, be)
    r1 = a_pml.evaluate(cache)
    assert r1.value.attractors.n_fixed_points == 1
    assert r1.value.fixed_point_phenotypes == ("differentiated",)

    # Switching genetic background to PLZF::RARA invalidates downstream cache key -> 2 FPs
    m_plzf = logical_model_feature(
        "apl_model", APL_SBML, genetic_background="PLZF::RARA", ra_dose=2
    )
    a_plzf = attractor_search_feature("apl_att", m_plzf, be)
    assert a_pml.key() != a_plzf.key()
    r2 = a_plzf.evaluate(cache)
    assert r2.value.attractors.n_fixed_points == 2
    assert r2.value.fixed_point_phenotypes == ("differentiated", "proliferative")

    # DiskCache hit on identical graph without re-running backend
    class _SpyBackend:
        name = be.name
        supports_exact_attractors = True
        supports_stochastic = True
        calls = 0

        def find_attractors(self, *args, **kwargs):
            self.calls += 1
            return be.find_attractors(*args, **kwargs)

        def simulate_stochastic(self, *args, **kwargs):
            self.calls += 1
            return be.simulate_stochastic(*args, **kwargs)

    spy = _SpyBackend()
    m_plzf2 = logical_model_feature(
        "apl_model", APL_SBML, genetic_background="PLZF::RARA", ra_dose=2
    )
    a_plzf2 = attractor_search_feature("apl_att", m_plzf2, spy)
    r3 = a_plzf2.evaluate(cache)
    assert spy.calls == 0
    assert r3.value.attractors.n_fixed_points == 2


@pytest.mark.skipif(
    not ColomotoLogicalBackend.is_available(), reason="mpbn/cmaboss not installed"
)
def test_ezh2_canonical_vs_noncanonical_comparison() -> None:
    be = ColomotoLogicalBackend(threads=2)
    f = ezh2_comparison_feature(
        "ezh2_cmp",
        APL_SBML,
        be,
        background="PLZF::RARA",
        ra_doses=(2,),
        max_time=30.0,
        sample_count=2000,
        seed=42,
        rate_ensemble_size=4,
    )
    res = f.evaluate()
    data = res.value
    assert data.matches_published_conclusion is True
    by_v = {v.variant: v for v in data.variants}
    assert by_v["no_perturbation"].global_fixed_points == 21
    assert by_v["ezh2_canonical_edgetic"].global_fixed_points == 21
    assert by_v["ezh2_ko"].global_fixed_points == 12
    assert by_v["ezh2_canonical_edgetic"].proliferative_prob > 0.05
    assert by_v["ezh2_ko"].proliferative_prob == 0.0
    assert SIGNALS_META_KEY in res.meta


@pytest.mark.skipif(
    not ColomotoLogicalBackend.is_available(), reason="mpbn/cmaboss not installed"
)
def test_logical_uncertainty_and_perturbation_scan() -> None:
    be = ColomotoLogicalBackend(threads=2)
    mf = logical_model_feature("plzf_ra2", APL_SBML, genetic_background="PLZF::RARA", ra_dose=2)

    unc_res = logical_uncertainty_feature(
        "unc",
        mf,
        be,
        rate_ensemble_size=6,
        rate_log10_sigma=0.4,
        sample_count=1000,
        seed=42,
    ).evaluate()
    u = unc_res.value
    assert u.update_scheme_agreement is True
    assert u.asynchronous_fixed_points == 2
    assert u.prolif_ci95[0] <= u.prolif_mean <= u.prolif_ci95[1]
    assert len(unc_res.meta[SIGNALS_META_KEY]) == 2

    scan_res = perturbation_scan_feature(
        "scan", mf, be, nodes=("EZH2", "SPI1"), modes=("KO",), sample_count=1000, seed=42
    ).evaluate()
    by_lbl = {e.label: e for e in scan_res.value.entries}
    assert by_lbl["EZH2 KO"].blocks_proliferation
    assert by_lbl["SPI1 KO"].blocks_differentiation


@pytest.mark.skipif(
    not ColomotoLogicalBackend.is_available(), reason="mpbn/cmaboss not installed"
)
def test_cross_scale_molecular_to_logical_bridge() -> None:
    be = ColomotoLogicalBackend(threads=2)
    mf = logical_model_feature("plzf_ra2", APL_SBML, genetic_background="PLZF::RARA", ra_dose=2)

    # 1. StabilityData (strongly destabilized EZH2 -> low proliferative probability)
    stab_wt = _stability_node("ezh2_wt", ddg=0.0, sigma=0.5)
    stab_mut = _stability_node("ezh2_destab", ddg=8.5, sigma=1.0)
    r_wt = molecular_to_logical_feature(
        "cs_wt", mf, stab_wt, be, target_node="EZH2", n_draws=8, sample_count=500, seed=42
    ).evaluate()
    r_mut = molecular_to_logical_feature(
        "cs_mut", mf, stab_mut, be, target_node="EZH2", n_draws=8, sample_count=500, seed=42
    ).evaluate()
    assert r_mut.value.folded_fraction_mean < 0.05
    assert r_mut.value.prolif_mean < r_wt.value.prolif_mean
    assert len(r_mut.meta[SIGNALS_META_KEY]) == 2

    # 2. EnzymeActivityData (activity=0.0 -> hard KO -> 0% proliferative)
    act_ko = enzyme_activity_feature("ezh2_act_ko", activity=0.0, sigma=0.0)
    r_act = molecular_to_logical_feature(
        "cs_act", mf, act_ko, be, target_node="EZH2", n_draws=4, sample_count=500, seed=42
    ).evaluate()
    assert r_act.value.prolif_mean == 0.0


def test_scale_registry_and_web_api_logical_endpoints(tmp_path: Path) -> None:
    assert "logical" in SCALE_MODELS["cell"]
    reg = BackendRegistry(root=REPO_ROOT)
    assert ("cell", "logical") in reg.scale_builders
    spec = ScaleLevelSpec(model="logical", context="PLZF::RARA:2")
    doc = DesignDocument.load(REPO_ROOT / "designs" / "gb1_demo.json")
    feat, inputs = reg.scale_feature("cell", doc, spec, {})
    assert feat.name == "scale/cell"
    assert inputs == []

    # Spin up local web server and exercise /api/logical/meta and /api/logical/run
    session = DesignSession(doc, reg, cache=DiskCache(tmp_path / "cache"))
    ws = Workspace(session, REPO_ROOT / "designs" / "gb1_demo.json", REPO_ROOT / "designs")
    srv = make_server(ws, host="127.0.0.1", port=0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/logical/meta") as resp:
            meta = json.loads(resp.read().decode())
        assert meta["n_species"] == 36
        assert "EZH2" in meta["species"]
        assert "PLZF::RARA" in meta["backgrounds"]

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/logical/run",
            data=json.dumps(
                {
                    "background": "PLZF::RARA",
                    "ra_dose": 2,
                    "preset": "ezh2_ko",
                    "rate_ensemble_size": 4,
                    "sample_count": 500,
                    "wait": True,
                }
            ).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            out = json.loads(resp.read().decode())
        assert out["ok"] is True
        assert out["job"]["status"] == "completed"
        assert out["result"]["attractors"]["n_fixed_points"] == 1
        assert out["result"]["stochastic"]["baseline_proliferative"] == 0.0
        assert out["result"]["published_comparison"]["matches_published"] is True
    finally:
        srv.shutdown()
        srv.server_close()
        ws.jobs.shutdown()


def test_toolchain_status_and_phenotype_classifier() -> None:
    st = toolchain_status()
    assert isinstance(st, dict)
    assert "mpbn" in st and "cmaboss" in st
    assert classify_apl_phenotype({"E2F1": 1, "SPI1": 0, "CDKN1A": 0}) == "proliferative"
    assert classify_apl_phenotype({"E2F1": 0, "SPI1": 1, "CDKN1A": 1}) == "differentiated"
    assert classify_apl_phenotype({"E2F1": 0, "SPI1": 0, "CDKN1A": 1}) == "arrested"

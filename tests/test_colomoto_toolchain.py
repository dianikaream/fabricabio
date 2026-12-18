"""Tests for the full CoLoMoTo toolchain (GINsim, bioLQM, MaBoSS, cmaboss, mpbn)."""

from __future__ import annotations

import importlib.util
import json
import shutil
import threading
import urllib.request
from pathlib import Path

import pytest

from fabricabio.backends.logical_base import (
    LogicalModelData,
    LogicalPerturbation,
    LogicalSpecies,
    load_logical_model,
    parse_sbml_qual,
)
from fabricabio.backends.logical_colomoto import (
    ColomotoLogicalBackend,
    colomoto_toolchain_status,
    convert_logical_model,
    default_logical_backend,
    export_to_maboss,
    load_zginml,
)
from fabricabio.backends.logical_python import PythonLogicalBackend
from fabricabio.design.document import DesignDocument
from fabricabio.design.registry import BackendRegistry
from fabricabio.design.session import DesignSession
from fabricabio.engine import DiskCache
from fabricabio.features.logical import (
    APL_BACKGROUNDS,
    APL_MODEL_RELATIVE_PATH,
    apl_gmp_initial_state,
)
from fabricabio.gui.server import Workspace, make_server

REPO_ROOT = Path(__file__).resolve().parent.parent
APL_SBML = REPO_ROOT / APL_MODEL_RELATIVE_PATH
APL_ZGINML = APL_SBML.with_suffix(".zginml")

_STATUS = colomoto_toolchain_status()
_HAS_FULL_COLOMOTO = bool(_STATUS["full_colomoto_ready"])


def test_toolchain_status_structure_and_live_versions() -> None:
    st = colomoto_toolchain_status()
    for key in (
        "java",
        "ginsim",
        "biolqm",
        "maboss",
        "cmaboss",
        "mpbn",
        "clingo",
        "full_colomoto_ready",
        "versions",
        "paths",
    ):
        assert key in st
    assert isinstance(st["versions"], dict)
    if _HAS_FULL_COLOMOTO:
        assert st["java"] is True
        assert st["ginsim"] is True
        assert st["biolqm"] is True
        assert st["maboss"] is True
        assert st["cmaboss"] is True
        assert st["mpbn"] is True
        for k in ("java", "ginsim", "biolqm", "maboss", "maboss_cli", "cmaboss", "mpbn"):
            assert st["versions"][k], f"Expected non-empty version for {k}"


def test_graceful_degradation_when_tools_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)

    st = colomoto_toolchain_status()
    assert st["java"] is False
    assert st["ginsim"] is False
    assert st["biolqm"] is False
    assert st["maboss"] is False
    assert st["cmaboss"] is False
    assert st["mpbn"] is False
    assert st["full_colomoto_ready"] is False
    assert ColomotoLogicalBackend.is_available() is False
    assert isinstance(default_logical_backend(), PythonLogicalBackend)

    with pytest.raises(RuntimeError, match="GINsim and bioLQM require"):
        load_zginml(APL_ZGINML)


def test_backend_engine_validation() -> None:
    with pytest.raises(ValueError, match="engine must be"):
        ColomotoLogicalBackend(engine="invalid")
    with pytest.raises(ValueError, match="stochastic_engine must be"):
        ColomotoLogicalBackend(stochastic_engine="invalid")


@pytest.mark.skipif(not _HAS_FULL_COLOMOTO, reason="Full CoLoMoTo toolchain not installed")
def test_load_zginml_and_convert_formats(tmp_path: Path) -> None:
    assert APL_ZGINML.is_file()
    zmodel = load_zginml(APL_ZGINML)
    smodel = parse_sbml_qual(APL_SBML)

    assert len(zmodel.species) == len(smodel.species) == 36
    assert zmodel.source_path == str(APL_ZGINML)
    assert dict(zmodel.metadata)["loaded_via"] == "ginsim+biolqm"

    # load_logical_model auto-dispatches .zginml and .sbml
    via_dispatch = load_logical_model(APL_ZGINML)
    assert len(via_dispatch.species) == 36

    # bioLQM format conversions: .zginml -> .sbml, .bnet, and MaBoSS
    out_sbml = convert_logical_model(APL_ZGINML, tmp_path / "apl_rt.sbml")
    assert out_sbml.is_file() and out_sbml.stat().st_size > 1000
    rt_model = parse_sbml_qual(out_sbml)
    assert len(rt_model.species) == 36

    out_bnet = convert_logical_model(APL_ZGINML, tmp_path / "apl_rt.bnet")
    assert out_bnet.is_file() and out_bnet.stat().st_size > 200

    mb_sim = export_to_maboss(
        APL_ZGINML,
        inputs={**APL_BACKGROUNDS["PLZF::RARA"], "RA": 2},
    )
    assert "E2F1" in mb_sim.network and "SPI1" in mb_sim.network


@pytest.mark.skipif(not _HAS_FULL_COLOMOTO, reason="Full CoLoMoTo toolchain not installed")
def test_biolqm_vs_mpbn_exact_agreement_on_apl() -> None:
    zmodel = load_zginml(APL_ZGINML)
    smodel = parse_sbml_qual(APL_SBML)

    be_bio = ColomotoLogicalBackend(engine="biolqm", stochastic_engine="maboss", threads=2)
    be_mp = ColomotoLogicalBackend(engine="mpbn", stochastic_engine="cmaboss", threads=2)

    assert be_bio.name == "colomoto-biolqm-maboss"
    assert be_mp.name == "colomoto-mpbn-cmaboss"

    cases = [
        ((), 21),
        ((LogicalPerturbation(node="EZH2", mode="edgetic", target="PRC2", value=0),), 21),
        ((LogicalPerturbation(node="EZH2", mode="KO"),), 12),
    ]
    for perts, expected in cases:
        r_bio = be_bio.find_attractors(zmodel, perturbations=perts)
        r_mp = be_mp.find_attractors(smodel, perturbations=perts)
        assert r_bio.n_fixed_points == expected
        assert r_bio.n_minimal_trap_spaces == expected
        assert r_bio.fixed_points == r_mp.fixed_points
        assert r_bio.minimal_trap_spaces == r_mp.minimal_trap_spaces
        assert dict(r_bio.metadata)["attractor_engine"] == "biolqm"


@pytest.mark.skipif(not _HAS_FULL_COLOMOTO, reason="Full CoLoMoTo toolchain not installed")
def test_maboss_cli_vs_cmaboss_agreement_on_plzf_ra2() -> None:
    zmodel = load_zginml(APL_ZGINML)
    inputs = {**APL_BACKGROUNDS["PLZF::RARA"], "RA": 2}
    init = apl_gmp_initial_state("PLZF::RARA", 2)

    be_mb = ColomotoLogicalBackend(engine="biolqm", stochastic_engine="maboss", threads=2)
    be_cm = ColomotoLogicalBackend(engine="mpbn", stochastic_engine="cmaboss", threads=2)

    res_base_mb = be_mb.simulate_stochastic(
        zmodel,
        inputs=inputs,
        initial_state=init,
        output_nodes=("E2F1", "SPI1"),
        max_time=30.0,
        sample_count=4000,
        seed=42,
    )
    res_base_cm = be_cm.simulate_stochastic(
        zmodel,
        inputs=inputs,
        initial_state=init,
        output_nodes=("E2F1", "SPI1"),
        max_time=30.0,
        sample_count=4000,
        seed=42,
    )
    p_mb = res_base_mb.node_prob_dict().get("E2F1", 0.0)
    p_cm = res_base_cm.node_prob_dict().get("E2F1", 0.0)
    assert 0.09 <= p_mb <= 0.16
    assert abs(p_mb - p_cm) < 0.02

    # EZH2 KO eliminates proliferation completely under MaBoSS CLI
    res_ko = be_mb.simulate_stochastic(
        zmodel,
        inputs=inputs,
        perturbations=(LogicalPerturbation(node="EZH2", mode="KO"),),
        initial_state=init,
        output_nodes=("E2F1", "SPI1"),
        max_time=30.0,
        sample_count=2000,
        seed=42,
    )
    assert res_ko.node_prob_dict().get("E2F1", 0.0) == 0.0


@pytest.mark.skipif(not _HAS_FULL_COLOMOTO, reason="Full CoLoMoTo toolchain not installed")
def test_biolqm_in_memory_model_agrees_with_python_and_mpbn() -> None:
    # Simple toggle switch (2 fixed points: A=1,B=0 and A=0,B=1) with no file on disk
    toy = LogicalModelData(
        model_id="toggle",
        species=(LogicalSpecies("A"), LogicalSpecies("B")),
        boolean_rules=(("A", "!B"), ("B", "!A")),
    )
    r_bio = ColomotoLogicalBackend(engine="biolqm").find_attractors(toy)
    r_mp = ColomotoLogicalBackend(engine="mpbn").find_attractors(toy)
    r_py = PythonLogicalBackend().find_attractors(toy)

    assert r_bio.n_fixed_points == 2
    assert r_bio.fixed_points == r_mp.fixed_points == r_py.fixed_points
    assert r_bio.minimal_trap_spaces == r_mp.minimal_trap_spaces == r_py.minimal_trap_spaces


def test_gui_logical_meta_reports_colomoto_toolchain(tmp_path: Path) -> None:
    demo = REPO_ROOT / "designs" / "gb1_demo.json"
    doc = DesignDocument.load(demo)
    session = DesignSession(doc, BackendRegistry(), cache=DiskCache(tmp_path / "cache"))
    ws = Workspace(session, demo, REPO_ROOT / "designs")
    server = make_server(ws, host="127.0.0.1", port=0)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/logical/meta", timeout=5) as r:
            meta = json.loads(r.read().decode("utf-8"))
        tc = meta["toolchain"]
        assert "versions" in tc and "full_colomoto_ready" in tc
        assert meta["zginml_path"] == "data/models/SanchezVillanueva_RA_APL_model_19Nov2024.zginml"
        if _HAS_FULL_COLOMOTO:
            assert tc["full_colomoto_ready"] is True
            assert tc["ginsim"] is True and tc["biolqm"] is True and tc["maboss"] is True
    finally:
        server.shutdown()
        server.server_close()

"""Tests for Milestone 3: metabolic-network node, uncertainty propagation, and sensitivity."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from fabricabio.backends.metabolic_cobra import CobraMetabolicBackend, cobra_available
from fabricabio.backends.metabolic_fake import FakeMetabolicBackend
from fabricabio.design import (
    DesignDocument,
    DesignSession,
    ScaleLevelSpec,
    ScalesSpec,
)
from fabricabio.design.views import summarize
from fabricabio.engine import DiskCache, Feature, Result
from fabricabio.features.metabolic import (
    EnzymeActivityData,
    EnzymePerturbation,
    MetabolicData,
    boltzmann_folded_fraction,
    enzyme_activity_feature,
    metabolic_feature,
    relative_folded_fraction,
)
from fabricabio.features.stability import StabilityData
from fabricabio.fidelity.signals import SIGNALS_META_KEY, SignalKind
from test_design import SpyRegistry, make_doc

needs_cobra = pytest.mark.skipif(not cobra_available(), reason="COBRApy (cobra) not installed")


# -- Boltzmann folding model --------------------------------------------------


def test_boltzmann_folding_properties():
    # At ddG = 0, relative fraction is 1.0 and folded fraction is near 1 for dG_wt = -5.
    assert relative_folded_fraction(0.0, dg_wt_kcal=-5.0) == pytest.approx(1.0)
    assert boltzmann_folded_fraction(0.0, dg_wt_kcal=-5.0) > 0.999
    # Midpoint at ddG = -dG_wt -> f_folded = 0.5.
    assert boltzmann_folded_fraction(5.0, dg_wt_kcal=-5.0) == pytest.approx(0.5, abs=1e-6)
    # Monotonically decreasing with destabilizing ddG.
    f0 = relative_folded_fraction(0.0)
    f4 = relative_folded_fraction(4.0)
    f6 = relative_folded_fraction(6.0)
    assert f0 > f4 > f6 > 0.0
    # Extreme values never overflow or return NaN.
    assert math.isfinite(boltzmann_folded_fraction(1000.0))
    assert math.isfinite(boltzmann_folded_fraction(-1000.0))
    assert boltzmann_folded_fraction(1000.0) == pytest.approx(0.0, abs=1e-12)
    assert boltzmann_folded_fraction(-1000.0) == pytest.approx(1.0, abs=1e-12)


# -- Graph, caching, invalidation, and propagation (FakeMetabolicBackend) -----


def _fake_stability_node(name: str, ddg: float, sigma: float) -> Feature:
    def compute(params: dict, upstream: list[Result]) -> Result:
        data = StabilityData(
            mutations=("A2V",),
            ddg_kcal=float(params["ddg"]),
            sigma_kcal=float(params["sigma"]),
            sampling_sigma_kcal=float(params["sigma"]),
            model_sigma_kcal=None,
            raw_ddg=float(params["ddg"]),
            calibrated=True,
            estimator="fake",
        )
        unc = data.sigma_kcal / (data.sigma_kcal + 1.0)
        return Result(value=data, uncertainty=unc, fidelity="fake")

    return Feature(name, "stability", compute, params={"ddg": ddg, "sigma": sigma})


def test_metabolic_graph_invalidation_and_stability_propagation():
    backend = FakeMetabolicBackend()
    stab = _fake_stability_node("gly_stab", ddg=5.0, sigma=0.8)
    node = metabolic_feature(
        "toy_fba",
        "toy_pathway",
        backend,
        upstream_perturbations=[
            (stab, EnzymePerturbation(name="gly_ddG", gene_id="g_gly", mode="stability_ddg"))
        ],
        tracked_reactions=("R_gly", "R_tca", "BIOMASS"),
        n_samples=120,
        seed=11,
    )

    r1 = node.evaluate()
    assert isinstance(r1.value, MetabolicData)
    assert r1.value.wt_objective == pytest.approx(1.0)
    assert 0.2 < r1.value.objective_mean < 0.8
    assert r1.value.objective_std > 0.05
    assert r1.value.objective_ci95[0] < r1.value.objective_mean < r1.value.objective_ci95[1]
    assert r1.value.feasibility_rate == pytest.approx(1.0)
    assert node.is_fresh

    # Structured UncertaintySignal entries are attached in Result.meta.
    sigs = r1.meta[SIGNALS_META_KEY]
    kinds = {s["kind"] for s in sigs}
    assert SignalKind.ERROR_BAR.value in kinds
    assert SignalKind.ENSEMBLE_DISAGREEMENT.value in kinds

    # Changing upstream stability invalidates the downstream metabolic node.
    stab.set_params(ddg=7.0)
    assert not node.is_fresh
    r2 = node.evaluate()
    assert r2.value.objective_mean < r1.value.objective_mean


def test_metabolic_disk_cache_round_trip(tmp_path: Path):
    calls = 0

    class CountingFakeBackend(FakeMetabolicBackend):
        def solve(self, *args, **kwargs):
            nonlocal calls
            calls += 1
            return super().solve(*args, **kwargs)

    cache = DiskCache(tmp_path / "cache")
    act1 = enzyme_activity_feature("tca_act", activity=0.6, sigma=0.15, reactions=("R_tca",))
    n1 = metabolic_feature(
        "toy",
        "toy_pathway",
        CountingFakeBackend(),
        upstream_perturbations=[
            (act1, EnzymePerturbation(name="tca", reactions=("R_tca",), mode="activity_scale"))
        ],
        n_samples=60,
        seed=5,
        fva_reactions=("R_tca",),
    )
    res1 = n1.evaluate(cache)
    assert calls > 0
    assert res1.value.fva is not None and "R_tca" in res1.value.fva

    # Fresh identical graph hits disk cache with zero backend calls.
    calls = 0
    act2 = enzyme_activity_feature("tca_act", activity=0.6, sigma=0.15, reactions=("R_tca",))
    n2 = metabolic_feature(
        "toy",
        "toy_pathway",
        CountingFakeBackend(),
        upstream_perturbations=[
            (act2, EnzymePerturbation(name="tca", reactions=("R_tca",), mode="activity_scale"))
        ],
        n_samples=60,
        seed=5,
        fva_reactions=("R_tca",),
    )
    res2 = n2.evaluate(cache)
    assert calls == 0
    assert res2.value == res1.value
    assert res2.uncertainty == pytest.approx(res1.uncertainty)


def test_metabolic_sensitivity_identifies_bottleneck():
    backend = FakeMetabolicBackend()
    # Perturb R_gly (global bottleneck) and R_ferm (unused overflow branch when R_tca=10).
    gly = enzyme_activity_feature("gly", activity=0.5, sigma=0.15, reactions=("R_gly",))
    ferm = enzyme_activity_feature("ferm", activity=0.5, sigma=0.15, reactions=("R_ferm",))
    node = metabolic_feature(
        "toy_sens",
        "toy_pathway",
        backend,
        upstream_perturbations=[
            (gly, EnzymePerturbation(name="gly", reactions=("R_gly",), mode="activity_scale")),
            (ferm, EnzymePerturbation(name="ferm", reactions=("R_ferm",), mode="activity_scale")),
        ],
        n_samples=150,
        seed=3,
        compute_sensitivity=True,
    )
    res = node.evaluate()
    sens = res.value.sensitivity
    assert len(sens) == 2
    assert sens[0].parameter == "gly"
    assert sens[0].prcc > 0.9
    assert sens[0].local_elasticity == pytest.approx(1.0, abs=0.05)
    assert abs(sens[1].prcc) < 0.25
    assert sens[1].local_elasticity == pytest.approx(0.0, abs=1e-6)


def test_metabolic_seeded_reproducibility_and_sigma_monotonicity():
    backend = FakeMetabolicBackend()
    p_low = EnzymePerturbation(
        name="gly", reactions=("R_gly",), mode="activity_scale", mean=0.6, sigma=0.05
    )
    p_high = EnzymePerturbation(
        name="gly", reactions=("R_gly",), mode="activity_scale", mean=0.6, sigma=0.20
    )
    r_a = metabolic_feature(
        "a", "toy", backend, perturbations=[p_low], n_samples=100, seed=9
    ).evaluate()
    r_b = metabolic_feature(
        "b", "toy", backend, perturbations=[p_low], n_samples=100, seed=9
    ).evaluate()
    r_hi = metabolic_feature(
        "c", "toy", backend, perturbations=[p_high], n_samples=100, seed=9
    ).evaluate()

    assert r_a.value.objective_mean == pytest.approx(r_b.value.objective_mean)
    assert r_a.value.objective_std == pytest.approx(r_b.value.objective_std)
    assert r_hi.value.objective_std > r_a.value.objective_std
    assert r_hi.uncertainty > r_a.uncertainty


def test_enzyme_activity_data_validation():
    assert EnzymeActivityData(activity=0.8, sigma=0.1).activity == 0.8
    with pytest.raises(ValueError):
        EnzymeActivityData(activity=-0.1, sigma=0.1)
    with pytest.raises(ValueError):
        EnzymeActivityData(activity=0.5, sigma=-0.1)


# -- COBRApy backend and e_coli_core integration ------------------------------


@needs_cobra
def test_cobra_ecoli_core_inspect_solve_and_knockouts():
    backend = CobraMetabolicBackend()
    info = backend.inspect_model("e_coli_core")
    assert info.model_id == "e_coli_core"
    assert info.n_reactions == 95
    assert info.n_metabolites == 72
    assert info.n_genes == 137
    assert "CS" in info.gene_reaction_map["b0720"]

    sol_fba = backend.solve("e_coli_core", method="fba")
    assert sol_fba.feasible
    assert sol_fba.objective_value == pytest.approx(0.873922, abs=1e-4)

    sol_pfba = backend.solve("e_coli_core", method="pfba", fva_reactions=("CS", "EX_glc__D_e"))
    assert sol_pfba.feasible
    assert sol_pfba.objective_value == pytest.approx(0.873922, abs=1e-4)
    assert sol_pfba.fva is not None
    assert sol_pfba.fva["EX_glc__D_e"][0] <= sol_pfba.fva["EX_glc__D_e"][1]

    kos = backend.single_gene_deletions("e_coli_core", gene_ids=("b0720", "b1241"))
    assert kos["b0720"] == pytest.approx(0.0, abs=1e-6)  # gltA essential on glucose
    assert kos["b1241"] == pytest.approx(0.873922, abs=1e-4)  # adhE dispensable aerobically


@needs_cobra
def test_cobra_loads_local_json_model(tmp_path: Path):
    import cobra

    m = cobra.io.load_model("textbook")
    out = tmp_path / "core_copy.json"
    cobra.io.save_json_model(m, str(out))

    backend = CobraMetabolicBackend()
    sol = backend.solve(str(out), method="fba")
    assert sol.feasible
    assert sol.objective_value == pytest.approx(0.873922, abs=1e-4)


@needs_cobra
def test_cobra_ecoli_core_ddg_propagation_and_sensitivity():
    backend = CobraMetabolicBackend()
    stab = _fake_stability_node("glta_stab", ddg=5.2, sigma=0.9)
    gap_act = enzyme_activity_feature("gapa_act", activity=0.65, sigma=0.15, gene_id="b1779")
    node = metabolic_feature(
        "ecoli_core_mc",
        "e_coli_core",
        backend,
        upstream_perturbations=[
            (stab, EnzymePerturbation(name="gltA_ddG", gene_id="b0720", mode="stability_ddg")),
            (gap_act, EnzymePerturbation(name="gapA_act", gene_id="b1779", mode="activity_scale")),
        ],
        tracked_reactions=("CS", "GAPD", "EX_glc__D_e"),
        n_samples=80,
        seed=42,
        compute_sensitivity=True,
    )
    res = node.evaluate()
    d = res.value
    assert d.model_id == "e_coli_core"
    assert d.wt_objective == pytest.approx(0.873922, abs=1e-4)
    assert 0.0 < d.objective_mean < d.wt_objective
    assert d.objective_std > 0.01
    assert d.feasibility_rate > 0.9
    assert len(d.sensitivity) == 2
    assert "CS" in d.tracked_fluxes and "GAPD" in d.tracked_fluxes
    summary = summarize("metabolic", res)["summary"]
    assert "e_coli_core" in summary and "WT" in summary


@needs_cobra
def test_cell_scale_cobra_integration_in_design_session(tmp_path: Path):
    doc = make_doc(
        scales=ScalesSpec(cell=ScaleLevelSpec(context="e_coli_core:b0720", model="cobra"))
    )
    reg = SpyRegistry()
    session = DesignSession(doc, reg, DiskCache(tmp_path / "cache"))
    assert session.node_status("scale/cell") == "not_computed"
    # scale/cell is wired to the variant stability node.
    assert any(inp.endswith("/stability") for inp in session.node("scale/cell").inputs)

    run = session.execute(["scale/cell"])
    assert not run.failed
    assert "scale/cell" in run.computed
    cell_res = session.result("scale/cell")
    assert cell_res is not None
    assert isinstance(cell_res.value, MetabolicData)
    assert cell_res.value.model_id == "e_coli_core"

    # Editing the cell scale target invalidates scale/cell cleanly without recomputing.
    session.apply({"op": "set_scale", "level": "cell", "context": "e_coli_core:CS"})
    assert session.node_status("scale/cell") == "stale"
    assert DesignDocument.load(doc.save(tmp_path / "d.json")).scales.cell.model == "cobra"
    saved = json.loads((tmp_path / "d.json").read_text())
    assert saved["scales"]["cell"]["model"] == "cobra"

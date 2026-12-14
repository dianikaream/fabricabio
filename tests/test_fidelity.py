"""Uncertainty signals and the controller policy scaffolding (Milestone 2)."""

import math
import pathlib

import numpy as np
import pytest

from fabricabio.engine import DiskCache, Feature, Result
from fabricabio.features.gnm import GNMData
from fabricabio.features.md import MDData
from fabricabio.features.multifidelity import multifidelity_feature
from fabricabio.features.stability import StabilityData
from fabricabio.features.structure import StructureData
from fabricabio.fidelity import (
    SIGNALS_META_KEY,
    Action,
    NodeView,
    SignalKind,
    ThresholdPolicy,
    UncertaintySignal,
    assess,
    ensemble_disagreement_signal,
    error_bar_signal,
    md_convergence_signal,
    plddt_signal,
    predictive_spread_signal,
    signals_from_result,
    signals_to_meta,
)

# -- the signal type ------------------------------------------------------------------------


def test_signal_rejects_out_of_range_and_nan():
    for bad in (-0.1, 1.1, math.nan):
        with pytest.raises(ValueError):
            UncertaintySignal(SignalKind.ERROR_BAR, bad, 1.0, "u", "s")
    with pytest.raises(ValueError):
        UncertaintySignal(SignalKind.ERROR_BAR, 0.5, math.inf, "u", "s")
    with pytest.raises(ValueError):
        UncertaintySignal(SignalKind.ERROR_BAR, 0.5, 1.0, "u", "s", per_residue=(0.2, 1.5))


def test_signal_kind_accepts_its_string_value():
    s = UncertaintySignal("md_convergence", 0.3, 0.3, "u", "s")
    assert s.kind is SignalKind.MD_CONVERGENCE


def test_signal_round_trips_through_plain_dicts_and_the_disk_cache(tmp_path):
    s = plddt_signal([90.0, 40.0, 80.0], "boltz", capped_positions=[1])
    assert UncertaintySignal.from_dict(s.to_dict()) == s
    cache = DiskCache(tmp_path)
    cache.put("k", Result(1, 0.1, "x", meta={SIGNALS_META_KEY: signals_to_meta([s])}))
    loaded = cache.get("k")
    assert signals_from_result(loaded) == [s]


# -- builders -------------------------------------------------------------------------------


def test_plddt_signal_matches_the_structure_node_mapping():
    s = plddt_signal([90.0, 50.0, 70.0], "boltz")
    assert s.kind is SignalKind.STRUCTURE_CONFIDENCE
    assert s.raw == pytest.approx(70.0)
    assert s.value == pytest.approx(0.3)
    assert s.per_residue == pytest.approx((0.1, 0.5, 0.3))
    assert s.details["min_plddt"] == 50.0
    assert s.details["fraction_below_70"] == pytest.approx(1 / 3)
    assert not s.calibrated
    with pytest.raises(ValueError):
        plddt_signal([], "boltz")
    with pytest.raises(ValueError):
        plddt_signal([101.0], "boltz")


def test_md_convergence_signal_uses_the_existing_heuristic():
    conv = {"split_half_rmsf_change": 0.1, "split_half_rmsd_change": 0.3, "md_uncertainty": 0.45}
    s = md_convergence_signal(conv, production_ps=10.0, source="openmm")
    assert s.value == pytest.approx(0.45)
    assert s.raw == pytest.approx(0.3)
    assert s.details["production_ps"] == 10.0
    with pytest.raises(ValueError):
        md_convergence_signal({"md_uncertainty": 0.4}, 10.0, "openmm")


def test_ensemble_disagreement_signal():
    s = ensemble_disagreement_signal([1.0, 2.0, 3.0], scale=1.0, units="kcal/mol", source="seeds")
    assert s.raw == pytest.approx(1.0)  # sample std
    assert s.value == pytest.approx(0.5)
    assert s.details["n_members"] == 3
    same = ensemble_disagreement_signal([2.0, 2.0], scale=1.0, units="kcal/mol", source="seeds")
    assert same.value == 0.0
    with pytest.raises(ValueError):
        ensemble_disagreement_signal([1.0], 1.0, "u", "s")
    with pytest.raises(ValueError):
        ensemble_disagreement_signal([1.0, 2.0], 0.0, "u", "s")


def test_predictive_spread_and_error_bar_signals():
    s = predictive_spread_signal([0.1, 0.3], reference_spread=1.0, threshold=0.25, source="mf")
    assert s.value == pytest.approx(0.2)
    assert s.details["n_flagged"] == 1
    assert predictive_spread_signal([0.1], 0.0, 0.1, "mf").value == 1.0
    e = error_bar_signal(1.0, 1.0, "kcal/mol", "lra", calibrated=True)
    assert e.value == pytest.approx(0.5) and e.calibrated
    with pytest.raises(ValueError):
        error_bar_signal(-1.0, 1.0, "kcal/mol", "lra", calibrated=False)


# -- signals attached by real nodes ---------------------------------------------------------


def _gnm(profile):
    # relative_rmsf() is sqrt(profile), so store the squares.
    n = len(profile)
    return GNMData("t", n, 7.3, tuple([4] * n), tuple(float(v) ** 2 for v in profile))


def _md(rmsf, production_ps=10.0):
    n = len(rmsf)
    return MDData(
        sequence_id="t", n_residues=n, time_ps=(0.0, 1.0), rmsd_angstrom=(0.0, 1.0),
        rmsf_angstrom=tuple(rmsf), mean_rmsd=0.5, mean_rmsf=float(np.mean(rmsf)),
        production_ps=production_ps, backend="fake",
    )


def test_multifidelity_node_attaches_a_predictive_spread_signal():
    n = 30
    x = np.linspace(0, 1, n)
    low = 0.3 + x**2
    low_f = Feature("gl", "gnm", lambda p, u: Result(_gnm(low), 0.0, "gnm"))
    high_f = Feature("md", "md", lambda p, u: Result(_md(2 * low), 0.0, "md"))
    target_f = Feature("gt", "gnm", lambda p, u: Result(_gnm(low + 0.01), 0.0, "gnm"))
    mf = multifidelity_feature("mf", low_f, high_f, target_f)
    result = mf.evaluate()
    (s,) = signals_from_result(result)
    assert s.kind is SignalKind.PREDICTIVE_SPREAD
    assert s.details["reference_spread"] == pytest.approx(result.meta["reference_spread"])
    assert len(s.per_residue) == n


def test_signals_are_derived_for_results_cached_before_signals_existed():
    structure = StructureData("t", "PDB", (90.0, 30.0), "boltz")
    (s,) = signals_from_result(Result(structure, 0.4, "boltz"))
    assert s.kind is SignalKind.STRUCTURE_CONFIDENCE and s.raw == pytest.approx(60.0)

    mutant = Result(structure, 0.4, "pdbfixer",
                    meta={"template_backend": "boltz", "mutations": ["A2G"]})
    assert signals_from_result(mutant)[0].details["capped_positions"] == [1]

    conv = {"split_half_rmsf_change": 0.2, "split_half_rmsd_change": 0.1, "md_uncertainty": 0.5}
    (m,) = signals_from_result(Result(_md([1.0, 2.0]), 0.5, "openmm", meta={"convergence": conv}))
    assert m.kind is SignalKind.MD_CONVERGENCE and m.value == pytest.approx(0.5)
    assert signals_from_result(Result(_md([1.0, 2.0]), 0.5, "openmm")) == []  # no data, no signal

    stab = StabilityData(("T25A",), 1.0, 0.5, 0.5, None, 1.0, False, "lra")
    (e,) = signals_from_result(Result(stab, 0.3, "lra-raw"))
    assert e.kind is SignalKind.ERROR_BAR and not e.calibrated
    assert e.value == pytest.approx(0.5 / 1.5)

    assert signals_from_result(Result("anything", 0.0, "x")) == []


# -- policy ---------------------------------------------------------------------------------


def _sig(kind, value, calibrated=False, raw=None):
    return UncertaintySignal(kind, value, value if raw is None else raw, "u", "src",
                             calibrated=calibrated)


def _view(kind="md", signals=(), upstream=()):
    return NodeView("n", kind, "openmm", 0.5, tuple(signals), tuple(upstream))


def test_threshold_policy_validates_its_thresholds():
    with pytest.raises(ValueError):
        ThresholdPolicy(accept=0.7, refine=0.6)
    with pytest.raises(ValueError):
        ThresholdPolicy(structure_unreliable=1.5)


@pytest.mark.parametrize(
    ("kind", "signals", "upstream", "action"),
    [
        ("sequence", [], [], Action.KEEP),
        ("md", [_sig(SignalKind.MD_CONVERGENCE, 0.1)], [], Action.KEEP),
        ("multifidelity", [_sig(SignalKind.PREDICTIVE_SPREAD, 0.1)], [], Action.USE_SURROGATE),
        ("multifidelity", [_sig(SignalKind.PREDICTIVE_SPREAD, 0.4)], [], Action.RUN_MD),
        ("md", [_sig(SignalKind.MD_CONVERGENCE, 0.9)], [], Action.RUN_MD),
        ("stability", [_sig(SignalKind.ERROR_BAR, 0.9)], [], Action.RUN_MD),
        ("stability", [_sig(SignalKind.ERROR_BAR, 0.9, calibrated=True)], [],
         Action.FLAG_UNRELIABLE),
        ("x", [_sig(SignalKind.ENSEMBLE_DISAGREEMENT, 0.8)], [], Action.FLAG_UNRELIABLE),
        ("md", [_sig(SignalKind.MD_CONVERGENCE, 0.1)],
         [_sig(SignalKind.STRUCTURE_CONFIDENCE, 0.6, raw=40.0)], Action.FLAG_UNRELIABLE),
        ("structure", [_sig(SignalKind.STRUCTURE_CONFIDENCE, 0.3)], [], Action.RUN_MD),
        ("stability", [_sig(SignalKind.ERROR_BAR, 0.1)], [_sig(SignalKind.MD_CONVERGENCE, 0.5)],
         Action.RUN_MD),
        ("stability", [_sig(SignalKind.ERROR_BAR, 0.1)], [_sig(SignalKind.MD_CONVERGENCE, 0.1)],
         Action.KEEP),
    ],
)
def test_threshold_policy_decisions(kind, signals, upstream, action):
    decision = ThresholdPolicy().decide(_view(kind, signals, upstream))
    assert decision.action is action
    assert decision.policy == "threshold-placeholder"
    assert decision.reason


def test_policy_reports_the_driving_signal():
    d = ThresholdPolicy().decide(
        _view("md", [_sig(SignalKind.MD_CONVERGENCE, 0.3), _sig(SignalKind.ERROR_BAR, 0.1)])
    )
    assert d.driver is SignalKind.MD_CONVERGENCE and d.score == pytest.approx(0.3)


def test_assess_never_computes_and_carries_upstream_signals():
    calls = []

    def structure(p, u):
        calls.append("structure")
        s = plddt_signal([40.0, 45.0], "boltz")
        return Result("S", s.value, "boltz", meta={SIGNALS_META_KEY: signals_to_meta([s])})

    def md(p, u):
        calls.append("md")
        s = md_convergence_signal(
            {"split_half_rmsd_change": 0.05, "md_uncertainty": 0.05}, 1e5, "openmm")
        return Result("M", 0.6, "openmm", meta={SIGNALS_META_KEY: signals_to_meta([s])})

    s_f = Feature("structure", "structure", structure)
    m_f = Feature("md", "md", md, inputs=[s_f])
    assert assess([s_f, m_f]) == []  # nothing in memory: nothing judged, nothing run
    assert calls == []

    m_f.evaluate()
    decisions = {d.node: d for d in assess([s_f, m_f])}
    assert calls == ["structure", "md"]  # only the explicit evaluate ran anything
    assert decisions["structure"].action is Action.FLAG_UNRELIABLE
    # The MD itself converged, but it started from an unreliable structure.
    assert decisions["md"].action is Action.FLAG_UNRELIABLE
    assert decisions["md"].driver is SignalKind.STRUCTURE_CONFIDENCE


def test_custom_policies_plug_in():
    from fabricabio.fidelity import Decision

    class AlwaysMD:
        name = "always-md"

        def decide(self, node):
            return Decision(node.name, Action.RUN_MD, "test", self.name)

    f = Feature("a", "md", lambda p, u: Result(1, 0.0, "x"))
    f.evaluate()
    (d,) = assess([f], AlwaysMD())
    assert d.action is Action.RUN_MD and d.policy == "always-md"


def test_design_session_decisions_read_results_without_computing(tmp_path):
    from fabricabio.design.document import DesignDocument
    from fabricabio.design.registry import BackendRegistry
    from fabricabio.design.session import DesignSession

    root = pathlib.Path(__file__).resolve().parents[1]
    doc = DesignDocument.load(root / "designs" / "gb1_demo.json")
    session = DesignSession(doc, BackendRegistry(root), DiskCache(tmp_path / "c"))
    assert session.fidelity_decisions() == []  # nothing computed, nothing judged or run
    assert all(session.node_status(n) != "computed" for n in session.nodes)
    session.execute()
    decisions = {d.node: d for d in session.fidelity_decisions()}
    md_nodes = [n for n, i in session.nodes.items() if i.kind == "md"]
    assert md_nodes and all(decisions[n].driver is SignalKind.MD_CONVERGENCE for n in md_nodes)
    # A fresh session on the same disk cache sees the same results without recomputing.
    again = DesignSession(doc, BackendRegistry(root), DiskCache(tmp_path / "c"))
    assert {d.node: d.action for d in again.fidelity_decisions()} == {
        n: d.action for n, d in decisions.items()
    }

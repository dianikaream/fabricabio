"""Mutant structure, stability node and stability validation, all with fakes."""

import json
import math

import numpy as np
import pytest

from fabricabio.backends.fake import FakeStructureBackend
from fabricabio.backends.md_base import MDSettings
from fabricabio.backends.md_fake import FakeMDBackend
from fabricabio.backends.stability_fake import FakeStabilityEstimator
from fabricabio.engine import DiskCache
from fabricabio.features import mutation_feature, sequence_feature
from fabricabio.features.md import md_feature
from fabricabio.features.mutant_structure import MUTATED_PLDDT_CAP, mutant_structure_feature
from fabricabio.features.stability import Calibration, StabilityData, stability_feature
from fabricabio.features.structure import structure_feature
from fabricabio.validation.stability import (
    StabilityCriteria,
    judge,
    load_benchmark,
    loo_calibration,
    score,
    select_subset,
)

SEQ = "MTYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNGVDGEWTYDDATKTFTVTE"
SETTINGS = MDSettings(production_ps=40.0, report_interval_ps=10.0, equilibration_ps=0.0)


class RenamingBuilder:
    """Fake mutant builder: renames the residue in a CA-only PDB."""

    name = "fake-builder"
    version = "1"

    def __init__(self):
        self.calls = []

    def config(self):
        return {}

    def build(self, template_pdb, mutations):
        from fabricabio.backends.mutate import THREE

        self.calls.append(list(mutations))
        lines = template_pdb.splitlines()
        for m in mutations:
            position, new = int(m[1:-1]), m[-1]
            lines = [
                (line[:17] + THREE[new] + line[20:]) if line.startswith("ATOM") and int(line[22:26]) == position else line
                for line in lines
            ]
        return "\n".join(lines) + "\n"


def pipeline(mutations=("T25A",), estimator=None, calibration=None, n_snapshots=4, builder=None):
    wt = sequence_feature("wt", SEQ, "protein")
    mut = mutation_feature("mut", wt, list(mutations))
    fold = structure_feature("fold", wt, FakeStructureBackend())
    builder = builder or RenamingBuilder()
    mfold = mutant_structure_feature("mfold", mut, fold, builder)
    md = FakeMDBackend(n_snapshots=n_snapshots)
    wt_md = md_feature("wt_md", fold, md, SETTINGS)
    mut_md = md_feature("mut_md", mfold, md, SETTINGS)
    estimator = estimator or FakeStabilityEstimator()
    node = stability_feature("ddg", wt_md, mut_md, list(mutations), estimator, calibration)
    return wt, fold, mfold, node, estimator, builder


def test_mutant_structure_uses_template_and_caps_confidence():
    _, fold, mfold, _, _, builder = pipeline()
    r = mfold.evaluate()
    assert builder.calls == [["T25A"]]
    assert " ALA A  25" in r.value.pdb
    template = fold.evaluate().value
    assert r.value.plddt[24] == min(template.plddt[24], MUTATED_PLDDT_CAP)
    assert r.value.plddt[:24] == template.plddt[:24]
    assert r.meta["mutations"] == ["T25A"]


def test_mutant_structure_rejects_plain_sequence():
    wt = sequence_feature("wt", SEQ, "protein")
    fold = structure_feature("fold", wt, FakeStructureBackend())
    node = mutant_structure_feature("m", wt, fold, RenamingBuilder())
    with pytest.raises(ValueError, match="no mutations"):
        node.evaluate()


def test_fake_md_snapshots_flow_into_md_data():
    _, fold, _, _, _, _ = pipeline()
    r = md_feature("md", fold, FakeMDBackend(n_snapshots=3), SETTINGS).evaluate()
    assert len(r.value.snapshots) == 3
    assert r.value.snapshots[0].count(" CA ") == len(SEQ)
    assert md_feature("md0", fold, FakeMDBackend(), SETTINGS).evaluate().value.snapshots is None


def test_stability_uncalibrated_reports_raw_and_warns():
    *_, node, est, _ = pipeline(estimator=FakeStabilityEstimator(table={"T25A": 2.0}, jitter=0.2))
    r = node.evaluate()
    v = r.value
    assert isinstance(v, StabilityData)
    assert not v.calibrated and v.model_sigma_kcal is None
    assert abs(v.raw_ddg - 2.0) < 0.5 and v.ddg_kcal == v.raw_ddg
    assert 0 < v.sigma_kcal < 1.0
    assert "warning" in r.meta and r.fidelity.endswith("-raw")
    assert 0.0 <= r.uncertainty <= 1.0


def test_stability_calibration_applies_and_widens_error():
    cal = Calibration(slope=0.5, intercept=0.1, model_rmse_kcal=0.8)
    *_, node, _, _ = pipeline(estimator=FakeStabilityEstimator(table={"T25A": 2.0}), calibration=cal)
    v = node.evaluate().value
    assert v.calibrated
    assert math.isclose(v.ddg_kcal, 0.5 * v.raw_ddg + 0.1)
    assert math.isclose(v.sigma_kcal, math.hypot(v.sampling_sigma_kcal, 0.8))
    low, high = v.interval_95
    assert low < v.ddg_kcal < high


def test_stability_needs_snapshots():
    *_, node, _, _ = pipeline(n_snapshots=0)
    with pytest.raises(ValueError, match="snapshots"):
        node.evaluate()


def test_stability_caches_and_invalidates_on_mutation_edit(tmp_path):
    cache = DiskCache(tmp_path)
    wt, _, _, node, est, _ = pipeline()
    first = node.evaluate(cache)
    _, _, _, node2, est2, _ = pipeline()
    second = node2.evaluate(cache)
    assert est2.calls == [] and second.value == first.value
    # Different calibration -> different key -> recompute.
    _, _, _, node3, est3, _ = pipeline(calibration=Calibration(1.0, 0.0, 0.5))
    node3.evaluate(cache)
    assert est3.calls == [["T25A"]]


def test_editing_wt_sequence_invalidates_stability():
    wt, _, mfold, node, est, builder = pipeline()
    node.evaluate()
    assert node.is_fresh
    wt.set_params(id="renamed")
    assert not node.is_fresh and not mfold.is_fresh


def test_mutation_must_match_parent():
    with pytest.raises(ValueError):
        pipeline(mutations=("A25T",))[3].evaluate()


# -- validation ----------------------------------------------------------------


def test_loo_calibration_recovers_line():
    x = np.arange(10.0)
    loo, slope, intercept = loo_calibration(x, 2 * x + 1)
    assert np.allclose(loo, 2 * x + 1) and math.isclose(slope, 2) and math.isclose(intercept, 1)


def test_score_and_judge():
    rng = np.random.default_rng(0)
    exp = rng.normal(size=30)
    s = score("t", 3 * exp + rng.normal(0, 0.3, 30), exp, sigma=np.full(30, 0.1))
    assert s.spearman > 0.8 and s.spearman_ci[0] < s.spearman < s.spearman_ci[1]
    assert s.loo_rmse_kcal < 0.3 and 0.0 <= s.coverage_1sigma <= 1.0
    ok, reasons = judge(s, StabilityCriteria(0.3, 16))
    assert ok and not reasons
    ok, reasons = judge(s, StabilityCriteria(0.99, 40))
    assert not ok and len(reasons) == 2


def test_benchmark_file_and_subset_are_deterministic():
    entries = load_benchmark("data/benchmark/gb1_nisthal2019_ddg.csv")
    assert len(entries) > 900
    for e in entries:
        assert SEQ[e.position - 1] == e.mutation[0]
    a, b = select_subset(entries, 16, seed=0), select_subset(entries, 16, seed=0)
    assert [e.mutation for e in a] == [e.mutation for e in b]
    assert not any(e.censored or "P" in (e.mutation[0], e.mutation[-1]) for e in a)
    values = [e.ddg_kcal for e in a]
    assert values == sorted(values)  # stratified across the range


def test_criteria_file_is_valid():
    data = json.load(open("validation/stability_criteria.json"))
    c = StabilityCriteria.from_json("validation/stability_criteria.json")
    assert c.min_n == data["subset_size"]


def test_settings_backward_compatible_keys():
    assert "solvent" not in MDSettings().to_params()
    implicit = MDSettings.implicit_defaults()
    assert implicit.to_params()["solvent"] == "implicit"
    assert "implicit/gbn2.xml" in implicit.forcefield
    with pytest.raises(ValueError):
        MDSettings(solvent="vacuum").validate()

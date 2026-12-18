"""Unit and integration tests for Milestone 5 multi-protein assemblies and CG dynamics."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from fabricabio.backends.cg_base import CGSettings
from fabricabio.backends.cg_fake import FakeCoarseGrainedBackend
from fabricabio.backends.cg_openmm import OpenMMCoarseGrainedBackend
from fabricabio.engine import DiskCache
from fabricabio.engine.control import RunCancelled, RunControl, use_control
from fabricabio.features.assembly import (
    AssemblyMutation,
    MembraneSpec,
    assembly_feature,
    load_assembly,
    mutated_assembly_feature,
    parse_mmcif_assembly,
    parse_pdb_assembly,
)
from fabricabio.features.coarse_grained import (
    CGAnalysis,
    MembraneMetrics,
    coarse_grained_md_feature,
)
from fabricabio.fidelity.signals import SIGNALS_META_KEY, SignalKind

ROOT = Path(__file__).resolve().parents[1]
PDB_1AY7 = ROOT / "data" / "structures" / "1AY7.pdb"
PDB_1AFO = ROOT / "data" / "structures" / "1AFO.pdb"

SYNTHETIC_PDB = """ATOM      1  CA  LEU A   1       0.000   0.000 -10.000  1.00 20.00           C
ATOM      2  CA  ILE A   2       0.000   0.000  -6.200  1.00 20.00           C
ATOM      3  CA  VAL A   3       0.000   0.000  -2.400  1.00 20.00           C
ATOM      4  CA  PHE A   4       0.000   0.000   1.400  1.00 20.00           C
ATOM      5  CA  LEU A   5       0.000   0.000   5.200  1.00 20.00           C
ATOM      6  CA  ILE A   6       0.000   0.000   9.000  1.00 20.00           C
TER
ATOM      7  CA  LEU B   1       6.000   0.000 -10.000  1.00 20.00           C
ATOM      8  CA  ILE B   2       6.000   0.000  -6.200  1.00 20.00           C
ATOM      9  CA  VAL B   3       6.000   0.000  -2.400  1.00 20.00           C
ATOM     10  CA  PHE B   4       6.000   0.000   1.400  1.00 20.00           C
ATOM     11  CA  LEU B   5       6.000   0.000   5.200  1.00 20.00           C
ATOM     12  CA  ILE B   6       6.000   0.000   9.000  1.00 20.00           C
END
"""

SYNTHETIC_MMCIF = """data_test
loop_
_atom_site.group_PDB
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.auth_asym_id
_atom_site.auth_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.pdbx_PDB_model_num
ATOM CA ALA A 1 0.0 0.0 0.0 1
ATOM CA GLY A 2 3.8 0.0 0.0 1
ATOM CA VAL B 10 0.0 5.5 0.0 1
ATOM CA LEU B 11 3.8 5.5 0.0 1
#
"""


def test_parse_pdb_and_interface_detection() -> None:
    asm = parse_pdb_assembly(SYNTHETIC_PDB, name="helical_dimer", interface_cutoff_angstrom=8.0)
    assert asm.n_chains == 2
    assert asm.chain_ids == ("A", "B")
    assert asm.n_residues == 12
    assert asm.stoichiometry == {"A": 2}
    assert len(asm.interface_contacts) >= 6
    assert all(c.chain_a == "A" and c.chain_b == "B" for c in asm.interface_contacts)


def test_parse_mmcif_assembly() -> None:
    asm = parse_mmcif_assembly(SYNTHETIC_MMCIF, name="cif_dimer", interface_cutoff_angstrom=7.0)
    assert asm.n_chains == 2
    assert asm.chains[0].sequence == "AG"
    assert asm.chains[1].sequence == "VL"
    assert asm.chains[1].residue_numbers == (10, 11)
    assert asm.stoichiometry == {"A": 1, "B": 1}
    assert len(asm.interface_contacts) == 4


def test_load_real_pdb_structures() -> None:
    ay7 = load_assembly(PDB_1AY7, name="1AY7")
    assert ay7.chain_ids == ("A", "B")
    assert ay7.n_residues == 185
    assert ay7.stoichiometry == {"A": 1, "B": 1}
    assert len(ay7.interface_contacts) == 22

    mem = MembraneSpec(auto_orient=True, auto_center=True)
    afo = load_assembly(PDB_1AFO, name="1AFO", membrane=mem)
    assert afo.chain_ids == ("A", "B")
    assert afo.n_residues == 80
    assert afo.stoichiometry == {"A": 2}
    assert len(afo.interface_contacts) == 47
    # After auto_orient, the z-span of 1AFO should exceed x/y spans.
    span = afo.ca_angstrom.max(axis=0) - afo.ca_angstrom.min(axis=0)
    assert span[2] > span[0] and span[2] > span[1]


def test_assembly_mutations_and_validation() -> None:
    asm = parse_pdb_assembly(SYNTHETIC_PDB, name="dimer")
    mut = asm.with_mutations(["A:V3D", "B:V3D"])
    assert mut.get_chain("A").sequence == "LIDFLI"
    assert mut.get_chain("B").sequence == "LIDFLI"
    assert [m.label for m in mut.mutations] == ["A:V3D", "B:V3D"]

    with pytest.raises(ValueError, match="expects"):
        asm.with_mutations(["A:G3D"])
    with pytest.raises(KeyError, match="unknown chain"):
        asm.with_mutations(["Z:V3D"])
    with pytest.raises(KeyError, match="no residue number"):
        asm.with_mutations(["A:V99D"])
    with pytest.raises(ValueError, match="synonymous"):
        AssemblyMutation.parse("A:V3V")


def test_fake_cg_dag_caching_invalidation_and_signals(tmp_path: Path) -> None:
    cache = DiskCache(tmp_path / "cache")
    backend = FakeCoarseGrainedBackend()
    cfg = CGSettings(equilibration_ps=0.0, production_ps=40.0, report_interval_ps=5.0, seed=0)
    mem = MembraneSpec(half_thickness_angstrom=15.0, transition_width_angstrom=2.5)

    asm_node = assembly_feature(SYNTHETIC_PDB, name="dimer", membrane=mem)
    cg_node = coarse_grained_md_feature(asm_node, backend, cfg, n_replicas=3)

    r1 = cg_node.evaluate(cache=cache)
    assert r1.fidelity == "cg"
    assert isinstance(r1.value, CGAnalysis)
    assert r1.value.n_replicas == 3
    assert isinstance(r1.value.membrane_metrics, MembraneMetrics)
    assert set(r1.value.per_chain_rmsf_angstrom) == {"A", "B"}
    assert 0.0 <= r1.uncertainty <= 1.0

    # Signals must include both md_convergence and ensemble_disagreement.
    raw_signals = r1.meta[SIGNALS_META_KEY]
    kinds = {s["kind"] for s in raw_signals}
    assert SignalKind.MD_CONVERGENCE.value in kinds
    assert SignalKind.ENSEMBLE_DISAGREEMENT.value in kinds

    # Second evaluation with a fresh node must hit DiskCache cleanly (pickle-free round-trip).
    asm_node2 = assembly_feature(SYNTHETIC_PDB, name="dimer", membrane=mem)
    cg_node2 = coarse_grained_md_feature(asm_node2, backend, cfg, n_replicas=3)
    r2 = cg_node2.evaluate(cache=cache)
    assert np.allclose(r1.value.overall_rmsf_angstrom, r2.value.overall_rmsf_angstrom)
    assert r2.value.membrane_metrics == r1.value.membrane_metrics

    # Downstream mutation node must invalidate the cache key and produce a distinct result.
    mut_node = mutated_assembly_feature(asm_node2, ["A:V3D", "B:V3D", "A:F4D", "B:F4D"])
    cg_mut = coarse_grained_md_feature(mut_node, backend, cfg, n_replicas=3)
    assert cg_mut.key() != cg_node2.key()
    r_mut = cg_mut.evaluate(cache=cache)
    assert (
        r_mut.value.membrane_metrics.mean_transfer_energy_kcal_mol
        > r2.value.membrane_metrics.mean_transfer_energy_kcal_mol
    )


def test_cooperative_cancellation_fake_and_openmm(tmp_path: Path) -> None:
    cache = DiskCache(tmp_path / "cancel_cache")
    asm_node = assembly_feature(SYNTHETIC_PDB, name="dimer")
    cfg = CGSettings(equilibration_ps=0.0, production_ps=40.0, report_interval_ps=5.0, seed=0)

    # Cancel immediately during fake CG run.
    cg_fake = coarse_grained_md_feature(asm_node, FakeCoarseGrainedBackend(), cfg)
    ctrl = RunControl()
    ctrl.cancel()
    with pytest.raises(RunCancelled), use_control(ctrl):
        cg_fake.evaluate(cache=cache)
    assert cache.get(cg_fake.key()) is None

    # Cancel after first progress report in real OpenMM CG run.
    cg_omm = coarse_grained_md_feature(asm_node, OpenMMCoarseGrainedBackend(threads=1), cfg)
    seen_stages: list[str] = []
    ctrl2 = RunControl(on_progress=lambda stage, _frac: (seen_stages.append(stage), ctrl2.cancel()))
    with pytest.raises(RunCancelled), use_control(ctrl2):
        cg_omm.evaluate(cache=cache)
    assert seen_stages
    assert cache.get(cg_omm.key()) is None


def test_openmm_cg_real_pdb_membrane_smoke() -> None:
    mem = MembraneSpec(
        half_thickness_angstrom=15.0,
        transition_width_angstrom=2.5,
        auto_orient=True,
        auto_center=True,
    )
    afo_mem = load_assembly(PDB_1AFO, name="1AFO", membrane=mem)
    afo_mut = afo_mem.with_mutations(["A:I85D", "B:I85D", "A:L75D", "B:L75D"])

    backend = OpenMMCoarseGrainedBackend(threads=2)
    cfg = CGSettings(equilibration_ps=5.0, production_ps=20.0, report_interval_ps=5.0, seed=0)

    res_wt = backend.run(afo_mem, cfg, membrane=mem)
    res_mut = backend.run(afo_mut, cfg, membrane=mem)
    assert res_wt.ca_angstrom.shape == (4, 80, 3)
    assert np.all(np.isfinite(res_wt.ca_angstrom))
    assert np.all(np.isfinite(res_wt.potential_energy_kj_mol))
    assert res_wt.ns_per_day > 100.0

    # Membrane transfer energy of 4xD core mutant must be substantially less favorable than WT.
    from fabricabio.features.coarse_grained import compute_membrane_metrics

    mm_wt = compute_membrane_metrics(res_wt.ca_angstrom, afo_mem, mem)
    mm_mut = compute_membrane_metrics(res_mut.ca_angstrom, afo_mut, mem)
    assert mm_mut.mean_transfer_energy_kcal_mol > mm_wt.mean_transfer_energy_kcal_mol + 5.0

    # Water-only run should also succeed cleanly.
    res_wat = backend.run(replace(afo_mem, membrane=None), cfg, membrane=None)
    assert res_wat.meta["has_membrane"] is False
    assert np.all(np.isfinite(res_wat.ca_angstrom))

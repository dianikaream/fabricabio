import pytest

from fabricabio.backends.base import Prediction
from fabricabio.backends.fake import FakeStructureBackend
from fabricabio.engine import DiskCache, Feature, Result
from fabricabio.features import SequenceData, mutation_feature, sequence_feature
from fabricabio.features.structure import structure_feature

PROTEIN = "MKTAYIAKQR"


def atom_lines(pdb):
    return [line for line in pdb.splitlines() if line.startswith("ATOM")]


# -- the fake backend ----------------------------------------------------------


def test_fake_backend_writes_one_ca_atom_per_residue():
    backend = FakeStructureBackend()
    prediction = backend.predict(PROTEIN, "protein")

    lines = atom_lines(prediction.pdb)
    assert len(lines) == len(PROTEIN) == len(prediction.plddt)
    first = lines[0]
    assert first[12:16] == " CA "
    assert first[17:20] == "MET"
    assert first[21] == "A"
    assert int(first[22:26]) == 1
    assert prediction.pdb.rstrip().endswith("END")


def test_fake_backend_is_deterministic_and_seed_dependent():
    a = FakeStructureBackend(seed=0).predict(PROTEIN, "protein")
    b = FakeStructureBackend(seed=0).predict(PROTEIN, "protein")
    c = FakeStructureBackend(seed=1).predict(PROTEIN, "protein")
    assert a == b
    assert a.plddt != c.plddt


def test_fake_backend_confidence_is_in_range():
    prediction = FakeStructureBackend().predict(PROTEIN * 5, "protein")
    assert all(50.0 <= p <= 95.0 for p in prediction.plddt)


def test_fake_backend_rejects_non_protein():
    with pytest.raises(ValueError):
        FakeStructureBackend().predict("ACGT", "dna")


# -- the structure node ----------------------------------------------------------


def test_structure_node_end_to_end():
    wt = sequence_feature("wt", PROTEIN, "protein", seq_id="P1")
    node = structure_feature("fold", wt, FakeStructureBackend())
    result = node.evaluate()

    structure = result.value
    assert structure.sequence_id == "P1"
    assert structure.backend == "fake-helix"
    assert len(structure.plddt) == len(PROTEIN)
    assert result.fidelity == "fake-helix"
    assert result.uncertainty == pytest.approx(1.0 - structure.mean_plddt / 100.0)
    assert result.meta["backend"]["name"] == "fake-helix"
    assert len(structure.residue_uncertainty()) == len(PROTEIN)


def test_structure_node_rejects_non_protein_input():
    dna = sequence_feature("d", "ACGTACGT", "dna")
    node = structure_feature("fold", dna, FakeStructureBackend())
    with pytest.raises(ValueError):
        node.evaluate()


def test_structure_node_requires_a_sequence_input():
    not_a_sequence = Feature("x", "test", lambda p, u: Result("oops", 0.0, "test"))
    node = structure_feature("fold", not_a_sequence, FakeStructureBackend())
    with pytest.raises(TypeError):
        node.evaluate()


def test_mutant_gets_its_own_structure():
    backend = FakeStructureBackend()
    wt = sequence_feature("wt", PROTEIN, "protein")
    mutant = mutation_feature("k2a", wt, ["K2A"])
    fold_wt = structure_feature("fold_wt", wt, backend)
    fold_mut = structure_feature("fold_mut", mutant, backend)

    assert fold_wt.evaluate().value.pdb != fold_mut.evaluate().value.pdb
    assert backend.calls == [PROTEIN, "MATAYIAKQR"]


def test_editing_the_sequence_invalidates_the_structure():
    backend = FakeStructureBackend()
    wt = sequence_feature("wt", PROTEIN, "protein")
    fold = structure_feature("fold", wt, backend)
    fold.evaluate()
    assert fold.is_fresh

    wt.set_params(sequence="MQTAYIAKQR")
    assert not fold.is_fresh
    fold.evaluate()
    assert backend.calls == [PROTEIN, "MQTAYIAKQR"]


def test_uncertainty_is_not_lower_than_the_input_sequence():
    class PerfectConfidence:
        name = "stub"
        version = "1"

        def config(self):
            return {}

        def predict(self, sequence, molecule):
            return Prediction(pdb="END\n", plddt=tuple(100.0 for _ in sequence))

    shaky = Feature(
        "shaky", "test", lambda p, u: Result(SequenceData("s", "protein", PROTEIN), 0.4, "test")
    )
    node = structure_feature("fold", shaky, PerfectConfidence())
    assert node.evaluate().uncertainty == 0.4  # backend is certain, input is not


# -- identity and caching ----------------------------------------------------------


def test_backend_config_is_part_of_the_cache_key():
    wt = sequence_feature("wt", PROTEIN, "protein")
    seed0 = structure_feature("fold", wt, FakeStructureBackend(seed=0))
    seed1 = structure_feature("fold", wt, FakeStructureBackend(seed=1))
    same = structure_feature("fold", wt, FakeStructureBackend(seed=0))
    assert seed0.key() != seed1.key()
    assert seed0.key() == same.key()


def test_structure_results_cache_to_disk(tmp_path):
    cache = DiskCache(tmp_path)

    first_backend = FakeStructureBackend()
    wt = sequence_feature("wt", PROTEIN, "protein")
    first = structure_feature("fold", wt, first_backend).evaluate(cache)
    assert first_backend.calls == [PROTEIN]

    # New session: a fresh graph and a fresh backend instance. The backend must
    # not be called, because the identical result is already on disk.
    second_backend = FakeStructureBackend()
    wt2 = sequence_feature("wt", PROTEIN, "protein")
    second = structure_feature("fold", wt2, second_backend).evaluate(cache)
    assert second_backend.calls == []
    assert second == first


# -- guarding against bad backends ----------------------------------------------------


@pytest.mark.parametrize("scores", [(50.0,), tuple(150.0 for _ in PROTEIN)])
def test_bad_backend_output_is_rejected(scores):
    class Bad:
        name = "bad"
        version = "1"

        def config(self):
            return {}

        def predict(self, sequence, molecule):
            return Prediction(pdb="END\n", plddt=scores)

    wt = sequence_feature("wt", PROTEIN, "protein")
    with pytest.raises(ValueError):
        structure_feature("fold", wt, Bad()).evaluate()


# -- real PDB parsing (needs Biopython) -----------------------------------------------


def test_fake_pdb_parses_with_biopython():
    pytest.importorskip("Bio")
    from io import StringIO

    from Bio.PDB import PDBParser

    pdb = FakeStructureBackend().predict(PROTEIN, "protein").pdb
    structure = PDBParser(QUIET=True).get_structure("fake", StringIO(pdb))
    residues = list(structure.get_residues())
    assert len(residues) == len(PROTEIN)
    assert residues[0].get_resname() == "MET"

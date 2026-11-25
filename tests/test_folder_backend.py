import json

import pytest

from fabricabio.backends.folder import (
    FolderStructureBackend,
    PredictionNotAvailable,
    sequence_key,
)
from fabricabio.features import sequence_feature
from fabricabio.features.structure import structure_feature

GB1 = "MTYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNGVDGEWTYDDATKTFTVTE"


def store(root, sequence, plddt=None, meta=None, recorded=None):
    """Write a prediction folder the way the Colab notebook does."""
    folder = root / sequence_key(sequence)
    folder.mkdir(parents=True)
    (folder / "model.pdb").write_text("ATOM      1  CA  MET A   1       0.000   0.000   0.000  1.00 90.00           C\nEND\n")
    scores = plddt if plddt is not None else [90.0] * len(sequence)
    (folder / "plddt.json").write_text(json.dumps(scores))
    (folder / "sequence.txt").write_text(recorded or sequence)
    if meta is not None:
        (folder / "meta.json").write_text(json.dumps(meta))
    return folder


def test_sequence_key_matches_the_notebook_for_a_real_run():
    # This is the key the Colab notebook printed for the protein G B1 domain.
    assert sequence_key(GB1) == "7e859d8217104770"


def test_sequence_key_ignores_case_and_whitespace():
    assert sequence_key(" mtyk\nlilng ") == sequence_key("MTYKLILNG")


def test_reads_a_stored_prediction(tmp_path):
    store(tmp_path, GB1, meta={"model": "boltz2", "seed": 0})
    prediction = FolderStructureBackend(tmp_path).predict(GB1, "protein")
    assert len(prediction.plddt) == len(GB1)
    assert prediction.pdb.startswith("ATOM")
    assert prediction.meta == {"model": "boltz2", "seed": 0}


def test_missing_prediction_says_what_to_run(tmp_path):
    backend = FolderStructureBackend(tmp_path)
    with pytest.raises(PredictionNotAvailable) as info:
        backend.predict(GB1, "protein")
    message = str(info.value)
    assert sequence_key(GB1) in message
    assert GB1 in message
    assert isinstance(info.value, LookupError)


def test_rejects_non_protein(tmp_path):
    with pytest.raises(ValueError):
        FolderStructureBackend(tmp_path).predict("ACGT", "dna")


def test_rejects_a_folder_made_for_another_sequence(tmp_path):
    store(tmp_path, GB1, recorded="MKTAYIAKQR")
    with pytest.raises(ValueError):
        FolderStructureBackend(tmp_path).predict(GB1, "protein")


def test_works_through_the_graph_and_keeps_provenance(tmp_path):
    store(tmp_path, GB1, plddt=[94.8] * len(GB1), meta={"model": "boltz2", "boltz_version": "x"})
    wt = sequence_feature("gb1", GB1, "protein")
    node = structure_feature("fold", wt, FolderStructureBackend(tmp_path))

    result = node.evaluate()
    assert result.fidelity == "boltz"
    assert result.value.mean_plddt == pytest.approx(94.8)
    assert result.uncertainty == pytest.approx(0.052)
    assert result.meta["prediction"] == {"model": "boltz2", "boltz_version": "x"}


def test_node_recovers_after_a_missing_prediction_is_added(tmp_path):
    wt = sequence_feature("gb1", GB1, "protein")
    node = structure_feature("fold", wt, FolderStructureBackend(tmp_path))
    with pytest.raises(PredictionNotAvailable):
        node.evaluate()

    store(tmp_path, GB1)        # the user copies the Colab results in
    assert node.evaluate().fidelity == "boltz"


def test_label_is_part_of_the_cache_key(tmp_path):
    wt = sequence_feature("gb1", GB1, "protein")
    one = structure_feature("fold", wt, FolderStructureBackend(tmp_path, label="boltz2-seed0"))
    two = structure_feature("fold", wt, FolderStructureBackend(tmp_path, label="boltz2-seed1"))
    assert one.key() != two.key()
    # The folder path itself is not in the key, so moving the folder is harmless.
    moved = structure_feature("fold", wt, FolderStructureBackend(tmp_path / "elsewhere", label="boltz2-seed0"))
    assert one.key() == moved.key()

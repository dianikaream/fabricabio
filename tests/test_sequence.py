import pytest

from fabricabio.features import (
    SequenceData,
    apply_mutations,
    load_fasta,
    load_genbank,
    mutation_feature,
    normalize_sequence,
    parse_mutation,
    sequence_feature,
    write_fasta,
)

PROTEIN = "MKTAYIAKQR"  # M1 K2 T3 A4 Y5 I6 A7 K8 Q9 R10


# -- validation ---------------------------------------------------------------


def test_normalize_uppercases_and_strips_whitespace():
    assert normalize_sequence(" mkt\nay ", "protein") == "MKTAY"


@pytest.mark.parametrize("bad", ["MKTZ", "MK1T"])
def test_normalize_rejects_invalid_protein_characters(bad):
    with pytest.raises(ValueError):
        normalize_sequence(bad, "protein")


def test_normalize_rejects_empty_and_unknown_molecule():
    with pytest.raises(ValueError):
        normalize_sequence("   ", "protein")
    with pytest.raises(ValueError):
        normalize_sequence("ACGT", "lipid")


def test_dna_and_rna_alphabets_differ():
    assert normalize_sequence("ACGT", "dna") == "ACGT"
    assert normalize_sequence("ACGU", "rna") == "ACGU"
    with pytest.raises(ValueError):
        normalize_sequence("ACGU", "dna")


def test_sequence_feature_validates_immediately():
    with pytest.raises(ValueError):
        sequence_feature("bad", "MKT1", "protein")


def test_sequence_feature_result():
    node = sequence_feature("wt", " mktay ", "protein", seq_id="P1")
    result = node.evaluate()
    assert result.value == SequenceData(id="P1", molecule="protein", sequence="MKTAY")
    assert result.uncertainty == 0.0
    assert result.fidelity == "exact"


# -- mutation parsing --------------------------------------------------------


def test_parse_mutation():
    assert parse_mutation("a123g") == ("A", 123, "G")
    assert parse_mutation(" K2* ") == ("K", 2, "*")


@pytest.mark.parametrize("bad", ["", "A123", "123G", "A0G", "A12A", "AA12G"])
def test_parse_mutation_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        parse_mutation(bad)


# -- applying mutations -------------------------------------------------------


def test_apply_mutations_changes_only_the_named_positions():
    data = SequenceData("p", "protein", PROTEIN)
    assert apply_mutations(data, ["K2A", "R10W"]).sequence == "MATAYIAKQW"


def test_apply_mutations_checks_wild_type():
    data = SequenceData("p", "protein", PROTEIN)
    with pytest.raises(ValueError):
        apply_mutations(data, ["A2G"])  # position 2 is K, not A


def test_apply_mutations_checks_range_and_duplicates():
    data = SequenceData("p", "protein", PROTEIN)
    with pytest.raises(ValueError):
        apply_mutations(data, ["K99A"])
    with pytest.raises(ValueError):
        apply_mutations(data, ["K2A", "K2R"])


def test_apply_mutations_checks_new_residue_belongs_to_alphabet():
    data = SequenceData("d", "dna", "ACGT")
    with pytest.raises(ValueError):
        apply_mutations(data, ["A1U"])  # U is not DNA


# -- mutation nodes -------------------------------------------------------------


def test_mutation_node_end_to_end():
    wt = sequence_feature("wt", PROTEIN, "protein", seq_id="P1")
    mut = mutation_feature("k2a", wt, ["K2A"])
    result = mut.evaluate()
    assert result.value.sequence == "MATAYIAKQR"
    assert result.value.id == "P1|K2A"
    assert result.meta == {"mutations": ["K2A"], "parent_id": "P1"}


def test_double_mutant_by_chaining():
    wt = sequence_feature("wt", PROTEIN, "protein")
    single = mutation_feature("k2a", wt, ["K2A"])
    double = mutation_feature("r10w", single, ["R10W"])
    assert double.evaluate().value.sequence == "MATAYIAKQW"


def test_mutation_order_does_not_change_the_cache_key():
    wt = sequence_feature("wt", PROTEIN, "protein")
    one = mutation_feature("m", wt, ["R10W", "K2A"])
    two = mutation_feature("m", wt, ["K2A", "R10W"])
    assert one.key() == two.key()


def test_mutation_node_requires_at_least_one_mutation():
    wt = sequence_feature("wt", PROTEIN, "protein")
    with pytest.raises(ValueError):
        mutation_feature("empty", wt, [])


def test_editing_the_parent_revalidates_the_mutation():
    wt = sequence_feature("wt", PROTEIN, "protein")
    mut = mutation_feature("k2a", wt, ["K2A"])
    assert mut.evaluate().value.sequence == "MATAYIAKQR"

    # New parent has Q at position 2, so K2A no longer makes sense.
    wt.set_params(sequence="MQTAYIAKQR")
    assert not mut.is_fresh
    with pytest.raises(ValueError):
        mut.evaluate()


def test_mutation_results_cache_to_disk(tmp_path):
    from fabricabio.engine import DiskCache

    cache = DiskCache(tmp_path)
    wt = sequence_feature("wt", PROTEIN, "protein")
    mut = mutation_feature("k2a", wt, ["K2A"])
    first = mut.evaluate(cache)

    wt2 = sequence_feature("wt", PROTEIN, "protein")
    mut2 = mutation_feature("k2a", wt2, ["K2A"])
    assert mut2.evaluate(cache) == first
    assert not wt2.is_fresh  # upstream was never touched: served from cache


# -- file IO ---------------------------------------------------------------------


def test_write_fasta_wraps_lines(tmp_path):
    data = SequenceData("seq1", "dna", "ACGT" * 20)  # 80 characters
    path = tmp_path / "out.fasta"
    write_fasta(data, path, width=60)
    lines = path.read_text().splitlines()
    assert lines[0] == ">seq1"
    assert [len(x) for x in lines[1:]] == [60, 20]
    assert "".join(lines[1:]) == data.sequence


def test_write_fasta_accepts_a_result(tmp_path):
    node = sequence_feature("wt", PROTEIN, "protein", seq_id="P1")
    path = tmp_path / "p1.fasta"
    write_fasta(node.evaluate(), path)
    assert path.read_text() == f">P1\n{PROTEIN}\n"


def test_write_fasta_rejects_other_values(tmp_path):
    with pytest.raises(TypeError):
        write_fasta("not a sequence", tmp_path / "x.fasta")


def test_fasta_roundtrip_with_biopython(tmp_path):
    pytest.importorskip("Bio")
    original = SequenceData("P1", "protein", PROTEIN)
    path = tmp_path / "p1.fasta"
    write_fasta(original, path)

    (node,) = load_fasta(path, molecule="protein")
    assert node.evaluate().value == original


def test_load_fasta_guesses_dna(tmp_path):
    pytest.importorskip("Bio")
    path = tmp_path / "d.fasta"
    path.write_text(">d1\nATGGCGAAATTT\n")
    (node,) = load_fasta(path)
    assert node.evaluate().value.molecule == "dna"


def test_genbank_roundtrip_with_biopython(tmp_path):
    pytest.importorskip("Bio")
    from Bio import SeqIO
    from Bio.Seq import Seq
    from Bio.SeqRecord import SeqRecord

    record = SeqRecord(Seq("ATGGCGAAATTTGGG"), id="TEST1", name="TEST1", description="test")
    record.annotations["molecule_type"] = "DNA"
    path = tmp_path / "t.gb"
    SeqIO.write(record, str(path), "genbank")

    (node,) = load_genbank(path)
    value = node.evaluate().value
    assert (value.id, value.molecule, value.sequence) == ("TEST1", "dna", "ATGGCGAAATTTGGG")

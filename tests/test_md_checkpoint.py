import json

import numpy as np
import pytest

from fabricabio.backends.md_checkpoint import RunCheckpoint, run_fingerprint

R = 4  # residues in the toy system


def frames(n, offset=0.0):
    base = np.arange(n * R * 3, dtype=float).reshape(n, R, 3) + offset
    return {"ca": base, "amide_n": base + 1, "amide_h": base + 2}


def fresh(tmp_path, fingerprint="fp1"):
    checkpoint = RunCheckpoint(tmp_path / "run", fingerprint)
    checkpoint.start_fresh("SYSTEM PDB TEXT")
    return checkpoint


# -- fingerprints --------------------------------------------------------------------------


def test_fingerprint_changes_with_any_ingredient():
    base = run_fingerprint("pdb", {"seed": 0}, {"name": "b", "version": "1"})
    assert run_fingerprint("pdb", {"seed": 0}, {"name": "b", "version": "1"}) == base
    assert run_fingerprint("pdb2", {"seed": 0}, {"name": "b", "version": "1"}) != base
    assert run_fingerprint("pdb", {"seed": 1}, {"name": "b", "version": "1"}) != base
    assert run_fingerprint("pdb", {"seed": 0}, {"name": "b", "version": "2"}) != base


# -- saving and resuming ----------------------------------------------------------------------


def test_nothing_to_resume_before_the_first_save(tmp_path):
    assert fresh(tmp_path).resume() is None
    assert RunCheckpoint(tmp_path / "never-created", "fp1").resume() is None


def test_resume_returns_exactly_what_was_saved(tmp_path):
    checkpoint = fresh(tmp_path)
    checkpoint.save(3, "<State n=3/>", frames(3), extra={"n_protein_residues": R})
    resumed = checkpoint.resume()
    assert resumed.frames_done == 3 and resumed.state_xml == "<State n=3/>"
    assert resumed.system_pdb == "SYSTEM PDB TEXT"
    assert resumed.extra == {"n_protein_residues": R}
    for name, expected in frames(3).items():
        assert np.array_equal(resumed.arrays[name], expected)


def test_the_initial_zero_frame_save_resumes_with_empty_arrays(tmp_path):
    checkpoint = fresh(tmp_path)
    checkpoint.save(0, "<State n=0/>", {k: np.zeros((0, R, 3)) for k in ("ca", "amide_n", "amide_h")})
    resumed = checkpoint.resume()
    assert resumed.frames_done == 0 and resumed.arrays["ca"].shape == (0, R, 3)


def test_a_later_save_replaces_the_earlier_one_and_tidies_up(tmp_path):
    checkpoint = fresh(tmp_path)
    checkpoint.save(2, "<State n=2/>", frames(2))
    checkpoint.save(5, "<State n=5/>", frames(5))
    assert checkpoint.resume().frames_done == 5
    assert sorted(p.name for p in checkpoint.folder.glob("state_*.xml")) == ["state_5.xml"]
    assert not list(checkpoint.folder.glob("*.tmp"))


# -- crashes ------------------------------------------------------------------------------------


def test_a_crash_after_writing_frames_but_before_committing_is_harmless(tmp_path):
    checkpoint = fresh(tmp_path)
    checkpoint.save(3, "<State n=3/>", frames(3))
    # Simulate dying part-way through a later save: frames and state written, progress not updated.
    checkpoint._write_frames(frames(5))
    checkpoint._write_state(5, "<State n=5/>")
    resumed = checkpoint.resume()
    assert resumed.frames_done == 3 and resumed.state_xml == "<State n=3/>"
    assert resumed.arrays["ca"].shape == (3, R, 3)  # the extra frames are discarded
    assert np.array_equal(resumed.arrays["ca"], frames(3)["ca"])


def test_a_save_that_lost_frames_is_not_trusted(tmp_path):
    checkpoint = fresh(tmp_path)
    checkpoint.save(4, "<State n=4/>", frames(4))
    checkpoint._write_frames(frames(2))  # frames file now shorter than progress claims
    assert checkpoint.resume() is None


@pytest.mark.parametrize("damage", ["progress", "frames", "state", "system"])
def test_damaged_files_mean_start_fresh(damage, tmp_path):
    checkpoint = fresh(tmp_path)
    checkpoint.save(3, "<State n=3/>", frames(3))
    target = {
        "progress": checkpoint._progress,
        "frames": checkpoint._frames,
        "state": checkpoint.folder / "state_3.xml",
        "system": checkpoint._system,
    }[damage]
    if damage in ("progress", "frames"):
        target.write_bytes(b"garbage")
    else:
        target.unlink()
    assert checkpoint.resume() is None


# -- never mixing two different runs ----------------------------------------------------------------


def test_a_checkpoint_from_a_different_run_is_ignored(tmp_path):
    first = fresh(tmp_path, fingerprint="run-A")
    first.save(3, "<State n=3/>", frames(3))
    assert RunCheckpoint(first.folder, "run-B").resume() is None
    assert RunCheckpoint(first.folder, "run-A").resume().frames_done == 3


def test_starting_fresh_discards_the_old_run(tmp_path):
    checkpoint = fresh(tmp_path)
    checkpoint.save(3, "<State n=3/>", frames(3))
    checkpoint.start_fresh("NEW SYSTEM")
    assert checkpoint.resume() is None
    assert (checkpoint.folder / "system.pdb").read_text() == "NEW SYSTEM"
    assert not list(checkpoint.folder.glob("state_*.xml"))


def test_clear_removes_everything(tmp_path):
    checkpoint = fresh(tmp_path)
    checkpoint.save(1, "<State/>", frames(1))
    checkpoint.clear()
    assert not checkpoint.folder.exists() and checkpoint.resume() is None


def test_progress_file_is_plain_json(tmp_path):
    checkpoint = fresh(tmp_path)
    checkpoint.save(2, "<State/>", frames(2), extra={"n_protein_residues": R})
    progress = json.loads(checkpoint._progress.read_text())
    assert progress["frames_done"] == 2 and progress["fingerprint"] == "fp1"
    assert progress["state_file"] == "state_2.xml"

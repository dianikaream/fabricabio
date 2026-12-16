"""MACE-OFF as an ML-potential backend (optional; needs the mace-torch package).

Model: the pretrained MACE-OFF23 transferable organic force field (Kovacs et al.,
arXiv:2312.15211), trained on SPICE quantum-chemistry data (elements H, C, N, O, F,
P, S, Cl, Br, I). The weights are released under the Academic Software License
(ASL, non-commercial); mace-torch itself is MIT. Sizes: "small" (default, cheapest
on a CPU), "medium", "large".

Pipeline: the same structure preparation as the OpenMM MD backend (PDBFixer: missing
heavy atoms, then hydrogens at pH 7), a single-point energy + forces in vacuum, and
optionally a short L-BFGS relaxation with MACE itself (relax_steps > 0).

Model weights are looked up, in order: model_path; <model_dir>/MACE-OFF23_<size>.model
where model_dir defaults to $FABRICABIO_MACE_MODEL_DIR; then mace-torch's own cache
(~/.cache/mace). If none exists and allow_download is True, mace-torch downloads the
file from the ACEsuit/mace-off GitHub repository into its cache. The SHA-256 of the
weights is part of config(), so a different file never serves another file's cached
results.

Honest limits:
* Vacuum, no long-range electrostatics (MACE is local, 5 A cutoff per layer); ionized
  side chains at pH 7 are outside the neutral-molecule chemistry the model was mostly
  trained on. Treat absolute energies with care; differences between closely related
  structures are the intended use.
* A single model gives no uncertainty of its own (no committee).
* Energies and forces of one geometry are not free energies and not ddG.

torch / mace are imported only inside evaluate(), so the rest of the package works
without them; available() checks without importing torch.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import io
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np

from .mlpotential_base import MLPotentialEvaluation, MLPotentialUnavailable

MODEL_SIZES = ("small", "medium", "large")
MODEL_URL = "https://github.com/ACEsuit/mace-off/raw/main/mace_off23/MACE-OFF23_{size}.model"
_CALCULATORS: dict[tuple[str, str, str], Any] = {}  # loaded once per process
_SHA_CACHE: dict[tuple[str, float, int], str] = {}


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def mace_installed() -> tuple[bool, str]:
    """(True, "") if mace-torch and torch can be imported, else (False, why). No import."""
    def absent(module: str) -> bool:
        try:
            return importlib.util.find_spec(module) is None
        except (ImportError, ValueError):  # e.g. sys.modules[module] is None
            return True

    missing = [m for m in ("torch", "mace", "e3nn", "ase") if absent(m)]
    if missing:
        return False, (
            f"MACE is not installed (missing: {', '.join(missing)}); "
            "install mace-torch (and a CPU torch) to enable the ML-potential tier"
        )
    return True, ""


def _sha256(path: Path) -> str:
    stat = path.stat()
    key = (str(path.resolve()), stat.st_mtime, stat.st_size)
    if key not in _SHA_CACHE:
        h = hashlib.sha256()
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                h.update(chunk)
        _SHA_CACHE[key] = h.hexdigest()
    return _SHA_CACHE[key]


class MACEBackend:
    """MACE-OFF23 single point (and optional short relaxation) of a protein structure."""

    name = "mace-off23"

    def __init__(
        self,
        model: str = "small",
        model_path: str | Path | None = None,
        model_dir: str | Path | None = None,
        dtype: str = "float64",
        relax_steps: int = 0,
        relax_fmax_ev_a: float = 0.1,
        threads: int | None = None,
        allow_download: bool = True,
    ) -> None:
        if model not in MODEL_SIZES and model_path is None:
            raise ValueError(f"model must be one of {MODEL_SIZES} or give model_path")
        if dtype not in ("float32", "float64"):
            raise ValueError("dtype must be float32 or float64")
        if relax_steps < 0:
            raise ValueError("relax_steps must be >= 0")
        if relax_fmax_ev_a <= 0:
            raise ValueError("relax_fmax_ev_a must be positive")
        self.model = model
        self.model_path = None if model_path is None else Path(model_path)
        env_dir = os.environ.get("FABRICABIO_MACE_MODEL_DIR")
        self.model_dir = Path(model_dir) if model_dir else (Path(env_dir) if env_dir else None)
        self.dtype = dtype
        self.relax_steps = int(relax_steps)
        self.relax_fmax_ev_a = float(relax_fmax_ev_a)
        self.threads = threads  # not part of config: does not change results
        self.allow_download = allow_download
        self.version = _package_version("mace-torch") or "not-installed"

    # -- model file ---------------------------------------------------------------------

    @property
    def model_file_name(self) -> str:
        return self.model_path.name if self.model_path else f"MACE-OFF23_{self.model}.model"

    def resolve_model(self) -> Path | None:
        """Local weights file if one exists (no download)."""
        if self.model_path is not None:
            return self.model_path if self.model_path.is_file() else None
        candidates = []
        if self.model_dir is not None:
            candidates.append(self.model_dir / self.model_file_name)
        candidates.append(Path.home() / ".cache" / "mace" / self.model_file_name)
        return next((p for p in candidates if p.is_file()), None)

    def config(self) -> dict[str, Any]:
        path = self.resolve_model()
        return {
            "model": self.model_file_name.removesuffix(".model"),
            "model_sha256": None if path is None else _sha256(path),
            "dtype": self.dtype,
            "prepare": "pdbfixer-missing-atoms+H-pH7",
            "environment": "vacuum",
            "relax_steps": self.relax_steps,
            "relax_fmax_ev_a": self.relax_fmax_ev_a if self.relax_steps else None,
        }

    def available(self) -> tuple[bool, str]:
        ok, why = mace_installed()
        if not ok:
            return ok, why
        if self.resolve_model() is None and not (self.allow_download and self.model_path is None):
            return False, f"MACE model weights {self.model_file_name} not found and download is off"
        return True, ""

    def _calculator(self) -> Any:
        ok, why = self.available()
        if not ok:
            raise MLPotentialUnavailable(why)
        try:
            from mace.calculators import mace_off
        except Exception as error:  # broken install: report, do not crash the run
            raise MLPotentialUnavailable(f"importing mace failed: {error}") from error
        path = self.resolve_model()
        if path is None:  # allow_download and a named size
            target_dir = self.model_dir or Path.home() / ".cache" / "mace"
            target_dir.mkdir(parents=True, exist_ok=True)
            target = target_dir / self.model_file_name
            try:
                import urllib.request

                urllib.request.urlretrieve(MODEL_URL.format(size=self.model), target)
            except Exception as error:
                target.unlink(missing_ok=True)
                raise MLPotentialUnavailable(
                    f"downloading {self.model_file_name} failed: {error}"
                ) from error
            path = target
        key = (str(path.resolve()), self.dtype, "cpu")
        if key not in _CALCULATORS:
            import torch

            if self.threads:
                torch.set_num_threads(int(self.threads))
            _CALCULATORS[key] = mace_off(model=str(path), device="cpu", default_dtype=self.dtype)
        elif self.threads:
            import torch

            torch.set_num_threads(int(self.threads))
        return _CALCULATORS[key]

    # -- evaluation ---------------------------------------------------------------------

    @staticmethod
    def fixed_structure(pdb: str) -> tuple[Any, Any]:
        """PDBFixer completion + hydrogens at pH 7, like the MD backend.
        Returns the OpenMM (topology, positions).

        OpenMM places hydrogens whose position is not fixed by geometry (methyl,
        hydroxyl, amine H) at random before minimizing them, which moves single-point
        energies by several eV from call to call. The global random generator is
        seeded (and restored afterwards) so the same input gives the same structure
        (to about 0.002 A, the minimizer's own numerical noise).
        """
        from pdbfixer import PDBFixer

        state = random.getstate()
        random.seed(0)
        try:
            fixer = PDBFixer(pdbfile=io.StringIO(pdb))
            fixer.findMissingResidues()
            fixer.findMissingAtoms()
            try:
                fixer.addMissingAtoms(seed=0)
            except TypeError:  # older PDBFixer without the seed argument
                fixer.addMissingAtoms()
            fixer.addMissingHydrogens(7.0)
        finally:
            random.setstate(state)
        return fixer.topology, fixer.positions

    @staticmethod
    def prepare(pdb: str) -> tuple[list[str], np.ndarray, np.ndarray]:
        """fixed_structure() as (elements, residue_index, positions in A)."""
        from openmm import unit

        topology, positions = MACEBackend.fixed_structure(pdb)
        elements, residues = [], []
        for atom in topology.atoms():
            elements.append(atom.element.symbol)
            residues.append(atom.residue.index)
        xyz = np.asarray(positions.value_in_unit(unit.angstrom), dtype=float)
        return elements, np.asarray(residues, dtype=int), xyz

    def evaluate(self, pdb: str) -> MLPotentialEvaluation:
        calc = self._calculator()
        from ase import Atoms

        timings: dict[str, float] = {}
        t = time.perf_counter()
        elements, residue_index, positions = self.prepare(pdb)
        timings["prepare_s"] = time.perf_counter() - t

        model = calc.models[0]
        zs = [int(z) for z in calc.z_table.zs]
        e0 = model.atomic_energies_fn.atomic_energies.detach().cpu().numpy().reshape(-1)
        atoms = Atoms(symbols=elements, positions=positions)
        unknown = sorted({s for s, z in zip(elements, atoms.numbers, strict=True)
                          if int(z) not in zs})
        if unknown:
            raise ValueError(f"elements {unknown} are not covered by {self.model_file_name}")
        ref_per_atom = np.array([e0[zs.index(int(z))] for z in atoms.numbers])
        calc.reset()  # the calculator is shared: never serve a previous structure's result
        atoms.calc = calc

        def single_point() -> tuple[float, np.ndarray, np.ndarray]:
            # node_energy is the per-atom energy WITHOUT the isolated-atom references
            # (it sums to energy - sum(E0)); "energies" would include them.
            energy = float(atoms.get_potential_energy())
            forces = np.array(atoms.get_forces(), dtype=float)
            node = np.asarray(calc.results["node_energy"], dtype=float).reshape(-1)
            return energy, forces, node

        t = time.perf_counter()
        e_init, f_init, a_init = single_point()
        timings["single_point_s"] = time.perf_counter() - t
        steps = 0
        e_fin, f_fin, a_fin = e_init, f_init, a_init
        if self.relax_steps:
            from ase.optimize import LBFGS

            t = time.perf_counter()
            opt = LBFGS(atoms, logfile=None)
            opt.run(fmax=self.relax_fmax_ev_a, steps=self.relax_steps)
            steps = int(opt.nsteps)
            e_fin, f_fin, a_fin = single_point()
            timings["relax_s"] = time.perf_counter() - t
        return MLPotentialEvaluation(
            elements=tuple(elements),
            residue_index=residue_index,
            initial_positions_a=positions,
            final_positions_a=np.array(atoms.positions, dtype=float),
            initial_energy_ev=e_init,
            final_energy_ev=e_fin,
            reference_energy_ev=float(ref_per_atom.sum()),
            initial_forces_ev_a=f_init,
            final_forces_ev_a=f_fin,
            initial_atom_energy_ev=a_init,
            final_atom_energy_ev=a_fin,
            relax_steps=steps,
            timings_s=timings,
            meta={
                "packages": {
                    p: _package_version(p) for p in ("mace-torch", "torch", "e3nn", "ase")
                },
                "model_file": self.model_file_name,
                "license": "MACE-OFF23 weights: Academic Software License (non-commercial)",
            },
        )

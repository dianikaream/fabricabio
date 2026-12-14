"""AMOEBA polarizable MD through OpenMM's AMOEBA plugin (Milestone 1, AMOEBA item).

Same interface as OpenMMBackend (run(pdb, settings) -> Trajectory) and the same
pipeline: PDBFixer completes the structure, OpenMM minimizes, equilibrates and
runs production, and the trajectory is reduced to C-alpha frames, amide N-H
vectors and optional all-atom snapshots. Only the physics changes:

* force field: AMOEBA 2018 (amoeba2018.xml), polarizable atomic multipoles with
  induced dipoles, shipped with OpenMM itself;
* solvent: Generalized Kirkwood implicit solvent (amoeba2018_gk.xml). Explicit
  AMOEBA water is not supported by this backend yet: on a CPU it would be far too
  slow to be useful (see docs/amoeba-evaluation.md);
* no bond constraints, so 1 fs time steps (MDSettings.amoeba_defaults()).

Cost: OpenMM 8.6.1 on this box's CPU platform ran a 5-residue peptide (96 atoms)
at roughly 4 ns/day with GK solvent, and GB1 (56 residues) is ~10x the atoms.
Keep runs to a few picoseconds unless a GPU (CUDA/OpenCL) is available.

AMOEBA+ (charge penetration, charge transfer, charge flux) is NOT available in
OpenMM; see docs/amoeba-evaluation.md.
"""

from __future__ import annotations

from typing import Any

from .md_base import MDSettings
from .md_openmm import OpenMMBackend

AMOEBA_FORCEFIELDS = frozenset(
    {"amoeba2018.xml", "amoeba2018_gk.xml", "amoeba2013.xml", "amoeba2013_gk.xml"}
)
POLARIZATION = ("mutual", "extrapolated", "direct")


class AmoebaUnavailable(RuntimeError):
    """This OpenMM build cannot run AMOEBA (plugin or force field files missing)."""


def amoeba_support() -> dict[str, Any]:
    """What the installed OpenMM offers for AMOEBA. Cheap: no simulation is run."""
    import os

    import openmm
    from openmm import app

    data = os.path.join(os.path.dirname(app.__file__), "data")
    files = sorted(f for f in os.listdir(data) if f.startswith("amoeba"))
    forces = [n for n in ("AmoebaMultipoleForce", "AmoebaVdwForce",
                          "AmoebaGeneralizedKirkwoodForce", "AmoebaWcaDispersionForce",
                          "AmoebaTorsionTorsionForce", "HippoNonbondedForce")
              if hasattr(openmm, n)]
    platforms = [openmm.Platform.getPlatform(i).getName()
                 for i in range(openmm.Platform.getNumPlatforms())]
    return {
        "openmm_version": openmm.__version__,
        "forcefield_files": files,
        "forces": forces,
        "platforms": platforms,
        "available": "amoeba2018.xml" in files and "AmoebaMultipoleForce" in forces,
    }


class AmoebaBackend(OpenMMBackend):
    name = "openmm-amoeba2018"
    version = "1"

    def __init__(
        self,
        polarization: str = "mutual",
        induced_epsilon: float = 1e-5,
        n_snapshots: int = 0,
        threads: int | None = None,
        **kwargs: Any,
    ) -> None:
        """polarization: "mutual" (fully converged induced dipoles, the AMOEBA
        default), "extrapolated" (OPT approximation, faster) or "direct" (no mutual
        induction, fastest and least accurate). induced_epsilon: convergence target
        for mutual induced dipoles (Debye)."""
        if polarization not in POLARIZATION:
            raise ValueError(f"polarization must be one of {POLARIZATION}")
        if not 0 < induced_epsilon < 1:
            raise ValueError("induced_epsilon must be in (0, 1)")
        super().__init__(n_snapshots=n_snapshots, threads=threads, **kwargs)
        self.polarization = polarization
        self.induced_epsilon = induced_epsilon

    def config(self) -> dict[str, Any]:
        config = super().config()
        config.update(polarization=self.polarization, induced_epsilon=self.induced_epsilon)
        return config

    def _check_settings(self, settings: MDSettings) -> None:
        support = amoeba_support()
        if not support["available"]:
            raise AmoebaUnavailable(
                f"OpenMM {support['openmm_version']} has no usable AMOEBA support "
                f"(force field files: {support['forcefield_files']}, forces: {support['forces']})"
            )
        if not set(settings.forcefield) <= AMOEBA_FORCEFIELDS:
            raise ValueError(
                "the AMOEBA backend needs AMOEBA force field files, got "
                f"{list(settings.forcefield)}; use MDSettings.amoeba_defaults()"
            )
        has_gk = any(f.endswith("_gk.xml") for f in settings.forcefield)
        if settings.solvent != "implicit" or not has_gk:
            raise ValueError(
                "the AMOEBA backend supports Generalized Kirkwood implicit solvent only "
                "(solvent='implicit' with amoeba2018_gk.xml); explicit AMOEBA water is far "
                "too slow on a CPU and is not implemented yet"
            )
        if settings.timestep_fs > 1.0:
            raise ValueError("AMOEBA runs without bond constraints here: use timestep_fs <= 1.0")

    def _create_system(self, mm, app, unit, forcefield, topology, settings, kelvin):
        return forcefield.createSystem(
            topology,
            nonbondedMethod=app.NoCutoff,
            constraints=None,
            rigidWater=False,
            polarization=self.polarization,
            mutualInducedTargetEpsilon=self.induced_epsilon,
        )

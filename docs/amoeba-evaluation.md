# AMOEBA backend evaluation (Milestone 1)

Milestone 1 item: "AMOEBA backend: try OpenMM's AMOEBA support first, then evaluate
Tinker as a second backend, and confirm whether AMOEBA+ is available in the chosen
engine." Written 14 Dec 2026 on branch `amoeba-backend`. Sources were read on that
date; links are below each claim.

## Summary

| Question | Answer |
|---|---|
| Does OpenMM in this project's `.venv` run AMOEBA? | **Yes.** OpenMM 8.6.1 (CPU and Reference platforms only, no GPU on this box) ships `amoeba2018.xml` and `amoeba2018_gk.xml` and the AMOEBA force classes. A real simulation ran here (numbers below). |
| Is AMOEBA deprecated or removed in OpenMM? | No. AMOEBA 2018 is the recommended AMOEBA force field; only the older `amoeba2009`/`amoeba2013` files are marked deprecated. |
| Is AMOEBA+ available in OpenMM? | **No.** There is no AMOEBA+ force class or force field file in OpenMM 8.6.1; the upstream migration discussion (openmm/openmm#2375) is still open with no activity since Dec 2020. |
| Where is AMOEBA+ available? | In the Tinker family: Tinker-HP (CPU and GPU) lists AMOEBA+; canonical Tinker ships `amoebaplus.prm`; the Ren lab states Tinker9 (Tinker-GPU) has their AMOEBA+ development. None of these is installed here. |
| Chosen engine | OpenMM (AMOEBA 2018 + Generalized Kirkwood implicit solvent), implemented as `backends/md_amoeba.py`. Tinker is the documented second option if AMOEBA+ is needed; not implemented. |
| Is it usable on this box? | Only for tiny runs. Polarizable MD on this CPU is roughly 3.8-4.2 ns/day for a 96-atom peptide and much slower for GB1 (see measurements). |

## 1. What this environment actually has (measured, not assumed)

Checked with `.venv/bin/python` on 14 Dec 2026 (`fabricabio.backends.md_amoeba.amoeba_support()` reports the same):

- `openmm.__version__` = **8.6.1** (`8.6.1.dev-b399af4`); OpenMM 8.6.1 is also the latest upstream release (published 11 Sep 2026, per `gh release view -R openmm/openmm`).
- Force field files in `openmm/app/data`: `amoeba2009.xml`, `amoeba2009_gk.xml`, `amoeba2013.xml`, `amoeba2013_gk.xml`, `amoeba2018.xml`, `amoeba2018_gk.xml` (plus `iamoeba.xml`, a water model).
- Force classes present: `AmoebaMultipoleForce`, `AmoebaVdwForce`, `AmoebaGeneralizedKirkwoodForce`, `AmoebaWcaDispersionForce`, `AmoebaTorsionTorsionForce`, `HippoNonbondedForce`. No AMOEBA+ class (nothing for charge transfer, charge flux or AMOEBA+ charge penetration).
- Platforms: `Reference`, `CPU` (no CUDA/OpenCL: the box has no GPU).
- `ForceField('amoeba2018.xml', 'amoeba2018_gk.xml').createSystem(..., polarization='mutual')` builds a system with AmoebaMultipoleForce, AmoebaVdwForce, AmoebaGeneralizedKirkwoodForce, AmoebaWcaDispersionForce and AmoebaTorsionTorsionForce; valence terms come out as Custom*Force objects (consistent with the March 2021 plugin change described by Tinker-OpenMM below).

## 2. Measured performance on this box

Box: 8 vCPU "Intel(R) Xeon(R) Processor", no GPU, OpenMM CPU platform, 1 fs steps,
no constraints, AMOEBA 2018 + GK implicit solvent, Langevin middle integrator. Scripts:
`/workspace/fabricabio-runs/amoeba/probe.py` and `bench.py` (logs beside them).

| System | Atoms | Polarization | Production | ns/day |
|---|---|---|---|---|
| GB1 residues 1-5 (MTYKL), vacuum (probe) | 96 | mutual | 0.1 ps | 10.0 (CPU), 11.0 (Reference) |
| GB1 residues 1-5, GK implicit (probe) | 96 | mutual | 0.1 ps | 3.8 |
| GB1 residues 1-5, GK implicit (`AmoebaBackend`) | 96 | mutual | 1.0 ps | 3.8 |
| GB1 residues 1-5, GK implicit (`AmoebaBackend`) | 96 | extrapolated | 1.0 ps | 4.2 |
| GB1 full (56 aa), GK implicit (`AmoebaBackend`) | 855 | mutual | 0.4 ps | 0.077 (449 s wall for 0.4 ps; 869 s including minimization and 0.1 ps equilibration) |

Observations: the process used about one core (~110% CPU in `top`) and the CPU
platform was no faster than the Reference platform, which suggests the AMOEBA
kernels are not multithreaded on the CPU platform here. That is an observation from
this box, not a documented OpenMM statement. For comparison, the amber14/GBn2 runs
used for Milestone 1 are much faster, and even they are too slow on this CPU for
production-length validation.

At 0.077 ns/day, 1 ns of AMOEBA MD of GB1 would take about 13 days on this box.

What it means: AMOEBA is usable here for smoke tests and for picosecond-scale runs on
small systems. Anything like the nanosecond sampling needed for a stability estimate
needs a GPU (OpenMM's CUDA/OpenCL platforms, or Tinker9/Tinker-HP on an NVIDIA GPU).

## 3. OpenMM AMOEBA status (sources)

- The OpenMM 8.6 user guide has a chapter on the AMOEBA plugin: "OpenMM 8.6 provides a
  plugin that implements the AMOEBA polarizable atomic multipole force field from Jay
  Ponder's lab." It maps Tinker terms to OpenMM forces; supported options include
  mutual and direct polarization, and for solvation "Only born-radius='grycuk' and
  solvate='GK' supported".
  https://docs.openmm.org/latest/userguide/library/08_amoeba_plugin.html
- The OpenMM user guide's force field table lists `amoeba2018.xml` (AMOEBA 2018) and
  `amoeba2018_gk.xml` (Generalized Kirkwood) and marks `amoeba2013.xml` and
  `amoeba2009.xml` as "deprecated. It is recommended to use AMOEBA 2018 instead."
  It also says OpenMM can load Tinker files, "At present, only the AMOEBA force field is
  supported."
  https://docs.openmm.org/latest/userguide/application/02_running_sims.html
- OpenMM releases page: latest is 8.6.1.
  https://github.com/openmm/openmm/releases

## 4. AMOEBA+ (sources)

- **OpenMM: not available.** openmm/openmm#2375 "AMOEBA+ migrating to the latest
  OpenMM" describes an AMOEBA+ implementation built on the old AMOEBA plugin in a
  separate fork (vdW W-H combining rule, charge transfer, new polarization damping,
  charge penetration, charge flux) and discusses porting it, e.g. by adapting
  HippoNonbondedForce. The issue is **open**; its last update was 3 Dec 2020 (checked
  with `gh issue view 2375 -R openmm/openmm`). Only the W-H vdW combining rule was
  proposed upstream as a separate PR (openmm/openmm#2378).
  https://github.com/openmm/openmm/issues/2375 ·
  https://github.com/openmm/openmm/pull/2378 · fork:
  https://github.com/TinkerTools/tinker-openmm-archive
- **Tinker-HP: available.** README: "molecular dynamics package for large biomolecular
  systems with polarizable force fields (AMOEBA, AMOEBA+, HIPPO, ...)"; its feature
  table lists charge penetration, charge transfer and geometry-dependent charge flux on
  both CPU and GPU. The project site lists "AMOEBA, AMOEBA+, HIPPO" and gives the
  current release as Tinker-HP 1.3.0 (December 2026).
  https://github.com/TinkerTools/tinker-hp · https://tinker-hp.org/the-tinker-hp-software
- **Tinker9 (Tinker-GPU):** GPU rewrite of Tinker for NVIDIA GPUs (OpenACC + CUDA). The
  Ren lab wiki says that as of 2021 they "switched to Tinker9 for GPU simulations ...
  and has all our new development for AMOEBA+".
  https://github.com/TinkerTools/tinker9 · https://biomolmd.org/mw/index.php/Software:tinkergpu
- **Canonical Tinker (CPU):** distributes an `amoebaplus.prm` parameter file, and the
  Tinker repository has a commit titled "full support for AMOEBA+ including water
  parameters".
  https://dasher.wustl.edu/tinker/distribution/params/amoebaplus.prm ·
  https://github.com/TinkerTools/tinker

## 5. Tinker as the second backend (evaluation, not implemented)

- **Tinker-OpenMM** (Tinker front end, OpenMM back end) is effectively stuck: its README
  says that since 4 March 2021 OpenMM's AMOEBA plugin changes "break the Tinker-OpenMM
  interface" and it must be built against an OpenMM from before that date; Tinker's own
  `openmm/0README` says the same and that it needs CUDA. Not a viable route with
  OpenMM 8.6.1.
  https://github.com/TinkerTools/tinker-openmm ·
  https://github.com/TinkerTools/tinker/blob/release/openmm/0README
- **Tinker (CPU)**: would run AMOEBA and AMOEBA+ via its own executables
  (`dynamic`, `analyze`) and `.xyz`/`.key`/`.prm` files. A backend would have to
  convert the PDB to Tinker XYZ with atom types (e.g. Tinker's `pdbxyz`), write a key
  file, run `dynamic` as a subprocess and parse the archive back into C-alpha frames.
  Not installed here, and on a CPU it would face the same speed problem.
- **Tinker9 / Tinker-HP GPU**: the realistic way to get AMOEBA+ at useful speed, but
  both need an NVIDIA GPU (none on this box). Tinker-HP also runs on CPUs with MPI.

Recommendation: keep OpenMM AMOEBA 2018 as the in-process polarizable backend (done).
If AMOEBA+ is a hard requirement, add a Tinker9 or Tinker-HP subprocess backend on a
GPU machine (Colab or a rented GPU) behind the same `MDBackend` interface; that needs a
decision on compute first.

## 6. What was implemented

- `src/fabricabio/backends/md_amoeba.py`: `AmoebaBackend` (name `openmm-amoeba2018`,
  version 1, config includes polarization and the induced-dipole tolerance, so cache
  keys never mix with amber results), `amoeba_support()` probe, `AmoebaUnavailable`
  error. It reuses OpenMMBackend's pipeline (PDBFixer, minimize, equilibrate,
  production, snapshots) through two small hooks; only system creation differs.
- `MDSettings.amoeba_defaults()`: AMOEBA 2018 + GK, 1 fs, 0.2 ps equilibration,
  1 ps production.
- Design layer: `md.backend = "amoeba"` and `md.polarization` in design files and the
  workspace's Analyses panel; `designs/gb1_amoeba.json` (tiny GB1 T25A run). Old design
  files load unchanged.
- Limits: implicit (GK) solvent only; explicit AMOEBA water is refused with a clear
  error. No AMOEBA+. Checkpoint/resume works as in the amber backend but was not
  separately tested with AMOEBA. The stability node still rescores snapshots with
  amber14/GBn2, so an AMOEBA-based stability number mixes force fields.

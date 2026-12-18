# Fabricabio user guide

## 1. Installation

Fabricabio needs Python 3.11 or newer. The reference environment is the conda
environment in `environment.yml` (conda-forge: OpenMM, PDBFixer, Biopython, NumPy,
SciPy, MDTraj, pytest, ruff).

```bash
git clone https://github.com/dianikaream/fabricabio
cd fabricabio
conda env create -f environment.yml      # or reuse an existing Python 3.11 env
conda activate fabricabio
pip install -e .                         # core package
```

On the development box the environment is a virtualenv at `.venv`, so commands below
use `.venv/bin/python`.

### Optional extras

| Extra | Install | Enables |
| --- | --- | --- |
| `metabolic` | `pip install -e '.[metabolic]'` | COBRApy flux balance analysis for the metabolic-network node and the Cell scale (`model="cobra"`) |
| `sbol` | `pip install -e '.[sbol]'` | SBOL3 import/export (`sbol3` package). GenBank and FASTA I/O work without it (Biopython) |
| `logical` | `pip install -e '.[logical]'` (plus Java/GINsim/MaBoSS via `environment-colomoto.yml` or `scripts/setup_colomoto.sh`) | Full CoLoMoTo logical-network toolchain (GINsim `.zginml`, bioLQM fixpoints/trap spaces/conversion, MaBoSS/cmaboss CTMC, `mpbn`) for the Cell scale (`model="logical"`) |
| ML potential (MACE) | `pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install mace-torch` | Optional `ml_potential` tier (pretrained MACE-OFF23) |

There is no `[ml]` extra in `pyproject.toml`; MACE is installed by hand as above.

**MACE license note:** the pretrained MACE-OFF23 weights are distributed under an
Academic Software License (non-commercial use). Anyone planning commercial use
(for example through Dianitech) needs to check that license or leave the ML tier
off. The tier is optional and off by default.

**OpenMM:** runs on the CPU platform everywhere; CUDA/OpenCL platforms are used
automatically only if OpenMM finds a supported GPU.

Check the install:

```bash
.venv/bin/python -m pytest -q
```

## 2. Headless pipeline

```bash
.venv/bin/python scripts/run_gb1_stability.py T25A
```

runs sequence -> mutation -> structure -> MD of wild type and mutant -> stability
(ddG with an error bar). The wild-type structure is the stored Boltz prediction;
mutants are built by rebuilding side chains on that backbone.

## 3. Web CAD workspace

```bash
.venv/bin/python -m fabricabio.gui designs/gb1_demo.json      # open http://127.0.0.1:8765
```

`designs/gb1_demo.json` uses the stored GB1 Boltz structure with **fake** mutant,
MD and stability backends (instant, no physics, labelled FAKE). `designs/gb1_t25a.json`
is the real chain (OpenMM + linear-response stability), so pressing Run there starts
real MD, which takes minutes to hours on a CPU. Nothing is computed until you press
Run: editing, undo/redo and viewing never call a backend.

The top bar has Save, Undo/Redo, **Run selected**, **Run adaptive** and **Run all**,
and three tabs: **Design**, **Scale** and **Genome**.

### Design tab

- **Feature tree** (left) lists every node with a status chip (computed, cached,
  stale, not computed, error) and value +/- uncertainty. Below it are the **Jobs**
  panel and the edit **History**.
- **3D viewer** (middle, 3Dmol.js) colors the structure by pLDDT confidence, RMSF
  flexibility or mutations, and can play saved MD snapshots.
- **Click-to-refine:** shift-click or drag a residue range in the sequence strip, or
  shift-/Ctrl-click residues in the 3D viewer. The **Refine selection** bar then
  starts a region study as a job, either *region-only MD* or *full-structure MD read
  out for the region*. Studies are saved in the design file (`refinements`), are
  undoable and cached, and go stale when the structure or MD settings change. Only
  contiguous residue ranges can be selected. Region-only MD is an approximation of
  full MD (see `validation/m2_region_md.md`).
- **Right panels:** selected node details, adaptive-run decisions, target sequence,
  variants (mutations) and analyses (structure, MD and stability settings).

### Jobs panel

Run buttons submit jobs to the local job manager. Each job shows its state
(queued, running, completed, canceled, failed), a progress bar and the current
stage, with a per-job **Cancel**. Cancel stops a running MD simulation at its next
frame or equilibration slice; energy minimization and non-MD steps finish before a
cancel takes effect. Jobs run one at a time, in submission order, in the server
process. Remote jobs are not implemented (only the `JobBackend` interface exists),
and job history is kept in memory only.

### Scale tab (`?tab=scale`)

Protein / Cell / Tissue / Organism levels. Protein shows the real structure, MD and
ddG nodes. Cell can use the COBRApy metabolic model (`model="cobra"`, needs the
`metabolic` extra); with the default `model="none"` it is not modeled. Tissue and
Organism have no models yet and never show numbers.

### Genome tab (`?tab=genome`)

- **Load demo** attaches a synthetic two-contig genome (`DemoOrganism`: circular
  `chr1` + plasmid `pExpression`). **Clear** detaches it.
- **Contigs:** switch between chromosomes/plasmids, add, remove or rename contigs.
- **Annotation track:** a linear SVG track colored by role; origin-crossing features
  are split at the edges (no circular plasmid map yet).
- **Edits:** insert, delete, knock out, replace, substitute bases, mutate a codon,
  invert. Warnings (for example a premature stop codon or frameshift) appear live,
  and CDS features show translation checks. Edits are undoable from the top bar.
  A CDS can be synced to the protein target so downstream protein nodes update.
- **Import / Export:** GenBank, FASTA and SBOL3 (xml, ttl, nt, json-ld), including
  multi-record files. SBOL3 needs the `sbol` extra.

Limits: SBOL3 only (no SBOL2); CDS translation assumes intronless ORFs.

## 4. Reproducing benchmarks and validation

| Command | Output |
| --- | --- |
| `.venv/bin/python scripts/benchmark_suite.py --full` | `validation/m5_benchmarks.json`, `validation/m5_benchmarks.md` (all layers, including short MD) |
| `.venv/bin/python scripts/benchmark_suite.py --quick` | `validation/m5_benchmarks_quick.{json,md}` (no MD; used by tests) |
| `.venv/bin/python scripts/validate_gb1.py` | Milestone 1 GB1 MD validation |
| `.venv/bin/python scripts/validate_gb1_stability.py` | GB1 ddG stability benchmark |
| `.venv/bin/python scripts/validate_m3_metabolic.py` | `validation/m3_metabolic.{json,md}` |
| `.venv/bin/python scripts/validate_m5_assemblies.py` | `validation/m5_assemblies.{json,md}` |
| `.venv/bin/python scripts/run_m5_genome_sbol.py` | `validation/m5_genome_sbol.json` |

Other reports (`validation/m2_*.md`) were generated by the scripts named in their
headers or by their companion `.py` files. Timings depend on the machine and its
load; compare runs only on the same hardware.

`--output-dir DIR` sends benchmark reports elsewhere, and `--stem NAME` changes the
file name.

## 5. Responsible use

Fabricabio is meant for research design, primarily cancer research. Do not use it
to design pathogens, toxins or bioweapons. Read
[biosecurity-review.md](biosecurity-review.md) before sharing the tool publicly.

# Fabricabio architecture

Fabricabio is organized as a lazily evaluated feature graph. Every computation is a
node; every node returns a value together with an uncertainty and the fidelity that
produced it. Physics and data sources sit behind backend interfaces, so a fake,
local or (later) remote implementation can be swapped without changing the graph.

```
src/fabricabio/
  engine/     Result, Feature DAG, DiskCache, pickle-free serialization, run control
  backends/   structure, mutant builder, MD (amber, AMOEBA, region), CG, ML potential,
              stability, metabolic (COBRApy) backends and their fake counterparts
  features/   node types: sequence, structure, mutant, GNM, MD, surrogate, stability,
              ML potential, metabolic, assembly, coarse-grained, genome, genome I/O
  fidelity/   uncertainty signals, adaptive controller, calibration, thresholds,
              ranking, per-residue allocation
  design/     design documents, session (undo/redo), backend registry, job manager, views
  gui/        local web server (standard library) and static CAD workspace
  validation/ validation harness and metrics
```

## Result

`engine/result.py`: `Result(value, uncertainty, fidelity, meta)`. `uncertainty` is in
[0, 1] (0 exact, 1 no information); `fidelity` names the level that produced the
value (for example `surrogate`, `cg`, `md`, `fba`); `meta` holds extras such as
timings, backend names and structured uncertainty signals.

## Feature DAG and dirty-flag invalidation

`engine/graph.py`: a `Feature` has a name, kind, version, JSON parameters, a compute
function and upstream inputs. Inputs must exist before the node that uses them, so
the graph is acyclic by construction. A node's key is a SHA-256 hash of its kind,
version, parameters and the keys of all inputs.

- Evaluating a node twice runs it once (in-memory memoization).
- `set_params` invalidates that node and everything downstream, and nothing else.
- On a disk-cache hit the node's upstream inputs are not evaluated at all.

The design session builds this graph from a design document and adds a
session-level memory cache keyed by node key, so reopening or re-running reuses
results.

## Disk cache (pickle-free)

`engine/cache.py`: a content-addressed cache. Each entry is a folder
`<root>/<key[:2]>/<key>/` with `manifest.json` (structure and scalars) and
`arrays.npz` (numeric arrays, loaded with `allow_pickle=False`). Loading rebuilds
only known `fabricabio` dataclasses (`engine/serialization.py`), so a damaged or
tampered entry fails to load and is treated as a miss instead of running code.
Writes go to a staging folder and are moved into place atomically. `migrate_legacy`
is the only code that still reads old pickle entries, and only for caches you made
yourself.

## Uncertainty signals

`fidelity/signals.py`: `UncertaintySignal` objects record *why* a result is
uncertain: `kind`, normalized `value`, `raw` value and units, `source`,
`calibrated`, optional `per_residue` values and details. They are stored in
`Result.meta` under `uncertainty_signals`. Only normalizations checked against
observed errors are marked calibrated; the rest are heuristics. The adaptive
controller (`fidelity/adaptive.py`) uses them to decide whether to accept a cheap
estimate, refine with MD, or flag a node. Threshold provenance is in
`validation/calibrated_thresholds.json`.

## Backend registry

`design/registry.py`: `BackendRegistry` maps the choices in a design document
(structure source, mutant builder, MD backend including `amoeba` and region MD,
stability estimator) to backend objects, and resolves paths relative to the project
root. Scale levels use `scale_builders`, keyed by `(level, model)`, for example
`("cell", "cobra")`. Backends implement small protocols (`MDBackend`,
`CGBackend`, `MetabolicBackend`, `MLPotentialBackend`, ...), and fake backends
make tests and demos fast and deterministic.

## Cooperative cancellation and progress

`engine/control.py`: a job or run installs a `RunControl` (cancel event plus a
progress callback) with `use_control()`. Long loops, such as the OpenMM MD, region
MD and CG integration loops, call `checkpoint()` between chunks. It reports progress
and raises `RunCancelled` if cancellation was requested, so a simulation stops
within about one frame. A cancelled node raises before anything is cached, so no
partial result is stored. `RunCancelled` derives from `BaseException` so per-node
error handling does not swallow it. Energy minimization and single-call non-MD
steps cannot be interrupted.

## Job manager

`design/jobs.py`: `JobManager` runs jobs (`run`, `adaptive`, `refine`) on one worker
thread, one at a time in submission order. Each `Job` records status (queued,
running, completed, canceled, failed), progress, stage text, per-node progress and
`backend_kind`. `JobBackend` is the protocol a runner implements; today only
`LocalJobBackend` exists, and remote execution is not implemented. History is in
memory (last 100 jobs). The web server exposes `/api/jobs`, `/api/jobs/<id>`,
`/api/jobs/<id>/cancel` and `/api/refine`.

## Design layer and web workspace

`design/document.py` defines the design file schema (`fabricabio.design/1`) with
optional sections (`scales`, `refinements`, `genome`) so older files still load.
`design/session.py` holds the document, the graph, undo/redo history (a command
pattern over document snapshots) and run state. `gui/server.py` serves the static
workspace and a JSON API on 127.0.0.1 by default; it only reads and writes design
files inside its designs folder.

## Scale layers

| Layer | Implementation |
| --- | --- |
| Sequence / genome | `features/sequence.py`, `features/genome.py` (`GenomeData`, `MultiGenomeData`), `features/genome_io.py` (GenBank, FASTA, SBOL3) |
| Protein | structure, mutant, GNM, MD, region MD, surrogate, stability, ML potential nodes |
| Assemblies / membranes | `features/assembly.py`, `features/coarse_grained.py`, `backends/cg_openmm.py` (C-alpha Go-like model, implicit bilayer slab) |
| Cell (metabolic) | `features/metabolic.py`, `backends/metabolic_cobra.py` |
| Tissue / organism / logical networks | not modeled yet (Milestone 6 plans a logical-network node) |

## Benchmarks

`benchmarks.py` and `scripts/benchmark_suite.py` time each layer in its own
subprocess and write `validation/m5_benchmarks.{json,md}`. See
[performance-and-scaling.md](performance-and-scaling.md).

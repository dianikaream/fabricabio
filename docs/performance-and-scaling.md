# Performance profiling and hardware / cloud-scaling decisions

Milestone 5 item: "Performance profiling and hardware upgrade or cloud-scaling
decisions." Written 18 Dec 2026 on branch `milestone-5-hardening`.

Two kinds of numbers appear below, and they are labelled:

- **Measured in this benchmark run:** from `validation/m5_benchmarks.json`, produced
  by `.venv/bin/python scripts/benchmark_suite.py --full` on this box (18 Dec 2026).
- **From earlier reports:** measured previously on the same box and recorded in
  `validation/` or `docs/amoeba-evaluation.md`; the source file is named each time.

Any time estimate derived from a throughput is marked as *derived*. No hardware
prices, GPU speed-ups or cloud timings are given, because none were measured here.

## 1. Machine

Measured in this benchmark run: Intel(R) Xeon(R) Processor (x86_64, KVM virtual
machine), 8 logical CPUs, 15.63 GiB RAM, no GPU OpenMM platform (Reference and CPU
only). Python 3.11.18, OpenMM 8.6.1, COBRApy 0.32.1, sbol3 1.2.0.post0, NumPy 2.4.6,
SciPy 1.17.1. torch and mace-torch are not installed in the current `.venv`.

## 2. Measured profile (this benchmark run)

Each stage ran in its own subprocess. Peak RSS is that process's high-water mark,
including imported libraries.

| Layer | Measurement | Peak RSS |
| --- | --- | ---: |
| DAG + disk cache (GB1 demo, fake physics, 11 nodes, median of 5) | cold 0.365 s; warm disk-cache hit 0.0079 s; in-memory hit 0.00009 s | 58.6 MiB |
| Genome editing + I/O (DemoOrganism, 2 contigs, 1297 bp, 4 edits) | edit batch 0.0045 s; GenBank export 0.0024 s, import 0.0039 s; SBOL3 ttl export 0.656 s, `doc.validate()` 0.574 s; SBOL3 xml export 0.735 s, `doc.validate()` 0.559 s | 201.6 MiB |
| Metabolic FBA (COBRApy `e_coli_core`) | model load 0.381 s; one FBA solve 0.0049 s; 136-gene knockout scan 0.051 s; 200-sample Monte Carlo + sensitivity (6 enzymes) 2.58 s | 346.4 MiB |
| CG assembly MD, 1AY7 (185 residues, 4 threads, 10 ps eq + 100 ps prod) | wall 4.68 s; **2075 ns/day** (production) | 69.3 MiB (stage) |
| CG membrane MD, 1AFO (80 residues, implicit membrane, same settings) | wall 2.50 s; **3830 ns/day** (production) | 69.3 MiB (stage) |
| All-atom MD, 1PGB GB1 (56 residues, Amber14/GBn2, 4 threads, 0.2 ps eq + 2 ps prod) | wall 104.55 s; **1.653 ns/day** (whole-run wall) | 117.4 MiB (stage) |
| Surrogate (synthetic timing workload, 616 x 6 training rows) | fit 4.13 s; predict 0.070 s per 56-row call | 117.4 MiB (stage) |

Round-trip checks in the same run: GenBank, SBOL3 ttl and SBOL3 xml round trips were
equal, and SBOL3 validation reported 0 errors and 0 warnings.

Notes on the measurements:

- Stage wall times are larger than the sum of sub-stages because they include
  importing libraries (for example sbol3 with its validation stack, and COBRApy).
- The all-atom backend reports one `wall_seconds` for the whole run, so its ns/day
  uses the whole-run wall time, as in `validation/m5_assemblies.md`. The CG backend
  reports production time separately, and its ns/day uses production only.
- Genome edits themselves are milliseconds; SBOL3 export and validation dominate
  that stage, at well under a second each.

## 3. Earlier measurements on this box (from earlier reports)

| Workload | Measurement | Source |
| --- | --- | --- |
| All-atom GBn2, 1PGB, 4 threads, 2 ps | 1.57 ns/day (109.90 s) | `validation/m5_assemblies.md` |
| CG 1AY7 / 1AFO, 3 seeds x 500 ps | 1944 / 3677 ns/day | `validation/m5_assemblies.md` |
| Calibration MD, 24 runs of 40 ps GB1, several in parallel | 36,472 s production in total, 1.3-2.6 ns/day | `validation/m2_mace.md`, `validation/m2_calibration.json` |
| Region-only MD vs full MD on GB1 | about 3.47x faster per region [2.62, 4.65] in production time, but more total wall time at a fixed residue budget | `validation/m2_region_md.md` |
| AMOEBA 2018 + GK, GB1 (855 atoms) | 0.077 ns/day; about 13 days per ns (*derived* in that doc) | `docs/amoeba-evaluation.md` |
| AMOEBA 2018 + GK, 96-atom peptide | 3.8-4.2 ns/day | `docs/amoeba-evaluation.md` |
| MACE-OFF23 small, GB1 (855 atoms) | 1.07-1.33 s per energy + forces; about 70 s with a 60-step relaxation | `validation/m2_mace.md` |
| MACE-OFF23 medium | about 4.9 s per energy + forces | `validation/m2_mace.md` |

The new run agrees with the earlier ones within normal run-to-run variation:
all-atom 1.653 vs 1.57 ns/day, CG 2075 vs 1944 and 3830 vs 3677 ns/day (the CG runs
here were shorter: 100 ps production instead of 500 ps).

Boltz structure prediction is not run by Fabricabio on this box: the structure
backend reads predictions made in a Colab notebook. No Boltz timing was measured
here, and none is quoted.

## 4. What already runs interactively on this CPU

- **Genome editing and GenBank I/O:** milliseconds. **SBOL3 export + validation:**
  under 1.5 s per format, plus library import.
- **Metabolic FBA:** one solve about 5 ms, a full knockout scan about 0.05 s, and a
  200-sample Monte Carlo with sensitivity about 2.6 s.
- **DAG and cache:** a warm disk-cache reload of the demo design takes about 8 ms.
- **Surrogate:** prediction is well under 0.1 s; fitting takes a few seconds.
- **Coarse-grained assemblies and membranes:** about 2,000-3,800 ns/day, so hundreds
  of picoseconds to nanoseconds finish in seconds.

These layers are not the bottleneck.

## 5. Bottlenecks

| Bottleneck | Bound by | Evidence |
| --- | --- | --- |
| All-atom implicit-solvent MD (Amber14/GBn2) | CPU | 1.65 ns/day here. *Derived:* 1 ns is about 0.6 days and 100 ns about 60 days of continuous CPU time for one 56-residue GB1 run. Production-length validation (Milestone 1 "done when") is out of reach on this box |
| AMOEBA polarizable MD | CPU | 0.077 ns/day for GB1; the earlier evaluation observed roughly one core in use |
| MACE-OFF23 | CPU | about 1.3 s per evaluation (small), about 5 s (medium); a relaxation about 70 s per structure |
| Boltz structure prediction | GPU (not available here) | Only via the Colab notebook; no automated remote backend |
| Explicit-solvent MD | CPU | available but slower than implicit; not benchmarked in this run |
| Independent replicas / mutants | scheduling | the job manager runs one job at a time in one process; MD uses a fixed thread count (4 in these benchmarks), so part of the 8 cores sits idle during a single MD job |

Memory is not a constraint for the current workloads: the largest stage peak RSS
measured was 346 MiB (COBRApy), against 15.6 GiB RAM.

## 6. Recommendations

### Software-level wins (no new hardware)

1. **Process-level parallelism for independent work.** Replicas, mutants and region
   studies do not depend on each other. A process pool (or several job workers) with
   fewer OpenMM threads per process could use the idle cores. This has not been
   implemented or measured yet; benchmark it before relying on it. The content-hashed
   disk cache already makes parallel writers safe (atomic writes, identical keys).
2. **Keep caching aggressive.** Warm disk hits are about 46x faster than cold runs
   on the demo design (0.365 s vs 0.0079 s), and memory hits are faster still.
3. **Keep cheap tiers on the CPU.** Genome/SBOL, FBA, surrogate and CG assemblies are
   interactive here; moving them to a GPU is not needed.
4. **Lazy SBOL3 import** would shave library import from interactive exports, a
   minor gain.

### Hardware and cloud

1. **Local NVIDIA GPU (workstation or the user's own machine).** OpenMM's CUDA
   platform would speed up all-atom, explicit-solvent and AMOEBA MD, which is what
   production-length validation needs. GPU speed-ups were not measured here; run
   `scripts/benchmark_suite.py --full` on the GPU machine to get comparable numbers.
2. **Rented cloud GPU or Google Colab.** Already the path used for Boltz predictions.
   Suitable for Boltz, production-length MD ensembles, and MACE if it becomes useful.
   Needs the remote structure backend and a remote `JobBackend` (only the interface
   exists) so jobs can be submitted, monitored and cancelled from the workspace.
3. **Decision rule:** stay on CPU for design, genome, metabolic, surrogate and CG
   work. Use a GPU (local if one is available, otherwise rented or Colab) only for
   all-atom production MD, AMOEBA, MACE batches and structure prediction. Record
   GPU benchmark numbers with the same suite before committing to a provider.
4. **Licensing:** MACE-OFF23 weights are under a non-commercial academic license;
   check it before commercial use.

## 7. Reproducing

```bash
.venv/bin/python scripts/benchmark_suite.py --full --output-dir validation
.venv/bin/python scripts/benchmark_suite.py --quick --output-dir /tmp/bench   # no MD
```

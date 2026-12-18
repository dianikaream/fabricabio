# Fabricabio documentation

Fabricabio is a CAD-style, AI-adaptive multiscale simulation tool for genetic
engineering design, written in Python. It is aimed primarily at cancer research.

| Document | What it covers |
| --- | --- |
| [user-guide.md](user-guide.md) | Installation (core and optional extras), running the web workspace, the Design / Scale / Genome tabs, jobs, and reproducing the benchmark and validation suites |
| [architecture.md](architecture.md) | Core architecture: `Result`, the `Feature` DAG, invalidation, the disk cache, uncertainty signals, backend registry, cancellation and the job manager |
| [performance-and-scaling.md](performance-and-scaling.md) | Measured performance on the CPU dev box, bottlenecks, and hardware / cloud-scaling recommendations |
| [biosecurity-review.md](biosecurity-review.md) | Pre-public-sharing safety and biosecurity review and guardrail checklist |
| [amoeba-evaluation.md](amoeba-evaluation.md) | Milestone 1 evaluation of OpenMM AMOEBA and Tinker |

Validation reports live in [`../validation/`](../validation/), including
`m5_benchmarks.md` (the benchmark suite output). The milestone checklist is in the
[top-level README](../README.md).

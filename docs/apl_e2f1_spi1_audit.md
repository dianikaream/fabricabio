# APL / EZH2 Single-Mutant Sensitivity Benchmark Audit (`E2F1 OE` & `SPI1 OE`)

**Reference:** Sánchez-Villanueva JA, N'Guyen L, Poplineau M, Duprez E, Remy É, Thieffry D (2025). *Predictive modelling of acute Promyelocytic leukaemia resistance to retinoic acid therapy.* Briefings in Bioinformatics 26(1):bbaf002. DOI: `10.1093/bib/bbaf002`.

## Executive Finding
FabricaBio's SBML-qual boolean rules, exact fixed points (21 global / 21 canonical EZH2 edgetic / 12 EZH2 KO), minimal trap spaces, and CTMC/MaBoSS stochastic trajectories match Sánchez-Villanueva et al. (2025) **100%**.

The previously disclosed discrepancy—where FabricaBio's single-mutant sensitivity scan in `PLZF::RARA, RA=2` flagged `E2F1 OE` as blocking differentiation and `SPI1 OE` as blocking proliferation—is **not** a bug in the model rules or solver. It is a **phenotype-scoring protocol difference** caused by forcing strict mutual exclusion on the two output readout nodes (`E2F1` and `SPI1`):

| Perturbation | Exact Fixed Points (`E2F1`, `SPI1`, `CDKN1A`) | Stochastic State Probabilities (GMP, N=2000) | Strict Exclusive Phenotypes | Marginal Marker Activity |
|---|---|---|---|---|
| **`E2F1 OE`** | `(1, 1, 1)` and `(1, 0, 0)` | `E2F1 -- SPI1 -- CDKN1A`: **0.728**<br>`E2F1`: **0.272** | `proliferative` = 0.272<br>`differentiated` = **0.000**<br>`other (hybrid)` = **0.728** | `P(SPI1=1)` = **0.728** (not blocked)<br>`P(E2F1=1)` = **1.000** |
| **`SPI1 OE`** | `(0, 1, 1)` and `(1, 1, 0)` | `SPI1 -- CDKN1A`: **0.8845**<br>`E2F1 -- SPI1`: **0.1155** | `differentiated` = 0.8845<br>`proliferative` = **0.000**<br>`other (hybrid)` = **0.1155** | `P(E2F1=1)` = **0.1155** (not blocked)<br>`P(SPI1=1)` = **1.000** |

### Why this happens
1. In the published model, `E2F1` (proliferation marker) and `SPI1` (differentiation marker) are downstream phenotype readout nodes.
2. When `E2F1` is clamped to `1` (`E2F1 OE`), the differentiation pathway (`RARA -> SPI1, CDKN1A`) remains fully active, yielding the hybrid attractor `(E2F1=1, SPI1=1, CDKN1A=1)`. Because `classify_apl_phenotype()` requires `SPI1 == 1 and E2F1 == 0` for `"differentiated"`, that attractor is classified as `"other"`, dropping exclusive `P(differentiated)` to `0.0`.
3. Symmetrically, when `SPI1` is clamped to `1` (`SPI1 OE`), the resistant proliferative attractor still activates `E2F1=1` (`CDKN1A=0`), yielding the hybrid attractor `(E2F1=1, SPI1=1, CDKN1A=0)`. Because `classify_apl_phenotype()` requires `E2F1 == 1 and SPI1 == 0` for `"proliferative"`, that attractor is classified as `"other"`, dropping exclusive `P(proliferative)` to `0.0`.

## Resolution in FabricaBio
- `classify_apl_phenotype()` remains unchanged so hybrid states are never silently hidden.
- `perturbation_scan_feature(..., protocol="published" | "exclusive")` now explicitly exposes both protocols:
  - `protocol="published"` (marginal marker activity `P(SPI1=1)` and `P(E2F1=1)`): **exact 100% match** with Sánchez-Villanueva et al. (2025):
    - **Blocking differentiation (3/3):** `PLZF_RARA OE`, `RARA KO`, `SPI1 KO` (0 extra, 0 missing).
    - **Blocking proliferation (10/10):** `CAK KO`, `CDKN1A OE`, `CDKN1B OE`, `CEBPAB OE`, `E2F1 KO`, `EZH2 KO`, `MYC KO`, `PLZF_RARA KO`, `RB1 OE`, `USP37 KO` (0 extra, 0 missing).
  - `protocol="exclusive"` (default for backward compatibility): preserves the strict mutually exclusive phenotype view and explicitly annotates hybrid states.
- `run_apl_benchmark_audit()` and `GET /api/logical/apl-audit` expose the full side-by-side comparison.

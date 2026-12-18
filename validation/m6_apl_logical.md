# Milestone 6 Validation: APL Retinoic Acid Resistance Logical Model

## Provenance
- **Paper:** Sánchez-Villanueva JA, N'Guyen L, Poplineau M, Duprez E, Remy É, Thieffry D (2025). Predictive modelling of acute Promyelocytic leukaemia resistance to retinoic acid therapy. Briefings in Bioinformatics 26(1):bbaf002. DOI: 10.1093/bib/bbaf002
- **Model Repository:** https://ginsim.github.io/models/2024-mammal-promyelocytic-leukaemia/ (Zenodo DOI: `10.5281/ZENODO.10901795`)
- **SBML-qual file:** `data/models/SanchezVillanueva_RA_APL_model_19Nov2024.sbml` (36 species, 33 transitions, 131 arcs)
- **Backend used:** `colomoto-mpbn-cmaboss` (total runtime: **21.06 s** on CPU)
- **CoLoMoTo toolchain status on this box:** `biolqm`=no, `clingo`=yes, `cmaboss`=yes, `ginsim`=no, `java`=no, `maboss`=no, `mpbn`=yes, `pyboolnet`=no

## 1. Global Exact Attractors & Minimal Trap Spaces (All 12 Input Combinations)

| Variant | Fixed Points (ours / Python / published) | Minimal Trap Spaces (ours / published) | Cyclic | Exact Match |
| --- | --- | --- | --- | --- |
| `no_perturbation` | 21 / 21 / 21 | 21 / 21 | False | YES |
| `ezh2_canonical_edgetic` | 21 / 21 / 21 | 21 / 21 | False | YES |
| `ezh2_ko` | 12 / 12 / 12 | 12 / 12 | False | YES |

## 2. RA-Dose Scenarios Across Genetic Backgrounds (9 Biologically Relevant Combinations)

| Background | RA Dose | FPs (ours / pub) | Phenotypes (ours vs published) | MaBoSS P(Prolif) | MaBoSS P(Diff) | MaBoSS P(Arr) | Match |
| --- | ---: | --- | --- | ---: | ---: | ---: | --- |
| `WT` | 0 | 2 / 2 | arrested, proliferative | 0.1528 | 0.0000 | 0.8472 | YES |
| `WT` | 1 | 1 / 1 | differentiated | 0.0000 | 1.0000 | 0.0000 | YES |
| `WT` | 2 | 1 / 1 | differentiated | 0.0000 | 1.0000 | 0.0000 | YES |
| `PML::RARA` | 0 | 2 / 2 | arrested, proliferative | 0.2533 | 0.0000 | 0.7467 | YES |
| `PML::RARA` | 1 | 2 / 2 | differentiated, proliferative | 0.1612 | 0.8388 | 0.0000 | YES |
| `PML::RARA` | 2 | 1 / 1 | differentiated | 0.0000 | 1.0000 | 0.0000 | YES |
| `PLZF::RARA` | 0 | 2 / 2 | arrested, proliferative | 0.2590 | 0.0000 | 0.7410 | YES |
| `PLZF::RARA` | 1 | 2 / 2 | differentiated, proliferative | 0.1258 | 0.8742 | 0.0000 | YES |
| `PLZF::RARA` | 2 | 2 / 2 | differentiated, proliferative | 0.1257 | 0.8743 | 0.0000 | YES |

## 3. EZH2 Canonical (`EZH2:PRC2%0`) vs Non-Canonical (`EZH2 KO`) Comparison

**Matches published conclusion:** YES

> At PLZF::RARA RA=2: unperturbed (21 global FPs, P(prolif)=0.126) and canonical-only EZH2:PRC2%0 (21 global FPs, P(prolif)=0.124) both retain the resistant proliferative attractor, whereas full EZH2 KO (12 global FPs, P(prolif)=0.000) eliminates proliferation completely — matching Sánchez-Villanueva et al. (2025).

| Variant | RA | Global FPs | Scenario Phenotypes | MaBoSS P(Prolif) | MaBoSS P(Diff) | Rate Ensemble P(Prolif) mean ± std [95% CI] |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| No perturbation | 1 | 21 | differentiated, proliferative | 0.1258 | 0.8742 | 0.1205 ± 0.1471 [0.0019, 0.4586] |
| No perturbation | 2 | 21 | differentiated, proliferative | 0.1258 | 0.8742 | 0.1606 ± 0.1699 [0.0192, 0.5163] |
| EZH2:PRC2%0 (canonical inhibition / GSK126) | 1 | 21 | differentiated, proliferative | 0.1243 | 0.8757 | 0.1542 ± 0.1321 [0.0211, 0.4067] |
| EZH2:PRC2%0 (canonical inhibition / GSK126) | 2 | 21 | differentiated, proliferative | 0.1243 | 0.8757 | 0.1197 ± 0.1244 [0.0071, 0.3624] |
| EZH2 KO (total loss / MS1943) | 1 | 12 | differentiated | 0.0000 | 1.0000 | 0.0000 ± 0.0000 [0.0000, 0.0000] |
| EZH2 KO (total loss / MS1943) | 2 | 12 | differentiated | 0.0000 | 1.0000 | 0.0000 ± 0.0001 [0.0000, 0.0003] |

## 4. Single-Mutant Perturbation Scan (29 Published Sensitivity Nodes, `PLZF::RARA`, `RA=2`)

- **Baseline (MaBoSS, 4,000 samples):** P(prolif) = 0.1295, P(diff) = 0.8705 (published notebook baseline ≈ 0.125 / 0.875)
- **Blocking differentiation (ours, n=4):** E2F1 OE, PLZF_RARA OE, RARA KO, SPI1 KO
- **Blocking differentiation (published, n=3):** PLZF_RARA OE, RARA KO, SPI1 KO — **Exact match: NO**
- **Blocking proliferation (ours, n=11):** CAK KO, CDKN1A OE, CDKN1B OE, CEBPAB OE, E2F1 KO, EZH2 KO, MYC KO, PLZF_RARA KO, RB1 OE, SPI1 OE, USP37 KO
- **Blocking proliferation (published, n=10):** CAK KO, CDKN1A OE, CDKN1B OE, CEBPAB OE, E2F1 KO, EZH2 KO, MYC KO, PLZF_RARA KO, RB1 OE, USP37 KO — **Exact match: NO**

## 5. Model-Choice Uncertainty (Update Schemes & Stochastic Rate Ensemble, `PLZF::RARA`, `RA=2`)

- **Update schemes:** asynchronous/most-permissive fixed points = 2, synchronous fixed points = 2, synchronous cycles detected = False (**agreement: True**).
- **Rate perturbation ensemble** (24 draws, independent log10 σ = 0.5 on all 33 internal nodes): P(prolif) = **0.1863 ± 0.2001** (95% CI [0.0025, 0.6438]).
- **Emitted `UncertaintySignal`s:** 2 signals attached to `Result.meta['uncertainty_signals']`.

## 6. Stretch Goal: Cross-Scale Molecular `ddG ± σ` → `EZH2` → APL Phenotype (`PLZF::RARA`, `RA=2`)

Propagating a hypothetical destabilizing mutation in `EZH2` (`ddG` from 0 to +8 kcal/mol, `σ = 1.0 kcal/mol`, `ΔG_wt = -5.0 kcal/mol`, T = 310.15 K) via the two-state Boltzmann folded fraction into `EZH2` transition rates / knockout:

| EZH2 ddG (kcal/mol) | σ (kcal/mol) | Folded Fraction (mean ± std) | P(Prolif) mean ± std | P(Prolif) 95% CI | P(Diff) mean |
| ---: | ---: | --- | --- | --- | ---: |
| +0.0 | 1.0 | 0.9997 ± 0.0006 | 0.1279 ± 0.0004 | [0.1275, 0.1287] | 0.8721 |
| +2.0 | 1.0 | 0.9858 ± 0.0151 | 0.1279 ± 0.0005 | [0.1270, 0.1287] | 0.8721 |
| +4.0 | 1.0 | 0.7730 ± 0.1829 | 0.1280 ± 0.0009 | [0.1263, 0.1292] | 0.8720 |
| +5.0 | 1.0 | 0.4964 ± 0.2677 | 0.1271 ± 0.0015 | [0.1239, 0.1291] | 0.8729 |
| +6.0 | 1.0 | 0.2327 ± 0.2172 | 0.1246 ± 0.0027 | [0.1210, 0.1284] | 0.8754 |
| +8.0 | 1.0 | 0.0191 ± 0.0326 | 0.0456 ± 0.0601 | [0.0000, 0.1231] | 0.9544 |

- *Note on reporter-node clamping:* `E2F1` and `SPI1` are themselves the mutually exclusive phenotype output reporters (`E2F1=1, SPI1=0` proliferative vs `SPI1=1, E2F1=0` differentiated). Forcing `E2F1 OE` or `SPI1 OE` produces the co-active `E2F1 -- SPI1` state, which accounts for the 2 extra entries relative to the notebook's Cell 30 list (all 3/3 published differentiation-blocking and 10/10 published proliferation-blocking perturbations are reproduced).

## Honest Limitations
- **CoLoMoTo Java/NuSMV tools not installed on this box:** `mpbn` (clingo ASP) and `cmaboss` (C++ MaBoSS) are installed and verified, reproducing all exact attractors, minimal trap spaces, EZH2 variants, and MaBoSS stochastic probabilities. Java (`GINsim`, `bioLQM`) and NuSMV (`PyBoolNet` exact basin-of-attraction commitment diagrams) are not installed on this Linux box.
- **Cross-scale calibration:** the Boltzmann folding-fraction-to-transition-rate mapping is a physically motivated bridge (matching `features/metabolic.py`), not yet calibrated against measured EZH2 mutant degradation kinetics.

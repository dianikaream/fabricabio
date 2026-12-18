# Milestone 3 Validation: COBRApy Metabolic-Network Node (`e_coli_core`)

## 1. Model and Experimental Benchmark
- **Model:** `e_coli_core` (Orth et al., *EcoSal Plus* 2010; bundled in COBRApy as `textbook.xml.gz`), 95 reactions, 72 metabolites, 137 genes (136 *E. coli* b-numbers + `s0001`).
- **Wild-type aerobic glucose FBA objective (`Biomass_Ecoli_core`):** `0.873922` h^-1 (glucose uptake -10.0 mmol/gDW/h).
- **Experimental dataset:** `data/benchmark/ecoli_core_keio_m9_glucose.csv` — Price et al. (2018) *Nature* 557:503–509 / Wetmore et al. (2015) *mBio* 6(3):e00306-15 (`Keio_ML9` RB-TnSeq library in *E. coli* K-12 BW25113, 3 aerobic M9 minimal media + D-Glucose replicates: `set1IT003`, `set1IT004`, `set2IT096`).
- **Coverage:** **110 / 136** `e_coli_core` b-genes have quantitative RB-TnSeq fitness measurements. The remaining **26** genes had too few transposon insertions in the LB-grown library (including **6 of the 7 FBA-essential genes**: `icd, gapA, ptsH, ptsI, eno, pgk`, plus all 8 `atpA-H` ATP synthase subunits and `aceF, lpd, tpiA`). These 26 genes are reported separately rather than imputed.

## 2. Single-Gene Knockout Predictions vs. Experiment (n = 110 measured genes)
- **Spearman rho** (FBA relative growth vs. mean experimental M9-glucose fitness): **+0.540** (95% bootstrap CI [+0.419, +0.645]).
- **Pearson r:** **+0.140** (95% bootstrap CI [-0.048, +0.395]).

| Threshold (exp. fitness) | FBA cutoff | TP | TN | FP | FN | Accuracy | Sensitivity | Specificity | Precision | MCC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Strong defect (<= -2.0) | rel < 0.95 | 2 | 85 | 18 | 5 | 0.791 | 0.286 | 0.825 | 0.100 | +0.070 |
| Moderate defect (<= -1.0) | rel < 0.95 | 3 | 78 | 17 | 12 | 0.736 | 0.200 | 0.821 | 0.150 | +0.019 |

### Honest Analysis of Disagreements
- **True positives (strong defect, n=2):** `aceE` (FBA 0.91, fit -2.12), `gltA` (FBA 0.00, fit -3.61). `gltA` (citrate synthase) is the single strongest measured growth defect (-3.61) and is predicted essential by FBA (0.000).
- **False positives (n=18 at <= -2.0):** Dominated by the **13 `nuoA-N` subunits** (NADH dehydrogenase I: FBA predicts 24.2% WT growth, while RB-TnSeq measures mild defects of -0.11 to -0.43), plus `sdhA-D` (FBA 93.2%, fit -0.17 to -0.37) and `mdh` (FBA 94.5%, fit -1.74, which is a true positive at <= -1.0). The `nuoA-N` over-prediction is a known core-model reduction artifact: real *E. coli* has alternative NADH dehydrogenase II (`ndh`), omitted from `e_coli_core`.
- **False negatives (n=5 at <= -2.0):** `acnB` (FBA 1.00, fit -2.48), `sucA` (FBA 0.98, fit -2.85), `glnA` (FBA 1.00, fit -2.17), `pfkA` (FBA 1.00, fit -2.64), `ppc` (FBA 1.00, fit -3.46).
  - `acnB` (-2.48) and `pfkA` (-2.64): FBA Boolean OR rules let minor isozymes (`acnA`, `pfkB`) carry 100% of WT flux with no kinetic or expression penalty.
  - `ppc` (-3.46): FBA reroutes anaplerotic flux through the glyoxylate shunt (`ICL/MALS`), which is transcriptionally repressed on glucose in vivo.
  - `glnA` (-2.17) and `sucA` (-2.85): FBA uses alternative nitrogen/TCA bypasses that are kinetically or transcriptionally constrained in vivo.
- **Takeaway:** On the 110 measured non-LB-essential genes, `e_coli_core` FBA achieves 79.1% accuracy (<= -2.0) and 73.6% accuracy (<= -1.0) with positive rank correlation (Spearman rho = +0.540), but modest MCC (+0.070 / +0.019) because 6 of 7 FBA-essential genes are absent from the RB-TnSeq table due to LB lethality/severe defects, and pure stoichiometry lacks regulation and isozyme kinetics.

## 3. Enzyme ddG Uncertainty Propagation (`gltA` / `CS`, dG_WT = -5.0 kcal/mol)
Two-state Boltzmann folding coupled to WT-reference-anchored FBA (n_samples = 400, seed = 100), shown for sigma_ddG = 1.0 kcal/mol:

| ddG (kcal/mol) | Mean alpha (active frac) | Nominal rel. growth | MC mean +/- std rel. growth | 95% CI rel. growth | Graph unc. |
| ---: | ---: | ---: | --- | --- | ---: |
| +0.0 | 0.999 +/- 0.002 | 1.000 | 1.000 +/- 0.000 | [1.000, 1.000] | 0.000 |
| +2.0 | 0.977 +/- 0.043 | 1.000 | 0.999 +/- 0.002 | [0.992, 1.000] | 0.009 |
| +4.0 | 0.755 +/- 0.233 | 0.992 | 0.982 +/- 0.046 | [0.936, 1.000] | 0.157 |
| +4.5 | 0.637 +/- 0.271 | 0.985 | 0.958 +/- 0.106 | [0.566, 0.999] | 0.298 |
| +5.0 | 0.503 +/- 0.284 | 0.975 | 0.908 +/- 0.184 | [0.264, 0.998] | 0.423 |
| +5.5 | 0.368 +/- 0.269 | 0.954 | 0.826 +/- 0.267 | [0.120, 0.996] | 0.517 |
| +6.0 | 0.248 +/- 0.228 | 0.934 | 0.703 +/- 0.330 | [0.054, 0.991] | 0.569 |
| +7.0 | 0.086 +/- 0.119 | 0.239 | 0.383 +/- 0.347 | [0.011, 0.973] | 0.581 |

## 4. Multi-Enzyme Sensitivity Analysis (6 Central-Carbon Enzymes, n = 600)
All 6 enzymes perturbed simultaneously with identical destabilizing uncertainty (ddG = +4.8 +/- 0.8 kcal/mol, dG_WT = -5.0 kcal/mol). Combined growth: 0.2730 +/- 0.1467 h^-1 (95% CI [0.0355, 0.5896], WT 0.8739 h^-1).

| Parameter | Reactions | PRCC | Spearman rho (95% CI) | Variance share | Local elasticity |
| --- | --- | ---: | --- | ---: | ---: |
| `gapA (GAPD)` | `GAPD` | +0.563 | +0.434 [+0.367, +0.500] | 28.1% | +0.254 |
| `nuoA (NADH16)` | `NADH16` | +0.542 | +0.366 [+0.290, +0.449] | 26.1% | +0.375 |
| `atpA (ATPS4r)` | `ATPS4r` | +0.508 | +0.352 [+0.281, +0.418] | 22.9% | +0.416 |
| `pgk (PGK)` | `PGK` | +0.506 | +0.340 [+0.269, +0.406] | 22.7% | +0.254 |
| `gltA (CS)` | `CS` | +0.027 | +0.036 [-0.044, +0.123] | 0.1% | +0.000 |
| `icd (ICDHyr)` | `ICDHyr` | +0.013 | +0.003 [-0.079, +0.081] | 0.0% | +0.000 |

## 5. Known Limitations
- `capacity_mode='wt_reference'` anchors wild-type enzyme capacity to |v_wt| * headroom because standard FBA models use +/-1000 placeholder bounds rather than measured k_cat * [E]. Supply `vmax` or `headroom` when kinetic data are available.
- Two-state Boltzmann folding assumes equilibrium thermodynamics and ignores aggregation, chaperones, proteolysis, and active-site k_cat/K_M effects.
- `e_coli_core` omits alternative pathways (`ndh`) and transcriptional regulation (e.g. glucose repression of the glyoxylate shunt), which directly accounts for the observed false positives and false negatives.

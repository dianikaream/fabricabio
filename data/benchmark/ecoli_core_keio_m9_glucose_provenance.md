# Benchmark Provenance: `ecoli_core_keio_m9_glucose.csv`

## Source and Citations
- **Primary experimental dataset (RB-TnSeq mutant fitness in *E. coli* K-12 BW25113):**
  - Price, M. N., Wetmore, K. M., Waters, R. J., Callaghan, M., Ray, J., Liu, H., Kuehl, J. V., Melnyk, R. A., Lamson, J. S., Suh, Y., Carlson, H. K., Esquivel, Z., Sadeeshkumar, H., Chakraborty, R., Zane, G. M., Rubin, B. E., Wall, J. D., Visel, A., Bristow, J., Blow, M. J., Arkin, A. P., & Deutschbauer, A. M. (2018). "Mutant phenotypes for thousands of bacterial genes of unknown function." *Nature*, 557(7706), 503–509. https://doi.org/10.1038/s41586-018-0124-0
  - Wetmore, K. M., Price, M. N., Waters, R. J., Lamson, J. S., He, J., Hoover, C. A., Blow, M. J., Bristow, J., Butland, G., Arkin, A. P., & Deutschbauer, A. M. (2015). "Rapid quantification of mutant fitness in diverse bacteria by sequencing randomly bar-coded transposons." *mBio*, 6(3), e00306-15. https://doi.org/10.1128/mBio.00306-15
  - Fitness Browser archive: https://genomics.lbl.gov/supplemental/bigfit/html/Keio/
- **Curated table retrieved from:**
  - `dbernste/E_coli_GEM_validation` (`Fitness_Data/E_coli_BW25113/fit_organism_Keio.tsv` and `exp_organism_Keio_Mapped.txt`), commit on `main` fetched 2026-12-17.
- **Metabolic model:**
  - Orth, J. D., Fleming, R. M. T., & Palsson, B. Ø. (2010). "Reconstruction and Use of Microbial Metabolic Networks: the Core *Escherichia coli* Metabolic Model as an Educational Guide." *EcoSal Plus*, 4(1). https://doi.org/10.1128/ecosalplus.10.2.1 (bundled in COBRApy as `textbook.xml.gz`, model ID `e_coli_core`, 95 reactions, 72 metabolites, 137 genes: 136 *E. coli* b-numbers plus 1 spontaneous pseudo-gene `s0001`).

## Experimental Conditions
All three replicates in the CSV are aerobic liquid tube cultures (37 °C, 200 rpm) of the *E. coli* BW25113 `Keio_ML9` RB-TnSeq library in M9 minimal medium with D-Glucose as the sole carbon source:
- `fit_set1IT003`: M9 minimal media + 20 mM D-Glucose (replicate 1, 2014-06-19)
- `fit_set1IT004`: M9 minimal media + 20 mM D-Glucose (replicate 2, 2014-06-19)
- `fit_set2IT096`: M9 minimal media + 22 mM D-Glucose (replicate 3, 2014-06-30)

Fitness values are log2 fold-changes in mutant strain abundance over ~4–8 generations of growth relative to the time-zero library (0 = wild-type growth; negative values indicate growth defects; values ≤ −2.0 represent strong growth defects).

## Coverage Note
Of the 136 *E. coli* b-number genes in `e_coli_core`:
- **110 genes** have quantitative RB-TnSeq fitness measurements across all 3 M9 + D-Glucose replicates (`measured_in_rbtnseq = true`).
- **26 genes** are absent from `fit_organism_Keio.tsv` (`measured_in_rbtnseq = false`) because they had too few transposon insertions in the LB-grown library (which includes rich-medium essential genes such as `gapA`, `eno`, `pgk`, `adk`, `fbaA`, as well as severe slow-growers such as `atpA–H`, `ptsH`, `ptsI`, `icd`). They are kept in the CSV with empty fitness fields rather than imputed.

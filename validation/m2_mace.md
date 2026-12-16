# Milestone 2: MACE-OFF as an optional intermediate fidelity (GB1)

Generated from validation/m2_mace.json by validation/m2_mace.py (Dec 2026, branch milestone-2-mace). CPU only (8 cores, torch 8 threads), no GPU, no new MD. Times are time.perf_counter, so pauses of the box are not counted.

## Setup

- Packages: mace-torch 0.3.17, torch 2.15.0+cpu, e3nn 0.4.4, ase 3.30.0 (with openmm 8.6.1, pdbfixer 1.12.0).
- Model: pretrained **MACE-OFF23 small** (transferable organic force field trained on SPICE; Kovacs et al., arXiv:2312.15211), file MACE-OFF23_small.model, SHA-256 165cce4cfec5a34b9c64d4ebf95de15d71106bb584b7291c8470f0749977c46f, float64. MACE-OFF23 medium (SHA-256 4842c52a...) was timed only. Weights: Academic Software License (non-commercial).
- Structures: the 12 GB1 structures of the calibration (wild type + T2A, L5A, K10A, T16A, D22A, T25A, F30A, Y33A, G38A, D46A, V54A), the same structure nodes the MD used. Preparation as in the MD backend (PDBFixer, hydrogens at pH 7; 843-855 atoms), in vacuum.
- Node settings: single point, then up to 60 L-BFGS steps with MACE (fmax 0.1 eV/A); focus region = residues with a centroid within 8 A of the mutated residue.

## Cost (full GB1 wild type, 855 atoms)

| Model | Load | Energy + forces (3 runs) |
| --- | --- | --- |
| MACE-OFF23 small | 2.8 s (first load) | 1.33, 1.31, 1.07 s |
| MACE-OFF23 medium | 0.1 s | 4.95, 4.90, 4.96 s |

The ML-potential node with the 60-step relaxation took 66-81 s per structure (single point 1.0-1.8 s, relaxation 65-79 s); all 12 structures took 936 s in total including the timing and force checks. For comparison, the 40 ps implicit-solvent MD runs of the calibration averaged about 25 minutes of production each (36,472 s over 24 runs, 1.3-2.6 ns/day, several running in parallel; validation/m2_calibration.json), and 40 ps is far too short for a production result. The full protein was cheap enough that no cropped region was needed.

## What the numbers are

| Structure | Atoms | RMS force, input (eV/A) | RMS force after 60 steps | Relaxation energy, whole protein (eV) | Focus region (residues) | Focus relaxation energy (eV) |
| --- | --- | --- | --- | --- | --- | --- |
| WT | 855 | 3.37 | 0.081 | 167.2 | 56 (whole) | 167.2 |
| T2A | 851 | 3.38 | 0.098 | 160.7 | 8 | 23.2 |
| L5A | 846 | 3.41 | 0.089 | 175.1 | 15 | 44.5 |
| K10A | 843 | 3.33 | 0.084 | 162.9 | 7 | 21.8 |
| T16A | 851 | 3.34 | 0.082 | 161.3 | 11 | 31.1 |
| D22A | 853 | 3.37 | 0.080 | 170.2 | 9 | 20.7 |
| T25A | 851 | 3.37 | 0.086 | 166.3 | 10 | 22.5 |
| F30A | 845 | 3.35 | 0.084 | 164.8 | 13 | 38.9 |
| Y33A | 844 | 3.36 | 0.087 | 158.2 | 10 | 27.1 |
| G38A | 844 | 3.33 | 0.079 | 158.2 | 7 | 16.5 |
| D46A | 853 | 3.38 | 0.075 | 166.0 | 10 | 27.1 |
| V54A | 849 | 3.34 | 0.087 | 162.7 | 15 | 39.7 |

The input structures are strained at the MACE level (RMS force about 3.4 eV/A everywhere, max 8.6-10.2 eV/A), and every relaxation stopped at the 60-step limit, not at fmax. Most of the 158-175 eV released is this general strain of the predicted/rebuilt geometry, not something specific to a mutation.

## Agreement with the MD force field (Amber14, vacuum, wild type)

| Geometry | Pearson r of force components, all atoms | heavy atoms | RMS force MACE / Amber (kJ/mol/nm) |
| --- | --- | --- | --- |
| Input (PDBFixer-prepared) | 0.947 | 0.925 | 3249 / 4612 |
| After the MACE relaxation | 0.072 | 0.116 | 79 / 1321 |

On the strained input both force fields see the same strain. Once MACE has relaxed it, the remaining forces are mostly where the two force fields disagree (Amber still has 1321 kJ/mol/nm RMS force at the MACE minimum), so the two tiers do not share a minimum: an ML-potential result is not a cheap stand-in for an Amber minimization.

## Does the ML score rank anything? (11 mutants, exploratory)

Spearman rank correlations (p from scipy, n = 11; nothing was tuned on these numbers):

| ML score | vs surrogate LOSO RMSF error (m2_ranking) | vs experimental ddG (Nisthal 2019) |
| --- | --- | --- |
| Focus relaxation energy (region sum, the score the node reports) | -0.536 (p 0.089) | +0.636 (p 0.035) |
| Mean RMS force in the region, input geometry | -0.491 (p 0.125) | +0.327 (p 0.326) |
| Relaxation energy of the mutated residue alone | +0.018 (p 0.958) | -0.109 (p 0.750) |
| Reference: Rosetta ddG column of the benchmark | | +0.591 (p 0.056) |

The +0.636 is mostly burial, not chemistry: the focus score is a sum over the region and tracks the region size (rho 0.926), and the region size alone gives +0.590 against ddG. Per residue of the region, the relaxation energy gives +0.309 (p 0.355) against ddG. Against the surrogate's error the sign is negative: buried sites, with large scores, are the ones the surrogate predicts best on this set.

## Adaptive run replayed with and without the ML tier

Same settings as validation/m2_ranking.md (12 candidates, seed 2, budget 6 MD runs, placeholder ThresholdPolicy, MD served from the cached runs). In every round all remaining candidates have the same surrogate score, so without the ML tier MD goes in list order.

| | MD order | Mean surrogate LOSO RMSE, mutants with MD | Mutants deferred |
| --- | --- | --- | --- |
| Without ML tier | WT, T2A, L5A, K10A, T16A, D22A | 0.126 A | 0.117 A |
| With ML tier (10 ML evaluations) | WT, T2A, L5A, V54A, F30A, T16A | 0.099 A | 0.139 A |

The ML tier does change which structures get MD (the two seeds are still taken in list order). On this set it sends MD to structures the surrogate already predicts well and defers the ones it gets wrong, which is the opposite of what an active-learning order should do. The tie-break order (highest strain first) was fixed before this measurement and was not flipped afterwards: one protein and 11 mutants are too few to choose a sign from.

## Conclusion

- MACE-OFF23 runs here, on the full 56-residue protein, in about 1.3 s (small) or 5 s (medium) per energy + forces on a CPU, and about 70 s with a 60-step relaxation. That is a real intermediate cost level between the surrogate and MD.
- The node, the cache and the adaptive-run integration work. The tier is optional and switches itself off with a reason when MACE is not installed.
- What it measures is not yet a useful signal for this loop: the strain score mostly reflects how buried a site is, it ranks experimental ddG no better than that burial count, and as an MD-ordering tie-break it picked structures with lower surrogate error. No accuracy or compute saving is claimed.

## Limits

- Vacuum, no long-range electrostatics. Charged side chains at pH 7 are outside the neutral organic chemistry MACE-OFF was mainly trained on.
- One model, so no model uncertainty (no committee).
- The relaxations stopped at the 60-step limit.
- The hydrogen placement is seeded for reproducibility. Repeat preparations of the same input still differ by about 0.002 A (OpenMM minimizer noise), which moves the wild-type single-point energy by up to about 0.07 eV between runs.
- One small protein, 11 alanine mutants, no new MD.

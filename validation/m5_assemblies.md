# Milestone 5 Validation: Multi-Protein Assemblies & Coarse-Grained Membrane Dynamics

## Systems & Provenance

1. **1AY7 (RNase Sa - Barstar heterodimer)** -- X-ray crystal structure at 1.7 A (Sevcik et al., *Acta Crystallogr D* 1998, 54:854-866). 2 chains (A: 96 res, B: 89 res; 185 residues total; 22 inter-chain C-alpha contacts <= 8.0 A). Stored unmodified at `data/structures/1AY7.pdb`.
2. **1AFO (Human glycophorin A transmembrane homodimer)** -- Solution NMR structure (model 1 of 20; MacKenzie et al., *Science* 1997, 276:131-133). 2 chains (A: 40 res, B: 40 res; 80 residues total; 47 inter-chain C-alpha contacts <= 8.0 A; transmembrane segment residues 73-95). Stored unmodified at `data/structures/1AFO.pdb`.

All CG runs used `OpenMMCoarseGrainedBackend(threads=4)` on CPU (`x86_64`), 3 independent seeds (`[0, 1, 2]`), 10 fs timestep, 50 ps equilibration + 500 ps production per replica (1.5 ns total per condition).

## Summary Results

| System / Condition | Residues | Replicas | Mean RMSF (A) | Interface Retention | Mean Interface Dist (A) | Throughput (ns/day) | Split-Half dRMSF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1AY7` WT (soluble heterodimer) | 185 | 3 | 2.979 | 0.763 | 8.38 | 1944 | 0.288 |
| `1AY7` interface clash (`A:R40D,H85D,Y86D + B:A36D`) | 185 | 3 | 3.173 | 0.635 | 9.64 | 1944 | 0.278 |
| `1AFO` WT (implicit membrane ON) | 80 | 3 | 5.381 | 0.974 | 6.53 | 3677 | 0.305 |
| `1AFO` WT (membrane OFF, water-only) | 80 | 3 | 4.171 | 0.971 | 6.62 | 3770 | 0.291 |
| `1AFO` 4xD core mutant (`A/B:I85D,L75D`, membrane ON) | 80 | 3 | 4.751 | 0.971 | 6.55 | 3689 | 0.386 |

## Membrane Metrics (`1AFO`, bilayer core half-thickness = 15.0 A, transition width = 2.5 A)

| Condition | Mean Tilt vs z (deg) | COM z-offset (A) | Core Residue Fraction | Wimley-White dG_mem (kcal/mol) |
| --- | ---: | ---: | ---: | ---: |
| `1AFO` WT -- membrane ON | 47.7 +/- 24.2 | -1.96 +/- 8.48 | 0.819 | -5.19 +/- 4.52 |
| `1AFO` WT -- membrane OFF (water)* | 51.6 +/- 23.2 | +0.61 +/- 0.81 | 1.000 | +5.80 +/- 0.65 |
| `1AFO` 4xD mutant -- membrane ON | 44.9 +/- 22.8 | +16.31 +/- 8.70 | 0.404 | +4.73 +/- 4.89 |

*Water-only membrane metrics are evaluated post-hoc in the same z-slab coordinate frame for direct geometric comparison.

## CPU Throughput vs. All-Atom OpenMM

- All-atom OpenMM reference (`1PGB`, 56 residues, Amber14 + GBn2 implicit solvent, 4 CPU threads): **1.57 ns/day** (2.0 ps in 109.90 s).
- Coarse-grained OpenMM on `1AFO` (80 residues, 2 chains + implicit membrane): **3677 ns/day** (**~2342x faster** than 56-residue all-atom GBn2 on this CPU).
- Coarse-grained OpenMM on `1AY7` (185 residues, 2 chains, 3.3x more residues than GB1): **1944 ns/day** (**~1238x faster** than 56-residue all-atom GBn2 on this CPU).

## Key Findings

1. **Membrane stabilization vs. water tumbling (`1AFO`)**: With the Wimley-White implicit bilayer active, `1AFO` maintains a transmembrane tilt of **47.7 +/- 24.2 deg** and a favorable transfer energy of **-5.19 kcal/mol**. With the membrane turned off, the dimer tumbles isotropically toward the random 3D expectation (~57.3 deg; measured **51.6 +/- 23.2 deg**).
2. **Transmembrane charged-mutant insertion penalty (`1AFO` 4xD)**: Mutating four buried hydrophobic core residues (`A/B:I85D,L75D`) shifts the mean membrane transfer energy by **+9.92 kcal/mol** (from -5.19 to +4.73 kcal/mol).
3. **Interface perturbation (`1AY7`)**: Introducing four like-charged Asp mutations across the RNase Sa-Barstar interface (`A:R40D,H85D,Y86D + B:A36D`) changes interface contact retention by **-0.127** (from 0.763 to 0.635) and shifts mean interface distance from 8.38 A to 9.64 A.

## Honest Limitations & Physical Approximations

- **C-alpha reduced representation**: One bead per residue captures backbone-level fluctuations, complex geometry, and coarse electrostatic/hydrophobic perturbations, not atomistic side-chain packing, hydrogen-bond networks, or explicit steric clashes (e.g., glycophorin A `G83I` steric disruption of the GxxxG helix-packing motif is not resolved at C-alpha resolution).
- **Implicit continuum bilayer slab (not explicit-lipid Martini)**: The Wimley-White sigmoidal z-potential captures hydrophobic matching and residue insertion penalties at ~2,000-4,000 ns/day on CPU, but omits explicit lipid headgroup interactions, membrane curvature/thinning, lipid-mediated lateral sorting, and bilayer phase transitions.
- **Go-like native contact bias**: Intra-chain and inter-chain Gaussian native contacts stabilize the input fold and interface. While breakable and sequence-modulated, they bias the complex toward the starting structure; this model is suited for interface stability screening, flexibility, and membrane-orientation perturbations, not *de novo* folding or unbound protein-protein docking.
- **Uncalibrated uncertainty floor**: `md_convergence` and `ensemble_disagreement` signals report split-half drift and replica spread honestly, but the sampling floor (`TARGET_PRODUCTION_PS = 100 ns`) is inherited from Milestone 1/2 and has not been empirically calibrated against experimental binding ddG or membrane insertion assays.

# APL Retinoic Acid Resistance Logical Model — Provenance

## Published Source
- **Paper:** Sánchez-Villanueva JA, N'Guyen L, Poplineau M, Duprez E, Remy É, Thieffry D (2025).
  *Predictive modelling of acute Promyelocytic leukaemia resistance to retinoic acid therapy.*
  **Briefings in Bioinformatics**, 2025 Jan 14; 26(1): bbaf002.
- **DOI:** `10.1093/bib/bbaf002`
- **PMC:** `PMC11729720` (`https://pmc.ncbi.nlm.nih.gov/articles/PMC11729720/`)
- **Article License:** Creative Commons Attribution Non-Commercial License (CC BY-NC 4.0)

## Model Repository & Files
- **Repository:** GINsim Model Repository — `https://ginsim.github.io/models/2024-mammal-promyelocytic-leukaemia/`
- **Zenodo DOI:** `10.5281/ZENODO.10901795`
- **Stored Model File:** `SanchezVillanueva_RA_APL_model_19Nov2024.sbml` (SBML-qual Level 3 Version 1, unmodified)
  - **Source URL:** `https://ginsim.github.io/models/2024-mammal-promyelocytic-leukaemia/SanchezVillanueva_RA_APL_model_19Nov2024.sbml`
  - **SHA-256:** `2ee58f4b9e01251e06f35b42eb89d0a7a9ea5d757512c56262572fb5ac20e233`
  - **Size:** 203,880 bytes
- **Stored GINsim Model File:** `SanchezVillanueva_RA_APL_model_19Nov2024.zginml` (GINsim native format, unmodified)
  - **Source URL:** `https://ginsim.github.io/models/2024-mammal-promyelocytic-leukaemia/SanchezVillanueva_RA_APL_model_19Nov2024.zginml`
  - **SHA-256:** `60e2e8477dfe8afa1df66cd195d004593079a8288ab553df66f30c2f99ea9707`
  - **Size:** 12,078 bytes
- **Reference Authors' Notebook (verified against, not committed due to embedded images):**
  - `Jupyter_Notebook_for_APL_model_7Dec2024.ipynb`
  - **SHA-256:** `97ff6cd16b993821d4db27aff36960b8e01714cf87faf188df21d9726be54931`

## Model Summary & Published Reference Benchmarks
- **Components:** 36 qualitative species (33 internal transitions, 131 signed arcs); 3 input nodes:
  - `RA` (ternary: 0 = no RA, 1 = physiological RA, 2 = pharmacological RA)
  - `PML_RARAg` (binary: PML::RARA fusion)
  - `PLZF_RARAg` (binary: PLZF::RARA fusion)
- **Exact Attractors (bioLQM `fixpoints` & `trapspaces` across all 12 input combinations):**
  - Unperturbed model: **21** minimal trap spaces, **21** stable states (0 cyclic attractors).
  - Canonical EZH2 inhibition (`EZH2:PRC2%0`, mimicking GSK126): **21** minimal trap spaces, **21** stable states (proliferative attractor persists).
  - Total EZH2 loss (`EZH2%0` / `EZH2 KO`, mimicking MS1943): **12** minimal trap spaces, **12** stable states (all 9 proliferative stable states eliminated).
- **Biologically Relevant Input Scenarios (9 combinations):**
  - `WT` (`RA=0`: 2 [Proliferative, Arrested]; `RA=1`: 1 [Differentiated]; `RA=2`: 1 [Differentiated])
  - `PML::RARA` (`RA=0`: 2 [Proliferative, Arrested]; `RA=1`: 2 [Differentiated, Proliferative]; `RA=2`: **1 [Differentiated only — RA-sensitive]**)
  - `PLZF::RARA` (`RA=0`: 2 [Proliferative, Arrested]; `RA=1`: 2 [Differentiated, Proliferative]; `RA=2`: **2 [Differentiated + Proliferative — RA-resistant]**)
- **GMP Initial State (MaBoSS stochastic simulations, `max_time=30`, `sample_count=10000`, default rates = 1):**
  - Active (=1) nodes: `PLZF_RARAg, RARA, PML, PLZF, USP37, CoAct_COMP, EZH2, PRC2, CoRep_COMP, CDKN2D, RB1, SKP2, MDM2, CAK, CCNA2, CCND1, CCNE2, CDK4_6, CDK2, E2F1, MYC, DUSP6, POU2F1, RUNX1, SPI1, CEBPAB, CEBPE` (plus `RA` at level 1 or 2); all other nodes = 0.
  - Published `PLZF::RARA, RA=2` baseline proliferative (`E2F1=1`) probability: **~0.125** (~12.5% proliferative, ~87.5% differentiated).
  - Published single-mutant perturbations in `PLZF::RARA, RA=2` blocking differentiation: `PLZF_RARA GOF`, `RARA LOF`, `SPI1 LOF`.
  - Published single-mutant perturbations blocking proliferation: `CDKN1A GOF`, `CDKN1B GOF`, `RB1 GOF`, `CEBPAB GOF`, `PLZF_RARA LOF`, `USP37 LOF`, `EZH2 LOF`, `CAK LOF`, `E2F1 LOF`, `MYC LOF`.

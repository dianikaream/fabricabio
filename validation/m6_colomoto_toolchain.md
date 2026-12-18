# Milestone 6 — Full CoLoMoTo Toolchain Validation (`.zginml` -> GINsim -> bioLQM -> MaBoSS)

Validated on unmodified `data/models/SanchezVillanueva_RA_APL_model_19Nov2024.zginml` (SHA-256 `60e2e8477dfe8afa...`, 36 species) in 8.33 s.

## Installed Toolchain

| Component | Version / Binary |
| --- | --- |
| Java | `openjdk version "25.0.5.1" 2026-11-17 LTS` |
| GINsim (`ginsim`) | Python `0.4.12` + `GINsim.jar` (3.1.post20261101) |
| bioLQM (`biolqm`) | Python `0.4.12` (via GINsim gateway) + `clingo version 5.6.2` |
| MaBoSS (`maboss` + CLI) | Python `0.8.17` + `MaBoSS version 2.6.8 [networks up to 64 nodes]` |
| cmaboss | `1.0.0b34` |
| mpbn | `4.4` |

## 1. Global Attractors (`.zginml` via `ginsim` + `biolqm` vs `mpbn` + published)

| Condition | Published | bioLQM FPs | bioLQM Trap Spaces | mpbn FPs | Exact Match |
| --- | ---: | ---: | ---: | ---: | --- |
| `unperturbed` | 21 | 21 | 21 | 21 | YES |
| `EZH2:PRC2%0` | 21 | 21 | 21 | 21 | YES |
| `EZH2 KO` | 12 | 12 | 12 | 12 | YES |

## 2. All 9 RA-Dose x Genetic-Background Scenarios

| Background | RA | bioLQM FPs | mpbn FPs | Phenotypes | Matches Published |
| --- | ---: | ---: | ---: | --- | --- |
| `WT` | 0 | 2 | 2 | arrested, proliferative | YES |
| `WT` | 1 | 1 | 1 | differentiated | YES |
| `WT` | 2 | 1 | 1 | differentiated | YES |
| `PML::RARA` | 0 | 2 | 2 | arrested, proliferative | YES |
| `PML::RARA` | 1 | 2 | 2 | differentiated, proliferative | YES |
| `PML::RARA` | 2 | 1 | 1 | differentiated | YES |
| `PLZF::RARA` | 0 | 2 | 2 | arrested, proliferative | YES |
| `PLZF::RARA` | 1 | 2 | 2 | differentiated, proliferative | YES |
| `PLZF::RARA` | 2 | 2 | 2 | differentiated, proliferative | YES |

## 3. Stochastic CTMC (`PLZF::RARA, RA=2`, 10,000 samples, `max_time=30`, seed=42)

| Condition | `biolqm.to_maboss` + MaBoSS CLI P(prolif) | Backend `maboss` CLI P(prolif) | Backend `cmaboss` P(prolif) | Published |
| --- | ---: | ---: | ---: | --- |
| `baseline` | 0.1258 | 0.1258 | 0.1258 | ~0.125 |
| `EZH2:PRC2%0` | 0.1236 | 0.1236 | 0.1236 | ~0.125 (persists) |
| `EZH2 KO` | 0.0000 | 0.0000 | 0.0000 | 0.000 (eliminated) |

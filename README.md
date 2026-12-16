# fabricabio

whats up everyone this is fabricabio a biocad program i am designing with claude here is the checklist
I want this software to be able to engineer organisms so that i can create customized organisms with different software
please do not use this software to create pokemon or bioweapons that is not its intended use and i take no responsibility for what anyone might do
with this software "I'm just a dev" :> The goal for this software is to design organism in the same fashion one would design objects in google sketch up
or autodesk inventor and have a workable Genome come out of it so you can use it to make mythical beasts like a pegasus a dragon or a unicorn but please dont
its primarily aimed at cancer research. I'm in the middle of milestone 1

## Todo list

Done items are checked and ~~crossed out~~. Open items stay unchecked; *partial* means some of the item exists, and the note says what is missing.

| Milestone | Status |
| --- | --- |
| 0. Environment and scaffolding | Done |
| 1. Single-enzyme pipeline (headless) | Mostly done: remote GPU structure backend and production-length validation still open |
| 2. Adaptive fidelity controller | In progress: signals, surrogate, adaptive Run and a first calibration check on real GB1 MD done (12 structures, 24 runs); thresholds still the placeholders; ML-potential tier added as an optional fidelity (MACE-OFF23, runs on GB1 in about 1.3 s per energy + forces on a CPU) but its score does not yet help the loop; ranking-signal diagnosis done, no signal ranks structures by error and no surrogate variant beats the mean-profile baseline on this set |
| 3. Pathway and cell level | Not started |
| 4. CAD-style interface | In progress: local web workspace first slice |
| 5. Scale-up and hardening | Not started |
| 6. Case study: RA resistance in APL | Not started |

---

### Milestone 0: Environment and scaffolding (done)

- [x] ~~Install the latest NVIDIA Windows driver~~
- [x] ~~Enable WSL2 and install Ubuntu (`wsl --install -d Ubuntu`)~~
- [x] ~~Install Miniforge inside WSL and create the bio-cad environment (Python 3.11)~~
- [x] ~~Verify OpenMM sees the GPU (CUDA platform listed)~~
- [x] ~~Create the Git repo in the Linux filesystem (~/projects), with ruff, pytest and pre-commit~~ (ruff and pytest are configured in pyproject.toml; no pre-commit config is committed yet)
- [x] ~~Set up the project layout: engine/, backends/, gui/, tests/~~
- [x] ~~Run a trivial OpenMM simulation (a small peptide in water) as a smoke test~~ (tests/smoke_md.py)

---

### Milestone 1: Single-enzyme pipeline (headless)

- [x] ~~Define the Result(value, uncertainty, fidelity) type and the Feature graph with dirty-flag recomputation~~
- [x] ~~Add a content-hashed disk cache for node results~~
- [x] ~~Sequence feature: load, edit and mutate a protein or DNA sequence (Biopython; GenBank/FASTA import and export)~~
- [ ] Structure node behind a predict() interface, with a local backend (tiny targets) and a remote backend (Colab or rented GPU running Boltz). *Partial: the interface and local backend exist; the remote backend is only the Colab notebook, not an automated GPU backend.*
- [x] ~~MD node: short OpenMM run for a wild type plus several point mutants~~
- [x] ~~AMOEBA backend: try OpenMM's AMOEBA support first, then evaluate Tinker as a second backend, and confirm whether AMOEBA+ is available in the chosen engine~~
- [x] ~~Pick a benchmark dataset (e.g. a ProteinGym or FireProtDB subset) and write a validation script comparing predictions against experiment~~
- [x] ~~Unit tests for graph invalidation, caching and the backend interfaces~~

**Done when:** one script goes from a mutation to a structure to MD to a stability estimate, with uncertainty, and accuracy against experimental data can be reported. *Not yet: the script runs end to end, but no accuracy number at production-length MD exists.*

#### Status (Dec 2026; branches milestone-1-pipeline and amoeba-backend)

- **Pipeline:** scripts/run_gb1_stability.py T25A runs sequence -> mutation -> structure (WT from the stored Boltz prediction; mutants by rebuilding side chains on the WT backbone, features/mutant_structure.py) -> OpenMM MD of WT and mutant (GBn2 implicit solvent by default, explicit available) -> stability node (features/stability.py) giving ddG (positive = destabilizing) with a bootstrap sampling error bar, plus a model error bar once calibrated.
- **Stability method:** linear-response endpoint estimate over a folded vs local-fragment cycle, rescored with amber14/GBn2 (backends/stability_lra.py). A physics-based approximation, not a free-energy calculation; raw scores need the empirical calibration that the validation script fits.
- **Benchmark:** data/benchmark/gb1_nisthal2019_ddg.csv (931 GB1 single mutants, Nisthal et al. PNAS 2019; rebuilt by scripts/build_gb1_benchmark.py). scripts/validate_gb1_stability.py scores a pre-registered 16-mutant subset (validation/stability_criteria.json) with Spearman/Pearson + bootstrap intervals, leave-one-out calibrated RMSE and error-bar coverage, and scores the published Rosetta predictions for context (all 827 usable mutants: Spearman 0.55).
- **AMOEBA:** backends/md_amoeba.py runs polarizable AMOEBA 2018 MD with Generalized Kirkwood implicit solvent through OpenMM's AMOEBA plugin (OpenMM 8.6.1), behind the same MD interface (design files: md.backend = "amoeba", e.g. designs/gb1_amoeba.json). Verified on a CPU-only box: ~4 ns/day for a 96-atom peptide, ~0.08 ns/day for GB1 (855 atoms), so only picosecond runs are practical without a GPU. AMOEBA+ is not available in OpenMM; it exists in the Tinker family (Tinker-HP, Tinker9, Tinker CPU). Tinker was evaluated but not implemented as a backend. Details, sources and measurements: docs/amoeba-evaluation.md.
- **Still open:** the structure item's remote backend runs only through the Colab notebook (no automated GPU backend; mutants use the local template rebuild instead of Boltz); validation numbers at production-length MD not yet produced (the dev box has no GPU, so dev runs use a few ps of MD and are far too short for a meaningful score).

---

### Milestone 2: Adaptive fidelity controller

- [x] ~~Define uncertainty signals (AlphaFold/Boltz confidence scores, ensemble disagreement, MD convergence metrics)~~
- [x] ~~Build a fast surrogate (start simple, e.g. gradient boosting on MD-derived features, before neural potentials)~~ (now measured against real GB1 MD, leave-one-structure-out: per-residue RMSF RMSE 0.134 A over 12 structures / 672 residues, against a 0.133 A "mean profile of the other structures" baseline, i.e. no better than that baseline on this set)
- [ ] Add an ML potential as an optional intermediate fidelity (MACE or AIMNet2). *Partial: MACE was added (pretrained MACE-OFF23 small, node kind "ml_potential", optional tier of Run adaptive) and runs on all 12 GB1 calibration structures: 1.07-1.33 s per energy + forces on the full 855-atom protein (medium: about 5 s), about 70 s with a 60-step relaxation. What is missing is a useful signal: its strain score mostly tracks how buried the mutated site is, and as the MD-ordering tie-break it sent MD to structures the surrogate already predicts well (validation/m2_mace.md). It gives energies and forces of one geometry, not a cheaper estimate of what MD measures (RMSF, ddG).*
- [x] ~~Controller policy: decide per node whether to use the surrogate, run MD, or flag as unreliable~~ (placeholder thresholds, uncalibrated; Run adaptive acts on its decisions)
- [ ] Active-learning loop: spend MD compute where uncertainty is highest, then retrain the surrogate. *Partial: Run adaptive now runs on real GB1 MD (12 structures, budget 6 MD runs: 6 run, 6 left without MD), but it is still per structure rather than per residue, the ranking signal did not predict which structure would be mispredicted on this set, and the thresholds are still placeholders. Checked in validation/m2_ranking.md: on this set the score cannot rank structures at all (see status below), and no replacement signal tried ranks them usefully.*
- [x] ~~Calibration checks: do reported uncertainties actually match observed errors?~~ (done on real GB1 MD: 12 structures x 2 replica seeds, 672 residues; the surrogate's std is underconfident, 86.0% of errors inside 1 sigma against 68.3% for a Gaussian, and the evidence did not support changing the thresholds: validation/m2_calibration.md)

**Done when:** compute savings at fixed accuracy can be shown compared with running full MD on everything. *Not yet: no savings are claimed. The first real-MD run is measured (validation/m2_calibration.md) but at fixed accuracy nothing is demonstrated, because the surrogate matches a trivial baseline on this set.*

#### Status (Dec 2026; branches milestone-2-fidelity, milestone-2-surrogate and milestone-2-adaptive-run)

- **Signals** (fidelity/signals.py): a typed UncertaintySignal (kind, value normalized to 0-1 like Result.uncertainty, raw value + units, source, calibrated flag, optional per-residue values). Kinds: structure_confidence (pLDDT), md_convergence (split-half RMSF/RMSD/S2 change + sampling-length floor), ensemble_disagreement (spread across replicas/seeds/backends), predictive_spread (a surrogate's own predictive std), error_bar (the stability node's bootstrap sigma, plus model RMSE when calibrated).
- **Attached where the data already exists:** structure, mutant_structure, md, multifidelity, surrogate and stability nodes store their signals in Result.meta["uncertainty_signals"]; fidelity.signals_from_result() also derives them from older cached results. Mutant pLDDT at rebuilt sites is a cap, not a prediction, and the signal records those positions. No node produces an ensemble yet, so ensemble_disagreement is API only.
- **Surrogate** (features/surrogate.py, node kind "surrogate"): predicts the per-residue MD RMSF of a structure from cheap features of its GNM node (GNM relative RMSF, contacts, chain position, distance to the nearest terminus). Gradient-boosted regression trees written in numpy (no new dependency), as a bootstrap ensemble: std = sqrt(ensemble variance + out-of-bag RMSE^2). Residues whose features fall outside the training range are marked out of domain and get a std at least the spread of the training MD, because trees cannot extrapolate. Trains on any number of (gnm, md) pairs, so it can grow as MD results accumulate. Attaches a predictive_spread signal, so the controller can answer USE_SURROGATE or RUN_MD for it. The 19 tests use synthetic profiles only: there is no accuracy number on real MD or experiment yet, and the flagging threshold is a placeholder. The adaptive run builds and retrains it on the fly; it is not a node in design files.
- **Controller** (fidelity/policy.py): FidelityPolicy interface, decide(NodeView) -> Decision (keep / use_surrogate / run_md / flag_unreliable, with a reason and the driving signal); assess() and DesignSession.fidelity_decisions() judge computed nodes only and never compute. The one policy, ThresholdPolicy, uses PLACEHOLDER thresholds (accept 0.2, refine 0.6, structure flag at mean pLDDT < 50); nothing is calibrated.
- **Adaptive run** (fidelity/adaptive.py, DesignSession.run_adaptive, the Run adaptive button): the first time Run acts on the controller. Cheap tiers first (structure and GNM for the wild type and every variant). A structure the policy flags (e.g. mean pLDDT < 50) gets no MD and no surrogate. seed_count structures run MD (or reuse MD already in the cache) so the surrogate has data; then the surrogate predicts the rest and the policy decides: USE_SURROGATE / KEEP keeps the prediction and skips MD, RUN_MD sends the most uncertain structures to MD (md_per_round at a time, within an MD budget), and each new MD result joins the training set, the surrogate is rebuilt and the others are judged again. Structures that wanted MD but hit the budget or round limit are recorded as deferred, never dropped. A variant's ddG is only computed when MD exists for it and for the wild type; otherwise the report says why. The report is COUNTS only (MD runs made, reused, avoided; surrogate, deferred, flagged, failed; rounds and retrains) plus a reason per structure. It claims no accuracy and no time saved. The web workspace shows it in the Adaptive run panel (POST /api/execute with an adaptive object, GET /api/adaptive). Tested with mock backends and synthetic profiles only (tests/test_adaptive.py, tests/test_adaptive_session.py).
- **Calibration on real MD** (fidelity/calibration.py, scripts/run_m2_calibration_md.py, validation/m2_calibration.py; report in validation/m2_calibration.json and validation/m2_calibration.md): GB1 wild type plus 11 alanine mutants from the Nisthal 2019 benchmark (T2A, L5A, K10A, T16A, D22A, T25A, F30A, Y33A, G38A, D46A, V54A), two replica seeds each, 24 OpenMM runs (amber14/GBn2 implicit, 300 K, 10 ps equilibration + 40 ps production, frames every 0.5 ps) on 8 CPU cores: 36,472 s of production wall time, ~20.6 h elapsed, 1.3-2.6 ns/day per run. Measured, leave-one-structure-out on 672 residues: surrogate RMSE 0.134 A, MAE 0.076 A, Pearson 0.809, Spearman 0.887 against the held-out structure's own MD, versus 0.133 A for simply predicting the mean RMSF profile of the other structures (so the surrogate adds nothing over that baseline here). Calibration: 86.0% of errors within 1 sigma and 96.1% within 2 sigma (a calibrated Gaussian gives 68.3% and 95.4%), z = error/std has mean -0.07 and std 1.01, RMS(error/std) 1.01, and the std would have to be scaled by 0.60 for 68% coverage: the std is too large for typical residues while the largest-std bin under-covers (0.138 A predicted versus 0.209 A observed). Spearman(std, |error|) is 0.137 per residue, so a larger std barely signals a larger error. Two replicas of the same structure differ by 0.155 A RMS per-residue RMSF, which is the tolerance the thresholds were fitted against; the md node's split-half convergence number did not track that replica difference (Pearson 0.056, n = 24), and md_uncertainty sat at its 0.5 sampling-length floor for every run.
- **Thresholds: unchanged.** No per-structure accept level passed the test "every structure scored at or below it is within the replica noise floor", so ThresholdPolicy keeps its placeholders (accept 0.2, refine 0.6, structure flag at mean pLDDT < 50). Worse, the predictive_spread score correlates NEGATIVELY with the measured error across these 12 structures (Spearman -0.923): on this set the signal the controller ranks by points the wrong way, which is exactly what a calibration check is for. Sample size: 12 structures, 1 protein, 24 runs of 40 ps.
- **Adaptive run on real MD** (counts only, no savings claim): 12 candidates, budget 6 new MD runs, seed 2, MD served from the disk cache. 6 MD run (WT, T2A, L5A, K10A, T16A, D22A), 6 deferred when the budget ran out (T25A, F30A, Y33A, G38A, D46A, V54A), 0 accepted on the surrogate, 0 flagged, 0 failed, 5 rounds, 4 retrains. The placeholder thresholds send every structure to MD, so nothing was accepted on the surrogate; the deferred six kept provisional surrogate values whose measured RMSE against their real MD was 0.060-0.180 A. The MD the loop asked for was 8,454 s of production wall time against 16,575 s for MD on all twelve, which is a budget effect, not a demonstrated saving at fixed accuracy.
- **Ranking and baseline check** (fidelity/ranking.py, validation/m2_ranking.py; report in validation/m2_ranking.json and validation/m2_ranking.md): same cached MD, 12 structures, 672 residues, no new MD. Diagnosis of the -0.923: the surrogate's cheap features are IDENTICAL for all 12 structures, because the alanine mutants are rebuilt on the wild-type backbone and GNM only sees C-alpha positions. So the surrogate cannot tell the structures apart. In leave-one-structure-out each structure is scored by a different model (trained on the other 11), and its score depends only on that training set. The std is almost exactly the training out-of-bag RMSE (ensemble spread about 0.02 A, out-of-bag RMSE about 0.11-0.13 A), and leaving out a structure whose MD differs from the rest leaves a more self-consistent training set, which lowers the score while that structure's own error is large. In the adaptive loop all candidates in a round are scored by the same model, so they all get the SAME score (every round of the replayed run, and every sampled shared training set), and the loop falls back to list order: MD went to WT, T2A, L5A, K10A, T16A, D22A, the first six in the list.
- **Ranking signals tried:** mutation-aware features (mutation site, sequence distance to it, side-chain heavy-atom count and side-chain contacts from the mutant structure) make the scores differ between structures. Within shared training sets (2, 4 or 6 training structures, up to 60 sets each, the situation the loop ranks in) their predictive_spread correlates only weakly with error: mean within-set Spearman 0.111 to 0.209. Leave-one-structure-out stays negative: -0.336 with mutation features, -0.524 with side-chain plus mutation features, against -0.923 for the current features. Per residue, leave-one-structure-out Spearman(std, |error|) is 0.137 now, 0.244 with mutation features, 0.265 with side-chain plus mutation features; the ensemble spread alone gives 0.374, 0.376 and 0.400. Weak, and dependent on the split, so no signal ranks structures by error usefully here and the signal, the surrogate and the adaptive loop are unchanged.
- **Surrogate vs the mean-profile baseline**, same leave-one-structure-out split, test on seed-0 MD: baseline 0.1330 A, current surrogate 0.1341 A. Variants tried: mutation features 0.1305 A, side-chain plus mutation features 0.1299 A, residual learning (mean profile plus a shrunken boosted fit of the residuals) best 0.1296 A, ridge regression 0.166-0.171 A, shallower trees 0.1412 A. The best grid entries beat the baseline by about 0.003 A, but their bootstrap intervals over the 12 structures cross zero (for example [-0.0089, +0.0029] A), and they were picked after seeing the held-out errors. Nested selection, where the variant is chosen by inner leave-one-out on the training structures only, gives 0.1361 A against 0.1330 A for the baseline (difference 95% bootstrap [-0.0029, +0.0106] A). Against seed-1 MD: baseline 0.1112 A, current surrogate 0.1135 A, best grid entry 0.1104 A, nested selection 0.1127 A. So no variant clearly beats the mean-profile baseline on this set.
- **ML potential, MACE** (backends/mlpotential_base.py, backends/mlpotential_mace.py, features/ml_potential.py; report in validation/m2_mace.py, validation/m2_mace.json and validation/m2_mace.md; branch milestone-2-mace): optional, needs pip install mace-torch (with a CPU torch) and the MACE-OFF23 weights (Academic Software License, non-commercial; downloaded from github.com/ACEsuit/mace-off, looked up in $FABRICABIO_MACE_MODEL_DIR or ~/.cache/mace, SHA-256 in the cache key). Measured with mace-torch 0.3.17, torch 2.15.0+cpu, e3nn 0.4.4, ase 3.30.0. The ml_potential node prepares the structure like the MD backend (PDBFixer, hydrogens at pH 7, seeded so the same input gives the same hydrogens), computes the MACE energy and forces in vacuum, optionally relaxes with L-BFGS, and reports per-residue energies, forces, relaxation energy and a focus_score around given residues (the mutated sites, 8 A). It passes on the structure's uncertainty and adds none (a single model has no committee). Run adaptive takes it as an optional tier (Candidate.ml, DesignSession.run_adaptive(ml_potential=MACEBackend()), or "ml_potential": "mace-off23-small" in the adaptive options of POST /api/execute; there is no button in the web workspace yet): candidates the policy sends to MD are scored once, and the ML score breaks ties in the MD queue after the policy score. It never replaces MD or changes a decision. Without MACE, the tier switches itself off and the report says why (AdaptiveReport.ml_unavailable). **Measured on GB1** (12 structures, no new MD): the input structures are strained at the MACE level (RMS force about 3.4 eV/A), and MACE and Amber14 forces agree on that strain (Pearson 0.947) but not at the MACE minimum (0.072). Across the 11 mutants the focus score correlates with experimental ddG at Spearman +0.636 (p 0.035, n 11), but it tracks the size of the 8 A region (rho 0.926) and the region size alone gives +0.590, so this is mostly burial. Against the surrogate's leave-one-structure-out error it is -0.536. In the adaptive replay (budget 6) the ML tier changed the MD order to WT, T2A, L5A, V54A, F30A, T16A, giving MD to mutants with mean surrogate error 0.099 A and deferring those with 0.139 A, the wrong way round for active learning. The order was not flipped after seeing this. Limits: vacuum, no long-range electrostatics, ionized side chains outside the mostly neutral training chemistry, relaxations stopped at the 60-step limit, one protein. AIMNet2 was not tried.
- **Still open:** longer MD and more proteins (40 ps of one small protein is a small, short sample), a surrogate that beats the mean-profile baseline (mutation-aware features, residuals and regularization were tried and did not clearly do it), an uncertainty signal that actually ranks structures by error (features that differ between these mutants did not give a usable ranking; MACE strain did not either), an ML-potential tier that estimates what MD measures instead of the strain of one geometry, real ensembles (MD replicas, folding seeds), running the adaptive loop on real MD and checking it against held-out MD, deciding per residue or region (MD still runs on a whole structure, so the surrogate's per-residue flags are only reported), lengthening MD that the policy calls unconverged (reported as a follow-up, not acted on), adaptive runs on scale levels above the protein, calibration checks to set the thresholds, and the compute-savings-at-fixed-accuracy demonstration.

---

### Milestone 3: Pathway and cell level

- [ ] Add a metabolic-network node (flux balance analysis, e.g. COBRApy)
- [ ] Propagate enzyme-level uncertainty into flux predictions
- [ ] Import a small published model (a minimal organism or simple pathway) as a test case
- [ ] Sensitivity analysis: which molecular parameters most affect pathway outcomes?
- [ ] Compare predictions against published experimental data

**Done when:** a mutation's effect propagates from molecule to pathway with an honest error bar.

---

### Milestone 4: CAD-style interface

- [ ] PySide6 main window: feature tree panel, 3D viewport, properties editor. *Partial: the same panels exist in the local web workspace (below), not in PySide6.*
- [ ] PyVista viewport rendering structures, colored by confidence or uncertainty. *Partial: the web workspace's 3Dmol.js viewport colors by pLDDT, RMSF or mutations; no PyVista.*
- [ ] Click-to-refine: select a region and spawn a higher-fidelity study
- [x] ~~Undo/redo and edit history (a command pattern on the feature tree)~~
- [x] ~~Save/load project files~~
- [ ] Job manager for long-running local and remote simulations, with progress and cancellation. *Partial: a run log and stop-between-nodes only.*

**Done when:** a non-programmer can load a sequence, edit it, run a study and read the results visually.

#### Status (Dec 2026; branch design-layer)

First slice of the design layer, built as a local web workspace instead of PySide6/PyVista for now (works from WSL2 in any Windows browser, no X server needed). The design model is front-end independent, so a PySide6 window can sit on the same session later.

- **Design documents:** designs/*.json (schema fabricabio.design/1): target sequence, structure source, variants (mutations), MD and stability settings. src/fabricabio/design/.
- **Lazy by construction:** editing, undo/redo, preview and viewing never call a backend. Each node shows computed / cached / stale / not computed / error; only Run (all, or the selected node) computes, and only the nodes that are not already in memory or the disk cache.
- **Workspace** (src/fabricabio/gui/): feature tree with status chips and value +/- uncertainty, edit history, 3Dmol.js viewport (vendored, BSD-3) colored by pLDDT, RMSF or mutations, MD snapshot animation, sequence strip (click a residue to start a mutation), property editors, run log.
- **Scale tab** (Protein / Cell / Tissue / Organism): a log-scale ruler with approximate textbook length scales (labelled approximate), and one card per level. Protein shows the real structure, MD and ddG nodes with status and uncertainty (click one to open it in the viewer). Cell, tissue and organism have NO models yet: they appear as "not modeled yet" nodes in the feature tree and on the tab, carry only context you type (cell type, tissue, species, notes; saved in the design's optional "scales" section, so older design files still load), never show numbers, and are skipped by Run. A future model plugs in by adding its name to document.SCALE_MODELS and registering a builder in BackendRegistry.scale_builders; it then becomes a normal lazily computed node. Open the tab directly with ?tab=scale.
- **Still open:** click-to-refine, a real job manager (runs are in-process; "stop" only takes effect between nodes), full trajectories for animation (only the saved snapshots play), PySide6 shell if still wanted.

#### Design workspace (local web UI)

```bash
.venv/bin/python -m fabricabio.gui designs/gb1_demo.json      # then open http://127.0.0.1:8765
```

designs/gb1_demo.json uses the stored GB1 Boltz structure with FAKE mutant/MD/stability backends (instant, no physics, labelled as such); designs/gb1_t25a.json is the real Milestone 1 chain (OpenMM + LRA, same settings and cache keys as scripts/run_gb1_stability.py), so pressing Run there starts real MD. Options: --port, --cache, --threads, --root. Nothing computes until you press Run.

---

### Milestone 5: Scale-up and hardening

- [ ] Multi-protein assemblies and membrane systems (coarse-grained level)
- [ ] Genome-level editing features and interoperability (SBOL)
- [ ] Performance profiling and hardware upgrade or cloud-scaling decisions
- [ ] Documentation and a reproducible benchmark suite
- [ ] Review the safety and biosecurity implications of what the tool can design before sharing it publicly

---

### Milestone 6: Case study: logical model of RA resistance in APL

- [ ] Add a logical-network node type: Boolean or multivalued models imported from SBML-qual, with parameters (initial states, perturbations) as node inputs
- [ ] Set up the CoLoMoTo toolchain (GINsim, bioLQM, MaBoSS) in WSL2, possibly in a separate conda environment, and wrap it behind a backend interface like the structure backends
- [ ] Reproduce the published analyses from the authors' notebook and confirm your pipeline gives the same attractors and perturbation results
- [ ] Implement model queries as graph nodes: attractor search, in-silico knock-outs and overexpression, and RA-dose scenarios
- [ ] Represent the genetic background (PML::RARA versus PLZF::RARA) as a parameter of the model node, so switching it invalidates downstream results through the normal graph
- [ ] Attach uncertainty: robustness to the model's choices (update scheme, stochastic rates), reported through the Result type
- [ ] Reproduce the EZH2 canonical versus non-canonical comparison and check it against the paper's conclusions
- [ ] Stretch goal: connect scales, so that a molecular-level change (for example a mutation's predicted effect on binding) sets a node's activity in the logical model, with uncertainty carried across the boundary

**Done when:** a perturbation can be specified in the CAD interface, run through the logical model, and compared to published results with stated uncertainty.

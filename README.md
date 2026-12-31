# Constraint-Preserving QAOA for Structured Model Selection in Nonlinear Dynamical Systems

## Research Motivation

Identifying governing dynamical regimes from noisy time-series observations is a central problem in nonlinear science and engineering. When a system switches between multiple candidate physical regimes over time, structured model selection naturally reduces to a constrained combinatorial optimization problem over discrete regime assignments (e.g., selecting exactly one active dynamical model per time window or transition block).

Standard penalty-based QUBO formulations enforce hard cardinality and structural constraints via large quadratic penalty weights. On noisy intermediate-scale quantum (NISQ) processors, large penalty terms distort the energy landscape, flatten optimization gradients, and amplify two-qubit gate errors. Constraint-preserving Quantum Approximate Optimization Algorithm (QAOA) architectures restrict quantum evolution directly to the feasible subspace through structured encodings and symmetry-preserving mixers—offering a principled alternative whose circuit depth, qubit overhead, and noise resilience remain poorly characterized on modern superconducting hardware.

## Central Research Question

**How do constraint-preserving QAOA encodings and mixers—specifically one-hot with XY mixers, domain-wall with constraint-preserving mixers, and binary with Grover-style mixers—compare in feasibility preservation, solution quality, circuit resource overhead, and noise resilience when applied to recurrent regime identification in nonlinear dynamical systems on ideal simulators, noisy simulators, and IBM Quantum hardware (`ibm_fez` and `ibm_marrakesh`)?**

## Three Proposed QAOA Approaches

All three approaches are **proposed for future implementation** and systematic head-to-head benchmarking:

1. **One-Hot Encoding with XY Mixer**
   - Encodes $M$ candidate regimes using $M$ qubits per selection block with Hamming-weight $1$ constraints.
   - Preserves feasibility via Dicke/W-state initialization and partial/ring XY mixers ($XX + YY$ interactions).
2. **Domain-Wall Encoding with Constraint-Preserving Mixer**
   - Encodes $M$ candidate regimes using $M - 1$ qubits via monotonic domain-wall bitstrings.
   - Eliminates one qubit per selection block relative to one-hot encoding while preserving feasibility through domain-wall-preserving local mixer operators.
3. **Binary Encoding with Grover-Style Mixer**
   - Encodes $M$ candidate regimes compactly in $\lceil \log_2 M \rceil$ qubits.
   - Restricts state evolution to the feasible computational subspace using a rank-one Grover-style mixer ($H_M = |s_5\rangle\langle s_5|$) constructed from an exact feasible-state preparation unitary (not Grover amplitude-amplification search).

## Mathematical Application

The benchmark application is **recurrent regime identification in nonlinear dynamical systems**, beginning with a **switching Duffing oscillator**. Using weak-form integral formulations to suppress sensitivity to numerical differentiation of noisy trajectory data, candidate dynamical models are evaluated over segmented time windows, and regime selection is cast into structured QUBO/Ising Hamiltonians suitable for classical exact verification and quantum optimization.

## Broad Nine-Month Scope

| Phase | Planned Focus | Status |
| :--- | :--- | :--- |
| **Phase 0** | Project initialization, environment verification, reproducibility baseline, Git setup | **Completed** (CP-00) |
| **Phase 1** | Weak-form mathematical modelling & switching Duffing oscillator data generation | **Completed** (CP-01) |
| **Phase 2** | Classical optimization, exact exhaustive & dynamic programming ground-truth reference | **Completed** (CP-02) |
| **Phase 3** | Encodings, unitary initial-state preparation, exact cost Hamiltonians & switching oracles | **Completed** (CP-03 & CP-04) |
| **Phase 4** | Constraint-preserving QAOA mixers, full $p$-layer circuit integration, & variational optimization (CP-05–CP-07) | **Completed** (CP-05–CP-07) |
| **Phase 5** | Ideal statevector verification & benchmarking (CP-06–CP-07); Qiskit Aer device noise infrastructure (CP-08) & frozen-calibration noisy QAOA benchmarks (CP-09) | **Completed** (CP-06–CP-09) |
| **Phase 6** | Hardware execution on IBM Quantum (`ibm_fez`; `ibm_marrakesh` retired Dec 2026) | **Completed** (CP-10 Pilot) |
| **Phase 7** | Noise-component ablation & audits (CP-12–CP-12.2), multi-instance dataset & protocol (CP-13–CP-14.3), Plan A & Plan B optimization/Aer/inference (CP-15–CP-19), integrated synthesis & peer-review manuscript (CP-20–CP-21) | **Completed** (CP-12–CP-21); Scaling & Extended Hardware Proposed |

## Current Development Status

### Completed (CP-00 to CP-21)
- **CP-00**: Verified the Python 3.13.12 scientific and quantum computing stack (`qiskit`, `qiskit-aer`, `qiskit-ibm-runtime`, `numpy`, `scipy`, `matplotlib`, `pytest`), established the `src`-layout repository structure, dependency pins, and `.gitignore`.
- **CP-01**: Implemented the piecewise switching Duffing oscillator simulator (`src/qaoa_model_selection/dynamics/duffing.py`), configurable candidate model library A–E (`candidate_models.py`), derivative-free weak-form reconstruction and cost matrix builder (`weak_form.py`), reproducible position-only dataset generator (`data_generation.py`), mathematical documentation ([`docs/cp01_weak_form_modelling.md`](docs/cp01_weak_form_modelling.md)), and reproducible `B -> D` example ([`experiments/cp01_duffing_weak_form.py`](experiments/cp01_duffing_weak_form.py)).
- **CP-02**: Implemented the exact classical reference solvers (`src/qaoa_model_selection/optimisation/objective.py` and `exact_solver.py`) using both exhaustive enumeration and $\mathcal{O}(LM^2)$ Bellman dynamic programming, validated against CP-01 raw costs with switching-penalty sensitivity analysis ([`docs/cp02_classical_reference.md`](docs/cp02_classical_reference.md), [`experiments/cp02_classical_reference.py`](experiments/cp02_classical_reference.py)).
- **CP-03**: Implemented one-hot (`5` qubits/window), domain-wall (`4` qubits/window), and binary (`3` qubits/window) encodings with documented Qiskit bit ordering (`src/qaoa_model_selection/encodings/`) and canonical unitary `StatePreparation` circuits retaining $U$ and $U^\dagger$ (`src/qaoa_model_selection/circuits/preparation.py`), verified via statevector and resource benchmarks ([`docs/cp03_encodings_and_state_preparation.md`](docs/cp03_encodings_and_state_preparation.md), [`experiments/cp03_state_preparation.py`](experiments/cp03_state_preparation.py)).
- **CP-04**: Implemented exact cost-layer circuits and switching oracles (`src/qaoa_model_selection/circuits/cost_layers.py` and `switching_oracles.py`) for one-hot, domain-wall, and binary encodings (including the 64-pair direct XOR equality oracle), verified against live CP-01 raw costs across all 25 feasible pairs ([`docs/cp04_cost_hamiltonians.md`](docs/cp04_cost_hamiltonians.md), [`experiments/cp04_cost_layer_verification.py`](experiments/cp04_cost_layer_verification.py)).
- **CP-05**: Implemented and verified the one-hot XY path mixer (first-order even–odd product-formula approximation), domain-wall conditional-`RX` path mixer (first-order even–odd product-formula approximation), and binary rank-one Grover-style mixer (`src/qaoa_model_selection/circuits/mixers.py`), confirming unitarity, zero feasible-subspace leakage, product-formula approximation errors, and pre-routing 3-stage resource counts ([`docs/cp05_constraint_preserving_mixers.md`](docs/cp05_constraint_preserving_mixers.md), [`experiments/cp05_mixer_verification.py`](experiments/cp05_mixer_verification.py)).
- **CP-06**: Integrated full $p$-layer QAOA circuits (`src/qaoa_model_selection/circuits/qaoa.py`) and ideal `Statevector` verification (`src/qaoa_model_selection/simulation/statevector.py`) across $p = 0, 1, 2$ for all three encodings, cross-checked against an independent $25$-dimensional reduced feasible-subspace solver ([`docs/cp06_full_qaoa_statevector.md`](docs/cp06_full_qaoa_statevector.md), [`experiments/cp06_qaoa_statevector.py`](experiments/cp06_qaoa_statevector.py)).
- **CP-07**: Implemented controlled COBYLA variational optimization (`src/qaoa_model_selection/optimisation/qaoa_optimizer.py`) over normalized $[0, 2\pi]$ cost and mixer spectral-width parameterizations with 8 matched restarts across $p = 1, 2$ and ideal-statevector verification of one-hot/domain-wall equivalence ([`docs/cp07_variational_optimization.md`](docs/cp07_variational_optimization.md), [`experiments/cp07_variational_optimization.py`](experiments/cp07_variational_optimization.py)).
- **CP-08**: Implemented read-only IBM Quantum backend calibration snapshot retrieval (`ibm_fez` v1.3.37, SHA-256 verified), Qiskit Aer backend-derived `NoiseModel` / manifest construction (`src/qaoa_model_selection/simulation/noise_model.py`), and 4-circuit `density_matrix` diagnostic validation (`configs/backend_snapshots/`, [`docs/cp08_backend_noise_model.md`](docs/cp08_backend_noise_model.md), [`experiments/cp08_backend_noise_model.py`](experiments/cp08_backend_noise_model.py)).
- **CP-09**: Implemented purely offline frozen-calibration `NoiseModel` reconstruction, deterministic `10`-qubit connected-prefix physical subgraph selection, compiled-circuit noiseless correctness gating, and `8192`-shot × `10`-seed Aer `density_matrix` benchmarks across all three encodings at $p = 0, 1, 2$ (`src/qaoa_model_selection/simulation/noisy_benchmark.py`, [`docs/cp09_noisy_qaoa.md`](docs/cp09_noisy_qaoa.md), [`experiments/cp09_noisy_qaoa.py`](experiments/cp09_noisy_qaoa.py), [`results/cp09_noisy_qaoa.json`](results/cp09_noisy_qaoa.json)).
- **CP-10**: Executed the approved 9-circuit, `2,048`-shot/circuit (`18,432` total shots, `8` quantum seconds) `SamplerV2` job-mode hardware pilot on `ibm_fez` (`job_id = dcjahae3bgfs73doqkgg`) on the calibration-audited `[140, 141, 142, 143, 144, 145, 136, 123, 124, 122]` layout (`src/qaoa_model_selection/simulation/hardware_pilot.py`, [`docs/cp10_physical_qpu_validation.md`](docs/cp10_physical_qpu_validation.md), [`experiments/cp10_qpu_hardware_pilot.py`](experiments/cp10_qpu_hardware_pilot.py), [`results/cp10_qpu_hardware_results.json`](results/cp10_qpu_hardware_results.json)).
- **CP-11 / CP-11.1 / CP-11.2**: Performed purely offline matched-calibration Aer (`density_matrix`, `10` seeds `2000..2009` × `2,048` shots) validation against immutable `ibm_fez` QPU counts using the exact December 19 snapshot (`ibm_fez_calibration_cp10_20261219T154053Z.json`) and exact submitted QPY circuits, plus estimand-consistent two-sample bootstrap / Newcombe–Wilson / pooled-score statistical auditing (`src/qaoa_model_selection/simulation/matched_validation.py`, `statistical_audit.py`, `reporting_audit.py`, [`docs/cp11_matched_calibration_validation.md`](docs/cp11_matched_calibration_validation.md), [`experiments/cp11_matched_calibration_validation.py`](experiments/cp11_matched_calibration_validation.py), [`experiments/cp11_1_statistical_audit.py`](experiments/cp11_1_statistical_audit.py), [`experiments/cp11_2_reporting_consistency_audit.py`](experiments/cp11_2_reporting_consistency_audit.py), [`results/cp11_matched_calibration_validation.json`](results/cp11_matched_calibration_validation.json), [`results/cp11_1_statistical_audit.json`](results/cp11_1_statistical_audit.json), [`results/cp11_2_reporting_consistency_audit.json`](results/cp11_2_reporting_consistency_audit.json)).
- **CP-12 / CP-12.1 / CP-12.2**: Conducted controlled 9-variant noise-component sensitivity and non-additivity ablation across all 9 QPY circuits (`2,048` shots × `10` matched seeds `2000..2009` per variant), corrected thermal-channel isolation in CP-12.1, and completed the statistical consistency, estimand-reconciliation, and scientific claims audit in CP-12.2 (`src/qaoa_model_selection/simulation/noise_ablation.py`, `cp12_2_audit.py`, [`docs/cp12_noise_component_ablation.md`](docs/cp12_noise_component_ablation.md), [`docs/cp12_1_thermal_isolation_audit.md`](docs/cp12_1_thermal_isolation_audit.md), [`docs/cp12_2_statistical_consistency_audit.md`](docs/cp12_2_statistical_consistency_audit.md), [`experiments/cp12_2_statistical_consistency_audit.py`](experiments/cp12_2_statistical_consistency_audit.py), [`results/cp12_2_statistical_consistency_audit.json`](results/cp12_2_statistical_consistency_audit.json)).
- **CP-13 / CP-13.1**: Constructed the reproducible 75-instance (`25` true two-window Duffing sequences × `3` noise realizations) multi-instance generalization benchmark preserving CP-01 (`B -> D`, `seed = 42`) and CP-02 exact DP/exhaustive references, with leakage-free grouped `15` train (`45` instances) / `10` held-out test (`30` instances) splits, and clarified grouped whole-sequence vs. marginal window-level accuracies and held-out split limitations in CP-13.1 (`src/qaoa_model_selection/dynamics/multi_instance.py`, `multi_instance_audit.py`, [`data/multi_instance_cp13/manifest.json`](data/multi_instance_cp13/manifest.json), [`results/cp13_multi_instance_audit.json`](results/cp13_multi_instance_audit.json), [`docs/cp13_multi_instance_dataset.md`](docs/cp13_multi_instance_dataset.md), [`experiments/cp13_multi_instance_dataset.py`](experiments/cp13_multi_instance_dataset.py), [`experiments/cp13_1_reporting_audit.py`](experiments/cp13_1_reporting_audit.py)).
- **CP-14 / CP-14.1–CP-14.3**: Finalized and audited the strictly design-only multi-instance QAOA experimental protocol across Levels A (ideal `Statevector` COBYLA + group-balanced zero-shot parameter transfer), B (frozen CP-10 Aer `density_matrix` on authoritative CP-10.3 layout `[140, 141, 142, 143, 144, 145, 136, 123, 124, 122]`), and C (deferred authorization-gated IBM hardware validation), including salted SHA-256 Plan A (`30` instances, `1,440` H6 candidate-scoring evals) / reconciled Plan B (`75` instances, `12,420` H6 candidate-scoring evals, `855` circuits, `8,550` Aer runs) budgets, depth-specific paired group-level H2 inference (`df = 4` / `9`, 6-comparison Holm correction, secondary Kendall's $W$), and H6 centroid/oracle-isolation rules (`src/qaoa_model_selection/simulation/cp14_protocol.py`, [`docs/cp14_experimental_protocol.md`](docs/cp14_experimental_protocol.md), [`results/cp14_experimental_protocol.json`](results/cp14_experimental_protocol.json), [`experiments/cp14_protocol_audit.py`](experiments/cp14_protocol_audit.py)).
- **CP-15**: Executed Plan A Level A noiseless `Statevector` COBYLA optimization across all `90` training problems (`15` Plan A training instances × `3` encodings × `2` depths `p={1,2}`, `360` restarts, `23,834 / 72,000` actual/max COBYLA evals, `0` held-out leakage) and **H6** shared-policy candidate scoring (`1,440` candidate-instance evals, `104.574 s` total measured wall time across `8` workers; zero Aer/QPU runs) (`src/qaoa_model_selection/simulation/cp15_plan_a_level_a.py`, [`docs/cp15_plan_a_level_a.md`](docs/cp15_plan_a_level_a.md), [`results/cp15_plan_a_level_a/cp15_execution_manifest.json`](results/cp15_plan_a_level_a/cp15_execution_manifest.json), [`experiments/cp15_plan_a_level_a.py`](experiments/cp15_plan_a_level_a.py)).
- **CP-16A**: Executed Plan A Level B frozen-calibration Aer `density_matrix` noise evaluation across all `270` primary circuits (`30` Plan A instances = `15` train + `15` held-out × `3` encodings × `3` depths `p={0,1,2}`) using `p=0` uniform baseline and frozen CP-15 policies on authoritative CP-10.3 layout `[140..122]` across `5` Aer seeds `(2000..2004)` × `2,048` shots (`1,350` runs, `2,764,800` shots, `571.34 s` wall time; `0` optimizer evals, `0` held-out hypothesis tests, `0` QPU jobs) (`src/qaoa_model_selection/simulation/cp16a_plan_a_level_b.py`, [`docs/cp16a_plan_a_level_b.md`](docs/cp16a_plan_a_level_b.md), [`results/cp16a_plan_a_level_b/cp16a_execution_manifest.json`](results/cp16a_plan_a_level_b/cp16a_execution_manifest.json), [`experiments/cp16a_plan_a_level_b.py`](experiments/cp16a_plan_a_level_b.py)).
- **CP-16B / CP-16B.1**: Executed strictly offline Plan A held-out zero-shot evaluation and CP-14.2 statistical inference over the `5` held-out sequence groups (`15` held-out instances, `135` circuits), followed in CP-16B.1 by an independent from-scratch audit confirming numerical agreement to `<= 1.48e-12` across all `6` Holm-corrected **H2** feasibility contrasts (`df = 4`, `B = 2,000` cluster bootstrap `seed = 2026142`, all `p_holm <= 1.405e-04`), Kendall's $W = 1.0000$ at $p=1,2$, scale-heterogeneity diagnostics (`R_C`), explicit 5-point `D->E` / `E->D` non-recovery disclosures, and exploratory/descriptive reclassification of all `42` secondary vs-`p=0` $p$-values (`src/qaoa_model_selection/simulation/cp16b_held_out_inference.py`, `cp16b_1_audit.py`, [`docs/cp16b_plan_a_held_out_inference.md`](docs/cp16b_plan_a_held_out_inference.md), [`docs/cp16b_1_statistical_audit.md`](docs/cp16b_1_statistical_audit.md), [`experiments/cp16b_1_statistical_audit.py`](experiments/cp16b_1_statistical_audit.py)).
- **CP-17**: Executed Plan B Level A noiseless `Statevector` COBYLA optimization across all `270` training problems (`45` Plan B training instances × `3` encodings × `2` depths `p={1,2}`, `2,160` restarts, `172,885 / 540,000` actual/max COBYLA evals, `0` held-out leakage), **H6** shared-policy selection (`12,420` candidate-instance evals across `46` candidates/pair, `725.07 s` wall time across `8` workers), and `135` training `p=0` baselines (`0` Aer/QPU runs) (`src/qaoa_model_selection/simulation/cp17_plan_b_level_a.py`, [`docs/cp17_plan_b_level_a.md`](docs/cp17_plan_b_level_a.md), [`results/cp17_plan_b_level_a/cp17_execution_manifest.json`](results/cp17_plan_b_level_a/cp17_execution_manifest.json), [`experiments/cp17_plan_b_level_a.py`](experiments/cp17_plan_b_level_a.py)).
- **CP-18**: Executed strictly zero-shot Plan B Level B frozen-calibration Aer `density_matrix` noise evaluation across all `75` CP-13 instances (`45` train + `30` held-out × `3` encodings × `3` depths `p={0,1,2}` = `675` compiled circuits on layout `[140..122]` × `10` seeds `2000..2009` × `2,048` shots = `6,750` runs, `13,824,000` shots, `0` failed runs, `4,107.47 s` wall time; `0` optimizer evals, `0` confirmatory tests, `0` QPU jobs) (`src/qaoa_model_selection/simulation/cp18_plan_b_aer.py`, [`docs/cp18_plan_b_aer.md`](docs/cp18_plan_b_aer.md), [`results/cp18_plan_b_aer/cp18_validation_report.json`](results/cp18_plan_b_aer/cp18_validation_report.json), [`experiments/cp18_plan_b_aer.py`](experiments/cp18_plan_b_aer.py)).
- **CP-18.1**: Completed strictly offline independent audit of CP-18 raw counts (`6,750` runs, `13,824,000` primary shots), compiled QPY archive (`675` circuits), frozen CP-17 policies, CP-10.3 noise-model provenance, and `225` group / `18` stratum aggregations (zero mismatches; empirical metrics `<= 4.55e-13`), reconciling pre-campaign smoke-test consumption (`18` runs, `2,304` shots $\rightarrow$ `6,768` runs / `13,826,304` total shots), the uninstrumented `16.20 s` wall-time gap, and Git commit `26761bb` (`src/qaoa_model_selection/simulation/cp18_1_audit.py`, [`docs/cp18_1_independent_audit.md`](docs/cp18_1_independent_audit.md), [`results/cp18_1_independent_audit/cp18_1_validation_report.json`](results/cp18_1_independent_audit/cp18_1_validation_report.json), [`experiments/cp18_1_independent_audit.py`](experiments/cp18_1_independent_audit.py)).
- **CP-19**: Executed strictly offline preregistered Plan B held-out inference over all `10` held-out sequence groups (`30` instances, `270` circuits, `5,529,600` shots) using equal-realization pooled-count group means (`df = 9`, `B = 2,000` `SeedSequence(2026142)` cluster bootstrap, 6-comparison Holm–Bonferroni **H2** family; all 6 contrasts `0/0/10` with `p_holm <= 5.548e-10`; secondary Kendall's $W = 1.0000$ at $p=1,2$; exploratory `p=0`/H3/H4/H5 strictly without $p$-values), independently verified from scratch to `<= 4.55e-13` (`src/qaoa_model_selection/simulation/cp19_plan_b_inference.py`, `cp19_independent_check.py`, [`docs/cp19_plan_b_held_out_inference.md`](docs/cp19_plan_b_held_out_inference.md), [`results/cp19_plan_b_held_out_inference/cp19_validation_report.json`](results/cp19_plan_b_held_out_inference/cp19_validation_report.json), [`experiments/cp19_plan_b_held_out_inference.py`](experiments/cp19_plan_b_held_out_inference.py)).
- **CP-20**: Completed strictly offline integrated scientific synthesis, cross-plan consistency check (keeping nested Plan A `df=4` and Plan B `df=9` strictly unpooled), verified `26`-sheet workbook ([`reports/Grover_vs_XY_Mixers_CP20_Integrated_Workbook.xlsx`](reports/Grover_vs_XY_Mixers_CP20_Integrated_Workbook.xlsx)), `4` publication figures, master scientific claims register, and independent reproducibility audit (`<= 3.33e-16` strata / `<= 7.86e-19` H2 parity; `0` Aer/COBYLA/QPU calls) (`src/qaoa_model_selection/simulation/cp20_synthesis.py`, `cp20_independent_audit.py`, [`docs/cp20_scientific_synthesis_report.md`](docs/cp20_scientific_synthesis_report.md), [`results/cp20_scientific_synthesis/cp20_validation_report.json`](results/cp20_scientific_synthesis/cp20_validation_report.json), [`experiments/cp20_scientific_synthesis.py`](experiments/cp20_scientific_synthesis.py)).
- **CP-21 & CP-21.1**: Prepared and audited the 20-section academic manuscript ([`docs/cp21_manuscript/cp21_full_manuscript.md`](docs/cp21_manuscript/cp21_full_manuscript.md) & formatted DOCX), complete supplementary material with degenerate-policy & `p_eff` analysis ([`cp21_policy_activity_table.json`](docs/cp21_manuscript/cp21_policy_activity_table.json)), `27` DOI/arXiv-verified scholarly references (reconciling **Choi, Lee, & Ryu, *Quantum Sci. Technol.* 11(4), 0450e4, 2026** and **Xie et al., *Phys. Rev. A* 111, 012401, 2025**), skeptical independent reviewer-style assessment, claim-to-evidence register, and `3` structural/mechanism figures (`src/qaoa_model_selection/simulation/cp21_manuscript_tools.py`, [`experiments/cp21_generate_manuscript_artifacts.py`](experiments/cp21_generate_manuscript_artifacts.py), [`docs/cp21_manuscript/cp21_manuscript_audit.json`](docs/cp21_manuscript/cp21_manuscript_audit.json)).

### Proposed / Not Yet Implemented
- Extended multi-seed / multi-day IBM hardware scaling campaigns and error-mitigation ablations.

## Repository Structure

```text
.
├── configs/                        # Version-controlled backend calibration snapshots & manifests (CP-08)
│   └── backend_snapshots/          # Sanitized ibm_fez calibration JSON and noise manifest
├── data/                           # Generated datasets (gitignored except .gitkeep)
├── docs/                           # Mathematical derivations and research notes
│   ├── cp01_weak_form_modelling.md
│   ├── cp02_classical_reference.md
│   ├── cp03_encodings_and_state_preparation.md
│   ├── cp04_cost_hamiltonians.md
│   ├── cp05_constraint_preserving_mixers.md
│   ├── cp06_full_qaoa_statevector.md
│   ├── cp07_variational_optimization.md
│   ├── cp08_backend_noise_model.md
│   ├── cp09_noisy_qaoa.md
│   ├── cp10_physical_qpu_validation.md
│   ├── cp11_matched_calibration_validation.md
│   ├── cp12_noise_component_ablation.md
│   ├── cp12_1_thermal_isolation_audit.md
│   ├── cp12_2_statistical_consistency_audit.md
│   ├── cp13_multi_instance_dataset.md
│   ├── cp14_experimental_protocol.md
│   ├── cp15_plan_a_level_a.md
│   ├── cp16a_plan_a_level_b.md
│   ├── cp16b_plan_a_held_out_inference.md
│   ├── cp16b_1_statistical_audit.md
│   ├── cp17_plan_b_level_a.md
│   ├── cp18_plan_b_aer.md
│   ├── cp18_1_independent_audit.md
│   └── cp19_plan_b_held_out_inference.md
├── experiments/                    # Reproducible benchmark scripts
│   ├── cp01_duffing_weak_form.py
│   ├── cp02_classical_reference.py
│   ├── cp03_state_preparation.py
│   ├── cp04_cost_layer_verification.py
│   ├── cp05_mixer_verification.py
│   ├── cp06_qaoa_statevector.py
│   ├── cp07_variational_optimization.py
│   ├── cp08_backend_noise_model.py
│   ├── cp09_noisy_qaoa.py
│   ├── cp10_qpu_hardware_pilot.py
│   ├── cp11_matched_calibration_validation.py
│   ├── cp11_1_statistical_audit.py
│   ├── cp11_2_reporting_consistency_audit.py
│   ├── cp12_noise_component_ablation.py
│   ├── cp12_1_thermal_isolation_audit.py
│   ├── cp12_2_statistical_consistency_audit.py
│   ├── cp13_multi_instance_dataset.py
│   ├── cp13_1_reporting_audit.py
│   ├── cp14_protocol_audit.py
│   ├── cp15_plan_a_level_a.py
│   ├── cp16a_plan_a_level_b.py
│   ├── cp16b_held_out_inference.py
│   ├── cp16b_1_statistical_audit.py
│   ├── cp17_plan_b_level_a.py
│   ├── cp18_plan_b_aer.py
│   ├── cp18_1_independent_audit.py
│   └── cp19_plan_b_held_out_inference.py
├── results/                        # Simulation/hardware JSONs (CP-09–CP-12 artifacts tracked)
├── src/
│   └── qaoa_model_selection/       # Core research Python package
│       ├── circuits/               # Preparation, oracles, cost layers, mixers, full QAOA (CP-03 to CP-06)
│       │   ├── __init__.py
│       │   ├── cost_layers.py
│       │   ├── mixers.py
│       │   ├── preparation.py
│       │   ├── qaoa.py
│       │   └── switching_oracles.py
│       ├── dynamics/               # Switching Duffing & weak-form reconstruction (CP-01)
│       │   ├── __init__.py
│       │   ├── candidate_models.py
│       │   ├── data_generation.py
│       │   ├── duffing.py
│       │   ├── multi_instance.py
│       │   ├── multi_instance_audit.py
│       │   └── weak_form.py
│       ├── encodings/              # One-hot, domain-wall, binary encodings (CP-03)
│       │   ├── __init__.py
│       │   ├── base.py
│       │   ├── binary_grover.py
│       │   ├── domain_wall.py
│       │   └── one_hot.py
│       ├── optimisation/           # Exact classical reference & QAOA optimizers (CP-02, CP-07)
│       │   ├── __init__.py
│       │   ├── exact_solver.py
│       │   ├── objective.py
│       │   └── qaoa_optimizer.py
│       ├── simulation/             # Ideal, frozen-noise & hardware validation (CP-06, CP-08–CP-12)
│       │   ├── __init__.py
│       │   ├── cp12_2_audit.py
│       │   ├── cp14_protocol.py
│       │   ├── cp15_plan_a_level_a.py
│       │   ├── cp16a_plan_a_level_b.py
│       │   ├── cp16b_held_out_inference.py
│       │   ├── cp16b_1_audit.py
│       │   ├── cp17_plan_b_level_a.py
│       │   ├── cp18_plan_b_aer.py
│       │   ├── cp18_1_audit.py
│       │   ├── cp19_independent_check.py
│       │   ├── cp19_plan_b_inference.py
│       │   ├── cp20_independent_audit.py
│       │   ├── cp20_synthesis.py
│       │   ├── hardware_pilot.py
│       │   ├── matched_validation.py
│       │   ├── noise_ablation.py
│       │   ├── noise_model.py
│       │   ├── noisy_benchmark.py
│       │   ├── reporting_audit.py
│       │   ├── statevector.py
│       │   └── statistical_audit.py
│       ├── reporting/              # CP-17.1 workbook, circuit diagram atlas & provenance
│       │   ├── artifact_inventory.py
│       │   ├── audit_cp17_2.py
│       │   ├── build_cp17_1_deliverables.py
│       │   ├── circuit_atlas.py
│       │   └── workbook_builder.py
│       └── __init__.py
├── reports/                        # Generated Excel workbook, Circuit Atlas PDF, SVG/PNG/PDF diagrams & ZIP
│   ├── circuit_diagrams/
│   ├── cp17_2_verified/            # CP-17.2 independent audit reports & verified revised deliverables
│   ├── Circuit_Diagram_Atlas.pdf
│   ├── Grover_vs_XY_Mixers_Complete_Research_Results.xlsx
│   ├── Research_Results_and_Circuit_Atlas.zip
│   └── CP17_1_*.json
├── tests/                          # Automated unit and verification tests
│   ├── test_binary_grover_mixer.py
│   ├── test_cost_layers.py
│   ├── test_cp12_2_statistical_consistency.py
│   ├── test_cp13_multi_instance_dataset.py
│   ├── test_cp13_1_reporting_audit.py
│   ├── test_cp14_experimental_protocol.py
│   ├── test_cp15_plan_a_level_a.py
│   ├── test_cp16a_plan_a_level_b.py
│   ├── test_cp16b_held_out_inference.py
│   ├── test_cp16b_1_statistical_audit.py
│   ├── test_cp17_plan_b_level_a.py
│   ├── test_cp17_1_workbook_and_atlas.py
│   ├── test_cp17_2_audit_and_verified.py
│   ├── test_cp18_plan_b_aer.py
│       │   ├── test_cp18_1_independent_audit.py
│   ├── test_cp19_plan_b_inference.py
│   ├── test_cp20_scientific_synthesis.py
│   ├── test_cp21_manuscript_artifacts.py
│   ├── test_domain_wall_mixer.py
│   ├── test_duffing.py
│   ├── test_encodings.py
│   ├── test_environment.py
│   ├── test_exact_solver.py
│   ├── test_hardware_pilot.py
│   ├── test_matched_validation.py
│   ├── test_mixer_invariance.py
│   ├── test_noise_ablation.py
│   ├── test_noise_model.py
│   ├── test_noisy_benchmark.py
│   ├── test_objective.py
│   ├── test_one_hot_mixer.py
│   ├── test_path_mixer_equivalence.py
│   ├── test_qaoa_circuit.py
│   ├── test_qaoa_optimizer.py
│   ├── test_qaoa_statevector.py
│   ├── test_qubit_counts.py
│   ├── test_reporting_audit.py
│   ├── test_reproducibility.py
│   ├── test_state_preparation.py
│   ├── test_statistical_audit.py
│   ├── test_switching_oracles.py
│   └── test_weak_form.py
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Reproducibility & Environment Management

### Verified Local Environment
- **Python**: `3.13.12`
- **Core Stack**:
  - `qiskit == 2.3.1`
  - `qiskit-aer == 0.17.2`
  - `qiskit-ibm-runtime == 0.45.1`
  - `numpy == 2.4.3`
  - `scipy == 1.17.1`
  - `matplotlib == 3.10.8`
  - `pytest == 9.1.1`

### Dependency Management Approach
Project metadata and package boundaries are defined in [`pyproject.toml`](pyproject.toml) using a standard `src`-layout, while [`requirements.txt`](requirements.txt) pins the exact verified versions of the core scientific and quantum software stack for deterministic reproduction without capturing unrelated global packages.

To reproduce the environment in an isolated virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e . --no-deps
```

### Verification

Run the full offline test suite and reproducible benchmark scripts:

```powershell
python -m pytest -v
$env:PYTHONPATH = "src"
python experiments/cp01_duffing_weak_form.py
python experiments/cp02_classical_reference.py
python experiments/cp03_state_preparation.py
python experiments/cp04_cost_layer_verification.py
python experiments/cp05_mixer_verification.py
python experiments/cp06_qaoa_statevector.py
python experiments/cp07_variational_optimization.py
# Live ibm_fez metadata snapshot & local Aer validation (requires authenticated IBM account):
python experiments/cp08_backend_noise_model.py
# Offline frozen-calibration noisy QAOA benchmark (8192 shots x 10 seeds):
python experiments/cp09_noisy_qaoa.py
# Offline analysis of saved CP-10 ibm_fez QPU counts (no hardware submission):
python experiments/cp10_qpu_hardware_pilot.py analyze --preflight-json results/cp10_qpu_preflight_20261219T154053Z_layout_cp10_3.json --hardware-json results/cp10_qpu_hardware_results.json
# Offline matched-calibration Aer vs. CP-10 ibm_fez validation (2048 shots x 10 seeds 2000..2009):
python experiments/cp11_matched_calibration_validation.py
# Offline CP-11.1 statistical audit (estimand-consistent Method A / Method B TVD & Newcombe/bootstrap CIs):
python experiments/cp11_1_statistical_audit.py
# Offline CP-11.2 inference consistency and complete probability-interval audit:
python experiments/cp11_2_reporting_consistency_audit.py
# Offline CP-12 controlled 9-variant noise-component ablation (2048 shots x 10 seeds 2000..2009):
python experiments/cp12_noise_component_ablation.py
# Offline CP-12.1 thermal-channel isolation audit & 4-variant rerun (2048 shots x 10 seeds 2000..2009):
python experiments/cp12_1_thermal_isolation_audit.py
# Offline CP-12.2 statistical consistency, estimand reconciliation & claims audit:
python experiments/cp12_2_statistical_consistency_audit.py
# Offline CP-13 multi-instance Duffing generalization benchmark (75 instances, train=45 / test=30):
python experiments/cp13_multi_instance_dataset.py
# Offline CP-13.1 recovery-metric clarification & split-composition audit:
python experiments/cp13_1_reporting_audit.py
# Offline CP-14 / CP-14.3 multi-instance benchmark protocol audit (design-only; zero execution):
python experiments/cp14_protocol_audit.py
# Plan A Level A noiseless Statevector optimization & H6 shared-policy selection (90 problems, 1,440 H6 evals; zero Aer/QPU):
python experiments/cp15_plan_a_level_a.py
# Plan A Level B frozen-calibration Aer density-matrix evaluation (270 circuits x 5 seeds = 1,350 runs, 2,764,800 shots; offline):
python experiments/cp16a_plan_a_level_b.py
# Plan A held-out zero-shot evaluation and CP-14.2 statistical inference (strictly offline analysis):
python experiments/cp16b_held_out_inference.py
# Offline CP-16B.1 independent statistical verification and scientific claims audit:
python experiments/cp16b_1_statistical_audit.py
# Plan B Level A noiseless Statevector optimization & H6 selection (270 problems, 12,420 H6 evals; zero Aer/QPU):
python experiments/cp17_plan_b_level_a.py
# CP-17.1 research Excel workbook, 44-diagram vector Circuit Atlas & ZIP archive (strictly offline synthesis):
python experiments/cp17_1_workbook_and_atlas.py
# CP-17.2 independent workbook & circuit atlas quality audit + verified deliverables:
python experiments/cp17_2_audit_and_verify.py
# Plan B Level B frozen-calibration Aer density-matrix evaluation (675 circuits x 10 seeds = 6,750 runs, 13,824,000 shots; offline):
python experiments/cp18_plan_b_aer.py
# Offline CP-18.1 independent raw-count, QPY, noise-model, and resource-ledger audit (zero Aer/QPU):
python experiments/cp18_1_independent_audit.py
# Offline CP-19 Plan B held-out inference & independent reproducibility audit (zero Aer/COBYLA/QPU):
python experiments/cp19_plan_b_held_out_inference.py
# Offline CP-20 integrated scientific synthesis, claims register & 26-sheet workbook audit (zero Aer/COBYLA/QPU):
python experiments/cp20_scientific_synthesis.py
# Offline CP-21 manuscript figures, DOCX, and claim/reference audit (zero Aer/COBYLA/QPU):
python experiments/cp21_generate_manuscript_artifacts.py
```

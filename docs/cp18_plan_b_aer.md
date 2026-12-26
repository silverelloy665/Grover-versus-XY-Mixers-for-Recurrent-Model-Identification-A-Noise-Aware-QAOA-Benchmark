# CP-18 — Plan B Level B: Frozen-Policy Multi-Instance Aer Noise Evaluation

## 1. Purpose and Scope

CP-18 executes **Plan B Level B** of the pre-registered CP-14 / CP-14.2 / CP-14.3 experimental protocol under the frozen `ibm_fez` calibration-derived `AerSimulator(method="density_matrix", enable_truncation=True)` noise model (`CP-10.3` snapshot). All **75** CP-13 switching-Duffing instances (`45` training instances across `15` sequence groups; `30` zero-shot held-out instances across `10` sequence groups) are evaluated across three encodings (`one_hot`, `domain_wall`, `binary_grover`) and three circuit depths (`p = 0, 1, 2`):

- **`p = 0`**: Parameter-free uniform feasible-state preparation baseline ($U_M = I$, zero cost/mixer layers).
- **`p = 1` and `p = 2`**: Exact frozen shared policies selected strictly on training instances in **CP-17** (`held_out_instances_used = 0`, unchanged).
- **Binary encoding**: **Binary encoding with a rank-one Grover-style projector mixer** (`binary_grover`), NOT Grover amplitude-amplification search.

Strict scope boundaries observed in CP-18:
1. Zero parameter optimization (`cobyla_evaluations = 0`, `new_ideal_optimization_runs = 0`).
2. Zero held-out oracle optimization (`held_out_oracle_optimizations = 0`; `180` secondary held-out oracle configurations excluded).
3. Zero IBM Quantum Runtime access, zero fresh calibration retrievals, zero QPU jobs submitted (`ibm_runtime_calls = 0`, `calibration_retrievals = 0`, `qpu_jobs_submitted = 0`).
4. Strictly descriptive summaries only — zero confirmatory p-values, confidence intervals, or Kendall's $W$ statistics (all formal inference on Plan B held-out groups is reserved for CP-19).

---

## 2. Provenance, Immutable Inputs, and Protocol Settings

- Starting Git HEAD on `main`: `26761bb241858cb3c70881c2151cc53a3b6c16a2` (preserving `8e50943`, `930c30c`, `fa1448d`, `cbd6874`, `1ffc07a`, `0ae0a16`, `35d051a`, and all prior historical checkpoints as intact ancestors).
- `pyproject.toml` pytest configuration retained: `addopts = "-ra --capture=sys"`; `KMP_DUPLICATE_LIB_OK` absent.
- Verified upstream SHA-256 digests:
  - `data/multi_instance_cp13/dataset_arrays.npz`: `1008854d4c1c9eabbfe308763fdb18d1f3fdf6b37d11ff130ed7002a6e3c9748`
  - `data/multi_instance_cp13/manifest.json`: `f0ea6152e01fac855c7e271d9143cd0f8b865ee02a173ad7abfb28ec64c84670`
  - `results/cp17_plan_b_level_a/cp17_selected_shared_policies.json`: `9b2b7ae370db317760215af846fbfdcc62f59348086043b622a33eb652015605`
  - `configs/backend_snapshots/ibm_fez_calibration_cp10_20261219T154053Z.json`: `da9a385864e89352849dacf31b81b79791ec39242338b83c8a8d868063dcc36e` (canonical JSON digest `8679a79a6323b5c07ef15acc11ef390cf1aef1899c0f780416d3f2907ee3c511`)
  - Frozen CP-10.3 `AerSimulator.from_backend(backend, method="density_matrix")` noise model (`noise_model_sha256`): `b66e897b813a46c3f46ca9a1d26f3a6ad9ca7db7d9c934329d211bdb0268c25a`
  - `results/cp14_experimental_protocol.json`: `7c484c4ac064403f694d0ebd07e79429714ed30dad2c5834c69e8971d5e6ef92`

### Simulation and Transpilation Configuration
- Authoritative CP-10.3 physical qubit prefix layout: `[140, 141, 142, 143, 144, 145, 136, 123, 124, 122]` (`10` qubits for `one_hot`, first `8` for `domain_wall`, first `6` for `binary_grover`).
- Transpiler: `optimization_level = 1`, `seed_transpiler = 42`, `trotter_steps = 1`, target reconstructed from the frozen CP-10.3 `ibm_fez` calibration (`0` missing calibration entries).
- Aer settings: `method = "density_matrix"`, `enable_truncation = True`, `shots_per_seed = 2048`, pre-registered `10` seeds `2000..2009` (`20,480` pooled shots per circuit).
- Unconditional objective convention: `feasible_sum_zero_for_invalid_bitstrings_no_artificial_penalty`.

---

## 3. Frozen CP-17 Shared Policies Verified

All six policies match `results/cp17_plan_b_level_a/cp17_selected_shared_policies.json` identically (`all_six_policies_verified = True`, `policies_modified_after_cp17 = False`, `held_out_instances_used = 0`):

| Policy Key | Selected Candidate ID | Normalized $\tilde{\gamma}$ | Normalized $\tilde{\beta}$ | CP-17 Group-Weighted $J_{\mathrm{train}}$ |
|---|---|---|---|---:|
| `one_hot_p1` | `one_hot_p1_cand_01_cp13_A_A_r0` | `[6.283135307179586]` | `[1.2793056948401168e-20]` | `0.296289` |
| `one_hot_p2` | `one_hot_p2_cand_00_centroid` | `[4.014649999514992, 1.6786347676922087]` | `[4.754658525140152, 6.091023821274478]` | `0.188939` |
| `domain_wall_p1` | `domain_wall_p1_cand_01_cp13_A_A_r0` | `[5.783185307179586]` | `[0.0]` | `0.296289` |
| `domain_wall_p2` | `domain_wall_p2_cand_00_centroid` | `[4.014693347474712, 1.6787026937721279]` | `[4.754665725880586, 6.091021079861226]` | `0.188939` |
| `binary_grover_p1` | `binary_grover_p1_cand_01_cp13_A_A_r0` | `[5.783185307179586]` | `[3.3443599229673008e-18]` | `0.296289` |
| `binary_grover_p2` | `binary_grover_p2_cand_07_cp13_A_C_r0` | `[1.3503883193854387, 0.0]` | `[4.634759958772582, 5.542886206601758]` | `0.119110` |

Note: At $p = 1$, H6 shared-policy selection in CP-17 converged on candidates with $\tilde{\beta}_1 \approx 0$ (`<= 3.34e-18`) for all three encodings, making their ideal $p=1$ statevector distributions equal to $p=0$ while adding a full compiled cost + mixer depth layer under device noise.

---

## 4. Circuit Compilation, Equivalence Verification, and Resource Accounting

- Unique compiled circuits in QPY bundle (`results/cp18_plan_b_aer/cp18_compiled_circuits_675.qpy`, SHA-256 `aaf9e1ec8f1fa40eda8b996e0779e90f7c8b01813e6194c94c68078a5388e699`): **675**.
- Max noiseless logical-vs-transpiled statevector probability difference across all `675` circuits: **`1.298961e-14`** (`all_noiseless_equivalence_passed = True`).
- Execution counts (`cp18_resource_ledger.json`): `675` circuits $\times$ `10` seeds = **`6,750` Aer runs**, `0` failed runs, `0` retries, **`13,824,000` total Aer shots**.
- Measured wall-clock times across `8` worker processes:
  - Compilation + statevector validation: `177.60 s`
  - Aer density-matrix simulations: `3,902.56 s`
  - Metric reconstruction & serialization: `11.11 s`
  - Total wall time: `4,107.47 s` (`68.46 min`)

| Encoding | Depth $p$ | Circuits | Mean Logical Depth | Mean Transpiled Depth | Mean CZ Count | Mean SWAP Count |
|---|---:|---:|---:|---:|---:|---:|
| `one_hot` | 0 | 75 | 1.0 | 343.0 | 130.0 | 26.0 |
| `one_hot` | 1 | 75 | 5.0 | 443.0 | 197.0 | 45.0 |
| `one_hot` | 2 | 75 | 9.0 | 601.0 | 284.0 | 60.0 |
| `domain_wall` | 0 | 75 | 1.0 | 161.0 | 55.0 | 11.0 |
| `domain_wall` | 1 | 75 | 7.0 | 236.0 | 120.0 | 26.0 |
| `domain_wall` | 2 | 75 | 25.0 | 719.0 | 337.0 | 65.0 |
| `binary_grover` | 0 | 75 | 1.0 | 23.0 | 10.0 | 2.0 |
| `binary_grover` | 1 | 75 | 13.0 | 182.0 | 108.0 | 24.0 |
| `binary_grover` | 2 | 75 | 18.0 | 270.0 | 140.0 | 28.0 |

---

## 5. Descriptive Plan B Aer Results (No Inference Tests)

Every per-seed (`6,750`) and pooled (`675`) measurement distribution sums exactly to `1.0` (`min_pooled_feasible_shots = 10,149` out of `20,480`; `min_per_seed_feasible_shots = 966` out of `2,048`). Equal sequence-group weighting assigns `1/15` per group on training (`15` groups $\times$ `3` realizations) and `1/10` per group on held-out (`10` groups $\times$ `3` realizations).

### 5.1 Training Partition (`45` instances, `15` sequence groups, `921,600` shots per stratum)

| Encoding | $p$ | Ideal $P(\mathrm{opt})$ | Noisy $P(\mathrm{Feas})$ (Mean $\pm$ SD) | Noisy $P(\mathrm{opt})$ (Mean $\pm$ SD) | Cond. $P(\mathrm{opt} \mid \mathrm{Feas})$ | Norm. Cond. Gap $\tilde{\Delta}_{\mathrm{cond}}$ (Mean $\pm$ SD) | Full TVD vs Ideal | Group-Mean $\tilde{\Delta}_{\mathrm{cond}}$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `one_hot` | 0 | 0.040000 | 0.697607 $\pm$ 0.000000 | 0.028187 $\pm$ 0.001582 | 0.040405 | 0.292250 $\pm$ 0.077016 | 0.302393 | 0.292250 |
| `one_hot` | 1 | 0.040000 | 0.601729 $\pm$ 0.000024 | 0.024066 $\pm$ 0.001457 | 0.039994 | 0.291344 $\pm$ 0.077029 | 0.398271 | 0.291344 |
| `one_hot` | 2 | 0.052525 | 0.499735 $\pm$ 0.002581 | 0.024518 $\pm$ 0.023821 | 0.049099 | 0.206896 $\pm$ 0.095577 | 0.504249 | 0.206896 |
| `domain_wall` | 0 | 0.040000 | 0.866943 $\pm$ 0.000000 | 0.034395 $\pm$ 0.001375 | 0.039673 | 0.295548 $\pm$ 0.076293 | 0.133057 | 0.295548 |
| `domain_wall` | 1 | 0.040000 | 0.785651 $\pm$ 0.000170 | 0.030915 $\pm$ 0.002182 | 0.039349 | 0.296679 $\pm$ 0.078973 | 0.214349 | 0.296679 |
| `domain_wall` | 2 | 0.052525 | 0.580775 $\pm$ 0.005437 | 0.026846 $\pm$ 0.023084 | 0.046100 | 0.217780 $\pm$ 0.103775 | 0.438994 | 0.217780 |
| `binary_grover` | 0 | 0.040000 | 0.971191 $\pm$ 0.000000 | 0.039150 $\pm$ 0.001936 | 0.040312 | 0.297271 $\pm$ 0.076910 | 0.036514 | 0.297271 |
| `binary_grover` | 1 | 0.040000 | 0.889770 $\pm$ 0.002458 | 0.035743 $\pm$ 0.002339 | 0.040171 | 0.295669 $\pm$ 0.079034 | 0.110230 | 0.295669 |
| `binary_grover` | 2 | 0.067752 | 0.873660 $\pm$ 0.001970 | 0.055014 $\pm$ 0.009557 | 0.062989 | 0.151953 $\pm$ 0.079894 | 0.155792 | 0.151953 |

### 5.2 Held-Out Zero-Shot Partition (`30` instances, `10` sequence groups, `614,400` shots per stratum)

| Encoding | $p$ | Ideal $P(\mathrm{opt})$ | Noisy $P(\mathrm{Feas})$ (Mean $\pm$ SD) | Noisy $P(\mathrm{opt})$ (Mean $\pm$ SD) | Cond. $P(\mathrm{opt} \mid \mathrm{Feas})$ | Norm. Cond. Gap $\tilde{\Delta}_{\mathrm{cond}}$ (Mean $\pm$ SD) | Full TVD vs Ideal | Group-Mean $\tilde{\Delta}_{\mathrm{cond}}$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `one_hot` | 0 | 0.040000 | 0.697607 $\pm$ 0.000000 | 0.027788 $\pm$ 0.001928 | 0.039833 | 0.272987 $\pm$ 0.068775 | 0.302393 | 0.272987 |
| `one_hot` | 1 | 0.040000 | 0.601724 $\pm$ 0.000023 | 0.023872 $\pm$ 0.001363 | 0.039673 | 0.273416 $\pm$ 0.067263 | 0.398276 | 0.273416 |
| `one_hot` | 2 | 0.022544 | 0.499979 $\pm$ 0.002964 | 0.012236 $\pm$ 0.010113 | 0.024399 | 0.190363 $\pm$ 0.089124 | 0.502929 | 0.190363 |
| `domain_wall` | 0 | 0.040000 | 0.866943 $\pm$ 0.000000 | 0.034966 $\pm$ 0.001470 | 0.040332 | 0.276267 $\pm$ 0.068469 | 0.133057 | 0.276267 |
| `domain_wall` | 1 | 0.040000 | 0.785640 $\pm$ 0.000165 | 0.032021 $\pm$ 0.002270 | 0.040758 | 0.275146 $\pm$ 0.072306 | 0.214360 | 0.275146 |
| `domain_wall` | 2 | 0.022544 | 0.584564 $\pm$ 0.008561 | 0.016976 $\pm$ 0.010686 | 0.029017 | 0.191710 $\pm$ 0.095873 | 0.439013 | 0.191710 |
| `binary_grover` | 0 | 0.040000 | 0.971191 $\pm$ 0.000000 | 0.038872 $\pm$ 0.001803 | 0.040025 | 0.278840 $\pm$ 0.068424 | 0.036514 | 0.278840 |
| `binary_grover` | 1 | 0.040000 | 0.890876 $\pm$ 0.002683 | 0.035527 $\pm$ 0.001612 | 0.039879 | 0.275128 $\pm$ 0.071430 | 0.109124 | 0.275128 |
| `binary_grover` | 2 | 0.063619 | 0.873237 $\pm$ 0.001960 | 0.050951 $\pm$ 0.008347 | 0.058350 | 0.131005 $\pm$ 0.078705 | 0.156505 | 0.131005 |

### 5.3 Descriptive Observations and Group Extremes ($p = 2$)

- Across all depths and both partitions, noisy feasibility follows the same ordering as compiled CZ gate count and transpiled circuit depth: `binary_grover > domain_wall > one_hot` (held-out $p=2$: `0.873237` vs `0.584564` vs `0.499979`).
- At $p=2$, all three frozen policies reduce `pooled_normalized_conditional_optimality_gap` relative to $p=0$ and $p=1$ in both training and held-out splits; `binary_grover` ($p=2$) combines the lowest CZ count (`140.0` vs `284.0` for `one_hot` and `337.0` for `domain_wall`) with the lowest held-out mean $\tilde{\Delta}_{\mathrm{cond}}$ (`0.131005` vs `0.190363` and `0.191710`) and highest held-out noisy $P(\mathrm{opt})$ (`0.050951` vs `0.012236` and `0.016976`).
- Group-level $p=2$ extremes across the `225` sequence-group summaries (`results/cp18_plan_b_aer/cp18_per_group_summaries_225.csv`):
  - `one_hot` ($p=2$): best $P(\mathrm{opt})$ on `C->C` (`train`: `0.079395`), worst on `D->E` (`train`: `0.001709`); best $\tilde{\Delta}_{\mathrm{cond}}$ on `C->C` (`train`: `0.113207`), worst on `D->D` (`test`: `0.351611`).
  - `domain_wall` ($p=2$): best $P(\mathrm{opt})$ on `C->C` (`train`: `0.077832`), worst on `D->D` (`test`: `0.002376`); best $\tilde{\Delta}_{\mathrm{cond}}$ on `C->B` (`test`: `0.120794`), worst on `D->D` (`test`: `0.385239`).
  - `binary_grover` ($p=2$): best $P(\mathrm{opt})$ on `E->E` (`train`: `0.071191`), worst on `D->C` (`train`: `0.042627`); best $\tilde{\Delta}_{\mathrm{cond}}$ on `C->E` (`test`: `0.074752`), worst on `D->D` (`test`: `0.264231`).

---

## 6. Scientific Limitations

1. All six policies remain frozen as selected on Plan B training in CP-17; zero held-out feedback touched parameter selection.
2. As documented in CP-13.1, the two CP-13 classical identification failure groups (`D->E`, `E->D`) sit exclusively inside the training partition; CP-18 metrics measure noisy circuit execution of the frozen policies and do not claim quantum outperformance of classical identification.
3. No confirmatory statistical inference (p-values, bootstrap confidence intervals, Holm corrections, or Kendall's $W$) is computed in CP-18; formal Plan B held-out hypothesis testing belongs strictly to CP-19.
4. No physical QPU validation of Plan B parameters was executed in CP-18 (`qpu_jobs_submitted = 0`).

---

## 7. Artifact Inventory

Module and script:
- `src/qaoa_model_selection/simulation/cp18_plan_b_aer.py`
- `experiments/cp18_plan_b_aer.py`
- `tests/test_cp18_plan_b_aer.py`

Generated outputs in `results/cp18_plan_b_aer/` (with recorded SHA-256 checksums in `cp18_artifact_checksums.json`):
- `cp18_audit_and_execution_plan.md`
- `cp18_provenance_report.json`
- `cp18_train_held_out_mapping.json`
- `cp18_policy_verification_report.json`
- `cp18_frozen_noise_model_report.json`
- `cp18_calibration_provenance.json`
- `cp18_aer_config_manifest.json`
- `cp18_simulation_seed_manifest.json`
- `cp18_circuit_manifest_675.json`
- `cp18_compiled_circuits_675.qpy`
- `cp18_circuit_compilation_and_resources.json`
- `cp18_per_seed_raw_counts_6750.json`
- `cp18_per_seed_metrics_6750.json`
- `cp18_pooled_raw_counts_675.json`
- `cp18_pooled_circuit_metrics_675.json`
- `cp18_per_instance_metrics_675.json` and `cp18_per_instance_metrics_675.csv`
- `cp18_per_group_summaries_225.json` and `cp18_per_group_summaries_225.csv`
- `cp18_train_vs_held_out_summary.json`
- `cp18_resource_ledger.json`
- `cp18_failed_runs_and_retries_ledger.json`
- `cp18_validation_report.json`
- `cp18_scientific_interpretation_and_limitations.json`
- `cp18_artifact_checksums.json`

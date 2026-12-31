# CP-18.1 — Independent Raw-Count, Noise-Model, and Experimental Integrity Audit

## 1. Executive Classification
**Final Classification:** **Verified with resource-accounting corrections**

All `675` compiled circuits, `6,750` primary Aer density-matrix runs, `13,824,000` raw measurement counts, `225` sequence-group summaries, `18` train/held-out descriptive strata, `6` frozen CP-17 shared policies, `675` QPY circuits (layouts, measurement maps, and extracted noiseless statevector distributions), and offline CP-10.3 noise-model provenance match the committed **CP-18** outputs with zero mismatches (`mismatch_count = 0`; empirical metrics match within `4.55e-13` absolute; ideal expected cost on QPY vs logical circuits matches within `4.38e-14` relative). Resource accounting is explicitly corrected to record the pre-campaign 1-instance smoke test (`18` Aer runs, `2,304` shots), the uninstrumented `16.20 s` (`16.199107 s`) interior wall-time block, and intervening Git commit `26761bb`.

Strictly zero Aer simulations, zero optimizations, zero IBM Runtime/QPU calls, and zero confirmatory hypothesis tests (`p`-values, confidence intervals, Kendall's $W$) were executed during CP-18.1.

---

## 2. Provenance and Git Ancestry (Audit J)
- **Repository Root**: `C:\Users\Aarush\Desktop\A QAOA Benchmark on IBM Quantum Hardware\Grover-versus-XY-Mixers-for-Recurrent-Model-Identification-A-Noise-Aware-QAOA-Benchmark`
- **Branch**: `main` (`history_rewritten_or_amended = False`)
- **Commit Chain Verified via `git merge-base --is-ancestor` and `git log`**:
  - CP-15: `35d051aea52c7827ad08762d51483e5e8fcd3ba1`
  - CP-16A (actual): `0ae0a1615f15c8012f88ab8a787584972a3e65d6` *(note: prompt character 24 read `a` in `...3a65d6`; actual commit hash on `main` has `e`)*
  - CP-16B: `1ffc07a523d9775c2bfe4324458b459442944b1b`
  - CP-16B.1: `cbd68742a62f8aa11edf81b126bf70e9e8ed6aad`
  - CP-17: `fa1448d32f77d4b62f8b9e60423d4bda8322478e`
  - CP-17.1: `930c30ca4428f6d7a175e907fd2d98976ac4bb9d`
  - CP-17.2: `8e50943230c171ca1fd7f8dae438131c8b08f8d2` (`2026-12-26 23:37:43 +0530`)
  - Intervening preparation commit: `26761bb241858cb3c70881c2151cc53a3b6c16a2` (`2026-12-26 23:50:31 +0530`, `"exterior search algorithm boost"`, parent `8e509432...`) committed `.gitignore`, `experiments/cp18_plan_b_aer.py`, `src/qaoa_model_selection/simulation/cp18_plan_b_aer.py`, and `results/cp18_plan_b_aer/cp18_audit_and_execution_plan.md` 29 seconds before `task-2793` began.
  - CP-18: `e92c86ba71f7386899002d04f24f06e89cdf327b` (`2026-12-27 01:10:00 +0530`, `"feat: evaluate Plan B frozen QAOA policies under Aer noise"`, exact parent `26761bb2...`).
- **Verified Immutable Input SHA-256 Digests**:
  - `data/multi_instance_cp13/dataset_arrays.npz`: `1008854d4c1c9eabbfe308763fdb18d1f3fdf6b37d11ff130ed7002a6e3c9748`
  - `data/multi_instance_cp13/manifest.json`: `f0ea6152e01fac855c7e271d9143cd0f8b865ee02a173ad7abfb28ec64c84670`
  - `results/cp17_plan_b_level_a/cp17_selected_shared_policies.json`: `9b2b7ae370db317760215af846fbfdcc62f59348086043b622a33eb652015605`
  - `configs/backend_snapshots/ibm_fez_calibration_cp10_20261219T154053Z.json`: raw `da9a385864e89352849dacf31b81b79791ec39242338b83c8a8d868063dcc36e`, canonical `8679a79a6323b5c07ef15acc11ef390cf1aef1899c0f780416d3f2907ee3c511`
  - `results/cp18_plan_b_aer/cp18_compiled_circuits_675.qpy`: `aaf9e1ec8f1fa40eda8b996e0779e90f7c8b01813e6194c94c68078a5388e699`
  - `results/cp14_experimental_protocol.json`: `7c484c4ac064403f694d0ebd07e79429714ed30dad2c5834c69e8971d5e6ef92`
  - `cp16a`–`cp17` manifests and all `24/24` checksummed CP-18 deliverables match identically (`all_historical_untouched = True`).

---

## 3. Preregistered Workload & Smoke-Test Accounting (Audits A, B, I)

- **Expected Primary Workload (CP-14.2)**: `75` instances (`45` train across `15` sequence groups; `30` held-out across `10` sequence groups; `3` realizations/group) $\times$ `3` encodings $\times$ `3` depths (`p = 0, 1, 2`) = **`675` configurations** $\times$ `10` seeds (`2000..2009`) $\times$ `2,048` shots = **`6,750` runs** and **`13,824,000` shots** (`180` secondary held-out oracle configurations excluded). Actual primary records match `6,750 / 6,750` with zero deviations.
- **Forensic Smoke-Test Accounting**:
  - `task-2776` (`2026-12-26T18:18:04Z`): failed inside `load_and_verify_cp18_inputs` (`TypeError: unhashable type: 'list'`) before any circuit compilation or Aer call (`0` runs, `0` shots).
  - `task-2781` (`2026-12-26T18:19:02Z`–`18:20:47Z`, task wall `~104 s`, Aer sim `65.27 s`): ran `run_cp18_plan_b_aer('.', aer_seeds=(2000, 2001), shots_per_seed=128, max_workers=2, write_outputs=False, max_instances=1)` on `cp13_A_A_r0` (`9` circuits $\times$ `2` seeds = **`18` Aer runs**, **`2,304` shots**) using frozen noise model `b66e897b...`, discarded in memory (`write_outputs=False`), and excluded from both `cp18_per_seed_raw_counts_6750.json` and `cp18_resource_ledger.json`. All `18` `(cp13_A_A_r0, enc, p, seed in {2000, 2001})` pairs were cleanly re-executed independently at `2,048` shots in `task-2793`.

| Execution category | Aer runs | Shots | Included in primary dataset |
|---|---:|---:|---|
| Smoke test (`task-2781`) | 18 | 2,304 | No (discarded in memory, `write_outputs=False`) |
| Primary campaign (`task-2793`) | 6,750 | 13,824,000 | Yes |
| Authorized retries | 0 | 0 | No |
| **Total actual consumption** | **6,768** | **13,826,304** | — |

- **Reconciliation of `16.20 s` Wall-Clock Difference**:
  - CP-18 reported stages: `177.600358 s` (compilation/validation) + `3902.560262 s` (Aer simulation) + `11.109579 s` (reconstruction) = `4091.270199 s` vs `total_wall_seconds = 4107.469305 s` $\Rightarrow$ exact interior difference **`16.199107 s`** (`~16.20 s`).
  - Inspection of [cp18_plan_b_aer.py](file:///C:/Users/Aarush/Desktop/A%20QAOA%20Benchmark%20on%20IBM%20Quantum%20Hardware/Grover-versus-XY-Mixers-for-Recurrent-Model-Identification-A-Noise-Aware-QAOA-Benchmark/src/qaoa_model_selection/simulation/cp18_plan_b_aer.py) (lines `315–652`) shows `total_wall_s` spans two uninstrumented interior blocks excluded from the three stage timers: (1) `load_and_verify_cp18_inputs(repo_root)` prior to `comp_t0` (loading 75-instance arrays/manifest, SHA-256 verification, reconstructing the frozen `ibm_fez` noise model), and (2) `qpy.dump(...)` + `_file_sha256(...)` writing the `28.82 MB` `cp18_compiled_circuits_675.qpy` between `comp_elapsed_s` and `sim_t0`. Because individual sub-timers were not recorded for those two blocks, their internal split is reported as unattributed interior overhead rather than fabricated. Additionally, post-`total_wall_s` JSON/CSV serialization (`~86 MB`) plus process startup/shutdown account for `~10.53 s` (`task-2793` total `4,118 s` minus `4,107.47 s`). Sum of `6,750` per-seed worker times across `8` parallel processes = `30,976.36 s`.

---

## 4. Independent Raw-Count, Metric, and Aggregation Verification (Audits C–F)
Using a standalone decoder (`decode_independent_bitstring`), exact 25-state cost lookup cross-checked against `CP-02` DP, and noiseless reference distributions extracted directly from `cp18_compiled_circuits_675.qpy`:
- **Per-Seed Raw Completeness (`6,750` records)**: `0` missing run IDs, `0` duplicate run IDs, `0` duplicate `(circuit_id, seed)` pairs, `0` malformed records, `0` shot-sum failures (every record totals `2,048`), `0` noise-hash mismatches (`b66e897b...`).
- **Pooled Raw Completeness (`675` records)**: Every summed 10-seed dictionary totals `20,480` shots; `0` dictionary mismatches; max normalized probability difference vs `cp18_pooled_raw_counts_675.json` = **`0.0`**.
- **Metric Reconciliation Summary (`mismatch_count = 0` everywhere)**:
  - All probabilities (`feasible`, `invalid`, `optimal`, `runner_up`, `optimal_conditional`, `runner_up_conditional`) across `6,750` per-seed, `675` pooled/per-instance CSV, and `225` per-group CSV records match with **`max_abs_discrepancy = 0.000e+00`**.
  - `normalized_conditional_optimality_gap`: max abs diff `2.220e-16` (`per_seed`), `1.665e-16` (`pooled` & `per_group`).
  - `conditional_expected_cost`, `conditional_optimality_gap`, `unconditional_feasible_sum_objective`: max abs diff `4.547e-13`.
  - `tvd_full_vs_ideal_statevector` and `tvd_conditional_feasible_vs_ideal_statevector`: max abs diff `2.132e-14` (`per_seed`), `2.059e-14` (`pooled`).
  - `mean_ideal_expected_cost` (`per_group_csv_225`): max abs diff `2.910e-11` (**relative diff `4.384e-14`**), arising strictly because CP-18.1 extracted ideal probabilities from the compiled/routed `156Q` QPY circuits rather than logical circuits (`mean_ideal_expected_cost ~ 1,415.63`).
  - **Estimator Comparison (`675` circuits, equal `2,048` shots/seed)**: linear probabilities coincide identically between pooled counts and arithmetic seed means (`max = 0.0`), while nonlinear ratios diverge slightly as expected (`conditional_expected_cost` max diff `0.364581`; `tvd_full` max diff `0.018605`; `norm_gap` max diff `7.779e-05`).
- **Aggregation Reconciliation (`Audit F`)**: Equal `1/3` realization weighting across all `25` groups (`225` rows) and equal group weighting (`1/15` train, `1/10` test) across all `18` strata in `cp18_train_vs_held_out_summary.json` match with `max_abs_discrepancy = 5.551e-17`.

---

## 5. Frozen Policies, QPY Circuits, Noise Provenance, and Scientific Claims (Audits G, H, K)
- **Policies (`Audit G1`)**: All `6` CP-17 shared policies match `cp17_selected_shared_policies.json` bit-for-bit (`held_out_instances_used = 0`, `policy_angle_mismatches_count = 0` across all `675` circuits under $\gamma_{\mathrm{circuit}} = \tilde{\gamma}/R_C$, $\beta_{\mathrm{circuit}} = \tilde{\beta}/\Delta_{\mathrm{total}}$).
- **QPY Integrity (`Audit G2`)**: All `675 / 675` circuits present, zero duplicates, exact `[140, 141, 142, 143, 144, 145, 136, 123, 124, 122]` prefixes (`10Q`/`8Q`/`6Q`), `0` measurement mapping mismatches, `0` transpiled-depth or CZ mismatches vs `cp18_circuit_manifest_675.json`, max QPY ideal leakage `1.975e-29`, max ideal $P(\mathrm{opt})$ diff `8.521e-15`.
- **Offline Noise-Model Provenance (`Audit H`)**: Verified from stored artifacts without instantiating or running `AerSimulator`: `ibm_fez` (`v1.3.37`, `2026-12-19T15:26:11+00:00`, `156` qubits, `156/156` readout calibrated, `2,224` gate entries), exact equality between CP-16A `noise_model_summary` and CP-18 `inspection` (`1,912` error entries = `1,404` 1Q + `352` CZ + `156` readout + `RelaxationNoisePass`), `method="density_matrix"`, `enable_truncation=True`, and `noise_model_sha256 = b66e897b...` on all `6,750` runs. Epistemic boundary: offline audit verifies recorded provenance and config equality without live simulator re-execution.
- **Scientific Consistency (`Audit K`)**: Every held-out summary value in the 9-row table reconciles from raw counts (`max_diff_vs_6dp_rounding < 1e-6`). Claims are classified cleanly (`verified_numerical_observation`, `descriptive_comparison`, `interpretation`, `unsupported_or_overstated_claim`), with confirmatory testing strictly deferred to CP-19.

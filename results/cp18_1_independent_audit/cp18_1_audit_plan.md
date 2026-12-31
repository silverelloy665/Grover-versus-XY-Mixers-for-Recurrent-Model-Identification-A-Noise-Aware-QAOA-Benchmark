# CP-18.1 — Independent Raw-Count, Noise-Model, and Experimental Integrity Audit Plan

## 1. Starting Provenance Verification
- **Repository Root**: `C:\Users\Aarush\Desktop\A QAOA Benchmark on IBM Quantum Hardware\Grover-versus-XY-Mixers-for-Recurrent-Model-Identification-A-Noise-Aware-QAOA-Benchmark`
- **Branch & HEAD**: `main` at `e92c86ba71f7386899002d04f24f06e89cdf327b` (`feat: evaluate Plan B frozen QAOA policies under Aer noise`).
- **Ancestors Verified (`git merge-base --is-ancestor`)**:
  - CP-15: `35d051aea52c7827ad08762d51483e5e8fcd3ba1`
  - CP-16A (actual): `0ae0a1615f15c8012f88ab8a787584972a3e65d6` (note: prompt listed `...a3a65d6`, single hex-char typo)
  - CP-16B: `1ffc07a523d9775c2bfe4324458b459442944b1b`
  - CP-16B.1: `cbd68742a62f8aa11edf81b126bf70e9e8ed6aad`
  - CP-17: `fa1448d32f77d4b62f8b9e60423d4bda8322478e`
  - CP-17.1: `930c30ca4428f6d7a175e907fd2d98976ac4bb9d`
  - CP-17.2: `8e50943230c171ca1fd7f8dae438131c8b08f8d2`
  - Intervening commit: `26761bb241858cb3c70881c2151cc53a3b6c16a2` (`exterior search algorithm boost`)
  - CP-18: `e92c86ba71f7386899002d04f24f06e89cdf327b`
- **Protected SHA-256 Digests Verified**:
  - `data/multi_instance_cp13/dataset_arrays.npz`: `1008854d4c1c9eabbfe308763fdb18d1f3fdf6b37d11ff130ed7002a6e3c9748`
  - `data/multi_instance_cp13/manifest.json`: `f0ea6152e01fac855c7e271d9143cd0f8b865ee02a173ad7abfb28ec64c84670`
  - `results/cp17_plan_b_level_a/cp17_selected_shared_policies.json`: `9b2b7ae370db317760215af846fbfdcc62f59348086043b622a33eb652015605`
  - `configs/backend_snapshots/ibm_fez_calibration_cp10_20261219T154053Z.json`: `da9a385864e89352849dacf31b81b79791ec39242338b83c8a8d868063dcc36e` (canonical JSON verified in Audit H as `8679a79a6323b5c07ef15acc11ef390cf1aef1899c0f780416d3f2907ee3c511`)
  - `results/cp18_plan_b_aer/cp18_compiled_circuits_675.qpy`: `aaf9e1ec8f1fa40eda8b996e0779e90f7c8b01813e6194c94c68078a5388e699`
  - `results/cp14_experimental_protocol.json`: `7c484c4ac064403f694d0ebd07e79429714ed30dad2c5834c69e8971d5e6ef92`

## 2. Strict Offline Audit Scope
- **Prohibited**: Aer simulation (including smoke tests), COBYLA / ideal-statevector / held-out oracle optimization, IBM Runtime calls, calibration retrieval, QPU submissions, confirmatory hypothesis tests (`p`-values, confidence intervals, Kendall's $W$), modifying CP-13/CP-15/CP-16A/CP-16B/CP-16B.1/CP-17/CP-18 artifacts, setting `KMP_DUPLICATE_LIB_OK`.
- **Retained Config**: `pyproject.toml` `addopts = "-ra --capture=sys"`.

## 3. Audit A–K Execution Plan
- **Audit A**: Independently build expected 675 configurations (`75` CP-13 instances $\times$ `3` encodings $\times$ `3` depths) and `6,750` run keys (`2000..2009`, `2,048` shots/run, `13,824,000` shots; zero held-out oracle configs) from `manifest.json` + `cp14_experimental_protocol.json` and cross-check CP-18 run manifests.
- **Audit B**: Extract complete smoke-test evidence from `task-2776`, `task-2781`, and `transcript.jsonl` (`1` instance `cp13_A_A_r0`, `9` circuits, `2` seeds `2000,2001`, `128` shots/run = `18` Aer runs, `2,304` shots, excluded from `6,750`-run primary dataset, `0` retries; total consumption = `6,768` runs, `13,826,304` shots).
- **Audit C–E**: Implement a standalone raw-count decoding, cost-table (`C[i,j] = D[0,i] + D[1,j] + 0.05 * 1(i!=j)`), and metric reconstruction engine (no calls to `cp18_plan_b_aer` or `evaluate_counts_metrics`) over all `6,750` per-seed count dicts and `675` summed pooled dicts, extracting exact ideal probabilities directly from each read-only circuit in `cp18_compiled_circuits_675.qpy`, and reconcile every metric discrepancy against CP-18 stored outputs (keeping pooled vs mean-of-seeds estimators explicit).
- **Audit F**: Independently aggregate realizations (`675` $\rightarrow$ `225` group $\times$ encoding $\times$ depth rows $\rightarrow$ `18` equal-group-weighted `train` (`15` groups) and `test` (`10` groups) strata) and reconcile with `cp18_per_group_summaries_225.csv` and `cp18_train_vs_held_out_summary.json`.
- **Audit G**: Audit all `6` frozen CP-17 policies (`R_C`, $\Delta_{\mathrm{total}}$, $(\tilde{\gamma}, \tilde{\beta}) \rightarrow (\gamma, \beta)$) and inspect all `675` circuits in `cp18_compiled_circuits_675.qpy` (qubit count, `[140, 141, 142, 143, 144, 145, 136, 123, 124, 122]` prefixes, measurement map, zero missing configs/duplicates, `Statevector` equivalence).
- **Audit H**: Audit frozen `ibm_fez` (`1.3.37`, `156Q`) snapshot, basis gates, `1,912` noise entries (`156` readout + `1,404` 1Q + `352` 2Q + `RelaxationNoisePass`), `density_matrix` + `enable_truncation=True` config provenance against CP-16A without instantiating or running Aer.
- **Audit I**: Reconcile `4,107.47 - (177.60 + 3902.56 + 11.11) = 16.20 s` directly via `cp18_plan_b_aer.py` timer boundaries (`load_and_verify_cp18_inputs` pre-`comp_t0` + `qpy.dump`/SHA-256 between `comp_t0` and `sim_t0`), task duration `4,118 s`, and `task-2781` (`1m44s`, `65.27 s` Aer).
- **Audit J**: Verify exact Git ancestry (`CP-17.2` $\rightarrow$ `26761bb` $\rightarrow$ `CP-18`) with `git log` / `git show --stat`.
- **Audit K**: Verify all `9` held-out descriptive rows from raw counts and classify scientific claims vs unsupported/overstated claims without hypothesis testing.

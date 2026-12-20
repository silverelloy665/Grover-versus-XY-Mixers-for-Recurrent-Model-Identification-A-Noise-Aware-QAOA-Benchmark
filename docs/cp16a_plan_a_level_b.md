# CP-16A: Plan A Level B Frozen-Noise Aer Evaluation

## 1. Objective and Strict Scope

CP-16A executes **Level B (frozen IBM calibration-derived Aer density-matrix noise evaluation)** for the complete **Plan A primary circuit set** pre-registered in CP-14 / CP-14.3, consuming the exact frozen shared policies selected by CP-15 without any parameter tuning, held-out optimization, or hardware access.

- **Unique circuit configurations evaluated**: `270` (`30` Plan A instances × `3` encodings × `3` depths `p in {0, 1, 2}`)
  - Training split (`5` sequence groups × `3` realizations = `15` instances): `135` circuits
  - Held-out test split (`5` sequence groups × `3` realizations = `15` instances): `135` circuits
- **Aer simulation schedule**: `5` pre-registered seeds `(2000, 2001, 2002, 2003, 2004)` × `2,048` shots/seed (`10,240` pooled shots/circuit)
- **Total Aer executions**: `1,350` `AerSimulator(method="density_matrix", enable_truncation=True)` runs
- **Total measurement shots**: `2,764,800`
- **Prohibited actions (all verified `0` / `false`)**: parameter optimization (`0` evals), held-out policy tuning, Plan B runs, held-out statistical hypothesis tests ($p$-values, CIs, Holm corrections, Kendall's $W$ — deferred to **CP-16B**), live IBM calibration retrieval, or physical QPU submission (`0` jobs).

## 2. Verified Provenance & Simulation Configuration

| Artifact / Parameter | Verified Value / SHA-256 |
|---|---|
| Frozen CP-10.3 snapshot | `configs/backend_snapshots/ibm_fez_calibration_cp10_20261219T154053Z.json` |
| Snapshot file SHA-256 | `da9a385864e89352849dacf31b81b79791ec39242338b83c8a8d868063dcc36e` |
| Snapshot canonical SHA-256 | `8679a79a6323b5c07ef15acc11ef390cf1aef1899c0f780416d3f2907ee3c511` |
| Frozen noise-model SHA-256 | `b66e897b813a46c3f46ca9a1d26f3a6ad9ca7db7d9c934329d211bdb0268c25a` |
| CP-15 selected policies SHA-256 | `fc8811fcb8bb5f9a4477d74312e8d953a2494469e6af9a03b1a22fd661cc73cd` |
| CP-15 execution manifest SHA-256 | `a1566b037cf4111bd543d2db66726884f79c59ca3da403d073221c59f0dc1c8d` |
| Authoritative 10-qubit physical layout | `[140, 141, 142, 143, 144, 145, 136, 123, 124, 122]` |
| Encoding prefixes | `one_hot`: `10`Q (`[:10]`), `domain_wall`: `8`Q (`[:8]`), `binary_grover`: `6`Q (`[:6]`) |
| Transpiler settings | `optimization_level = 1`, `seed_transpiler = 42`, `trotter_steps = 1` |
| Parameter denormalization ($p=1,2$) | $\gamma_\ell = \tilde{\gamma}_\ell / R_{C,i}$, $\beta_\ell = \tilde{\beta}_\ell / \Delta_{\mathrm{total}}$ |
| $p = 0$ baseline | Parameter-free uniform feasible initial superposition ($\gamma = (), \beta = ()$) |
| Max noiseless compiled equiv. error | `8.21565e-15` (270/270 passed; `0` missing calibration entries) |
| Measured execution wall time | `571.34 s` total (`506.66 s` Aer simulation across `8` workers) |

All 22 protected historical artifacts from CP-09 through CP-14.3 and all CP-13 (`f0ea6152...`, `1008854d...`) and CP-15 checksums passed cryptographic verification before execution. Note that CP-09's superseded December 18 layout/calibration is never pooled with CP-16A.

## 3. Metric Conventions (Conditional vs. Unconditional)

Because invalid bitstrings outside the feasible subspace $\mathcal{F}$ do not encode valid two-window model pairs and therefore lack a classical reconstruction objective $C(s)$ without introducing an arbitrary external penalty:

1. **Conditional expected cost** $\mathbb{E}[C \mid \mathcal{F}] = \sum_{s \in \mathcal{F}} \frac{\hat{P}(s)}{\hat{P}_{\mathrm{feas}}} C(s)$ reports expected objective conditioned on valid model-selection outcomes (`null` if zero feasible shots occur; in CP-16A the minimum observed feasible shots was `967` per-seed and `5,013` pooled).
2. **Unconditional feasible-sum objective** `unconditional_feasible_sum_objective` $= \sum_{s \in \mathcal{F}} \hat{P}(s)\,C(s) = \hat{P}_{\mathrm{feas}} \cdot \mathbb{E}[C \mid \mathcal{F}]$ (convention: `feasible_sum_zero_for_invalid_bitstrings_no_artificial_penalty`), matching CP-06's convention of assigning zero cost contribution to invalid shots rather than inventing an artificial penalty. Both metrics are stored and reported separately so feasibility loss is never silently conflated with conditional cost reduction.

## 4. Descriptive Plan A Results by Split, Encoding, and Depth

Values below are instance-level means over pooled `10,240`-shot distributions (`15` instances = `5` sequence groups × `3` realizations per cell). Group-balanced means (`sequence_group_means`) and full per-seed (`1,350` runs) / pooled (`270` circuits) distributions are saved in [`results/cp16a_plan_a_level_b/`](../results/cp16a_plan_a_level_b/).

### Training Split (`15` instances: `D->B`, `E->D`, `A->A`, `D->E`, `E->A`)

| Encoding | Depth | Mean Depth | Mean CZ | Mean SWAP | Mean $P_{\mathrm{feas}}$ | Mean $P_{\mathrm{invalid}}$ | Mean $P^*$ (Ideal) | Mean $P^*$ (Noisy) | Mean $P^* \mid \mathcal{F}$ | Mean $\mathbb{E}[C \mid \mathcal{F}]$ | Mean Uncond. Obj. | Mean $\mathrm{TVD}_{\mathrm{full}}$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `one_hot` | `0` | 343.0 | 130.0 | 26.0 | 0.7001 | 0.2999 | 0.0400 | 0.0282 | 0.0403 | 488.1402 | 341.7458 | 0.2999 |
| `one_hot` | `1` | 443.0 | 197.0 | 45.0 | 0.6035 | 0.3965 | 0.0400 | 0.0241 | 0.0400 | 491.5563 | 296.6145 | 0.3965 |
| `one_hot` | `2` | 601.0 | 284.0 | 60.0 | 0.4968 | 0.5032 | 0.0403 | 0.0197 | 0.0394 | 380.4734 | 187.4116 | 0.5081 |
| `domain_wall` | `0` | 161.0 | 55.0 | 11.0 | 0.8698 | 0.1302 | 0.0400 | 0.0337 | 0.0388 | 499.5422 | 434.5139 | 0.1302 |
| `domain_wall` | `1` | 236.0 | 120.0 | 26.0 | 0.7914 | 0.2086 | 0.0400 | 0.0299 | 0.0378 | 497.7509 | 393.8749 | 0.2086 |
| `domain_wall` | `2` | 719.0 | 337.0 | 65.0 | 0.5784 | 0.4216 | 0.0403 | 0.0208 | 0.0360 | 380.0692 | 221.2053 | 0.4433 |
| `binary_grover` | `0` | 23.0 | 10.0 | 2.0 | 0.9728 | 0.0272 | 0.0400 | 0.0399 | 0.0410 | 505.8848 | 492.1014 | 0.0392 |
| `binary_grover` | `1` | 182.0 | 108.0 | 24.0 | 0.8856 | 0.1144 | 0.0400 | 0.0355 | 0.0401 | 495.3413 | 439.1935 | 0.1153 |
| `binary_grover` | `2` | 270.0 | 140.0 | 28.0 | 0.8676 | 0.1324 | 0.0981 | 0.0747 | 0.0862 | 299.7584 | 260.8885 | 0.1841 |

### Held-Out Test Split (`15` instances: `A->E`, `B->B`, `A->D`, `D->D`, `B->C`)

| Encoding | Depth | Mean Depth | Mean CZ | Mean SWAP | Mean $P_{\mathrm{feas}}$ | Mean $P_{\mathrm{invalid}}$ | Mean $P^*$ (Ideal) | Mean $P^*$ (Noisy) | Mean $P^* \mid \mathcal{F}$ | Mean $\mathbb{E}[C \mid \mathcal{F}]$ | Mean Uncond. Obj. | Mean $\mathrm{TVD}_{\mathrm{full}}$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `one_hot` | `0` | 343.0 | 130.0 | 26.0 | 0.7001 | 0.2999 | 0.0400 | 0.0278 | 0.0397 | 322.3178 | 225.6539 | 0.2999 |
| `one_hot` | `1` | 443.0 | 197.0 | 45.0 | 0.6035 | 0.3965 | 0.0400 | 0.0237 | 0.0393 | 325.2607 | 196.2686 | 0.3965 |
| `one_hot` | `2` | 601.0 | 284.0 | 60.0 | 0.4972 | 0.5028 | 0.0167 | 0.0097 | 0.0196 | 370.9856 | 183.9131 | 0.5078 |
| `domain_wall` | `0` | 161.0 | 55.0 | 11.0 | 0.8698 | 0.1302 | 0.0400 | 0.0359 | 0.0412 | 324.6669 | 282.4031 | 0.1302 |
| `domain_wall` | `1` | 236.0 | 120.0 | 26.0 | 0.7913 | 0.2087 | 0.0400 | 0.0334 | 0.0422 | 323.8058 | 256.1207 | 0.2087 |
| `domain_wall` | `2` | 719.0 | 337.0 | 65.0 | 0.5842 | 0.4158 | 0.0167 | 0.0138 | 0.0233 | 358.7154 | 213.4884 | 0.4438 |
| `binary_grover` | `0` | 23.0 | 10.0 | 2.0 | 0.9728 | 0.0272 | 0.0400 | 0.0403 | 0.0414 | 335.7454 | 326.5977 | 0.0392 |
| `binary_grover` | `1` | 182.0 | 108.0 | 24.0 | 0.8881 | 0.1119 | 0.0400 | 0.0354 | 0.0399 | 323.7336 | 288.1997 | 0.1129 |
| `binary_grover` | `2` | 270.0 | 140.0 | 28.0 | 0.8676 | 0.1324 | 0.0781 | 0.0607 | 0.0700 | 299.3726 | 260.1477 | 0.1600 |

*Note*: Unoptimized $p = 0$ `one_hot` / `domain_wall` circuits and near-zero $\beta \approx 0$ $p = 1$ policies sit close to uniform `0.04` ideally and show $\mathrm{TVD}_{\mathrm{full}} \approx P_{\mathrm{invalid}}$ because conditional probabilities on $\mathcal{F}$ remain nearly uniform, whereas $p = 2$ `binary_grover` shifts both conditional optimal probability (`0.0862` train / `0.0700` test) and unconditional optimal probability (`0.0747` train / `0.0607` test) well above `0.04` while keeping `P_feas = 0.8676`. Remember from CP-13.1/CP-14 that the two classically failing groups (`D->E` and `E->D`) sit inside the training split, so Plan A held-out metrics apply conditional on the 5 sampled held-out groups rather than a difficulty-balanced split.

## 5. Saved Outputs

- `results/cp16a_plan_a_level_b/cp16a_execution_manifest.json`
- `results/cp16a_plan_a_level_b/cp16a_circuit_policy_table.json`
- `results/cp16a_plan_a_level_b/cp16a_per_seed_runs.json`
- `results/cp16a_plan_a_level_b/cp16a_pooled_circuit_results.json`
- `results/cp16a_plan_a_level_b/cp16a_summary_by_split_encoding_depth.json`
- `results/cp16a_plan_a_level_b/cp16a_resource_ledger.json`
- `results/cp16a_plan_a_level_b/cp16a_validation_report.json`
- `results/cp16a_plan_a_level_b/cp16a_artifact_checksums.json`

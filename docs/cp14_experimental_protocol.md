# CP-14 / CP-14.3 — Multi-Instance Quantum Benchmark Experimental Protocol

## 1. Purpose, Research Question & Non-Execution Scope

Checkpoint 14 (verified in **CP-14.3**) defines the experimental design, statistical tests, parameter-selection rules, H6 candidate-scoring cardinality, and unit-separated resource budgets for benchmarking our three constraint-preserving QAOA encodings across the frozen **75-instance** switching Duffing dataset ([`manifest.json`](../data/multi_instance_cp13/manifest.json), `arrays SHA-256 = 1008854d4c1c9eabbfe308763fdb18d1f3fdf6b37d11ff130ed7002a6e3c9748`, `manifest SHA-256 = f0ea6152e01fac855c7e271d9143cd0f8b865ee02a173ad7abfb28ec64c84670`):

> **Do the relative performance characteristics of one-hot XY, domain-wall path, and binary Grover-style rank-one projector mixers remain consistent across different underlying model sequences and noise realizations, and can their performance differences be explained by circuit resources and noise sensitivity?**

This checkpoint is **strictly design- and audit-only**: zero QAOA optimization, zero Aer benchmarks, zero IBM Runtime access, zero QPU jobs, and **no quantum advantage is claimed**.

## 2. Preserved Problem, Encodings & Research Hypotheses

- **Mathematical formulation**: $C(i, j) = D_{1i} + D_{2j} + \gamma_s\mathbf{1}(i \neq j)$ with $L = 2$ windows, $M = 5$ models (`A..E`), $\gamma_s = 0.05$, $\sigma = 0.01$, CP-01 weak-form matrices `D`, and CP-02 exact dynamic programming references. All 75 instances (`45` train across `15` sequence groups / `30` held-out test across `10` sequence groups, `split_seed = 202613`) remain frozen.
- **Encodings**: `one_hot` (`10` logical qubits; first-order even–odd XY path approximation, $\Delta_{\mathrm{total}} = 4\sqrt{3}$), `domain_wall` (`8` logical qubits; first-order conditional-`RX` path approximation, $\Delta_{\mathrm{total}} = 4\sqrt{3}$), and `binary_grover` (`6` logical qubits; rank-one projector mixer $H_M = |s_5\rangle\langle s_5|$, $\Delta_{\mathrm{total}} = 2$, explicitly distinct from Grover amplitude amplification).
- **Hypotheses**:
  - **H1** *(established invariant, verified only)*: Ideal `Statevector` evolution preserves $P_{\mathrm{feas}} = 1.0$.
  - **H2** *(primary — finalized statistical definition in Section 6)*: Under frozen CP-10 noise, depth-specific paired held-out sequence-group feasibility differences $d_{g,a,b,p}$ differ across encodings (`df = 4` in Plan A, `df = 9` in Plan B; 6-comparison Holm correction across `p = 1, 2`). Kendall's $W$ is retained strictly as a secondary descriptive agreement measure.
  - **H3** *(primary)*: Higher noisy $P_{\mathrm{feas}}$ does not automatically guarantee lower $\mathbb{E}[C\mid F]$ or higher $P^\star$.
  - **H4** *(exploratory associational)*: Noisy performance degradation correlates with transpiled 2Q `cz` count, 2Q depth, physical qubit count, and calibrated error exposure (association only, not causal proof).
  - **H5** *(exploratory)*: Classical identifiability ($\Delta_{\mathrm{gap}}$, cost span $R_C$, feasible cost spread) associates with $P^\star$ concentration and parameter transfer, evaluated without removing the 6 non-recovered (`D->E`, `E->D`) cases.
  - **H6** *(primary — finalized transfer & oracle isolation in Section 4)*: Group-balanced training parameters improve $\mathbb{E}[C\mid F]$ and $P^\star$ over $p = 0$ uniform baselines when transferred zero-shot to the held-out sequence groups.

## 3. Three-Level Evaluation Hierarchy & Canonical Layout

1. **Level A — Ideal Algorithmic Benchmark (`Statevector`)**: Exact noiseless simulation; all variational optimization executes here. Because optimal costs can approach zero (`~1.5e-5` on `A->A`), unscaled approximation ratios $C/C^\star$ are ill-defined and prohibited; instead report normalized objective gap $\Delta_{\mathrm{norm}} = (\mathbb{E}[C] - C_{\min}) / R_C$ and raw gap $\mathbb{E}[C] - C^\star$.
2. **Level B — Frozen-Calibration Aer Benchmark (`density_matrix`)**: Offline simulation using CP-10's frozen `ibm_fez` calibration snapshot (`configs/backend_snapshots/ibm_fez_calibration_cp10_20261219T154053Z.json`, canonical `snapshot_sha256 = 8679a79a6323b5c07ef15acc11ef390cf1aef1899c0f780416d3f2907ee3c511`, raw file SHA-256 `da9a385864e89352849dacf31b81b79791ec39242338b83c8a8d868063dcc36e`, reconstructed noise-model SHA-256 `b66e897b813a46c3f46ca9a1d26f3a6ad9ca7db7d9c934329d211bdb0268c25a`), `optimization_level = 1`, `seed_transpiler = 42`, and disabled dynamical decoupling/twirling:
   - **Authoritative CP-10.3 Physical Layout** (verified directly in [`cp10_qpu_preflight_20261219T154053Z_layout_cp10_3.json`](../results/cp10_qpu_preflight_20261219T154053Z_layout_cp10_3.json) and submitted QPY `002d8e03e1877fa34917c434ec27cfd9f5ce91ff7d53bc1a2e2435def5dbe2ed`): **`[140, 141, 142, 143, 144, 145, 136, 123, 124, 122]`** (`one_hot`: all 10 qubits; `domain_wall`: `[140, 141, 142, 143, 144, 145, 136, 123]`; `binary_grover`: `[140, 141, 142, 143, 144, 145]`).
   - **Historical Superseded CP-09 Layout (Never Mix Silently)**: CP-09 (`Dec 18` calibration, `8,192` shots, [`cp09_noisy_qaoa.json`](../results/cp09_noisy_qaoa.json)) used `[0, 1, 2, 3, 4, 16, 5, 23, 6, 22]`. That earlier layout was superseded in CP-10.3 due to elevated `Dec 19` readout errors on `q22` (`0.056641`) and `q3` (`0.039551`). CP-09 and CP-10.3/11/12/15 results must never be pooled without explicit separation.
3. **Level C — Physical IBM Hardware Validation (Future Deferred Stage)**: Strictly separate from Level A/B budgets; requires explicit user authorization of an exact signed manifest (`backend`, fresh snapshot SHA-256, `PUB` list, compiled QPY SHA-256, shots, job mode, estimated QPU seconds, verified remaining account allocation—never assuming prior free 600s availability—zero blind retries, and stop conditions).

## 4. H6 — Training-Policy Selection, Zero-Shot Transfer & Oracle Isolation

- **Instance Restart Selection (Training Only)**: For each training instance (`15` in Plan A; `45` in Plan B) and each `(encoding, p in {1, 2})`, COBYLA minimizes $\widetilde{C}_i = (\mathbb{E}_i[C] - C_{\min,i}) / R_{C,i}$. Retain all restarts; select the instance optimum using deterministic lexicographic tie-breaking (tolerance `1e-12`): `(1)` lowest finite `final_normalized_cost`, `(2)` highest `final_optimal_probability`, `(3)` lowest `restart_index`.
- **Candidate Pool & Group-Balanced Centroid**: Pool contains all training-instance-optimal normalized vectors plus one **group-balanced Euclidean centroid** formed by first averaging the `3` instance-optimal vectors within each training group, then averaging those group centroids with equal group weight (`1/5` in Plan A; `1/15` in Plan B).
- **Equal-Group-Weighted Policy Selection & Deterministic Tie-Break**: Score every candidate $\theta = (\tilde{\boldsymbol{\gamma}}, \tilde{\boldsymbol{\beta}})$ strictly on training instances via $\mathcal{J}_{\mathrm{train}}(\theta) = \frac{1}{|G_{\mathrm{train}}|}\sum_{g \in G_{\mathrm{train}}} \left[\frac{1}{3}\sum_{i \in g} \widetilde{C}_i(\tilde{\boldsymbol{\gamma}}/R_{C,i}, \tilde{\boldsymbol{\beta}}/\Delta_{\mathrm{total}})\right]$. Select the winner using exact hierarchy (`1e-12` tolerance): `(1)` lowest $\mathcal{J}_{\mathrm{train}}(\theta)$, `(2)` highest group-weighted training $P^\star$, `(3)` **group-balanced centroid strictly prioritized ahead of individual-instance candidates**, `(4)` lowest source `instance_index`.
- **Zero-Shot Held-Out Evaluation**: Freeze $\theta^\star_{e,p}$ (zero held-out tuning or selection feedback allowed), denormalize per held-out instance ($\gamma_{\mathrm{circuit}} = \tilde{\gamma}/R_C$, $\beta_{\mathrm{circuit}} = \tilde{\beta}/\Delta_{\mathrm{total}}$), and compare paired group-level $\mathbb{E}[C\mid F]$ and $P^\star$ against the matched encoding's parameter-free `p = 0` uniform baseline (`|psi_0>`) across held-out sequence groups (`df = 4` Plan A; `df = 9` Plan B).
- **Plan B Secondary Oracle Isolation (`IN_SAMPLE_ORACLE_DIAGNOSTIC_NOT_GENERALIZATION`)**: Per-instance held-out optimizations (`30 × 3 × 2 = 180` problems, max `360,000` COBYLA evals, `180` circuits, `1,800` Aer runs, `3,686,400` shots) are **oracle-only upper-bound diagnostics**. They reside in an isolated `secondary_oracle_diagnostics` block (`influences_primary_policy = false`, `influences_primary_zero_shot_evaluation = false`) and must never be mixed with primary shared-policy outcomes or labeled generalization.

## 5. Plan A Pre-Registered Deterministic Subset (CP-14.2)

Selected strictly by sorting each existing CP-13 partition by ascending hexadecimal $\mathrm{SHA256}(\texttt{"CP14.2-PlanA-v1|"} + s)$ (secondary tie-break: group name $s$), with zero outcome inspection and zero modification to the frozen CP-13 split:
- **Plan A Training Groups (`5` groups, `15` instances, `3` realizations each)**: **`D->B`** (`2d9e8b8fbe41...`), **`E->D`** (`42a89d796b92...`), **`A->A`** (`441461ed32a6...`), **`D->E`** (`4834f9069dc6...`), **`E->A`** (`522ca75224ea...`).
- **Plan A Held-Out Test Groups (`5` groups, `15` instances, `3` realizations each)**: **`A->E`** (`08677ffef186...`), **`B->B`** (`1570098ab629...`), **`A->D`** (`50296363d947...`), **`D->D`** (`7b57d20608ed...`), **`B->C`** (`b7ce22fba5d2...`).
- Verified zero train/test overlap and exact `15` train / `15` test instances derived exclusively from CP-13 [`manifest.json`](../data/multi_instance_cp13/manifest.json).

## 6. Finalized H2 & Statistical Analysis Plan

- **Primary H2 Estimand (Depths Kept Strictly Separate)**: For each held-out sequence group $g \in G_{\mathrm{test}}$, encoding $e$, and depth $p \in \{1, 2\}$, compute $\bar{P}_{\mathrm{feas},e,g,p} = \frac{1}{3}\sum_{r=1}^3 P_{\mathrm{feas},e,g,r,p}$ and paired difference $d_{g,a,b,p} = \bar{P}_{\mathrm{feas},a,g,p} - \bar{P}_{\mathrm{feas},b,g,p}$ for all 3 pairs (`one_hot - domain_wall`, `one_hot - binary_grover`, `domain_wall - binary_grover`) separately at `p = 1` and `p = 2`. Report mean paired difference, 95% paired Student-$t$ CI, exact group count, and `strict_wins / ties / strict_losses` at tie tolerance `1e-12`.
- **Independent Unit & Cluster Bootstrap**: The independent unit is the sequence group (`5` groups / `df = 4` in Plan A; `10` groups / `df = 9` in Plan B — never `15` or `30` realizations). Group-cluster percentile bootstrap resamples complete sequence groups (retaining all `3` realizations together) for `B = 2,000` iterations with fixed documented seed `2026142`.
- **Multiple Comparisons**: Holm–Bonferroni step-down correction across the **6** primary pairwise H2 comparisons (`3` encoding pairs × `2` depths `p = 1, 2`), keeping unadjusted effect sizes and CIs visible regardless of adjusted p-values.
- **Secondary Descriptive Kendall's $W$**: Not the primary H2 measure. Orientation: **objects ranked = 3 encodings** (`one_hot`, `domain_wall`, `binary_grover`); **raters = held-out sequence groups** (`5` in Plan A; `10` in Plan B). Within each group, rank $\bar{P}_{\mathrm{feas},e,g,p}$ with **higher feasibility receiving better rank (`1`)**, average mid-ranks for ties (`1e-12`), and standard tie correction, computed separately at `p = 1` and `p = 2` with `B = 2,000` (`seed = 2026142`) group-cluster bootstrap CIs. Measures inter-group ordering concordance only; does not independently prove universal superiority.
- **QAOA Optimizer & CP-07 Verification**: `COBYLA`, bounds $[0, 2\pi]$, `rhobeg = 0.5`, `tol = 1e-4`, `trotter_steps = 1`, instance-indexed seeds (`42 + 100 * instance_index`), noisy evaluation seeds `2000..2009`, exact $\gamma_{\mathrm{circuit}} = \tilde{\gamma}/R_C$ and $\beta_{\mathrm{circuit}} = \tilde{\beta}/\Delta_{\mathrm{total}}$ matching [`qaoa_optimizer.py`](../src/qaoa_model_selection/optimisation/qaoa_optimizer.py).
- **Primary & Secondary Metrics**: Primary metrics are $P_{\mathrm{feas}}$, $P^\star$, $\mathbb{E}[C\mid F]$ (undefined/NaN if $P_{\mathrm{feas}} = 0$), and $\mathrm{TVD}_{\mathrm{full}}$; secondary metrics are $P_2$, $\Delta_{\mathrm{norm}}$, $\mathrm{TVD}_{\mathrm{cond}}$, transpiled resource metrics, and classical identifiability metrics.

## 7. Reconciled Unit-Separated Resource Budgets (Heuristic Estimates Only — Zero Execution)

All COBYLA evaluation counts are **maximum permitted evaluations** (not actual measured counts), and all runtime figures have `is_measured_runtime = false` (`12.0 ms / Statevector eval`, `8.0 s / Aer run`). **H6 shared-policy candidate-instance scoring evaluations** are tracked separately from COBYLA optimizer evaluations and from the `270` / `675` final zero-shot primary circuit configurations (`p = 0, 1, 2`). Level C hardware proposals remain unauthorized and separate.

### H6 Shared-Policy Candidate-Instance Scoring Evaluations (Training Set Only)

| H6 Candidate-Scoring Resource | Plan A | Plan B |
|---|---:|---:|
| Training instances (`N_train`) | `15` | `45` |
| Candidates per `(encoding, depth)` pair (`N_train + 1` centroid) | `16` | `46` |
| Optimized `(encoding, depth)` pairs (`3 × 2`) | `6` | `6` |
| **Candidate-instance scoring evaluations** *(Statevector)* | **`1,440`** (`16 × 15 × 6`) | **`12,420`** (`46 × 45 × 6`) |
| Heuristic H6 scoring time (`12 ms/eval`; `is_measured_runtime = false`) | `17.28 s` (`0.288 min`) | `149.04 s` (`2.484 min`) |
| Aggregate primary Statevector objective evals *(COBYLA + H6 scoring)* | `73,440` (`72,000 + 1,440`) | `552,420` (`540,000 + 12,420`) |

### Complete Optimizer, Circuit, Aer & Shot Budgets

| Resource | Plan A (Conservative Subset) | Plan B (Full 75-Instance Benchmark) |
|---|---:|---:|
| Training instances (`groups × 3`) | `15` (`5 × 3`) | `45` (`15 × 3`) |
| Held-out instances (`groups × 3`) | `15` (`5 × 3`) | `30` (`10 × 3`) |
| Primary optimizer problems (`train × 3 enc × 2 depths`) | `90` | `270` |
| **Maximum primary COBYLA evaluations** *(permitted cap)* | **`72,000`** (`90 × 4 × 200`) | **`540,000`** (`270 × 8 × 250`) |
| **H6 candidate-instance scoring evaluations** *(separate unit)* | **`1,440`** (`16 × 15 × 6`) | **`12,420`** (`46 × 45 × 6`) |
| Secondary oracle optimizer problems (`test × 3 enc × 2 depths`) | `0` | `180` |
| **Maximum secondary oracle evaluations** *(permitted cap)* | **`0`** | **`360,000`** (`180 × 8 × 250`) |
| **Total maximum optimizer evaluations** | **`72,000`** | **`900,000`** |
| Primary circuit configurations (including `p = 0, 1, 2`) | `270` (`30 × 3 × 3`) | `675` (`75 × 3 × 3`) |
| Additional oracle circuit configurations (`p = 1, 2`) | `0` | `180` (`30 × 3 × 2`) |
| **Total unique circuit configurations** | **`270`** | **`855`** |
| Primary Aer runs (`5` seeds Plan A; `10` seeds Plan B) | `1,350` (`270 × 5`) | `6,750` (`675 × 10`) |
| Additional oracle Aer runs (`10` seeds Plan B) | `0` | `1,800` (`180 × 10`) |
| **Total Level B Aer runs** | **`1,350`** | **`8,550`** |
| Primary measurement shots (`2,048` / run) | `2,764,800` | `13,824,000` |
| Additional oracle measurement shots (`2,048` / run) | `0` | `3,686,400` |
| **Total Level B measurement shots** | **`2,764,800`** | **`17,510,400`** |
| Heuristic Level A primary optimizer time (`12 ms/eval`) | `14.40 min` | `108.00 min` |
| Heuristic Level A H6 candidate-scoring time (`12 ms/eval`) | `0.288 min` (`17.28 s`) | `2.484 min` (`149.04 s`) |
| Heuristic Level A secondary oracle time (`12 ms/eval`) | `0.00 min` | `72.00 min` |
| Heuristic primary policy-evaluation time (`12 ms/eval`) | `0.054 min` | `0.135 min` |
| **Heuristic Level B Aer time** (`8 s/run`; `is_measured_runtime = false`) | **`3.00 hr`** | **`19.00 hr`** (`15.00 hr` primary + `4.00 hr` oracle) |
| Deferred Level C QPU proposal *(unauthorized, separate)* | `9`–`18` circuits (`18,432`–`36,864` shots) | `15`–`36` circuits (`30,720`–`73,728` shots) |

## 8. Final Scientific Limitations

- The CP-13 benchmark dataset is entirely synthetic (`75` instances across `25` two-window sequence groups × `3` noise realizations).
- Only one noise standard deviation ($\sigma = 0.01$) and one switching penalty ($\gamma_s = 0.05$) are evaluated.
- Held-out inference rests on only `10` independent sequence groups in Plan B (`df = 9`) and `5` independent sequence groups in Plan A (`df = 4`), conditional on the fixed CP-13 grouped split.
- Both classical recovery failure groups (`D->E` and `E->D`) are assigned to CP-13 training and are absent from the `10` held-out groups.
- Plan A is a salted-hash smoke-test subset derived from CP-13, not an independent external dataset.
- All runtime figures are heuristic planning estimates (`is_measured_runtime = false`); live IBM Quantum allocation/availability remain unverified, and no quantum advantage is established or claimed.

## 9. Offline Audit & Validation

```powershell
$env:PYTHONPATH = "src"
python experiments/cp14_protocol_audit.py
python -m pytest tests/test_cp14_experimental_protocol.py -v
```

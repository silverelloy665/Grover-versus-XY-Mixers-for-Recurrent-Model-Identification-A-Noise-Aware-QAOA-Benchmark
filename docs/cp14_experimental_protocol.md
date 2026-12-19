# CP-14 / CP-14.1 — Multi-Instance Quantum Benchmark Experimental Protocol

## 1. Purpose, Research Question & Non-Execution Scope

Checkpoint 14 (reconciled in **CP-14.1**) defines the experimental design, resource accounting, and statistical protocol for benchmarking our three constraint-preserving QAOA encodings across the frozen **75-instance** switching Duffing dataset ([`manifest.json`](../data/multi_instance_cp13/manifest.json), `arrays SHA-256 = 1008854d4c1c9eabbfe308763fdb18d1f3fdf6b37d11ff130ed7002a6e3c9748`, `manifest SHA-256 = f0ea6152e01fac855c7e271d9143cd0f8b865ee02a173ad7abfb28ec64c84670`):

> **Do the relative performance characteristics of one-hot XY, domain-wall path, and binary Grover-style rank-one projector mixers remain consistent across different underlying model sequences and noise realizations, and can their performance differences be explained by circuit resources and noise sensitivity?**

This checkpoint is **strictly design- and audit-only**: zero QAOA optimization, zero Aer benchmarks, zero IBM Runtime access, zero QPU jobs, and **no quantum advantage is claimed**.

## 2. Preserved Problem, Encodings & Operationalized Hypotheses

- **Mathematical formulation**: $C(i, j) = D_{1i} + D_{2j} + \gamma_s\mathbf{1}(i \neq j)$ with $L = 2$ windows, $M = 5$ models (`A..E`), $\gamma_s = 0.05$, $\sigma = 0.01$, CP-01 weak-form matrices `D`, and CP-02 exact dynamic programming references. All 75 instances (`45` train across `15` sequence groups / `30` held-out test across `10` sequence groups, `split_seed = 202613`) remain frozen.
- **Encodings**: `one_hot` (`10` logical qubits; first-order even–odd XY path approximation, $\Delta_{\mathrm{total}} = 4\sqrt{3}$), `domain_wall` (`8` logical qubits; first-order conditional-`RX` path approximation, $\Delta_{\mathrm{total}} = 4\sqrt{3}$), and `binary_grover` (`6` logical qubits; rank-one projector mixer $H_M = |s_5\rangle\langle s_5|$, $\Delta_{\mathrm{total}} = 2$, explicitly distinct from Grover amplitude amplification).
- **Hypotheses**:
  - **H1** *(established invariant, verified only)*: Ideal `Statevector` evolution preserves $P_{\mathrm{feas}} = 1.0$.
  - **H2** *(primary — operationalized)*: Under frozen CP-10 noise at $p \in \{1, 2\}$, $P_{\mathrm{feas}}$ exhibits consistent between-encoding ordering across the `10` held-out true-sequence groups (Plan A smoke subset: `5` groups). Evaluated at sequence-group level (mean of 3 realizations per group) using **Kendall's coefficient of concordance $W$** across the $k = 3$ encodings (tie-corrected average mid-ranks; exact pairwise ties $| \Delta | \le 10^{-12}$ scored `0.5` and logged as `strict_win/tie/loss`) plus pairwise dominance fractions, paired Student-$t$ 95% CIs ($df = 9$), and nonparametric group-cluster bootstrap ($B = 2,000$) CIs.
  - **H3** *(primary)*: Higher noisy $P_{\mathrm{feas}}$ does not automatically guarantee lower $\mathbb{E}[C\mid F]$ or higher $P^\star$.
  - **H4** *(exploratory associational)*: Noisy performance degradation correlates with transpiled 2Q `cz` count, 2Q depth, physical qubit count, and calibrated error exposure (association only, not causal proof).
  - **H5** *(exploratory)*: Classical identifiability ($\Delta_{\mathrm{gap}}$, cost span $R_C$, feasible cost spread) associates with $P^\star$ concentration and parameter transfer, evaluated without removing the 6 non-recovered (`D->E`, `E->D`) cases.
  - **H6** *(primary — operationalized)*: Training-derived shared normalized parameters improve $\mathbb{E}[C\mid F]$ and $P^\star$ over $p = 0$ uniform baselines (`|psi_0>`) when transferred zero-shot to the `10` held-out sequence groups (evaluated via paired group-level Student-$t$ CIs, $df = 9$).

## 3. Three-Level Evaluation Hierarchy & Canonical Layout

1. **Level A — Ideal Algorithmic Benchmark (`Statevector`)**: Exact noiseless simulation; all variational optimization executes here. Because optimal costs can approach zero (`~1.5e-5` on `A->A`), unscaled approximation ratios $C/C^\star$ are ill-defined and prohibited; instead report normalized objective gap $\Delta_{\mathrm{norm}} = (\mathbb{E}[C] - C_{\min}) / R_C$ and raw gap $\mathbb{E}[C] - C^\star$.
2. **Level B — Frozen-Calibration Aer Benchmark (`density_matrix`)**: Offline simulation using CP-10's frozen `ibm_fez` calibration snapshot (`configs/backend_snapshots/ibm_fez_calibration_cp10_20261219T154053Z.json`, canonical `snapshot_sha256 = 8679a79a6323b5c07ef15acc11ef390cf1aef1899c0f780416d3f2907ee3c511`, raw file SHA-256 `da9a385864e89352849dacf31b81b79791ec39242338b83c8a8d868063dcc36e`, reconstructed noise-model SHA-256 `b66e897b813a46c3f46ca9a1d26f3a6ad9ca7db7d9c934329d211bdb0268c25a`), `optimization_level = 1`, `seed_transpiler = 42`, and disabled dynamical decoupling/twirling:
   - **Authoritative CP-10.3 Physical Layout** (verified directly in [`cp10_qpu_preflight_20261219T154053Z_layout_cp10_3.json`](../results/cp10_qpu_preflight_20261219T154053Z_layout_cp10_3.json) and submitted QPY `002d8e03e1877fa34917c434ec27cfd9f5ce91ff7d53bc1a2e2435def5dbe2ed`): **`[140, 141, 142, 143, 144, 145, 136, 123, 124, 122]`** (`one_hot`: all 10 qubits; `domain_wall`: `[140, 141, 142, 143, 144, 145, 136, 123]`; `binary_grover`: `[140, 141, 142, 143, 144, 145]`).
   - **Historical Superseded CP-09 Layout (Never Mix Silently)**: CP-09 (`Dec 18` calibration, `8,192` shots, [`cp09_noisy_qaoa.json`](../results/cp09_noisy_qaoa.json)) used `[0, 1, 2, 3, 4, 16, 5, 23, 6, 22]`. That earlier layout was superseded in CP-10.3 due to elevated `Dec 19` readout errors on `q22` (`0.056641`) and `q3` (`0.039551`). CP-09 and CP-10.3/11/12/15 results must never be pooled without explicit separation.
3. **Level C — Physical IBM Hardware Validation (Future Deferred Stage)**: Requires explicit user authorization of an exact signed manifest (`backend`, fresh snapshot SHA-256, `PUB` list, compiled QPY SHA-256, shots, job mode, estimated QPU seconds, verified remaining account allocation—never assuming prior free 600s availability—zero blind retries, and stop conditions).

## 4. Recommended Experimental Design & H6 Policy-Selection Protocol

- **Primary Protocol (Zero-Shot Group-Balanced Parameter Transfer)**:
  1. Optimize normalized angles $(\tilde{\boldsymbol{\gamma}}, \tilde{\boldsymbol{\beta}}) \in [0, 2\pi]^{2p}$ independently per training instance (`45` train instances) in Level-A `Statevector` minimizing $\widetilde{C}_i = (\mathbb{E}_i[C] - C_{\min,i}) / R_{C,i}$. For each training instance, select the finite restart with minimum `final_normalized_cost` (lexicographic tie-break: highest `final_optimal_probability`, lowest `restart_index`; retain all restarts in JSON).
  2. Select one frozen shared normalized policy $\theta^\star_{e,p} = (\tilde{\boldsymbol{\gamma}}^\star, \tilde{\boldsymbol{\beta}}^\star)$ per `(encoding, p)` strictly on training data by minimizing the equal group-weighted objective $\mathcal{J}_{\mathrm{train}}(\theta) = \frac{1}{15}\sum_{g=1}^{15} \left[\frac{1}{3}\sum_{i \in g} \widetilde{C}_i(\tilde{\boldsymbol{\gamma}}/R_{C,i}, \tilde{\boldsymbol{\beta}}/\Delta_{\mathrm{total}})\right]$ across the candidate pool of all `45` per-instance training-optimal vectors plus their group-balanced Euclidean centroid (so `B->D` carries `1/15` weight; tie-break within `1e-12` by training group-weighted mean $P^\star$, then centroid priority / lowest source `instance_index`).
  3. Freeze $\theta^\star_{e,p}$ (zero held-out feedback allowed) and evaluate **zero-shot** on the `10` held-out sequence groups (`30` instances) via instance-specific denormalization ($\gamma_{\mathrm{circuit}} = \tilde{\gamma} / R_C$, $\beta_{\mathrm{circuit}} = \tilde{\beta} / \Delta_{\mathrm{total}}$) in Level A and Level B.
- **Secondary Oracle Reference**: Independent per-instance optimization on the `30` held-out instances (`Plan B` only) is permitted *only* as an in-sample oracle ceiling ($\Delta_{\mathrm{transfer}}$), never labeled held-out generalization.
- **Plan A Subset Groups**: Train (`5` groups, `15` instances): `A->B`, `B->D`, `C->A`, `D->E`, `E->C`; Held-out test (`5` groups, `15` instances): `A->D`, `B->A`, `C->E`, `D->D`, `E->B`.

## 5. QAOA Optimization & Metric Specifications (CP-07 Verified)

- **Parameter Normalization Match**: Exact equations $\gamma_{\mathrm{circuit}} = \tilde{\gamma} / R_C$ (with $R_C = C_{\max} - C_{\min}$ over all 25 feasible states) and $\beta_{\mathrm{circuit}} = \tilde{\beta} / \Delta_{\mathrm{total}}$ ($\Delta_{\mathrm{total}} = L \cdot \Delta_{\mathrm{local}} = 4\sqrt{3}$ for `one_hot`/`domain_wall`, $2.0$ for `binary_grover`) match CP-07 [`qaoa_optimizer.py`](../src/qaoa_model_selection/optimisation/qaoa_optimizer.py) (`compute_cost_normalization`, `normalize_expected_cost`, `mixer_spectral_width`, `normalized_to_circuit_angles`, `optimize_qaoa_parameters`).
- **Optimizer baseline**: `COBYLA` at primary depths `p = 1, 2` (plus parameter-free `p = 0` uniform baseline), bounds $[0, 2\pi]$, `rhobeg = 0.5`, `tol = 1e-4`, `trotter_steps = 1`, identical restart/evaluation budgets across encodings, deterministic instance-indexed seeds (`42 + 100 * instance_index` preserving `42` on `B->D`), and strict separation from noisy evaluation seeds (`2000..2009`).
- **Primary metrics**: $P_{\mathrm{feas}} = \sum_{x \in F} P(x)$, $P^\star = P(x^\star)$, $\mathbb{E}[C \mid F] = (\sum_{x \in F} P(x) C(x)) / P_{\mathrm{feas}}$ (flagged undefined/NaN if $P_{\mathrm{feas}} = 0$), and full-space $\mathrm{TVD}_{\mathrm{full}}(P, Q) = \frac{1}{2}\sum_{x \in \Omega}|P(x) - Q(x)|$ (never confused with $\mathrm{TVD}_{\mathrm{cond}}$).
- **Secondary metrics**: $P_2$, $\Delta_{\mathrm{norm}}$, $\mathrm{TVD}_{\mathrm{cond}}$, transpiled qubit/gate/depth/error-exposure metrics, and classical identifiability metrics ($\Delta_{\mathrm{gap}}$, $R_C$, exact optimum, near-optimal counts).

## 6. Statistical Analysis Plan

- **Grouping unit**: True two-window **sequence group** ($N_{\mathrm{train}} = 15$, $N_{\mathrm{test}} = 10$); the `3` noise realizations per sequence are averaged within group before between-encoding or transfer inference (never treated as 30 independent sequences).
- **Inference & multiplicity**: Paired group-level Student-$t$ CIs ($df = 9$ on held-out test) alongside per-instance Newcombe/bootstrap (`B = 2,000`) uncertainty; Holm–Bonferroni / BH-FDR adjustment restricted to the `18`-test primary held-out family (`3` pairwise encoding contrasts $\times$ `2` depths $\times$ `3` primary metrics). All test reports must preserve that `D->E` and `E->D` are absent from the `10` held-out groups.

## 7. Unit-Separated Resource Budgets (Estimated Only — Zero Runs Executed)

| Unit Category | Plan A (Conservative Subset: 30 inst = 15 train + 15 test) | Plan B (Full Benchmark: 75 inst = 45 train + 30 test) |
| --- | --- | --- |
| **1. Optimizer Objective Evals** *(Statevector COBYLA)* | `15 × 3 × 2 = 90` problems × `4 × 200`: **`72,000`** primary evals (`0` secondary) | `45 × 3 × 2 = 270` problems × `8 × 250`: **`540,000`** primary evals + **`360,000`** secondary oracle (`30 × 3 × 2 × 8 × 250`) = **`900,000`** optimizer evals |
| **2. Unique Circuit Configurations** *(includes `p = 0, 1, 2`)* | `30 × 3 × 3 =` **`270`** frozen-policy circuits (`135` train + `135` test; `90` per depth) | `75 × 3 × 3 =` **`675`** frozen-policy circuits (`405` train + `270` test; `225` per depth) + `180` secondary test-oracle circuits (`p=1,2`) |
| **3. Level-B Aer Simulation Runs** *(frozen `p = 0, 1, 2`)* | `270 × 5 seeds =` **`1,350`** Aer `density_matrix` runs | `675 × 10 seeds =` **`6,750`** Aer `density_matrix` runs |
| **4. Level-B Measurement Shots** | `1,350 × 2,048 =` **`2,764,800`** shots (`10,240` / circuit) | `6,750 × 2,048 =` **`13,824,000`** shots (`20,480` / circuit) |
| **5. Est. Serial Runtime** *(heuristic only, NOT measured)* | Level A primary: ~**`14.40 min`** (`12 ms/eval`; `+0.054 min` for `270` policy evals); Level B Aer: ~**`3.00 hr`** (`8 s/run`) | Level A primary: ~**`108.00 min`** (`+72.00 min` secondary; `+0.135 min` for `675` policy evals); Level B Aer: ~**`15.00 hr`** (`8 s/run`) |
| **6. Deferred Level-C QPU Proposal** *(unauthorized)* | `9`–`18` circuits × `2,048` = `18,432`–`36,864` shots | `15`–`36` stratified circuits × `2,048` = `30,720`–`73,728` shots |

## 8. Offline Audit & Validation

```powershell
$env:PYTHONPATH = "src"
python experiments/cp14_protocol_audit.py
python -m pytest tests/test_cp14_experimental_protocol.py -v
```

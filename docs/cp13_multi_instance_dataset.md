# CP-13 — Multi-Instance Switching Duffing Generalization Benchmark Foundation

## 1. Objective & Scope

Checkpoint 13 establishes a balanced, reproducible 75-instance classical benchmark (`data/multi_instance_cp13/`) for future out-of-sample evaluation of QAOA encodings and mixers without altering the mathematical formulation established in CP-01 and CP-02. This checkpoint covers **dataset construction and exact classical references only**; no QAOA circuits, noise models, or IBM QPU jobs were run or modified.

## 2. Preserved Mathematical Formulation

Every instance preserves the exact CP-01/CP-02 equations and default settings:

- **Switching Duffing ODE**: $\ddot{x} + \delta\dot{x} + \alpha_r x + \beta_r x^3 = F\cos(\omega t)$ with $\delta = 0.2$, $F = 2.5$, $\omega = 1.4$, $(x_0, v_0) = (0.5, 0.0)$, $t \in [0, 20]$, switching time $t_s = 10.0$, piecewise `DOP853` (`rtol=1e-9`, `atol=1e-11`), `2,001` global samples (`1001` per segment sharing the boundary point).
- **Candidate Models A–E**: Soft hardening A `(0.2, 0.3)`, Moderate hardening B `(1.0, 1.5)`, Bistable double-well C `(-1.0, 1.0)`, Strong hardening D `(2.5, 3.5)`, Linear-dominated stiff E `(4.5, 0.4)`.
- **Observations & Weak-Form Reconstruction**: Position-only observations $x_{\mathrm{obs}}(t) = x(t) + \epsilon_t$ with $\epsilon_t \sim \mathcal{N}(0, 0.01^2)$ (`sigma = 0.01`), reconstructed via $K = 8$ fourth-order polynomial-bump test functions per window (`support_fraction = 0.45`, trapezoid quadrature, MSE aggregation).
- **Exact Objective**: $C(i, j) = D_{1i} + D_{2j} + \gamma_s \mathbf{1}(i \neq j)$ with $\gamma_s = 0.05$, cross-verified using both CP-02's $\mathcal{O}(LM^2)$ dynamic-programming solver and exhaustive enumeration (`25` assignments).

## 3. Dataset Construction, Seeds & Grouped Train/Test Split

- **Factorial design**: All $5^2 = 25$ ordered two-window true-model sequences $\times 3$ independent noise realizations = **`75` instances**.
- **Deterministic non-overlapping seed rule**:
  - Canonical CP-01 reference instance (`B -> D`, realization `0`): **`seed = 42`** (reproduces CP-01 `t`, `x_clean`, `x_observed`, `D_raw`, and CP-02 optimum identically).
  - All other realizations (`(sequence_index, realization_index)` in canonical lexicographic order `0..24` and `0..2`): **`seed = 13000 + 10 * sequence_index + realization_index`**.
- **Grouped train/test split (`split_seed = 202613`)**:
  - Grouped by true underlying sequence (all 3 noise realizations stay in the same split: **zero group leakage**).
  - `B -> D` is anchored in **`train`** so prior CP-01–CP-12 development never leaks into held-out testing; the remaining 24 sequences are shuffled deterministically (`np.random.default_rng(202613)`), yielding **`15` train groups (`45` instances)** and **`10` held-out test groups (`30` instances)** with **100% coverage of `{A, B, C, D, E}` in both window positions in both splits**.
  - **Train groups (`15`)**: `A->A`, `A->B`, `A->C`, `B->D`, `B->E`, `C->A`, `C->C`, `D->A`, `D->B`, `D->C`, `D->E`, `E->A`, `E->C`, `E->D`, `E->E`.
  - **Held-out test groups (`10`)**: `A->D`, `A->E`, `B->A`, `B->B`, `B->C`, `C->B`, `C->D`, `C->E`, `D->D`, `E->B`.

### Compact Storage Layout

- [`data/multi_instance_cp13/dataset_arrays.npz`](../data/multi_instance_cp13/dataset_arrays.npz) (`1,399,266` bytes; SHA-256 `1008854d4c1c9eabbfe308763fdb18d1f3fdf6b37d11ff130ed7002a6e3c9748`): stores shared `t (2001,)`, deduplicated `x_clean_by_sequence (25, 2001)`, per-instance `x_observed (75, 2001)`, and `raw_costs (75, 2, 5)`.
- [`data/multi_instance_cp13/manifest.json`](../data/multi_instance_cp13/manifest.json) (SHA-256 `f0ea6152e01fac855c7e271d9143cd0f8b865ee02a173ad7abfb28ec64c84670`): stores complete generation metadata, split assignments, DP/exhaustive references, and per-instance array SHA-256 digests.

## 4. Exact Classical Verification, Recovery Metrics & Held-Out Qualification

Across all 75 instances (`results/cp13_multi_instance_audit.json`):

- **Verification**: `75/75` matrices are finite and non-negative (`min = 7.82e-7`, `p50 = 7.817`, `p95 = 611.44`, `max = 4634.41`); `75/75` exact dynamic-programming and exhaustive-enumeration solutions agree identically (`|Δmin_cost| <= 1e-12`).
- **Exact two-window sequence recovery ($\sigma = 0.01, \gamma_s = 0.05$)**:
  - **Overall exact sequence recovery**: `69/75` (`92.0%`) | **Training exact sequence recovery**: `39/45` (`86.7%`) | **Held-out exact sequence recovery**: `30/30` (`100.0%`).
  - **Whole-sequence recovery grouped by true first-window model ($R_m^{(0)}$)** ("entire sequence correct when true W0 is $m$"): `A: 15/15`, `B: 15/15`, `C: 15/15`, `D: 12/15`, `E: 12/15`.
  - **Whole-sequence recovery grouped by true second-window model ($R_m^{(1)}$)** ("entire sequence correct when true W1 is $m$"): `A: 15/15`, `B: 15/15`, `C: 15/15`, `D: 12/15`, `E: 12/15`.
- **Marginal window-level model accuracy (evaluating each window independently)**:
  - **Overall first-window marginal accuracy ($A_0$)**: **`75/75` (`100.0%`)** — **Per-model $A_{0,m}$**: `A: 15/15`, `B: 15/15`, `C: 15/15`, `D: 15/15`, `E: 15/15` (the first-window model is identified correctly in every instance, including all six sequence failures).
  - **Overall second-window marginal accuracy ($A_1$)**: **`69/75` (`92.0%`)** — **Per-model $A_{1,m}$**: `A: 15/15`, `B: 15/15`, `C: 15/15`, `D: 12/15` (`3` `E->D` instances predicted `E->E`), `E: 12/15` (`3` `D->E` instances predicted `D->D`).
- **Unrecovered instances (`6/75`)**: `cp13_D_E_r0`, `cp13_D_E_r1`, `cp13_D_E_r2` (true `D->E`, predicted `D->D`, gaps `0.007939..0.008452`) and `cp13_E_D_r0`, `cp13_E_D_r1`, `cp13_E_D_r2` (true `E->D`, predicted `E->E`, gaps `0.018536..0.020727`), because switching penalty $\gamma_s = 0.05$ exceeds the second-window weak-form cost difference between stiff models `D` and `E`. Preserved intact without tuning.
- **Held-out split composition & interpretation**:
  - There is zero train/test sequence-group leakage, and both splits retain `100%` coverage of `{A, B, C, D, E}` in both window positions.
  - The held-out split achieved `30/30` exact sequence recovery. However, the two true-sequence groups associated with the six observed identification failures (`D->E` and `E->D`) were assigned to training, and neither failure group appears in the held-out split. Consequently, this result describes performance on the particular ten held-out groups under this grouped random holdout (not a difficulty-stratified holdout) and should not be interpreted as difficulty-balanced or universal generalization. The original `15/10` grouped split is retained frozen to prevent post-result test-set selection; a difficulty-stratified evaluation would require a separately pre-registered future dataset split.
- **Optimality gap distribution (`75` instances)**: `min = 0.007939`, `p25 = 0.145602`, `median = 0.570830`, `p75 = 1.998570`, `max = 61.605448`, `mean = 3.783669`, `std = 12.044808`; `6` instances have $\Delta_{\mathrm{gap}} < 0.05$ (`D->E`, `E->D`), and `3` have $\Delta_{\mathrm{gap}} < 0.01$ (`D->E`).

## 5. Offline Scope & Limitations

This benchmark contains `75` synthetic two-window Duffing instances at a single measurement noise level ($\sigma = 0.01$), a single switching penalty ($\gamma_s = 0.05$), and one fixed grouped random split whose held-out set excludes the two failure sequence groups (`D->E`, `E->D`) found in training. It establishes a held-out classical reference foundation only, does not establish universal generalization, and evaluates no QAOA performance, hardware noise, or quantum advantage.

```powershell
$env:PYTHONPATH = "src"
python -m pytest tests/test_cp13_multi_instance_dataset.py tests/test_cp13_1_reporting_audit.py -v
python experiments/cp13_multi_instance_dataset.py
python experiments/cp13_1_reporting_audit.py
```

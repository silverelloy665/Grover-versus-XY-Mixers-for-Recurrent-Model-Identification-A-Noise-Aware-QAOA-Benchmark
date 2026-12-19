# CP-14 — Multi-Instance Quantum Benchmark Experimental Protocol

## 1. Purpose, Research Question & Non-Execution Scope

Checkpoint 14 defines the experimental design and statistical protocol for benchmarking our three constraint-preserving QAOA encodings across the frozen **75-instance** switching Duffing dataset ([`manifest.json`](../data/multi_instance_cp13/manifest.json), `arrays SHA-256 = 1008854d4c1c9eabbfe308763fdb18d1f3fdf6b37d11ff130ed7002a6e3c9748`, `manifest SHA-256 = f0ea6152e01fac855c7e271d9143cd0f8b865ee02a173ad7abfb28ec64c84670`):

> **Do the relative performance characteristics of one-hot XY, domain-wall path, and binary Grover-style rank-one projector mixers remain consistent across different underlying model sequences and noise realizations, and can their performance differences be explained by circuit resources and noise sensitivity?**

This checkpoint is **strictly design-only**: zero QAOA optimization, zero Aer benchmarks, zero IBM Runtime access, zero QPU jobs, and **no quantum advantage is claimed**.

## 2. Preserved Problem, Encodings & Research Hypotheses

- **Mathematical formulation**: $C(i, j) = D_{1i} + D_{2j} + \gamma_s\mathbf{1}(i \neq j)$ with $L = 2$ windows, $M = 5$ models (`A..E`), $\gamma_s = 0.05$, $\sigma = 0.01$, CP-01 weak-form matrices `D`, and CP-02 exact dynamic programming references. All 75 instances (`45` train / `30` held-out test, `split_seed = 202613`) remain frozen.
- **Encodings**: `one_hot` (`10` logical qubits; first-order even–odd XY path approximation, $\Delta_{\mathrm{total}} = 4\sqrt{3}$), `domain_wall` (`8` logical qubits; first-order conditional-`RX` path approximation, $\Delta_{\mathrm{total}} = 4\sqrt{3}$), and `binary_grover` (`6` logical qubits; rank-one projector mixer $H_M = |s_5\rangle\langle s_5|$, $\Delta_{\mathrm{total}} = 2$, explicitly distinct from Grover amplitude amplification).
- **Hypotheses**:
  - **H1** *(established invariant, verified only)*: Ideal `Statevector` evolution preserves $P_{\mathrm{feas}} = 1.0$.
  - **H2** *(primary)*: Frozen-noise $P_{\mathrm{feas}}$ exhibits consistent between-encoding ordering across held-out sequence groups.
  - **H3** *(primary)*: Higher noisy $P_{\mathrm{feas}}$ does not automatically guarantee lower $\mathbb{E}[C\mid F]$ or higher $P^\star$.
  - **H4** *(exploratory associational)*: Noisy performance degradation correlates with transpiled 2Q `cz` count, 2Q depth, physical qubit count, and calibrated error exposure (association only, not causal proof).
  - **H5** *(exploratory)*: Classical identifiability ($\Delta_{\mathrm{gap}}$, cost span $R_C$, feasible cost spread) associates with $P^\star$ concentration and parameter transfer, evaluated without removing the 6 non-recovered (`D->E`, `E->D`) cases.
  - **H6** *(primary)*: Training-derived shared normalized parameters improve $\mathbb{E}[C\mid F]$ and $P^\star$ over $p = 0$ uniform baselines when transferred zero-shot to the `10` held-out sequence groups.

## 3. Three-Level Evaluation Hierarchy

1. **Level A — Ideal Algorithmic Benchmark (`Statevector`)**: Exact noiseless simulation; all variational optimization executes here. Because optimal costs can approach zero (`~1.5e-5` on `A->A`), unscaled approximation ratios $C/C^\star$ are ill-defined and prohibited; instead report normalized objective gap $\Delta_{\mathrm{norm}} = (\mathbb{E}[C] - C_{\min}) / R_C$ and raw gap $\mathbb{E}[C] - C^\star$.
2. **Level B — Frozen-Calibration Aer Benchmark (`density_matrix`)**: Offline simulation using CP-10's frozen `ibm_fez` calibration snapshot (`ibm_fez_calibration_cp10_20261219T154053Z.json`, model SHA-256 `b66e897b813a46c3f46ca9a1d26f3a6ad9ca7db7d9c934329d211bdb0268c25a`), layout `[140, 141, 142, 143, 144, 145, 136, 123, 124, 122]`, `optimization_level = 1`, `seed_transpiler = 42`, and disabled dynamical decoupling/twirling. CP-09 (`Dec 18` calibration, `8,192` shots) and CP-10/11/12 (`Dec 19` calibration, `2,048` shots) must never be pooled silently.
3. **Level C — Physical IBM Hardware Validation (Future Deferred Stage)**: Requires explicit user authorization of an exact signed manifest (`backend`, fresh snapshot SHA-256, `PUB` list, compiled QPY SHA-256, shots, job mode, estimated QPU seconds, verified remaining account allocation—never assuming prior free 600s availability—zero blind retries, and stop conditions).

## 4. Recommended Experimental Design & Parameter-Transfer Strategy

- **Primary Protocol (Zero-Shot Group-Balanced Parameter Transfer)**:
  1. Optimize normalized angles $(\tilde{\boldsymbol{\gamma}}, \tilde{\boldsymbol{\beta}}) \in [0, 2\pi]^{2p}$ independently per training instance (`45` train instances) in Level-A `Statevector`.
  2. Aggregate one shared normalized policy $(\tilde{\boldsymbol{\gamma}}_{\mathrm{shared}}, \tilde{\boldsymbol{\beta}}_{\mathrm{shared}})$ per `(encoding, p)` using equal `1/15` weight per training **sequence group** (so `B->D` carries `1/15` weight rather than dominating) to minimize training-group mean normalized objective $\widetilde C$.
  3. Freeze the shared policy and evaluate **zero-shot** on the `10` held-out sequence groups (`30` instances) via instance-specific denormalization ($\gamma_{\mathrm{circuit}} = \tilde{\gamma} / R_C$, $\beta_{\mathrm{circuit}} = \tilde{\beta} / \Delta_{\mathrm{total}}$) in Level A and Level B.
- **Secondary Oracle Reference**: Independent per-instance optimization on the `30` held-out instances is permitted *only* as an in-sample oracle upper bound ($\Delta_{\mathrm{transfer}}$), never labeled held-out generalization.

## 5. QAOA Optimization & Metric Specifications

- **Optimizer baseline**: `COBYLA` at primary depths `p = 1, 2` (plus parameter-free `p = 0` uniform baseline), bounds $[0, 2\pi]$, `rhobeg = 0.5`, `tol = 1e-4`, `trotter_steps = 1`, identical restart/evaluation budgets across encodings, deterministic instance-indexed seeds (`42 + 100 * instance_index` preserving `42` on `B->D`), retention of all finite/eval-limit restarts, selection of lowest best-objective restart, and strict separation from noisy evaluation seeds (`2000..2009`).
- **Primary metrics**: $P_{\mathrm{feas}} = \sum_{x \in F} P(x)$, $P^\star = P(x^\star)$, $\mathbb{E}[C \mid F] = (\sum_{x \in F} P(x) C(x)) / P_{\mathrm{feas}}$ (flagged undefined/NaN if $P_{\mathrm{feas}} = 0$), and full-space $\mathrm{TVD}_{\mathrm{full}}(P, Q) = \frac{1}{2}\sum_{x \in \Omega}|P(x) - Q(x)|$ (never confused with $\mathrm{TVD}_{\mathrm{cond}}$).
- **Secondary metrics**: $P_2$, $\Delta_{\mathrm{norm}}$, $\mathrm{TVD}_{\mathrm{cond}}$, transpiled qubit/gate/depth/error-exposure metrics, and classical identifiability metrics ($\Delta_{\mathrm{gap}}$, $R_C$, exact optimum, near-optimal counts).

## 6. Statistical Analysis Plan

- **Grouping unit**: True two-window **sequence group** ($N_{\mathrm{train}} = 15$, $N_{\mathrm{test}} = 10$); the `3` noise realizations per sequence are averaged within group before between-encoding or transfer inference (never treated as 30 independent sequences).
- **Inference & multiplicity**: Paired group-level Student-$t$ CIs ($df = 9$ on held-out test) alongside per-instance Newcombe/bootstrap (`B = 2,000`) uncertainty; Holm–Bonferroni / BH-FDR adjustment restricted to the `18`-test primary held-out family (`3` pairwise encoding contrasts $\times$ `2` depths $\times$ `3` primary metrics). All test reports must preserve that `D->E` and `E->D` are absent from the `10` held-out groups.

## 7. Resource Budgets (Estimated Only — Zero Runs Executed)

| Parameter | Plan A (Conservative Subset) | Plan B (Full 75-Instance Benchmark) |
| --- | --- | --- |
| Instances (Train / Held-out) | **30** (`15` / `15`, `5` + `5` groups) | **75** (`45` / `30`, `15` + `10` groups) |
| Encodings / Opt Depths / Eval Depths | `3` / `p={1,2}` / `p={0,1,2}` | `3` / `p={1,2}` / `p={0,1,2}` |
| COBYLA Restarts × Max Evals | `4 × 200 = 800` | `8 × 250 = 2,000` (CP-07 baseline) |
| Level-A Primary Max Evals (est. `12 ms/eval`) | **`72,000`** (~14.4 min est.) | **`540,000`** (~108.0 min est.; `+360,000` secondary = `900,675` max) |
| Level-B Aer Runs & Total Shots | `270` circ × `5` seeds × `2,048` = `1,350` runs (**`2,764,800`** shots) | `675` circ × `10` seeds × `2,048` = `6,750` runs (**`13,824,000`** shots) |
| Level-C Future QPU Proposal (deferred) | `9`–`18` circuits (`18,432`–`36,864` shots) | `15`–`36` stratified circuits (`30,720`–`73,728` shots) |

*(All runtimes are heuristic classical estimates for planning only, not measured timings; Plan A and Plan B execute no simulations in CP-14.)*

## 8. Offline Audit & Validation

```powershell
$env:PYTHONPATH = "src"
python experiments/cp14_protocol_audit.py
python -m pytest tests/test_cp14_experimental_protocol.py -v
```

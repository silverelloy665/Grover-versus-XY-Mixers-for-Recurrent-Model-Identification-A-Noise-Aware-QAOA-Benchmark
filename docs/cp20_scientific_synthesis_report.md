# CP-20 — Integrated Scientific Synthesis, Cross-Plan Consistency, and Publication-Readiness Audit

**Project**: *Grover versus XY Mixers for Recurrent Model Identification: A Noise-Aware QAOA Benchmark*  
**Checkpoint Scope**: Strictly offline multi-checkpoint synthesis and publication-readiness audit (`0` Aer simulations, `0` Statevector/COBYLA runs, `0` IBM Runtime/QPU calls, `0` QPY recompilations).

---

## 1. Executive Summary & Synthesis Verdict

**VERDICT: SCIENTIFICALLY CONSISTENT, INDEPENDENTLY VERIFIED, AND READY FOR MANUSCRIPT DRAFTING (WITH EXPLICIT SCOPE BOUNDARIES)**

Across two nested multi-instance benchmarks executed under a frozen IBM Heron (`ibm_fez` `CP-10.3`) calibration-derived `AerSimulator(method="density_matrix", enable_truncation=True)` noise model on physical layout `[140, 141, 142, 143, 144, 145, 136, 123, 124, 122]`, all six preregistered **H2** pairwise feasibility contrasts reach statistical significance under 6-test Holm–Bonferroni control (`familywise alpha = 0.05`) with unanimous group-level ordering **`binary_grover > domain_wall > one_hot`** in both **Plan A** (`n = 5` held-out sequence groups, `df = 4`, `0/0/5` win/tie/loss, all `p_holm <= 1.4050e-04`, Kendall's `W = 1.0000`) and **Plan B** (`n = 10` held-out sequence groups, `df = 9`, `0/0/10` win/tie/loss, all `p_holm <= 5.5476e-10`, Kendall's `W = 1.0000`). Plan A and Plan B are **nested** (`Plan A held-out` $\subset$ `Plan B held-out`) and are **never pooled** into an `n = 15` sample.

Four central scientific qualifications govern interpretation:
1. **Feasibility and conditional quality decouple**: Higher feasibility does not automatically guarantee lower conditional optimality gap inside the feasible subspace (`H3`); `binary_grover` at `p = 1` achieves higher feasibility (`0.8909` vs `0.5846`) yet worse normalized conditional gap (`0.2751` vs `0.1917`) than `domain_wall` at `p = 2` on held-out Plan B. At `p = 2`, however, `binary_grover` achieves both the highest feasibility (`0.8732`) and lowest normalized conditional gap (`0.1310`).
2. **Depth `p = 1` shared-policy collapse vs. `p = 2` transfer**: Both CP-15 (Plan A) and CP-17 (Plan B) H6 candidate selection collapsed at `p = 1` to near-zero mixer angles (`beta_tilde <= 3.34e-18`, leaving uniform superposition $P^* = 0.04$), whereas `p = 2` selected genuine non-trivial policies reducing exploratory normalized conditional optimality gap (`binary_grover -0.1478`, `domain_wall -0.0846`, `one_hot -0.0826` vs `p = 0` in Plan B).
3. **Simulation vs. single-job hardware scope**: Multi-instance Plan A (`2,764,800` shots) and Plan B (`13,824,000` primary shots + `2,304` smoke-test shots) ran strictly on frozen Aer `density_matrix` noise simulation; physical `ibm_fez` execution consists of a single `2,048`-shot-per-circuit (`18,432` total shots, `8` QPU seconds) `B->D` pilot (`dcjahae3bgfs73doqkgg`), which reproduced the qualitative feasibility advantage of `binary_grover` (`p=2` `P_feas = 0.7563`, `P* = 0.0820`) while exhibiting stronger hardware degradation on `domain_wall_p1/p2` than matched Aer predicted (`domain_wall_p2` `0.3223` QPU vs `0.5731` matched Aer).
4. **Classical reference & split boundary**: Exact $O(LM^2)$ Bellman dynamic programming recovers `69/75 (92.0%)` whole-sequence identities across the CP-13 dataset (`39/45 = 86.7%` training, `30/30 = 100.0%` held-out), with all six classical errors occurring on `D->E` and `E->D`—two groups placed exclusively in training and absent from both Plan A and Plan B held-out splits.

---

## 2. Provenance, Ancestry, and Offline Scope Integrity

| Verification Item | Observed State in Repository |
|---|---|
| Repository root | `C:\Users\Aarush\Desktop\A QAOA Benchmark on IBM Quantum Hardware\Grover-versus-XY-Mixers-for-Recurrent-Model-Identification-A-Noise-Aware-QAOA-Benchmark` |
| Branch / Starting `HEAD` | `main` / `133385f7302524c8b96aaaba681b301337ca8733` |
| Verified ancestors (`git merge-base --is-ancestor`) | `CP-16B.1` (`cbd6874`), `CP-17` (`fa1448d`), `CP-17.1` (`930c30c`), `CP-17.2` (`8e50943`), `CP-18` (`e92c86b`), `CP-18.1` (`418da53`), `CP-19` (`8bf5a8d`) |
| Software stack | Python `3.13.12`, Qiskit `2.3.1`, Qiskit Aer `0.17.2`, Qiskit IBM Runtime `0.45.1`, NumPy `2.4.3`, SciPy `1.17.1`, Matplotlib `3.10.8`, Pytest `9.1.1`, openpyxl `3.1.5` |
| Guardrails preserved | `pyproject.toml` retains `addopts = "-ra --capture=sys"`; `KMP_DUPLICATE_LIB_OK` absent; `reports/~$Grover_vs_XY_Mixers_Complete_Research_Results.xlsx` preserved untouched |
| Protected digests verified | `10 / 10` core protected files + `7 / 7` checkpoint checksum manifests (`cp16a`, `cp16b`, `cp16b_1`, `cp17`, `cp18`, `cp18_1`, `cp19`) verified `match = true` in [`cp20_provenance_report.json`](../results/cp20_scientific_synthesis/cp20_provenance_report.json) |
| Offline purity | `aer_simulations_executed = 0`, `statevector_simulations_executed = 0`, `cobyla_evaluations = 0`, `ibm_runtime_calls = 0`, `qpu_jobs_submitted = 0` |

![Research Pipeline and CP-20 Synthesis Architecture](../results/cp20_scientific_synthesis/figures/cp20_research_workflow_and_design.png)

---

## 3. Research Problem, Mathematical Model & Exact Classical Reference (CP-01 – CP-02)

The benchmark models regime identification in a switching Duffing oscillator driven by external harmonic forcing:

$$\ddot{x} + \delta\dot{x} + \alpha_r x + \beta_r x^3 = F\cos(\omega t),$$

with candidate model library `{A: (0.2, 0.3), B: (1.0, 1.5), C: (-1.0, 1.0), D: (2.5, 3.5), E: (4.5, 0.4)}` spanning soft-hardening, moderate-hardening, bistable double-well, strong-hardening, and stiff linear-dominated regimes. Observations are position-only $x(t)$ trajectories integrated piecewise across switching boundaries (`DOP853`), converted into per-window, per-model squared weak-form residuals $D \in \mathbb{R}^{L \times M}$ ($L=2$ windows, $M=5$ models, $K=8$ clamped polynomial test functions $(1-u^2)^4$ avoiding finite-difference velocity noise).

The combinatorial objective assigns one model per window $s = (s_1, s_2) \in \{0,\dots,4\}^2$:

$$C(i, j) = D_{1,i} + D_{2,j} + \gamma_s\,\mathbf{1}(i \neq j), \qquad \gamma_s = 0.05,$$

with `25` feasible joint assignments and no model-count or activation variables. Exact classical optimization via $O(LM^2)$ Bellman dynamic programming (verified against 25-state exhaustive enumeration in CP-02) solves every instance deterministically in microseconds; **quantum advantage over classical DP is neither observed nor claimed**.

---

## 4. Quantum Encodings, Cost Hamiltonians & Constraint-Preserving Mixers (CP-03 – CP-06)

Three constraint-preserving QAOA encodings represent the `5` candidate regimes per window across `L = 2` windows (`25` feasible computational basis states total):

| Encoding | Qubits / Window | Total Logical Qubits | Initial State Preparation | Mixer Operator & Circuit Method | Exact Matrix Exp? |
|---|---:|---:|---|---|---|
| `one_hot` | 5 | 10 | $|W_5\rangle \otimes |W_5\rangle$ | First-order even–odd product-formula (`trotter_steps=1`) via nearest-neighbor `XXPlusYYGate(2*beta)` | No (product formula) |
| `domain_wall` | 4 | 8 | Uniform symmetric superposition over monotonic `\|0000>,\|1000>,\|1100>,\|1110>,\|1111>` | First-order even–odd product-formula (`trotter_steps=1`) over adjacent 1- and 2-controlled `RX(2*beta)` transitions | No (product formula) |
| `binary_grover` | 3 | 6 | $|s_5\rangle \otimes |s_5\rangle$ uniform over `{000,001,010,011,100}` | **Rank-one Grover-style projector mixer** $U e^{-i\beta |000\rangle\langle 000|} U^\dagger$ via $U^\dagger + X + \mathrm{mcphase}(-\beta) + X + U$ | Yes (exact per window) |

Key implementation distinctions verified from [`mixers.py`](../src/qaoa_model_selection/circuits/mixers.py) and [`cost_layers.py`](../src/qaoa_model_selection/circuits/cost_layers.py):
- **Terminology precision**: `binary_grover` is a **rank-one Grover-style projector mixer** constructed from the exact 5-state preparation unitary (`U`), NOT amplitude-amplification Grover search.
- **Exact cost phase**: $U_C(\theta_{\mathrm{qaoa}}) = \exp(-i\theta C(i,j))$ is exact diagonal evolution up to a tracked explicit `omitted_global_phase_energy`.
- **Product-formula vs exact mixer**: `one_hot` and `domain_wall` rely on first-order even–odd Trotterization (`trotter_steps=1`), whereas `binary_grover` implements its rank-one projector exponential exactly per window.

---

## 5. Variational Parameterization & Zero-Shot Policy Transfer Framework (CP-07, CP-14)

Because weak-form cost ranges $R_C = C_{\max} - C_{\min}$ vary across switching regimes by over two orders of magnitude (e.g., `19.44` for `D->D` vs. `3190.32` for `A->E`), CP-07 optimizes dimensionless box-bounded parameters $(\tilde{\boldsymbol{\gamma}}, \tilde{\boldsymbol{\beta}}) \in [0, 2\pi]^{2p}$ via COBYLA and maps them zero-shot to any target instance via:

$$\gamma_{\mathrm{circuit}} = \frac{\tilde{\gamma}}{R_C}, \qquad \beta_{\mathrm{circuit}} = \frac{\tilde{\beta}}{\Delta_{\mathrm{total}}}.$$

In **H6 shared-policy selection** (CP-14.2 / CP-14.3), candidate pools contain all `N_train` individually optimized training parameter vectors plus one group-balanced Euclidean centroid, scored exhaustively on training instances only (`0` held-out leakage) with equal sequence-group weights and deterministic candidate tie-breaking.

---

## 6. Frozen Hardware Noise Model & Transpilation Architecture (CP-08, CP-10.3)

All Plan A (`CP-16A`) and Plan B (`CP-18`) multi-instance evaluations share one immutable hardware specification:
- **Calibration snapshot**: `configs/backend_snapshots/ibm_fez_calibration_cp10_20261219T154053Z.json` (`sha256: da9a3858...` raw / `8679a79a...` canonical; `noise_model_sha256: b66e897b813a46c3f46ca9a1d26f3a6ad9ca7db7d9c934329d211bdb0268c25a`).
- **Simulation backend**: `AerSimulator(method="density_matrix", enable_truncation=True)`.
- **Authoritative CP-10.3 physical layout**: `[140, 141, 142, 143, 144, 145, 136, 123, 124, 122]` with connected 6-, 8-, and 10-qubit prefixes (`transpiler_optimization_level = 1`, `seed_transpiler = 42`, dynamical decoupling and twirling disabled).

Mean physical compiled resources (Plan A and Plan B held-out circuits match identically per encoding and depth):
- `one_hot`: `(p=0/1/2)` mean CZ = `130 / 197 / 284`, mean depth = `343 / 443 / 601`
- `domain_wall`: `(p=0/1/2)` mean CZ = `55 / 120 / 337`, mean depth = `161 / 236 / 719`
- `binary_grover`: `(p=0/1/2)` mean CZ = `10 / 108 / 140`, mean depth = `23 / 182 / 270`

Note that `domain_wall` (`8Q`) uses fewer CZ gates than `one_hot` (`10Q`) at `p = 0, 1` (`55, 120` vs `130, 197`) but surpasses `one_hot` at `p = 2` (`337` CZ, depth `719` vs `284` CZ, depth `601`) due to decomposed multi-controlled `RX` synthesis and routing overhead.

---

## 7. Multi-Instance Benchmark Design & Nested Plan A / Plan B Structure (CP-13 – CP-14.3)

| Dataset / Plan Partition | Plan A | Plan B | Nesting & Non-Pooling Rule |
|---|---|---|---|
| **Dataset foundation** | Subset of CP-13 (`30 / 75` instances) | Full CP-13 (`75` instances = `25` sequences × `3` realizations) | Identical random seeds and instance IDs |
| **Training groups** | `5` (`A->A, D->B, D->E, E->A, E->D`, `15` instances) | `15` (all CP-13 train groups incl. `D->E, E->D`, `45` instances) | Plan A train $\subset$ Plan B train |
| **Held-out groups** | `5` (`A->D, A->E, B->B, B->C, D->D`, `15` instances) | `10` (adds `B->A, C->B, C->D, C->E, E->B`, `30` instances) | **Strictly nested (`df=4` vs `df=9`); NEVER pooled as `n=15`** |
| **CP-13 failure groups** | `D->E`, `E->D` strictly in training | `D->E`, `E->D` strictly in training | Absent from held-out in **both** plans |

Classical exact reference recovery in CP-13 / CP-13.1: `69/75 (92.0%)` overall whole-sequence (`39/45 = 86.7%` training; `30/30 = 100.0%` held-out), with all 6 errors occurring on `D->E` (`0/3`) and `E->D` (`0/3`).

---

## 8. Cross-Plan Level A Ideal Optimization & H6 Policy Selection (CP-15 vs. CP-17)

| Plan | Problems | Restarts | Actual / Max COBYLA Evals | H6 Evals | `workers=8` Wall Time | `p=1` H6 Outcome | `p=2` H6 Outcome |
|---|---:|---:|---:|---:|---:|---|---|
| **Plan A (CP-15)** | 90 | 360 | `23,834 / 72,000` | `1,440` (`16` cands/pair) | `104.574 s` | All 3 select `cp13_A_A_r0` (`beta_tilde ~ 0`, `J=0.333452`, `P*=0.04`) | `one_hot` & `domain_wall`: centroids (`J=0.227484`); `binary_grover`: `cp13_D_B_r1` (`J=0.135887`, `P*=0.098102`) |
| **Plan B (CP-17)** | 270 | 2,160 | `172,885 / 540,000` | `12,420` (`46` cands/pair) | `725.07 s` | All 3 select `cp13_A_A_r0` (`beta_tilde ~ 0`, `J=0.296289`, `P*=0.04`) | `one_hot` & `domain_wall`: centroids (`J=0.188939`, `P*=0.052525`); `binary_grover`: `cp13_A_C_r0` (`J=0.119110`, `P*=0.067752`) |

**Key structural finding**: Across heterogeneous dynamical regimes, `p = 1` offers insufficient expressivity for a single transferable policy to beat the uniform state (`beta_tilde = 0`), whereas `p = 2` enables transfer—with `binary_grover` achieving substantially lower training normalized cost (`J_train = 0.1359` Plan A / `0.1191` Plan B) than `one_hot` and `domain_wall` (`0.2275` / `0.1889`).

---

## 9. Cross-Plan Level B Held-Out Descriptive Synthesis (CP-16A/B vs. CP-18/18.1/19)

Held-out group-level descriptive means (`n = 5` Plan A groups, `5` Aer seeds × `2,048` shots; `n = 10` Plan B groups, `10` Aer seeds × `2,048` shots):

| Encoding | $p$ | Plan A CZ / Depth | Plan A $P(\mathrm{Feas})$ | Plan B $P(\mathrm{Feas})$ | Plan A $P^*$ | Plan B $P^*$ | Plan A $E[C\mid\mathcal{F}]$ | Plan B $E[C\mid\mathcal{F}]$ | Plan A $\widetilde{C}_{\mathrm{cond}}$ | Plan B $\widetilde{C}_{\mathrm{cond}}$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `one_hot` | 0 | 130 / 343 | `0.700098` | `0.697607` | `0.027813` | `0.027788` | `322.32` | `296.99` | `0.290228` | `0.272987` |
| `one_hot` | 1 | 197 / 443 | `0.603457` | `0.601724` | `0.023711` | `0.023872` | `325.26` | `298.06` | `0.291527` | `0.273416` |
| `one_hot` | 2 | 284 / 601 | `0.497168` | `0.499979` | `0.009733` | `0.012236` | `370.99` | `177.72` | `0.271372` | `0.190363` |
| `domain_wall` | 0 | 55 / 161 | `0.869824` | `0.866943` | `0.035879` | `0.034966` | `324.67` | `301.83` | `0.292579` | `0.276267` |
| `domain_wall` | 1 | 120 / 236 | `0.791270` | `0.785640` | `0.033398` | `0.032021` | `323.81` | `298.98` | `0.294309` | `0.275146` |
| `domain_wall` | 2 | 337 / 719 | `0.584160` | `0.584564` | `0.013757` | `0.016976` | `358.72` | `176.48` | `0.274708` | `0.191710` |
| `binary_grover` | 0 | 10 / 23 | `0.972754` | `0.971191` | `0.040313` | `0.038872` | `335.75` | `304.32` | `0.298000` | `0.278840` |
| `binary_grover` | 1 | 108 / 182 | `0.888066` | `0.890876` | `0.035430` | `0.035527` | `323.73` | `298.29` | `0.293689` | `0.275128` |
| `binary_grover` | 2 | 140 / 270 | `0.867578` | `0.873237` | `0.060716` | `0.050951` | `299.37` | `104.51` | `0.201705` | `0.131005` |

![Cross-Plan Held-Out Feasibility Separation](../results/cp20_scientific_synthesis/figures/cp20_cross_plan_feasibility_and_h2.png)

Notice two scale/policy features highlighted cleanly by the cross-plan table:
1. Feasibility probabilities match within `<= 0.006` across Plan A (`n=5`) and Plan B (`n=10`) at every `(encoding, depth)` cell because feasibility loss is governed primarily by circuit gate/relaxation channels rather than instance objective scale.
2. Mean raw conditional cost `E[C|F]` on Plan A (`370.99`, `358.72`, `299.37`) vs Plan B (`177.72`, `176.48`, `104.51`) differs sharply because Plan A's 5 held-out groups contain two huge-range regimes (`A->D` `3188.45`, `A->E` `3190.32` — `164x` larger than `D->D` `19.44`) comprising `40%` of Plan A held-out weight vs `20%` in Plan B, **and** Plan B's `CP-17` centroids outperform Plan A's `CP-15` centroids on the `p = 2` XY/domain-wall families.

![Depth vs Feasibility and Quality Trade-offs](../results/cp20_scientific_synthesis/figures/cp20_depth_vs_feasibility_and_quality.png)

---

## 10. Primary Confirmatory H2 Statistical Inference Across Plans (Keep Strictly Unpooled)

Using the `true_two_window_sequence_group` as inferential unit (`B = 2,000` cluster bootstrap resamples, `SeedSequence(2026142)`), two-sided paired Student $t$-tests with 6-test Holm–Bonferroni control reproduce unanimously across both plans:

| Contrast ($a - b$) | Depth | Plan A (`df=4`, `0/0/5`) $\bar{d}$ | Plan A $t$ | Plan A $p_{\mathrm{holm}}$ | Plan A Boot 95% CI | Plan B (`df=9`, `0/0/10`) $\bar{d}$ | Plan B $t$ | Plan B $p_{\mathrm{holm}}$ | Plan B Boot 95% CI | Both Sig.? |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|---:|
| `one_hot - domain_wall` | 1 | `-0.187812` | `-1284.99` | `1.3204e-11` | `[-0.188047, -0.187559]` | `-0.183916` | `-3370.45` | `5.4429e-28` | `[-0.184009, -0.183809]` | Yes |
| `one_hot - binary_grover` | 1 | `-0.284609` | `-204.17` | `1.3810e-08` | `[-0.286895, -0.282227]` | `-0.289152` | `-326.11` | `4.8809e-19` | `[-0.290588, -0.287363]` | Yes |
| `domain_wall - binary_grover` | 1 | `-0.096797` | `-66.44` | `9.2212e-07` | `[-0.099258, -0.094297]` | `-0.105236` | `-119.48` | `3.0698e-15` | `[-0.106669, -0.103480]` | Yes |
| `one_hot - domain_wall` | 2 | `-0.086992` | `-14.26` | `1.4050e-04` | `[-0.097858, -0.076803]` | `-0.084585` | `-27.41` | `5.5476e-10` | `[-0.090101, -0.078798]` | Yes |
| `one_hot - binary_grover` | 2 | `-0.370410` | `-245.35` | `8.2782e-09` | `[-0.373047, -0.367845]` | `-0.373258` | `-389.48` | `1.2340e-19` | `[-0.375186, -0.371561]` | Yes |
| `domain_wall - binary_grover` | 2 | `-0.283418` | `-61.17` | `9.2212e-07` | `[-0.291042, -0.275189]` | `-0.288674` | `-91.64` | `2.2237e-14` | `[-0.294882, -0.283082]` | Yes |

Secondary **Kendall's $W$** equals **`1.000000`** (`95%` cluster-bootstrap CI `[1.000000, 1.000000]`) at both `p = 1` and `p = 2` in both Plan A (`5` groups) and Plan B (`10` groups), establishing unanimous encoding rank concordance within the tested setup.

---

## 11. Solution Quality, Feasibility Decoupling & Resource Associations (H3, H4, H5 — Exploratory)

Per CP-16B.1, all `vs p=0` depth comparisons, $P^*$, conditional expectations, and resource correlations carry **zero confirmatory $p$-values**:
- **Depth trade-off (Plan B held-out)**: Moving from `p = 0 -> p = 2` reduces `P(Feas)` (`one_hot -0.1976`, `domain_wall -0.2824`, `binary_grover -0.0980`) while improving normalized conditional optimality gap (`one_hot -0.0826`, `domain_wall -0.0846`, `binary_grover -0.1478`). Only `binary_grover` raises optimum probability $P^*$ above the uniform `0.04` baseline (`+0.0121` to `0.05095`), whereas `one_hot` (`0.01224`) and `domain_wall` (`0.01698`) drop below `0.04` due to stronger feasibility dilution and lower ideal centroid $P^* = 0.0225$.
- **Feasibility–quality decoupling (H3)**: Comparing `binary_grover p=1` (`P_feas = 0.8909`, `norm_gap = 0.2751`) against `domain_wall p=2` (`P_feas = 0.5846`, `norm_gap = 0.1917`) proves feasibility retention alone never guarantees superior conditional energy.
- **Resource correlation (H4)**: Mean physical CZ count across the 9 Plan B strata exhibits `r = -0.8869` against mean `P(Feas)`. Because circuit architecture varies across encodings, this cross-strata correlation is observational only; physical mechanism requires the controlled ablations summarized next.

---

## 12. Physical Hardware Pilot vs. Matched Calibration & Noise Ablations (CP-10 – CP-12.2)

- **Physical pilot scope (`CP-10`)**: One `2,048`-shot-per-circuit (`18,432` total shots, `8` QPU seconds) `SamplerV2` job on `ibm_fez` `1.3.37` (`job_id = dcjahae3bgfs73doqkgg`) for the single anchor instance `B->D`.
- **Hardware vs. matched Aer (`CP-11 – CP-11.2`)**: Across `20,480` matched-calibration Aer shots vs. `2,048` QPU shots per circuit, `CP-11.2` resolved `3` legacy unpooled Wald-vs-Newcombe reporting contradictions using pooled score and Fisher exact tests across all `36` circuit-metric tests. Real hardware preserved the feasibility separation cleanly (`binary_grover_p2` `P_feas = 0.7563`, `P* = 0.0820` vs `one_hot_p2` `0.3418` / `0.0156`, `domain_wall_p2` `0.3223` / `0.0146`), while showing greater QPU-vs-Aer degradation on `domain_wall_p1/p2` (`domain_wall_p2` `0.3223` QPU vs `0.5731` matched Aer).
- **Controlled noise ablations (`CP-12 – CP-12.2`)**: Fixing `NoiseModel.from_backend(..., thermal_relaxation=False)` depolarizing-inflation confounding in `CP-12.1` established two mechanism rankings on `B->D`:
  1. For deep `p = 2` circuits, **two-qubit CZ error is the #1 driver** (`no_cz_error` gains `+0.1922` `one_hot`, `+0.1771` `domain_wall`, `+0.0832` `binary_grover`) and **thermal relaxation is #2** (`+0.0655`, `+0.0799`, `+0.0282`).
  2. For shallow `binary_grover_p0` (`10` CZ, depth `23`), **readout error dominates** (`+0.0224` vs `+0.0013` isolated thermal removal).
  3. Isolated `baseline` noise yields the smallest full `TVD_QPU` (`0.3444`, `0.3210`, `0.2282`) on all three `p = 2` circuits compared to any ablated channel subset; remaining QPU–Aer residual gaps reflect unmodeled physical effects (crosstalk, coherent calibration drift, leakage) not identified by additive simulation ablations.

![Single-Instance Pilot Aer vs Physical QPU](../results/cp20_scientific_synthesis/figures/cp20_pilot_aer_vs_qpu.png)

---

## 13. Consolidated Methodological Audits & Integrity Track Record

| Audit Checkpoint | Defect Identified | Resolution Enacted (Historical Artifacts Untouched) |
|---|---|---|
| **CP-11.1 / CP-11.2** | Unbounded sub-space normalization and 3 Wald-vs-Newcombe contradictions in `binary_grover_p0` / `p2` | Full-space Method A/B TVDs; explicit pooled score & Fisher exact tests across all 36 circuit metrics |
| **CP-12.1 / CP-12.2** | `NoiseModel(..., thermal_relaxation=False)` reallocated thermal infidelity to Pauli depolarizing rate | Exact `SuperOp` channel extraction holding residual `depol_error` fixed to `1e-15`; reconciled probability intervals |
| **CP-13.1** | Ambiguous marginal vs whole-sequence recovery metrics; unflagged `D->E`/`E->D` absence from held-out | Separated $R_m^{(0)}$, $R_m^{(1)}$, $A_0$, $A_1$; explicitly bounded held-out inference to realized groups |
| **CP-14.1 – CP-14.3** | Plan A/B layout mismatch, estimator definitions, and H6 evaluation counts (`1,440` / `12,420`) | Standardized canonical `[140..122]` layout, group-cluster bootstrap, and exact H6 candidate ledgers |
| **CP-16B.1** | Exploratory vs-`p=0` $p$-values mixed into reporting; 164x objective-scale `R_C` heterogeneity unflagged | Demoted all 42 non-H2 `p`-values to descriptive/exploratory; normalized equal-weight metrics |
| **CP-17.2** | Workbook/Atlas formula-precision and cross-sheet link checks | Independently verified 20-sheet baseline workbook & 44-diagram vector Circuit Atlas |
| **CP-18.1** | Pre-campaign 1-instance smoke test (`18` runs / `2,304` shots) & `16.20 s` uninstrumented overhead | Reconciled raw-count reconstruction (`<= 4.55e-13`), 675 QPY circuits, smoke test ledger, and commit `26761bb` |
| **CP-19** | Offline Plan B inference verification | From-scratch independent reconstruction matched to `<= 4.55e-13` |
| **CP-20** | Cross-plan integration & nested split discipline | Integrated 26-sheet workbook, 4 figures, claims register, and independent check (`<= 3.33e-16`) |

---

## 14. Master Scientific Claims Register

Complete verified machine-readable register in [`cp20_claims_register.json`](../results/cp20_scientific_synthesis/cp20_claims_register.json) and CSV:
- **Verified (Confirmatory)**: Binary Grover-style rank-one projector mixer > Domain-wall > One-hot XY for held-out noisy feasibility `P(Feas)` at `p = 1, 2` in both Plan A (`p_holm <= 1.405e-04`, `0/0/5`) and Plan B (`p_holm <= 5.548e-10`, `0/0/10`), conditional on evaluated synthetic Duffing splits, frozen policies, `[140..122]` layout, and `CP-10.3` Aer `density_matrix` noise.
- **Verified (Secondary Descriptive)**: Unanimous held-out group concordance `Kendall's W = 1.0000` at `p = 1, 2` in both plans.
- **Verified (Exploratory Only)**: Depth `p = 2` reduces normalized conditional optimality gap vs `p = 0, 1` (`-0.1478` binary, `-0.0846` domain-wall, `-0.0826` one-hot in Plan B) with zero confirmatory `p`-values.
- **Qualify**: `CP-19` CZ-feasibility `r = -0.8869` is observational across encodings (causal evidence comes from `CP-12.1` single-instance ablation); `CP-10` hardware validation covers only one `2,048`-shot `B->D` job (`dcjahae3bgfs73doqkgg`).
- **Rejected / Unsupported**: "Higher feasibility implies lower conditional cost/gap" (`binary_grover p=1` vs `domain_wall p=2`); "QAOA recovers `D->E`/`E->D` out-of-sample" (absent from held-out); "Quantum advantage over classical DP" (classical DP solves exact 25-state problems in microseconds).

---

## 15. Cross-Study Limitations & Boundary Conditions

1. Small fixed problem size (`M = 5`, `L = 2`, `25` feasible assignments, `gamma_s = 0.05`).
2. `D->E` and `E->D` (the 6 CP-13 classical errors) appear exclusively in training (`0` held-out instances).
3. Plan A (`5` groups) is strictly nested inside Plan B (`10` groups) and never pooled.
4. `R_C` spans `164x` across sequence groups, impacting unnormalized raw cost averages (`E[C|F]`).
5. Product-formula approximation (`trotter_steps=1`) is used for `one_hot` and `domain_wall` mixers vs. exact projector exponentiation for `binary_grover`.
6. Multi-instance Plan A and Plan B evaluations used `AerSimulator` `density_matrix` noise rather than multi-instance physical QPU execution.
7. `ibm_marrakesh` hardware validation was not conducted (`ibm_fez` single pilot `dcjahae3bgfs73doqkgg` only).

---

## 16. Resource Accounting Across the Program

| Stage | Scope | Evaluations / Shots | Measured Runtime / Usage |
|---|---|---|---|
| **CP-10 QPU Pilot** | 9 circuits (`B->D`), `ibm_fez` | `18,432` QPU shots (`2,048`/ckt) | `8` QPU sec (`0.118144` RU), job `dcjahae3bgfs73doqkgg` |
| **CP-11 – CP-12.1** | Matched validation + 9+4 ablations | `184,320` (CP-11) + `1,658,880` (CP-12) + `737,280` (CP-12.1) shots | Local Aer `density_matrix` (`10` seeds `2000..2009`) |
| **CP-15 (Plan A Opt)** | 90 problems, 360 restarts, H6 | `23,834` COBYLA + `1,440` H6 Statevector evals | `104.574 s` wall time (`8` workers) |
| **CP-16A (Plan A Aer)** | 270 circuits × 5 seeds | `1,350` runs, `2,764,800` Aer shots | `571.34 s` wall time |
| **CP-17 (Plan B Opt)** | 270 problems, 2,160 restarts, H6 | `172,885` COBYLA + `12,420` H6 + `135` `p=0` evals | `725.07 s` wall time (`8` workers) |
| **CP-18 / CP-18.1 (Plan B Aer)** | 675 circuits × 10 seeds + smoke test | `6,750` primary + `18` smoke runs (`13,826,304` total shots) | `4,107.47 s` primary + `16.20 s` setup/QPY overhead |

---

## 17. Deliverables Inventory & Integrated Workbook

- **Integrated Excel Workbook**: [`reports/Grover_vs_XY_Mixers_CP20_Integrated_Workbook.xlsx`](../reports/Grover_vs_XY_Mixers_CP20_Integrated_Workbook.xlsx) — preserves all `20` verified sheets from [`reports/cp17_2_verified/Grover_vs_XY_Mixers_Complete_Research_Results_verified.xlsx`](../reports/cp17_2_verified/Grover_vs_XY_Mixers_Complete_Research_Results_verified.xlsx) untouched and adds `6` CP-20 sheets:
  `CP20_CrossPlan_Matrix`, `CP20_HeldOut_Strata`, `CP20_H2_Holm_Separate`, `CP20_Claims_Register`, `CP20_Hardware_Pilot`, `CP20_Provenance_Index`.
- **Machine-readable synthesis outputs** ([`results/cp20_scientific_synthesis/`](../results/cp20_scientific_synthesis/)):
  `cp20_provenance_report.json`, `cp20_research_design_and_architecture.json`, `cp20_integrated_results_matrix.json`, `cp20_integrated_results_matrix.csv`, `cp20_cross_plan_h2_and_kendalls_w.json`, `cp20_claims_register.json`, `cp20_claims_register.csv`, `cp20_hardware_vs_simulation_summary.json`, `cp20_independent_reproducibility_audit.json`, `cp20_validation_report.json`, `cp20_artifact_checksums.json`.
- **Publication figures** ([`results/cp20_scientific_synthesis/figures/`](../results/cp20_scientific_synthesis/figures/)):
  `cp20_research_workflow_and_design.png`, `cp20_cross_plan_feasibility_and_h2.png`, `cp20_depth_vs_feasibility_and_quality.png`, `cp20_pilot_aer_vs_qpu.png`.

---

## 18. Publication-Readiness Checklist

- **Reproducibility & Archival**: All CP-00 through CP-20 outputs backed by SHA-256 manifests and offline pytest verification; zero fabricated external literature DOIs or citations.
- **Statistical Rigor**: Inferential units strictly respect sequence-group clustering (`df=4`, `df=9`), Plan A vs Plan B non-pooling, single Holm family discipline, and exploratory labeling of all non-H2 `p`-values.
- **Hardware & Simulation Separation**: Pilot QPU data (`18,432` shots, 1 instance) explicitly distinguished from multi-instance Aer campaigns (`2.76M` Plan A / `13.83M` Plan B shots).

---

## 19. Recommended Next Research Directions (Proposed Future Work)

1. **Multi-instance IBM QPU campaign (`Level C`)**: Execute a frozen-policy subset across representative low-`R_C` and high-`R_C` held-out sequence groups on `ibm_fez` (or next-generation IBM Heron hardware) with randomized error mitigation ablations (e.g., Pauli twirling / dynamical decoupling).
2. **Scaling beyond `M = 5, L = 2`**: Investigate crossover depth vs qubit overhead for `(M >= 8, L >= 3)` where compact binary state-preparation $U$ gate counts scale less favorably than local XY swaps.
3. **Out-of-sample hard-regime sampling**: Construct synthetic test suites including `D->E` / `E->D` equivalents and variable test-function regularization to evaluate QAOA robustness under regime ambiguity.

---

## 20. Offline Reproduction Commands

```powershell
$env:PYTHONPATH = "src"
python experiments/cp20_scientific_synthesis.py
python -m pytest tests/test_cp20_scientific_synthesis.py -v
```

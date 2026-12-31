# Supplementary Material — A Noise-Aware Comparison of Feasible-Subspace QAOA Mixers for Recurrent Model Identification

---

## S1. Complete Mathematical Definitions & Weak-Form Formulation

- **ODE System (`CP-01`)**: $\ddot{x}(t) + \delta\dot{x}(t) + \alpha_r x(t) + \beta_r x^3(t) = F\cos(\omega t)$ on $t \in [0, 20]$, interior switch at $t_s = 10.0$, $x(0) = 0.5$, $\dot{x}(0) = 0.0$, $\delta = 0.2$, $F = 2.5$, $\omega = 1.4$. Integrated piecewise using `scipy.integrate.solve_ivp(..., method="DOP853", rtol=1e-9, atol=1e-11)` on `1001` grid points per segment (`2001` global samples with shared boundary point).
- **Candidate Models (`M = 5`)**: `A: (0.2, 0.3)` (`soft_hardening`), `B: (1.0, 1.5)` (`moderate_hardening`), `C: (-1.0, 1.0)` (`bistable_double_well`), `D: (2.5, 3.5)` (`strong_hardening`), `E: (4.5, 0.4)` (`linear_dominated_stiff`).
- **Observations & Weak-Form Test Functions**: Position-only observations $y(t) = x(t) + \varepsilon(t)$, $\varepsilon \sim \mathcal{N}(0, 0.01^2)$. On each window $t \in \{1, 2\}$, $K = 8$ compact-support $L^2$-normalized polynomial bump functions $\phi_p(u) = (1 - u^2)^p$ ($p = 4$, `support_fraction = 0.45`, clamped to $u \in [-1, 1]$) vanish together with first and second derivatives at endpoints. Signed weak-form residuals integrate by parts using trapezoidal quadrature and aggregate as MSE $D_{t,m} = \frac{1}{K}\sum_{k=1}^K r_{t,m,k}^2$.
- **Discrete Objective (`CP-02`)**: $C(s_1, s_2) = D_{1,s_1} + D_{2,s_2} + \gamma_s\,\mathbf{1}(s_1 \neq s_2)$, $\gamma_s = 0.05$, $25$ feasible states. Solved classically via exact $O(LM^2)$ Bellman dynamic programming and cross-checked against 25-state exhaustive enumeration.

---

## S2. Encoding Conventions, Mixer Hamiltonians & Circuit Construction Details

This comparison evaluates three **architecturally distinct** feasible-subspace encodings (`one_hot`: `10` qubits, `domain_wall`: `8` qubits, `binary_grover`: `6` qubits) using a shared problem instance, shared `ibm_fez` calibration snapshot, fixed transpiler settings (`optimization_level=1`, `seed_transpiler=42`), fixed shot budget (`2,048` shots/circuit), and shared training/held-out instance partitions—without attempting to equalize qubit count, compiled CZ count, or physical depth across architectures. Qiskit orders register wires in **little-endian** (`w[0]` is least-significant bit of a codeword), whereas codewords below are written MSB-first (`b_{n-1}...b_0`, so logical left-most bit `j=0` sits on wire `w[n-1]`):

| Encoding | Qubits / Window ($n$) | Total Qubits ($L=2$) | Codewords `A, B, C, D, E` (MSB-first) | Invalid States | Local Spectral Width $\Delta_{\mathrm{local}}$ | Total Width $\Delta_{\mathrm{total}}$ |
|---|---:|---:|---|---:|---:|---:|
| `one_hot` | 5 | 10 | `10000, 01000, 00100, 00010, 00001` | 27 per window (`2^5 - 5`) | $2\sqrt{3} \approx 3.4641$ | $4\sqrt{3} \approx 6.9282$ |
| `domain_wall` | 4 | 8 | `0000, 1000, 1100, 1110, 1111` | 11 per window (`2^4 - 5`) | $2\sqrt{3} \approx 3.4641$ | $4\sqrt{3} \approx 6.9282$ |
| `binary_grover` | 3 | 6 | `000, 001, 010, 011, 100` | 3 per window (`101, 110, 111`) | $1.0$ | $2.0$ |

- **Initial States (`CP-03`)**: Canonical unitary `qiskit.circuit.library.StatePreparation` $U$ per window (no resets), retaining $U$ and $U^\dagger$.
- **Cost Unitaries (`CP-04`, `cost_layers.py`)**: Exact diagonal phases $\exp(-i\theta C(s_1, s_2))$ up to tracked omitted global phases:
  - `one_hot`: local `P(-theta*D[t,m])` + cross-window `CP(+theta*gamma_s)` (omitted constant $\gamma_s$).
  - `domain_wall`: telescoping `P(-theta*(D[t,j+1]-D[t,j]))` + `apply_domain_wall_switching_interaction` `P` & bilinear `CP` (omitted $\sum_t D_{t,0}$).
  - `binary_grover`: 5-state boolean polynomial `P` + `CP` + 64-pair XOR-uncomputed `mcphase(+theta*gamma_s)` equality oracle (omitted $\sum_t D_{t,A} + \gamma_s$). If $\theta_{\mathrm{qaoa}} = 0.0$, cost layer returns empty circuit (explaining $140$ CZ vs $208$ CZ when $\tilde{\gamma}_2 = 0$).
- **Mixers (`CP-05`, `mixers.py`)**:
  - `one_hot`: Nearest-neighbor XY path Hamiltonian implemented via **first-order even–odd product formula** (`trotter_steps=1`) with `XXPlusYYGate(2*beta)` on pairs `(0,1),(2,3)` then `(1,2),(3,4)` per window.
  - `domain_wall`: Adjacent path transitions implemented via **first-order even–odd product formula** (`trotter_steps=1`) using 1-controlled `RX(2*beta)` at endpoints `(0,1),(3,4)` and `X`-conjugated 2-controlled `mcrx(2*beta)` on `(1,2),(2,3)`.
  - `binary_grover`: Exact per-window **rank-one Grover-style projector mixer** $U e^{-i\beta |000\rangle\langle 000|} U^\dagger$ implemented via $U^\dagger \rightarrow X^{\otimes 3} \rightarrow \mathrm{mcphase}(-\beta) \rightarrow X^{\otimes 3} \rightarrow U$ (zero Trotter approximation error; strictly distinct from Grover amplitude amplification, and distinct from **Choi, Lee, & Ryu (2026)** [`DOI:10.1088/2058-9565/aebe5e`, `arXiv:2606.11530`] because both windows share one scalar angle $\beta_l = \tilde{\beta}_l/2.0$ rather than independent subsystem angles $\beta^{(1)}, \beta^{(2)}$; sampled with at best quadratic enhancement bound per **Xie et al. (2025)** [`Phys. Rev. A 111, 012401`, `DOI:10.1103/PhysRevA.111.012401`, `arXiv:2405.03173`]).

---

## S3. Optimization Settings & Frozen Shared Policies (`CP-15` Plan A vs. `CP-17` Plan B)

Fixed COBYLA bounds $(\tilde{\boldsymbol{\gamma}}, \tilde{\boldsymbol{\beta}}) \in [0, 2\pi]^{2p}$, `max_evaluations = 250`, `rhobeg = 0.5`, `tol = 1e-4`, `trotter_steps = 1`, deterministic restarts seeded by `SeedSequence([seed, p])` (`4` restarts/problem Plan A; `8` restarts/problem Plan B; `seed = 42` on `B->D_r0`, `42 + 100 * instance_index` otherwise). **H6 selection** scores `N_train + 1` candidates (instance optima + 1 group-balanced Euclidean centroid) across training instances only (`0` held-out access):

| Plan / Ckpt | Policy Key | Winning Candidate | Type | Frozen $\tilde{\boldsymbol{\gamma}}$ | Frozen $\tilde{\boldsymbol{\beta}}$ | $J_{\mathrm{train}}$ | $P^\star_{\mathrm{train}}$ |
|---|---|---|---|---|---|---:|---:|
| Plan A (`CP-15`) | `one_hot_p1` | `one_hot_p1_cand_01_cp13_A_A_r0` | instance | `[6.283135307179586]` | `[1.2793056948401168e-20]` | `0.333452` | `0.040000` |
| Plan A (`CP-15`) | `one_hot_p2` | `one_hot_p2_cand_00_centroid` | centroid | `[4.988383, 2.218792]` | `[4.218623, 6.108652]` | `0.227484` | `0.040250` |
| Plan A (`CP-15`) | `domain_wall_p1` | `domain_wall_p1_cand_01_cp13_A_A_r0` | instance | `[5.783185307179586]` | `[0.0]` | `0.333452` | `0.040000` |
| Plan A (`CP-15`) | `domain_wall_p2` | `domain_wall_p2_cand_00_centroid` | centroid | `[4.988381, 2.218770]` | `[4.218630, 6.108656]` | `0.227485` | `0.040250` |
| Plan A (`CP-15`) | `binary_grover_p1` | `binary_grover_p1_cand_01_cp13_A_A_r0` | instance | `[5.783185307179586]` | `[3.3443599229673008e-18]` | `0.333452` | `0.040000` |
| Plan A (`CP-15`) | `binary_grover_p2` | `binary_grover_p2_cand_05_cp13_D_B_r1` | instance | `[2.401554, 0.0]` | `[5.785348, 4.218443]` | `0.135887` | `0.098102` |
| Plan B (`CP-17`) | `one_hot_p1` | `one_hot_p1_cand_01_cp13_A_A_r0` | instance | `[6.283135307179586]` | `[1.2793056948401168e-20]` | `0.296289` | `0.040000` |
| Plan B (`CP-17`) | `one_hot_p2` | `one_hot_p2_cand_00_centroid` | centroid | `[4.014649999514992, 1.6786347676922087]` | `[4.754658525140152, 6.091023821274478]` | `0.188939` | `0.052525` |
| Plan B (`CP-17`) | `domain_wall_p1` | `domain_wall_p1_cand_01_cp13_A_A_r0` | instance | `[5.783185307179586]` | `[0.0]` | `0.296289` | `0.040000` |
| Plan B (`CP-17`) | `domain_wall_p2` | `domain_wall_p2_cand_00_centroid` | centroid | `[4.014693347474712, 1.6787026937721279]` | `[4.754665725880586, 6.091021079861226]` | `0.188939` | `0.052525` |
| Plan B (`CP-17`) | `binary_grover_p1` | `binary_grover_p1_cand_01_cp13_A_A_r0` | instance | `[5.783185307179586]` | `[3.3443599229673008e-18]` | `0.296289` | `0.040000` |
| Plan B (`CP-17`) | `binary_grover_p2` | `binary_grover_p2_cand_07_cp13_A_C_r0` | instance | `[1.3503883193854387, 0.0]` | `[4.634759958772582, 5.542886206601758]` | `0.119110` | `0.067752` |

*(Full 16-digit floating-point Plan A centroids reside in [`results/cp15_plan_a_level_a/cp15_selected_shared_policies.json`](../../results/cp15_plan_a_level_a/cp15_selected_shared_policies.json). Complete per-policy physical angles and layer gate counts reside in [`cp21_policy_activity_table.json`](cp21_policy_activity_table.json).)*

### S3b. Frozen Policy Physical Angles & Degenerate Layer Activity (`B->D` Anchor, $R_C = 36.43868003116026$)

Using `normalized_to_circuit_angles()` ($\gamma_l = \tilde{\gamma}_l / R_C$ where $R_C = \max C - \min C$, and $\beta_l = \tilde{\beta}_l / \Delta_{\mathrm{total}}$ with $\Delta_{\mathrm{total}} = 4\sqrt{3}$ for XY/domain-wall and $2.0$ for binary):

1. **All six $p=1$ frozen policies collapse onto non-mixing diagonal evolution ($U_M(\beta_1) \approx I$)**:
   Because $\langle \psi_0 | H_C | \psi_0 \rangle = J_{\mathrm{unif}}$ commutes diagonally with Z-basis measurements, small COBYLA steps at $p=1$ either hit exact `0.0` (`domain_wall`: $\tilde{\beta}_1 = 0.0 \implies$ `0` mixer gates emitted, `layer_gate_counts=[(20, 0)]`, `120` CZ) or tiny positive boundary residuals (`one_hot`: $\tilde{\beta}_1 \approx 1.28\times 10^{-20}$, $\beta_1 \approx 1.85\times 10^{-21}$, `layer_gate_counts=[(15, 8)]`, `197` CZ; `binary_grover`: $\tilde{\beta}_1 \approx 3.34\times 10^{-18}$, $\beta_1 \approx 1.67\times 10^{-18}$, `layer_gate_counts=[(21, 18)]`, `108` CZ). Since `mixers.py` skips gate emission only on strict `beta == 0.0`, `one_hot` and `binary_grover` execute full noisy mixer gates physically while remaining unitarily indistinguishable from $p=0$ ($P^\star_{\mathrm{ideal}} = 0.040000$).
2. **Plan A & Plan B `binary_grover` $p=2$ collapse onto effective unitary depth $p_{\mathrm{eff}} = 1$ ($\tilde{\gamma}_2 = 0.0$ exact)**:
   Both `binary_grover_p2_cand_05_cp13_D_B_r1` (Plan A: $\tilde{\gamma}=[2.401554, 0.0]$, $\tilde{\beta}=[5.785348, 4.218443]$) and `binary_grover_p2_cand_07_cp13_A_C_r0` (Plan B: $\tilde{\gamma}=[1.3503883193854387, 0.0]$, $\tilde{\beta}=[4.634759958772582, 5.542886206601758]$, physical $\gamma=[0.03705919968096167, 0.0]$, $\beta=[2.317379979386291, 2.771443103300879]$) select exact $\gamma_2 = 0.0$. Because $U_C(0) = I$ emits `0` layer-2 cost gates (`layer_gate_counts=[(21, 18), (0, 18)]`), the two exact rank-one projector mixers commute and combine unitarily into $U_M(\beta_1 + \beta_2) U_C(\gamma_1) |\psi_0\rangle$ while still compiling two physical mixer blocks (`140` CZ vs `208` CZ when $\gamma_2 \neq 0$, `p_eff = 1`). Plan A and Plan B `one_hot_p2` (`[(15,8),(15,8)]`) and `domain_wall_p2` (`[(20,20),(20,20)]`) remain fully non-degenerate ($p_{\mathrm{eff}} = 2$).

---

## S4. CP-13 Dataset Splits & Classical DP Reference Failures

- **Plan B Training (`15` groups, `45` instances)**: `A->A`, `A->B`, `A->C`, `B->D` (anchor), `B->E`, `C->A`, `C->C`, `D->A`, `D->B`, `D->C`, `D->E`, `E->A`, `E->C`, `E->D`, `E->E`. **Plan A Training (`5` groups, `15` instances)**: `A->A`, `D->B`, `D->E`, `E->A`, `E->D`.
- **Plan B Held-Out (`10` groups, `30` instances)**: `A->D`, `A->E`, `B->A`, `B->B`, `B->C`, `C->B`, `C->D`, `C->E`, `D->D`, `E->B`. **Plan A Held-Out (`5` groups, `15` instances, nested)**: `A->D`, `A->E`, `B->B`, `B->C`, `D->D`.
- **All 6 Classical DP Reference Misclassifications (strictly in training, `0` held-out errors)**:
  `cp13_D_E_r0` (`D->E -> D->D`, min cost `0.0416`), `cp13_D_E_r1` (`-> D->D`, `0.0421`), `cp13_D_E_r2` (`-> D->D`, `0.0420`), `cp13_E_D_r0` (`E->D -> E->E`, `0.0316`), `cp13_E_D_r1` (`-> E->E`, `0.0302`), `cp13_E_D_r2` (`-> E->E`, `0.0294`).

---

## S5. Complete Plan A Raw Group-Level Paired Differences (`n = 5` Groups, `30` Rows)

Derived directly from [`cp16b_h2_primary_comparisons.json`](../../results/cp16b_plan_a_held_out_inference/cp16b_h2_primary_comparisons.json) and [`cp21_group_paired_differences.json`](cp21_group_paired_differences.json):

| Comparison ID | Depth $p$ | Group | $P_{\mathrm{feas}}(a)$ | $P_{\mathrm{feas}}(b)$ | Paired Diff ($a - b$) |
|---|---:|---|---:|---:|---:|
| `p1__one_hot_minus_domain_wall` | 1 | `A->D` | `0.60341797` | `0.79101563` | `-0.18759766` |
| `p1__one_hot_minus_domain_wall` | 1 | `A->E` | `0.60341797` | `0.79082031` | `-0.18740234` |
| `p1__one_hot_minus_domain_wall` | 1 | `B->B` | `0.60351563` | `0.79130859` | `-0.18779297` |
| `p1__one_hot_minus_domain_wall` | 1 | `B->C` | `0.60341797` | `0.79160156` | `-0.18818359` |
| `p1__one_hot_minus_domain_wall` | 1 | `D->D` | `0.60351563` | `0.79160156` | `-0.18808594` |
| `p1__one_hot_minus_binary_grover` | 1 | `A->D` | `0.60341797` | `0.89023438` | `-0.28681641` |
| `p1__one_hot_minus_binary_grover` | 1 | `A->E` | `0.60341797` | `0.89042969` | `-0.28701172` |
| `p1__one_hot_minus_binary_grover` | 1 | `B->B` | `0.60351563` | `0.88496094` | `-0.28144531` |
| `p1__one_hot_minus_binary_grover` | 1 | `B->C` | `0.60341797` | `0.89023438` | `-0.28681641` |
| `p1__one_hot_minus_binary_grover` | 1 | `D->D` | `0.60351563` | `0.88447266` | `-0.28095703` |
| `p1__domain_wall_minus_binary_grover` | 1 | `A->D` | `0.79101563` | `0.89023438` | `-0.09921875` |
| `p1__domain_wall_minus_binary_grover` | 1 | `A->E` | `0.79082031` | `0.89042969` | `-0.09960938` |
| `p1__domain_wall_minus_binary_grover` | 1 | `B->B` | `0.79130859` | `0.88496094` | `-0.09365234` |
| `p1__domain_wall_minus_binary_grover` | 1 | `B->C` | `0.79160156` | `0.89023438` | `-0.09863281` |
| `p1__domain_wall_minus_binary_grover` | 1 | `D->D` | `0.79160156` | `0.88447266` | `-0.09287109` |
| `p2__one_hot_minus_domain_wall` | 2 | `A->D` | `0.49599609` | `0.59593099` | `-0.09993490` |
| `p2__one_hot_minus_domain_wall` | 2 | `A->E` | `0.49537760` | `0.59651693` | `-0.10113932` |
| `p2__one_hot_minus_domain_wall` | 2 | `B->B` | `0.49847005` | `0.57353516` | `-0.07506510` |
| `p2__one_hot_minus_domain_wall` | 2 | `B->C` | `0.49602865` | `0.58317057` | `-0.08714193` |
| `p2__one_hot_minus_domain_wall` | 2 | `D->D` | `0.49996745` | `0.57164714` | `-0.07167969` |
| `p2__one_hot_minus_binary_grover` | 2 | `A->D` | `0.49599609` | `0.86904297` | `-0.37304688` |
| `p2__one_hot_minus_binary_grover` | 2 | `A->E` | `0.49537760` | `0.86914063` | `-0.37376302` |
| `p2__one_hot_minus_binary_grover` | 2 | `B->B` | `0.49847005` | `0.86546224` | `-0.36699219` |
| `p2__one_hot_minus_binary_grover` | 2 | `B->C` | `0.49602865` | `0.86764323` | `-0.37161458` |
| `p2__one_hot_minus_binary_grover` | 2 | `D->D` | `0.49996745` | `0.86660156` | `-0.36663411` |
| `p2__domain_wall_minus_binary_grover` | 2 | `A->D` | `0.59593099` | `0.86904297` | `-0.27311198` |
| `p2__domain_wall_minus_binary_grover` | 2 | `A->E` | `0.59651693` | `0.86914063` | `-0.27262370` |
| `p2__domain_wall_minus_binary_grover` | 2 | `B->B` | `0.57353516` | `0.86546224` | `-0.29192708` |
| `p2__domain_wall_minus_binary_grover` | 2 | `B->C` | `0.58317057` | `0.86764323` | `-0.28447266` |
| `p2__domain_wall_minus_binary_grover` | 2 | `D->D` | `0.57164714` | `0.86660156` | `-0.29495443` |

---

## S6. Complete Plan B Raw Group-Level Paired Differences (`n = 10` Groups, `60` Rows)

Derived directly from [`cp19_held_out_group_metrics.csv`](../../results/cp19_plan_b_held_out_inference/cp19_held_out_group_metrics.csv) and verified against [`cp19_h2_primary_comparisons.json`](../../results/cp19_plan_b_held_out_inference/cp19_h2_primary_comparisons.json) (`max diff <= 1e-13`; full floats in [`cp21_group_paired_differences.json`](cp21_group_paired_differences.json)):

| Group | $p=1$ `OH-DW` | $p=1$ `OH-Bin` | $p=1$ `DW-Bin` | $p=2$ `OH-DW` | $p=2$ `OH-Bin` | $p=2$ `DW-Bin` |
|---|---:|---:|---:|---:|---:|---:|
| `A->D` | `-0.18383789` | `-0.29082031` | `-0.10698242` | `-0.08987630` | `-0.36958008` | `-0.27970378` |
| `A->E` | `-0.18374023` | `-0.29086914` | `-0.10712891` | `-0.08971354` | `-0.36946615` | `-0.27975260` |
| `B->A` | `-0.18403320` | `-0.29013672` | `-0.10610352` | `-0.07179362` | `-0.37063802` | `-0.29884440` |
| `B->B` | `-0.18413086` | `-0.28546549` | `-0.10133464` | `-0.07179362` | `-0.37827148` | `-0.30647786` |
| `B->C` | `-0.18403320` | `-0.29047852` | `-0.10644531` | `-0.07094727` | `-0.37133789` | `-0.30039062` |
| `C->B` | `-0.18403320` | `-0.29082031` | `-0.10678711` | `-0.09314779` | `-0.37685547` | `-0.28370768` |
| `C->D` | `-0.18393555` | `-0.29147135` | `-0.10753581` | `-0.09479167` | `-0.37522786` | `-0.28043620` |
| `C->E` | `-0.18388672` | `-0.29150391` | `-0.10761719` | `-0.09435221` | `-0.37470703` | `-0.28035482` |
| `D->D` | `-0.18398438` | `-0.28525391` | `-0.10126953` | `-0.08185221` | `-0.37298177` | `-0.29112956` |
| `E->B` | `-0.18354492` | `-0.28470052` | `-0.10115560` | `-0.08758138` | `-0.37351888` | `-0.28593750` |

---

## S7. Secondary & Exploratory Disclaimers, Noise Ablations & Pilot Reference

- **Secondary Kendall's $W$**: Both Plan A (`5` raters) and Plan B (`10` raters) obtain $W = 1.000000$, bootstrap 95% CI `[1.000000, 1.000000]`, tie correction `0.0`, ranks `(binary=1.0, domain_wall=2.0, one_hot=3.0)` at both $p=1$ and $p=2$.
- **Exploratory Depth Deltas (Plan B $p=2 - p=0$, zero confirmatory $p$-values)**:
  - $\Delta P(\mathrm{Feas})$: `one_hot -0.197629 [-0.199408, -0.195801]`, `domain_wall -0.282380 [-0.287816, -0.277326]`, `binary_grover -0.097954 [-0.099077, -0.096653]`.
  - $\Delta \widetilde{C}_{\mathrm{cond}}$: `one_hot -0.082624 [-0.095154, -0.067847]`, `domain_wall -0.084557 [-0.099609, -0.066097]`, `binary_grover -0.147835 [-0.155889, -0.136962]`.
  - $\Delta P^\star$: `binary_grover +0.012078 [+0.007998, +0.016903]`, `one_hot -0.015552 [-0.021890, -0.008873]`, `domain_wall -0.017990 [-0.024950, -0.010965]`.
- **CP-12.1 Isolated Noise Ablation (`B->D`, `20,480` shots/variant)**: Leave-one-out $\Delta P(\mathrm{Feas})$ relative to `baseline` (`no_cz_error` / `no_thermal_relaxation` / `no_readout_error` / `no_1q_error`):
  - `one_hot_p2`: `+0.192187 / +0.065479 / +0.051318 / +0.040723`
  - `domain_wall_p2`: `+0.177148 / +0.079883 / +0.032764 / +0.032178`
  - `binary_grover_p2`: `+0.083154 / +0.028174 / +0.016553 / +0.018408`
  - `binary_grover_p0`: `+0.003809 / +0.001318 / +0.022363 / +0.000879`

---

## S8. Reproducibility & Immutable Provenance Index

Large raw count datasets remain in their immutable committed locations (`data/multi_instance_cp13/dataset_arrays.npz` `1008854d...`, `results/cp10_compiled_circuits_20261219T154053Z_layout_cp10_3.qpy` `002d8e03...`, `results/cp18_plan_b_aer/cp18_compiled_circuits_675.qpy` `aaf9e1ec...`, `results/cp18_plan_b_aer/cp18_per_seed_raw_counts_6750.json`, `results/cp10_qpu_hardware_results.json` `ac95265c...`). Offline verification:

```powershell
$env:PYTHONPATH = "src"
python experiments/cp20_scientific_synthesis.py
python experiments/cp21_generate_manuscript_artifacts.py
python -m pytest tests/test_cp20_scientific_synthesis.py tests/test_cp21_manuscript_artifacts.py -v
```

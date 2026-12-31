# A Noise-Aware Comparison of Feasible-Subspace QAOA Mixers for Recurrent Model Identification

*(Full Research Manuscript Draft — CP-21; Historical Repository Title: "Grover versus XY Mixers for Recurrent Model Identification: A Noise-Aware QAOA Benchmark")*

---

## 1. Abstract

Constrained combinatorial optimization arises naturally when identifying switching dynamical regimes from noisy time-series observations. Under hardware noise on superconducting processors, penalty-free constraint-preserving Quantum Approximate Optimization Algorithm (QAOA) architectures offer an alternative to soft quadratic penalties, yet their compilation overhead, feasible-subspace retention, and out-of-sample generalization trade-offs remain insufficiently characterized under matched device-calibrated noise. We present a controlled, noise-aware benchmark comparing three constraint-preserving discrete QAOA encodings—one-hot encoding with a first-order even–odd XY path mixer (`10` logical qubits), domain-wall encoding with a first-order even–odd conditional-`RX` path mixer (`8` logical qubits), and compact binary encoding with a per-window rank-one Grover-style projector mixer (`6` logical qubits, distinct from Grover search)—applied to weak-form model selection in two-window switching Duffing oscillators ($M=5$ candidate models, $L=2$ windows, `25` feasible assignments). All circuits share dimensionless zero-shot policies optimized noiselessly (`Statevector` COBYLA) on disjoint training sequence groups and evaluated under a frozen `ibm_fez` (`v1.3.37`) calibration-derived `AerSimulator` density-matrix noise model on a fixed 10-qubit physical layout (`[140, 141, 142, 143, 144, 145, 136, 123, 124, 122]`). Evaluated separately on two nested held-out partitions—Plan A ($n=5$ sequence groups, `df=4`, `5` Aer seeds) and Plan B ($n=10$ sequence groups, `df=9`, `10` Aer seeds, strictly containing Plan A's held-out groups without sample pooling)—all six preregistered pairwise contrasts confirm the feasibility ordering `binary_grover > domain_wall > one_hot` at depths $p \in \{1,2\}$ under 6-test Holm–Bonferroni control (`p_holm <= 1.4050e-04` in Plan A; `p_holm <= 5.5476e-10` in Plan B; unanimous Kendall's $W=1.0000$). At $p=2$, binary rank-one projector circuits require fewer compiled two-qubit CZ gates (`140` vs `284` one-hot and `337` domain-wall, aided by $\tilde{\gamma}_2 = 0$ in the frozen zero-shot policy) and retain `P(Feas) = 0.8732` versus `0.5846` (domain-wall) and `0.5000` (one-hot) on held-out Plan B. Crucially, conditional solution quality decouples from feasibility (`H3`): `binary_grover` at $p=1$ achieves higher feasibility (`0.8909` vs `0.5846`) yet worse normalized conditional optimality gap (`0.2751` vs `0.1917`) than `domain_wall` at $p=2$, while $p=1$ shared-policy selection collapses toward zero mixer rotation ($\tilde{\beta}_1 \le 3.34\times 10^{-18}$). A single-instance `B->D` physical QPU pilot on `ibm_fez` (`18,432` total shots, `8` QPU seconds) qualitatively preserves feasibility ordering (`0.7563` binary vs `0.3418` one-hot and `0.3223` domain-wall at $p=2$), while exact classical $O(LM^2)$ dynamic programming solves all `25`-state instances in microseconds (`69/75 = 92.0%` dataset recovery; `0` held-out classical failures). Our results isolate two-qubit gate error and thermal relaxation as the dominant `p=2` feasibility bottlenecks in this noise-aware benchmark while delineating strict scope boundaries against generalization to larger systems or claims of quantum advantage.

---

## 2. Keywords

Quantum Approximate Optimization Algorithm; constraint-preserving mixers; one-hot XY mixer; domain-wall encoding; rank-one Grover-style projector mixer; switching Duffing oscillator; weak-form system identification; device-calibrated noise benchmarking.

---

## 3. Introduction

Discrete regime identification from noisy continuous-time observations is a canonical inverse problem in nonlinear science and engineering [Kovacic2011Duffing, Brunton2016SINDy]. When governing dynamics switch across piecewise-constant physical parameter regimes without velocity measurements, weak-form integral projections suppress derivative noise amplification [Reinbold2020WeakPDE, Messenger2021WeakSINDyODE] and cast finite-library window assignment as a structured discrete optimization problem with exact classical dynamic programming solutions of complexity $O(LM^2)$ [Bellman1957DP]. Although classical dynamic programming renders small-scale two-window identification trivial to solve exactly, this structured cardinality-constrained discrete problem provides a physically grounded, well-characterized testbed for studying how quantum circuit encodings behave under hardware-calibrated noise.

The Quantum Approximate Optimization Algorithm (QAOA) [Farhi2014QAOA] and its constraint-preserving generalization, the Quantum Alternating Operator Ansatz [Hadfield2019Alternating], enforce one-model-per-window cardinality constraints either via quadratic QUBO penalties or directly by restricting quantum state preparation and unitary mixing operators to the feasible subspace $\mathcal{F}$. Penalty-based encodings introduce distorted energy landscapes and extra interactions, whereas constraint-preserving mixers trade reduced penalty overhead for structured state-preparation circuits, controlled rotations, or multi-qubit interactions [Wang2020XYMixers, Chancellor2019DomainWall, Bartschi2020GroverMixers]. Under noisy intermediate-scale quantum (NISQ) hardware connectivity and decoherence, qubit count alone rarely predicts performance: hardware routing on planar or heavy-hex graphs, two-qubit entangling gate counts, multi-controlled gate decompositions, thermal relaxation, and measurement error jointly determine whether probability mass remains inside $\mathcal{F}$ and concentrates on low-cost states [Harrigan2021PlanarQAOA, StilckFranca2021Limitations, Weidenfeller2022ScalingQAOA, Pelofske2024HeavyHex].

In this work, we conduct a preregistered, strictly audited, noise-aware empirical comparison across three distinct constraint-preserving QAOA architectures applied to recurrent two-window ($L=2$), five-model ($M=5$) switching-Duffing identification: (1) a 10-qubit one-hot encoding with a nearest-neighbor XY path mixer [Wang2020XYMixers], (2) an 8-qubit domain-wall encoding with a conditional-`RX` path mixer [Chancellor2019DomainWall], and (3) a 6-qubit compact binary encoding equipped with a per-window rank-one Grover-style projector mixer [Bartschi2020GroverMixers] (emphatically distinct from unordered Grover amplitude-amplification search). Evaluating frozen zero-shot parameter policies across nested training/held-out sequence-group splits under an immutable `ibm_fez` calibration-derived density-matrix noise model—complemented by a single-instance physical `ibm_fez` pilot and isolated channel ablations—we quantify the competing trade-offs among qubit compression, compiled circuit complexity, subspace feasibility preservation, and conditional solution quality.

---

## 4. Related Work

Foundational QAOA [Farhi2014QAOA] mixes computational basis states via single-qubit $X$ rotations that violate discrete one-of-$M$ constraints. Hadfield et al. [Hadfield2019Alternating] formalized feasible-subspace alternating ansätze built on symmetry-preserving mixers and valid initial states. For one-hot cardinality constraints ($M$ qubits per block, Hamming weight 1), deterministic Dicke/$W$-state preparation [Bartschi2019Dicke] and excitation-preserving XY Hamiltonians were characterized analytically and numerically by Wang et al. [Wang2020XYMixers] and benchmarked across ring versus complete connectivity by Cook, Eidenbenz, and Bärtschi [Cook2020kVertexCover]. Because XY pair terms do not mutually commute along a path or ring, gate-based circuits generally approximate continuous evolution via Trotterized product formulas unless compiled into specialized matchgate blocks.

To reduce qubit overhead from $M$ to $M-1$ per variable while retaining two-body constraint penalties, Chancellor [Chancellor2019DomainWall] introduced domain-wall encodings, subsequently analyzed theoretically and experimentally in quantum annealing by Chen, Stollenwerk, and Chancellor [Chen2021DomainWallQA] and Berwald, Chancellor, and Dridi [Berwald2023DomainWall], alongside broader discrete-level encoding analyses [Sawaya2020DLevel]. However, gate-model QAOA transitions shifting a domain wall require multi-qubit controlled rotations across adjacent wall boundaries, whose decomposed native CZ/CX cost on sparse heavy-hex topologies has received limited head-to-head noise comparison against one-hot XY mixers.

Compacting further to $\lceil \log_2 M \rceil$ qubits per window leaves unused invalid basis states ($3$ per $3$-qubit block for $M=5$). Bärtschi and Eidenbenz [Bartschi2020GroverMixers] introduced Grover-Mixer QAOA (`GM-QAOA`), shifting structural complexity into an equal-superposition preparation unitary $U$ and executing exact rank-one projector mixing $U e^{-i\beta |0\cdots 0\rangle\langle 0\cdots 0|} U^\dagger$ without Hamiltonian Trotterization errors; related threshold and performance-bound analyses were developed by Golden et al. [Golden2021ThresholdQAOA] and Xie et al. [Xie2024GroverBound]. Recently, Choi, Lee, and Ryu [Choi2026LocallyActing] studied locally acting Grover mixers applied independently to disjoint subsystems against partitioned XY-ring mixers to mitigate global multi-controlled gate depth.

In nonlinear system identification, SINDy [Brunton2016SINDy] and its weak-form extensions [Reinbold2020WeakPDE, Messenger2021WeakSINDyODE, Messenger2021WeakSINDyPDE] replace noisy numerical differentiation with inner products against compact-support polynomial bump test functions $\phi_p(u)=(1-u^2)^p$, making finite-candidate Duffing model selection robust to observation noise. Meanwhile, hardware QAOA benchmarking on planar and heavy-hex superconducting chips [Harrigan2021PlanarQAOA, Weidenfeller2022ScalingQAOA, Pelofske2024HeavyHex] and theoretical noise limits [StilckFranca2021Limitations] establish that routing SWAP overhead and two-qubit gate errors rapidly erode algorithmic signal with circuit depth. No prior peer-reviewed study identified in our literature review compares all three encodings (one-hot XY, domain-wall conditional-`RX`, and binary rank-one projector) under matched heavy-hex calibration noise, zero-shot multi-instance sequence transfer, isolated noise-channel ablations, and preregistered sequence-group inferential controls on switching dynamical model selection.

---

## 5. Research Contributions

1. **Matched three-way noise-aware benchmark**: We implement and verify unit-tested Qiskit circuits and end-to-end benchmarks for 10-qubit one-hot XY (`trotter_steps=1`), 8-qubit domain-wall conditional-`RX` (`trotter_steps=1`), and 6-qubit binary rank-one projector QAOA on a unified weak-form switching-Duffing selection objective.
2. **Statistically controlled out-of-sample evaluation (`df=4` Plan A; `df=9` Plan B)**: Using preregistered sequence-group experimental units (avoiding realization/seed pseudoreplication), Holm–Bonferroni 6-contrast control, and strict train/held-out separation, we establish highly consistent feasible-subspace ordering (`binary_grover > domain_wall > one_hot`) under frozen `ibm_fez` density-matrix noise, while strictly keeping the nested Plan A and Plan B held-out cohorts unpooled.
3. **Mechanistic decomposition of feasibility vs. conditional solution quality**: We document two critical physical and variational phenomena: (i) decoupling between feasibility survival and conditional objective optimality (`H3`), and (ii) compiled CZ inversion at $p=2$ where `domain_wall` (`337` CZ) exceeds `one_hot` (`284` CZ), while isolated `SuperOp` noise ablation (`CP-12.1`) proves CZ depolarizing error (#1) and thermal relaxation (#2) drive $p=2$ feasibility loss (free of Aer's `thermal_relaxation=False` depolarizing inflation).
4. **Honest scope and classical baseline grounding**: We pair `13.83M`-shot multi-instance Aer evaluations with a single-instance physical `ibm_fez` QPU pilot (`18,432` shots) and exact $O(LM^2)$ DP baselines (`Bellman1957DP`), explicitly rejecting unsupported claims of quantum advantage, universal mixer superiority, or out-of-sample recovery on failed training regimes `D->E` and `E->D`.

---

## 6. Mathematical Problem Formulation

We consider a harmonically forced switching Duffing oscillator [Kovacic2011Duffing] governed piecewise on $t \in [0, 20]$ with interior switch at $t_s = 10.0$:

$$\ddot{x}(t) + \delta\,\dot{x}(t) + \alpha_r\,x(t) + \beta_r\,x^3(t) = F\cos(\omega t),$$

with fixed parameters $x(0)=0.5$, $\dot{x}(0)=0.0$, $\delta=0.2$, $F=2.5$, $\omega=1.4$, and five candidate physical regimes $\mathcal{M} = \{A, B, C, D, E\}$ defined by $(\alpha_r, \beta_r)$:
- `A` (`soft_hardening`): $(0.2, 0.3)$
- `B` (`moderate_hardening`): $(1.0, 1.5)$
- `C` (`bistable_double_well`): $(-1.0, 1.0)$
- `D` (`strong_hardening`): $(2.5, 3.5)$
- `E` (`linear_dominated_stiff`): $(4.5, 0.4)$

Trajectories are integrated piecewise across the known switching boundary using SciPy's `DOP853` (`1001` samples per segment, `rtol=1e-9`, `atol=1e-11`), exposing only noisy position observations $y(t) = x(t) + \varepsilon(t)$ ($\varepsilon \sim \mathcal{N}(0, \sigma^2)$, $\sigma = 0.01$). To avoid differentiating noisy measurements, each window $t \in \{1, 2\}$ ($L=2$) is projected against $K=8$ compact-support $L^2$-normalized polynomial bump test functions $\psi_k(t) \propto (1 - u_k(t)^2)^4$ (`support_fraction = 0.45`, clamped to $u_k \in [-1, 1]$) satisfying $\psi_k = \psi_k' = \psi_k'' = 0$ on support endpoints [Messenger2021WeakSINDyODE, Reinbold2020WeakPDE]. Integration by parts yields signed weak-form residuals per model $m \in \{0,\dots,4\}$:

$$r_{t,m,k} = \int \big[\psi_k'' y - \delta\,\psi_k' y + \alpha_m\psi_k y + \beta_m\psi_k y^3 - F\psi_k\cos(\omega t)\big]\,dt,$$

using trapezoidal quadrature and mean-squared aggregation $D_{t,m} = \frac{1}{K}\sum_{k=1}^K r_{t,m,k}^2 \in \mathbb{R}_{\ge 0}$ (`D_raw`). The combinatorial selection objective seeks $s = (s_1, s_2) \in \{0,\dots,4\}^2$ minimizing

$$C(s_1, s_2) = D_{1, s_1} + D_{2, s_2} + \gamma_s\,\mathbf{1}(s_1 \neq s_2), \qquad \gamma_s = 0.05,$$

across the `25` valid two-window assignments without model-count penalties or activation variables.

---

## 7. Classical Reference Method

Because $C(s_1, s_2)$ is Markovian over adjacent windows, exact dynamic programming [Bellman1957DP] evaluates $V[0, m] = D_{1,m}$ and iteratively updates $V[t, m] = D_{t+1, m} + \min_{m'} \{V[t-1, m'] + \gamma_s \mathbf{1}(m' \neq m)\}$ in $O(LM^2)$ operations and $O(LM)$ space (cross-checked identically against 25-state exhaustive enumeration across all instances). On modern CPUs, exact DP terminates in microseconds and supplies ground-truth optima $C_{\min}$, runner-up gaps, and $C_{\max}$. Crucially, exact minimization of $C(s_1, s_2)$ serves as a deterministic reference for the discrete optimization problem itself—not as a claim that QAOA offers computational speedup over classical $O(LM^2)$ DP.

Across the immutable 75-instance benchmark (`CP-13` / `CP-13.1`), exact DP recovers **`69/75` (`92.0%`)** true two-window sequences overall: **`39/45` (`86.7%`)** in training and **`30/30` (`100.0%`)** in the held-out split. All six misclassifications occur exclusively in two training sequence groups—**`D->E`** (`3/3` predicted as `D->D`, optimal cost `0.0416`–`0.0421`) and **`E->D`** (`3/3` predicted as `E->E`, optimal cost `0.0294`–`0.0316`)—where switching penalty $\gamma_s = 0.05$ outweighs stiff regime separation under noisy weak-form residuals. Because both failed groups belong strictly to training, 100% classical held-out recovery does not demonstrate out-of-sample generalization to `D->E` or `E->D`.

---

## 8. Feasible-State Encodings and Mixers

All three architectures map $M=5$ candidates per window (`L=2`, `25` feasible states total) using Qiskit little-endian wire ordering (`model m` MSB-first codeword `b_{n-1}...b_0` stored with `b_0` on register qubit `0`; Fig. 2). Initial-state unitaries $U$ preparing equal feasible superpositions per window are built via exact unitary `StatePreparation` without resets (`w0`, `w1` registers), retaining $U$ and $U^\dagger$.

![Three Feasible-Subspace QAOA Architectures](figures/fig2_encoding_mixer_architectures.png)
*Figure 2. Structural comparison of the three feasible-subspace encodings and mixers evaluated in this benchmark ($M=5, L=2$). Compiled CZ and depth values reflect Plan B held-out averages on physical layout `[140..122]` (`*` denotes frozen CP-17 binary $p=2$ policy having $\tilde{\gamma}_2 = 0$, skipping layer-2 cost phase gates; the single-instance CP-10 `B->D` circuit with non-zero $\tilde{\gamma}_2$ compiles to `208` CZ and depth `457`).*

### 8.1 One-Hot Encoding + XY Path Mixer (`10` Qubits)
- **Codewords (`5` qubits/window)**: `A:10000`, `B:01000`, `C:00100`, `D:00010`, `E:00001`; initial state $|W_5\rangle \otimes |W_5\rangle$.
- **Cost unitary $U_C(\theta)$**: Local phases $P(-\theta D_{t,m})$ plus cross-window `CP(+\theta \gamma_s)` implementing $-\gamma_s\sum_m y_{1,m}y_{2,m}$ (omitting $+\gamma_s$ as global phase).
- **Mixer unitary $U_M(\beta)$**: Nearest-neighbor path Hamiltonian $\sum_{k=0}^3 \frac{1}{2}(X_k X_{k+1} + Y_k Y_{k+1})$ [Wang2020XYMixers] implemented as a **first-order even–odd product-formula approximation** (`trotter_steps = 1`, even pairs `(0,1),(2,3)` followed by odd pairs `(1,2),(3,4)`) via Qiskit `XXPlusYYGate(2*beta)`, not exact continuous-time matrix exponentiation.

### 8.2 Domain-Wall Encoding + Conditional-`RX` Path Mixer (`8` Qubits)
- **Codewords (`4` qubits/window)**: Monotonic `A:0000`, `B:1000`, `C:1100`, `D:1110`, `E:1111` [Chancellor2019DomainWall]; initial state uniform over the 5 monotonic strings.
- **Cost unitary $U_C(\theta)$**: Exact telescoping local diagonal $P(-\theta(D_{t,j+1} - D_{t,j}))$ plus exact domain-wall equality indicator cross-window `P` and bilinear `CP` couplings (omitting $\sum_t D_{t,0}$ global phase).
- **Mixer unitary $U_M(\beta)$**: Adjacent path transitions implemented via **first-order even–odd product-formula approximation** (`trotter_steps = 1`) over boundary transitions: 1-controlled `RX(2*beta)` for endpoint flips `(0,1)` and `(3,4)` and 2-controlled (`X`-conjugated `mcrx`) rotations for interior transitions `(1,2)` and `(2,3)`. One-hot XY and domain-wall share the same 5-node path-graph spectral width $\Delta_{\mathrm{local}} = 2\sqrt{3}$, $\Delta_{\mathrm{total}} = 4\sqrt{3}$.

### 8.3 Compact Binary Encoding + Rank-One Projector Mixer (`6` Qubits)
- **Codewords (`3` qubits/window)**: `A:000`, `B:001`, `C:010`, `D:011`, `E:100`, leaving invalid states `{101, 110, 111}`; initial state $|s_5\rangle \otimes |s_5\rangle = (U|000\rangle)^{\otimes 2}$.
- **Cost unitary $U_C(\theta)$**: Exact 5-state boolean polynomial $P$ and $CP$ gates per window plus a bitwise-XOR uncomputed `mcphase(+\theta\gamma_s)` equality oracle across registers (`sum_t D_{t,A} + \gamma_s` omitted as global phase).
- **Mixer unitary $U_M(\beta)$**: Per-window **rank-one Grover-style projector mixer** [Bartschi2020GroverMixers] exponentiating $H_{M,\mathrm{local}} = |s_5\rangle\langle s_5|$ ($\Delta_{\mathrm{local}} = 1.0$, $\Delta_{\mathrm{total}} = 2.0$): implemented **exactly** (`trotter_steps=1`) via $U^\dagger \rightarrow X^{\otimes 3} \rightarrow \mathrm{mcphase}(-\beta) \rightarrow X^{\otimes 3} \rightarrow U$ on each register (`U exp(-i*beta*|000><000|) U^dagger`), with zero Hamiltonian Trotter error and zero structural similarity to Grover's search algorithm.

---

## 9. QAOA Methodology

Given feasible objective range $R_C = C_{\max} - C_{\min} > 0$ (which varies over two orders of magnitude across dynamical regimes) and mixer total spectral width $\Delta_{\mathrm{total}}$, variational parameters are normalized to dimensionless box bounds $(\tilde{\boldsymbol{\gamma}}, \tilde{\boldsymbol{\beta}}) \in [0, 2\pi]^{2p}$ (`CP-07`) and transferred zero-shot to any instance via:

$$\gamma_{\mathrm{circuit}} = \frac{\tilde{\gamma}}{R_C}, \qquad \beta_{\mathrm{circuit}} = \frac{\tilde{\beta}}{\Delta_{\mathrm{total}}}.$$

Full QAOA state evolution is evaluated noiselessly via `Statevector` simulation minimizing normalized cost $(\langle C \rangle - C_{\min})/R_C$ using bounded COBYLA [Powell1994COBYLA] (`max_evaluations = 250`, `rhobeg = 0.5`, `tol = 1e-4`; matched independent `SeedSequence([seed, p])` restarts across encodings; `4` restarts in Plan A, `8` in Plan B). Under **H6 shared-policy selection** (`CP-14.2 / CP-14.3`), candidate pools consist solely of the `N_train` individually optimized training parameter vectors plus one group-balanced Euclidean centroid, scored exhaustively across all training instances (`1,440` evals Plan A; `12,420` evals Plan B) with equal group weights and zero held-out access (`held_out_instances_used = 0`). Six frozen parameter vectors ($3$ encodings $\times$ $2$ depths $p \in \{1,2\}$) are frozen prior to noisy evaluation; $p=0$ uses the parameter-free initial state $|{\psi_0}\rangle$.

---

## 10. Dataset and Experimental Design

All instances derive from the immutable 75-instance CP-13 switching-Duffing benchmark (`25` ordered pairs $(s_1, s_2) \in \mathcal{M}^2 \times 3$ observation noise seeds), partitioned at the **sequence-group level** (`split_seed = 202613`) into `15` training groups (`45` instances, including anchor `B->D` and both classical failure groups `D->E`, `E->D`) and `10` disjoint held-out groups (`30` instances), ensuring full marginal candidate coverage in both windows across both splits.

![Overall Research Pipeline and Synthesis Workflow](../../results/cp20_scientific_synthesis/figures/cp20_research_workflow_and_design.png)
*Figure 1. End-to-end research pipeline linking weak-form mathematical modelling (`CP-01`–`CP-02`), three QAOA encodings (`CP-03`–`CP-07`), nested Plan A/Plan B evaluations (`CP-15`–`CP-19`), single-instance physical hardware and ablation checks (`CP-10`–`CP-12.2`), and offline synthesis (`CP-20`).*

Crucially, **Plan A and Plan B are strictly nested configurations and never pooled** (`n_A = 5` and `n_B = 10` are never combined into `n=15`; Fig. 3):
- **Plan A (`CP-15`, `CP-16A`, `CP-16B`, `CP-16B.1`)**: Uses a salted SHA-256 subset of `5` training groups (`A->A, D->B, D->E, E->A, E->D`, `15` instances; `360` COBYLA restarts) and `5` held-out groups (`A->D, A->E, B->B, B->C, D->D`, `15` instances), evaluated over `5` Aer seeds (`2000..2004`) $\times$ `2,048` shots (`270` primary circuits, `2,764,800` shots; `df = 4`).
- **Plan B (`CP-17`, `CP-18`, `CP-18.1`, `CP-19`)**: Uses all `15` training groups (`45` instances; `2,160` COBYLA restarts) and all `10` held-out groups (`A->D, A->E, B->A, B->B, B->C, C->B, C->D, C->E, D->D, E->B`, `30` instances), evaluated over `10` Aer seeds (`2000..2009`) $\times$ `2,048` shots (`675` primary circuits, `13,824,000` shots + `2,304` reconciled pre-campaign smoke-test shots; `df = 9`).

![Nested Plan A vs Plan B Experimental Design](figures/fig3_nested_plan_a_plan_b_design.png)
*Figure 3. Partitioning of the 75-instance CP-13 dataset showing Plan A's 5 held-out sequence groups strictly nested inside Plan B's 10 held-out groups, location of classical DP failures (`D->E`, `E->D`) strictly inside training, and non-pooling protocol controls.*

---

## 11. Noise Model and Simulation Methodology

Level B campaigns execute strictly offline using `AerSimulator(method="density_matrix", enable_truncation=True)` instantiated from the immutable `ibm_fez` (`v1.3.37`) calibration snapshot `ibm_fez_calibration_cp10_20261219T154053Z.json` (snapshot update `2026-12-19T15:26:11Z`; `noise_model_sha256: b66e897b...`, `1,912` error entries including gate depolarizing/thermal composition, `156` readout error entries, and `RelaxationNoisePass`). Device-wide CP-10.3 medians are $T_1 = 139.2\ \mu\mathrm{s}$, $T_2 = 98.2\ \mu\mathrm{s}$, readout error $= 0.01196$, and CZ error $= 0.002422$. Circuits are transpiled (`optimization_level = 1`, `seed_transpiler = 42`, dynamical decoupling and twirling disabled) onto the calibration-audited 10-qubit physical subgraph `[140, 141, 142, 143, 144, 145, 136, 123, 124, 122]` with connected prefixes of length 6, 8, and 10, gated by noiseless statevector equivalence checks (`tol <= 1e-10`). Note that `AerSimulator` density-matrix simulations model calibrated depolarizing, thermal-relaxation, and assignment channels only; they omit unmodeled hardware mechanisms such as crosstalk, drift, and leakage.

---

## 12. Plan A Results (`CP-15`, `CP-16A`, `CP-16B`, `CP-16B.1`)

### 12.1 Ideal Training Optimization & H6 Policy Selection (`CP-15`)
In Plan A (`5` training groups, `90` optimization problems, `360` restarts, `23,834` COBYLA evaluations), finite-restart training optimization achieves mean normalized costs `0.2921` (`one_hot`, `domain_wall`) and `0.3000` (`binary_grover`) at $p=1$, improving at $p=2$ to `0.1423` (`one_hot`, `domain_wall`) and `0.0857` (`binary_grover`). Under H6 candidate selection (`1,440` training evaluations, `0` held-out leakage), all three encodings collapse at $p=1$ to `cp13_A_A_r0` with near-zero mixer angles ($\tilde{\beta}_1 \le 3.34\times 10^{-18}$, $J_{\mathrm{train}} = 0.333452$, $P^\star = 0.040000$), whereas at $p=2$, `one_hot` and `domain_wall` select group-balanced centroids ($J_{\mathrm{train}} = 0.227484$, $P^\star = 0.040250$) and `binary_grover` selects `cp13_D_B_r1` ($\tilde{\gamma}=[2.401554, 0.0]$, $\tilde{\beta}=[5.785348, 4.218443]$, $J_{\mathrm{train}} = 0.135887$, $P^\star = 0.098102$). Ideal training objectives reflect training-split expressivity rather than out-of-sample noisy performance.

### 12.2 Held-Out Feasibility and Conditional Solution Quality ($n = 5$ Groups)
Across the `5` Plan A held-out sequence groups (`15` instances, `5` Aer seeds $\times$ `2,048` shots/circuit), group-level descriptive means follow monotonic depth degradation in feasibility alongside $p=2$ reductions in normalized conditional optimality gap:

| Encoding | $p$ | Mean CZ / Depth | Mean $P(\mathrm{Feas})$ | Mean $P^\star$ | Mean $E[C\mid\mathcal{F}]$ | Mean $\widetilde{C}_{\mathrm{cond}}$ |
|---|---:|---:|---:|---:|---:|---:|
| `one_hot` | 0 | 130 / 343 | `0.700098` | `0.027813` | `322.32` | `0.290228` |
| `one_hot` | 1 | 197 / 443 | `0.603457` | `0.023711` | `325.26` | `0.291527` |
| `one_hot` | 2 | 284 / 601 | `0.497168` | `0.009733` | `370.99` | `0.271372` |
| `domain_wall` | 0 | 55 / 161 | `0.869824` | `0.035879` | `324.67` | `0.292579` |
| `domain_wall` | 1 | 120 / 236 | `0.791270` | `0.033398` | `323.81` | `0.294309` |
| `domain_wall` | 2 | 337 / 719 | `0.584160` | `0.013757` | `358.72` | `0.274708` |
| `binary_grover` | 0 | 10 / 23 | `0.972754` | `0.040313` | `335.75` | `0.298000` |
| `binary_grover` | 1 | 108 / 182 | `0.888066` | `0.035430` | `323.73` | `0.293689` |
| `binary_grover` | 2 | 140 / 270 | `0.867578` | `0.060716` | `299.37` | `0.201705` |

Note an acute scale heterogeneity discovered in `CP-16B.1`: feasible cost ranges $R_C$ in Plan A span `164x` (`D->D` `19.44` vs `A->D` `3188.45` and `A->E` `3190.32`), causing unnormalized `E[C|F]` to rise at $p=2$ for `one_hot` (`370.99`) and `domain_wall` (`358.72`) even as equal-weight normalized $\widetilde{C}_{\mathrm{cond}}$ declines slightly (`0.2902 -> 0.2714` and `0.2926 -> 0.2747`).

## 13. Plan B Results (`CP-17`, `CP-18`, `CP-18.1`, `CP-19`)

### 13.1 Ideal Training Optimization & H6 Policy Selection (`CP-17`)
Across all `15` training groups (`270` problems, `2,160` restarts, `172,885` COBYLA evals), mean best training normalized costs reach `0.2174` (`one_hot`, `domain_wall`) and `0.2192` (`binary_grover`) at $p=1$, improving at $p=2$ to `0.1069` (`one_hot`, `domain_wall`) and `0.0731` (`binary_grover`). Under H6 candidate selection (`12,420` evals over `46` candidates/pair, `0` held-out access), $p=1$ again collapses to `cp13_A_A_r0` ($\tilde{\beta}_1 \le 3.34\times 10^{-18}$, $J_{\mathrm{train}} = 0.296289$, $P^\star = 0.040000$), whereas $p=2$ selects group-balanced centroids for `one_hot` and `domain_wall` ($J_{\mathrm{train}} = 0.188939$, $P^\star = 0.052525$) and `cp13_A_C_r0` for `binary_grover` ($\tilde{\gamma}=[1.350388, 0.0]$, $\tilde{\beta}=[4.634760, 5.542886]$, $J_{\mathrm{train}} = 0.119110$, $P^\star = 0.067752$). Again, $\tilde{\gamma}_2 = 0.0$ in frozen `binary_grover_p2` skips layer-2 cost unitaries, reducing compiled two-qubit count from `208` CZ (`B->D` CP-10) to `140` CZ.

### 13.2 Held-Out Feasibility and Conditional Solution Quality ($n = 10$ Groups, Nested)
Across the expanded `10` Plan B held-out sequence groups (`30` instances, `10` Aer seeds $\times$ `2,048` shots/circuit, all `6,750` primary runs verified to `<= 4.55e-13`), Plan B exhibits closely matching feasibility curves (`<= 0.006` difference vs Plan A) while achieving stronger $p=2$ conditional quality via its broader `CP-17` training policies (Table 2; Figs. 4–5):

| Encoding | $p$ | Mean CZ / Depth | Mean $P(\mathrm{Feas}) \pm \mathrm{SD}$ | Mean $P^\star$ | Mean $E[C\mid\mathcal{F}]$ | Mean $\widetilde{C}_{\mathrm{cond}}$ | Full TVD |
|---|---:|---:|---:|---:|---:|---:|---:|
| `one_hot` | 0 | 130 / 343 | `0.697607 +/- 0.000000` | `0.027788` | `296.99` | `0.272987` | `0.302393` |
| `one_hot` | 1 | 197 / 443 | `0.601724 +/- 0.000024` | `0.023872` | `298.06` | `0.273416` | `0.398276` |
| `one_hot` | 2 | 284 / 601 | `0.499979 +/- 0.003064` | `0.012236` | `177.72` | `0.190363` | `0.502929` |
| `domain_wall` | 0 | 55 / 161 | `0.866943 +/- 0.000000` | `0.034966` | `301.83` | `0.276267` | `0.133057` |
| `domain_wall` | 1 | 120 / 236 | `0.785640 +/- 0.000171` | `0.032021` | `298.98` | `0.275146` | `0.214360` |
| `domain_wall` | 2 | 337 / 719 | `0.584564 +/- 0.008871` | `0.016976` | `176.48` | `0.191710` | `0.439013` |
| `binary_grover` | 0 | 10 / 23 | `0.971191 +/- 0.000000` | `0.038872` | `304.32` | `0.278840` | `0.036514` |
| `binary_grover` | 1 | 108 / 182 | `0.890876 +/- 0.002781` | `0.035527` | `298.29` | `0.275128` | `0.109124` |
| `binary_grover` | 2 | 140 / 270 | `0.873237 +/- 0.002030` | `0.050951` | `104.51` | `0.131005` | `0.156505` |

![Cross-Plan Held-Out Feasibility Separation](../../results/cp20_scientific_synthesis/figures/cp20_cross_plan_feasibility_and_h2.png)
*Figure 4. Mean held-out sequence-group feasibility probabilities plotted strictly separately for Plan A ($n=5, \mathrm{df}=4$) and Plan B ($n=10, \mathrm{df}=9$, nested).*

![Depth vs Feasibility and Conditional Optimality Gap](../../results/cp20_scientific_synthesis/figures/cp20_depth_vs_feasibility_and_quality.png)
*Figure 5. Depth trade-offs from $p=0 \to 1 \to 2$ showing monotone feasibility loss (left) alongside exploratory $p=2$ improvements in normalized conditional optimality gap (right).*

---

## 14. Statistical Analysis

### 14.1 Primary Confirmatory H2 Inference (`Holm–Bonferroni` 6-Test Families)
Preregistered inference evaluates `H2` at the **sequence-group** unit (averaging equal-weight pooled-count realization means before testing) using two-sided paired Student $t$-tests and group-cluster percentile bootstraps (`B = 2,000`, `SeedSequence(2026142)`), corrected via Holm–Bonferroni [Holm1979HolmBonferroni] across all 6 contrasts (`alpha = 0.05`) independently for Plan A ($\mathrm{df}=4$) and Plan B ($\mathrm{df}=9$):

| Contrast ($a - b$) | $p$ | Plan A $\bar{d}$ (`SD`) | Plan A $t$ ($\mathrm{df}=4$) | Plan A $p_{\mathrm{raw}}$ | Plan A $p_{\mathrm{holm}}$ | Plan A 95% Student-$t$ / Boot CI | Plan B $\bar{d}$ (`SD`) | Plan B $t$ ($\mathrm{df}=9$) | Plan B $p_{\mathrm{raw}}$ | Plan B $p_{\mathrm{holm}}$ | Plan B 95% Student-$t$ / Boot CI |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| `OH - DW` | 1 | `-0.187812` (`0.000327`) | `-1284.99` | `2.201e-12` | `1.320e-11` | `[-0.188218,-0.187407]` / `[-0.188047,-0.187559]` | `-0.183916` (`0.000173`) | `-3370.45` | `9.072e-29` | `5.443e-28` | `[-0.184039,-0.183793]` / `[-0.184009,-0.183809]` |
| `OH - Bin` | 1 | `-0.284609` (`0.003117`) | `-204.17` | `3.452e-09` | `1.381e-08` | `[-0.288480,-0.280739]` / `[-0.286895,-0.282227]` | `-0.289152` (`0.002804`) | `-326.11` | `1.220e-19` | `4.881e-19` | `[-0.291158,-0.287146]` / `[-0.290588,-0.287363]` |
| `DW - Bin` | 1 | `-0.096797` (`0.003257`) | `-66.44` | `3.074e-07` | `9.221e-07` | `[-0.100842,-0.092752]` / `[-0.099258,-0.094297]` | `-0.105236` (`0.002785`) | `-119.48` | `1.023e-15` | `3.070e-15` | `[-0.107228,-0.103244]` / `[-0.106669,-0.103480]` |
| `OH - DW` | 2 | `-0.086992` (`0.013642`) | `-14.26` | `1.405e-04` | `1.405e-04` | `[-0.103931,-0.070054]` / `[-0.097858,-0.076803]` | `-0.084585` (`0.009757`) | `-27.41` | `5.548e-10` | `5.548e-10` | `[-0.091565,-0.077605]` / `[-0.090101,-0.078798]` |
| `OH - Bin` | 2 | `-0.370410` (`0.003376`) | `-245.35` | `1.656e-09` | `8.278e-09` | `[-0.374602,-0.366218]` / `[-0.373047,-0.367845]` | `-0.373258` (`0.003031`) | `-389.48` | `2.468e-20` | `1.234e-19` | `[-0.375426,-0.371091]` / `[-0.375186,-0.371561]` |
| `DW - Bin` | 2 | `-0.283418` (`0.010360`) | `-61.17` | `4.278e-07` | `9.221e-07` | `[-0.296282,-0.270554]` / `[-0.291042,-0.275189]` | `-0.288674` (`0.009961`) | `-91.64` | `1.112e-14` | `2.224e-14` | `[-0.295799,-0.281548]` / `[-0.294882,-0.283082]` |

Every contrast shows unanimous **`0/0/5`** (Plan A) and **`0/0/10`** (Plan B) win/tie/loss ordering (`binary_grover > domain_wall > one_hot`). **Interpretation of large $|t|$-statistics**: Values such as $t = -3370.45$ (`p=1 OH - DW`) arise mathematically because both `one_hot` and `domain_wall` compile identical gate skeletons across instances at $p=1$ (whose $\tilde{\beta}_1 \approx 0$ collapses cost-phase differences, leaving between-group variance dominated solely by residual Monte Carlo noise across `20,480` shots: $\mathrm{SD} = 1.73\times 10^{-4}$ vs $|\bar{d}| = 0.1839$). Thus extreme $t$-statistics quantify tight deterministic-simulation precision across these 10 fixed sequence groups—not biological/hardware effect-size universality.

### 14.2 Secondary Kendall's $W$ & Exploratory Metrics
Tie-corrected Kendall's $W$ [Kendall1939Rankings] equals **`1.000000`** (`95%` bootstrap CI `[1.000000, 1.000000]`, mean ranks `1.0` binary, `2.0` domain-wall, `3.0` one-hot) at both $p=1$ and $p=2$ in Plan A and Plan B, strictly classified as secondary descriptive rank concordance. Per `CP-16B.1`, all `p=0` depth comparisons, $P^\star$, conditional cost metrics, `H3` decoupling, and `H4` cross-strata correlations are reported **exclusively exploratorily without confirmatory $p$-values**:
- **H3 Decoupling (Fig. 6)**: On Plan B held-out instances, `binary_grover` at $p=1$ retains higher feasibility (`0.8909` vs `0.5846`) yet substantially worse normalized conditional gap (`0.2751` vs `0.1917`) than `domain_wall` at $p=2$, confirming feasibility retention is neither sufficient nor equivalent to conditional optimality.
- **H4 & Noise Mechanisms (Fig. 7)**: Across the 9 Plan B strata, mean CZ count correlates with mean feasibility (`Pearson r = -0.8869`, observational only). Causal mechanisms isolated in `CP-12.1` (`SuperOp` residual `depol_error` held fixed within `1e-15` across `4 x 9 x 10 x 2,048` shots) confirm that for $p=2$, removing CZ error yields the largest feasibility recovery (`+0.1922` one-hot, `+0.1771` domain-wall, `+0.0832` binary), thermal relaxation ranks second (`+0.0655`, `+0.0799`, `+0.0282`), and readout dominates shallow `binary_grover_p0` (`+0.0224` vs `+0.0013` isolated thermal removal).

![Descriptive Feasibility vs Conditional Quality](../../results/cp19_plan_b_held_out_inference/figures/cp19_feasibility_vs_quality_decoupling.png)
*Figure 6. Exploratory feasibility versus normalized conditional optimality gap across all 9 Plan B held-out strata showing `H3` decoupling (`binary_grover p=1` vs `domain_wall p=2`).*

![Circuit Complexity and Noise Ablations](figures/fig7_circuit_complexity_and_noise_ablation.png)
*Figure 7. Observational CZ–feasibility scaling across Plan B held-out strata (left, exploratory $r = -0.8869$) contrasted with controlled CP-12.1 leave-one-out channel ablations on single-instance `B->D` (right).*

---

## 15. IBM Quantum Hardware Pilot (`CP-10`, Single Instance Only)

Physical hardware validation consists strictly of **one single-instance (`B->D`) `SamplerV2` job** (`job_id = dcjahae3bgfs73doqkgg`, `ibm_fez` `v1.3.37`, `9` circuits $\times$ `2,048` shots = `18,432` total shots, `8` QPU seconds = `0.118144` RU, submitted `2026-12-19T15:54:16Z`) using CP-07 individually optimized `B->D` policies on physical layout `[140, 141, 142, 143, 144, 145, 136, 123, 124, 122]` (Fig. 8; multi-instance Plan A and Plan B were executed **exclusively on Aer**, never on physical QPU):

| Circuit (`B->D`) | Depth / CZ | QPU $P(\mathrm{Feas})$ | Matched Aer $P(\mathrm{Feas})$ | QPU $P^\star$ | Matched Aer $P^\star$ | QPU $E[C\mid\mathcal{F}]$ | Matched Aer $E[C\mid\mathcal{F}]$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `one_hot_p0` | 343 / 130 | `0.6743` | `0.6976` | `0.0181` | `0.0273` | `12.76` | `13.00` |
| `one_hot_p1` | 488 / 213 | `0.5068` | `0.5765` | `0.0122` | `0.0176` | `12.12` | `13.27` |
| `one_hot_p2` | 601 / 284 | `0.3418` | `0.5019` | `0.0156` | `0.0223` | `8.92` | `8.80` |
| `domain_wall_p0` | 161 / 55 | `0.7866` | `0.8669` | `0.0327` | `0.0320` | `12.69` | `13.06` |
| `domain_wall_p1` | 464 / 202 | `0.4507` | `0.6877` | `0.0107` | `0.0199` | `13.94` | `12.98` |
| `domain_wall_p2` | 719 / 337 | `0.3223` | `0.5731` | `0.0146` | `0.0220` | `12.12` | `9.27` |
| `binary_grover_p0` | 23 / 10 | `0.9785` | `0.9712` | `0.0317` | `0.0364` | `12.78` | `13.20` |
| `binary_grover_p1` | 175 / 106 | `0.8525` | `0.8946` | `0.0322` | `0.0354` | `12.21` | `13.00` |
| `binary_grover_p2` | 457 / 208 | `0.7563` | `0.8310` | `0.0820` | `0.0906` | `9.91` | `7.78` |

Real hardware reproduces the qualitative feasibility separation and $p=2$ binary optimum amplification (`P(Feas) = 0.7563`, `P* = 0.0820`), while exhibiting steeper QPU-vs-Aer feasibility decay on `domain_wall_p1/p2` (`0.3223` QPU vs `0.5731` matched Aer) consistent with unmodeled crosstalk, coherent gate errors, or multi-controlled `RX` compilation sensitivity. Because CP-10 comprises one job on one instance, it provides illustrative hardware grounding rather than statistical multi-instance hardware proof.

![Single-Instance Pilot Aer vs Physical QPU](../../results/cp20_scientific_synthesis/figures/cp20_pilot_aer_vs_qpu.png)
*Figure 8. Single-instance `B->D` physical `ibm_fez` (`2,048` shots/circuit) versus `CP-11` matched-calibration Aer (`20,480` shots/circuit) feasibility probabilities.*

---

## 16. Discussion

Two complementary mechanisms explain why the compact `6`-qubit binary encoding with a rank-one projector mixer outperforms the `8`-qubit domain-wall and `10`-qubit one-hot XY architectures in this benchmark. First, qubit compaction (`6` vs `8` vs `10`) shortens Manhattan/heavy-hex routing paths and eliminates intra-window two-qubit SWAP chains, keeping compiled CZ counts lowest (`10/108/140` vs `55/120/337` domain-wall and `130/197/284` one-hot) and avoiding first-order product-formula gate duplication. Second, `domain_wall` reverses its $p=0/1$ gate advantage over `one_hot` at $p=2$ (`337` vs `284` CZ, depth `719` vs `601`) because its interior boundary transitions synthesize via 2-controlled `RX` gates on restricted qubit topology—echoing hardware routing sensitivities analyzed in planar superconducting processors [Harrigan2021PlanarQAOA, Pelofske2024HeavyHex]. At the same time, our results underscore fundamental asymptotic caveats: as $M$ grows, general `StatePreparation` $U$ in `GM-QAOA` scales poorly without structured sparse state preparation [Bartschi2020GroverMixers, Choi2026LocallyActing], and the frozen $\tilde{\gamma}_2 = 0$ choice in Plan B binary $p=2$ demonstrates how COBYLA can exploit single-cost-layer simplifications whose benefit may not persist at larger $M, L$, or $p \ge 3$.

---

## 17. Limitations and Threats to Validity

1. **Dataset & Classical Reference Boundaries**: Only `L=2` windows and `M=5` synthetic Duffing regimes (`25` states) are studied. Classical DP fails on `6/45` training instances (`D->E` and `E->D`), both of which reside strictly inside training (`0` held-out test instances), so held-out QAOA performance cannot demonstrate out-of-sample recovery on those difficult regime pairs.
2. **Statistical Constraints**: Plan A (`n=5`, `df=4`) and Plan B (`n=10`, `df=9`) are small-sample **nested** groups rather than independent cohorts; increasing shot count reduces Monte Carlo variance but cannot raise inferential degrees of freedom. Extreme $|t|$-values reflect low cross-instance variance under identical transpiled templates rather than universal superiority.
3. **Algorithmic & Parameterization Scope**: Evaluated only at $p \in \{0, 1, 2\}$ under fixed box-bounded finite-restart COBYLA (`250` evals/restart), zero-shot $R_C/\Delta_{\mathrm{total}}$ scaling, `trotter_steps = 1` product formulas for XY/domain-wall vs exact rank-one projectors for binary, and single-step (`beta ~= 0`) collapse at $p=1$.
4. **Hardware & Noise-Model Constraints**: Multi-instance Plan A (`2.76M` shots) and Plan B (`13.83M` shots) rely exclusively on frozen `ibm_fez` density-matrix noise simulations (`CP-10.3`); physical hardware evidence rests on one `18,432`-shot `B->D` job (`dcjahae3bgfs73doqkgg`), excluding `ibm_marrakesh` (retired) and omitting error mitigation ablations.
5. **Generalization Constraints**: Findings do not automatically extrapolate to $L \ge 3$, $M \ge 8$, real experimental noisy trajectories, alternative qubit connectivities, or other quantum hardware modalities.

---

## 18. Conclusion

Across two nested multi-instance switching-Duffing benchmarks (`df=4` Plan A; `df=9` Plan B) evaluated under frozen `ibm_fez` calibration noise, the `6`-qubit binary encoding with a rank-one Grover-style projector mixer preserves significantly higher feasible-subspace probability than `8`-qubit domain-wall conditional-`RX` and `10`-qubit one-hot XY path mixers (`p_holm <= 1.405e-04` Plan A; `p_holm <= 5.548e-10` Plan B), driven primarily by reduced compiled two-qubit CZ exposure and thermal relaxation sensitivity. Nevertheless, higher feasibility neither guarantees conditional optimality (`H3`) nor establishes quantum advantage over exact classical $O(LM^2)$ dynamic programming, and multi-instance physical QPU validation remains an important prerequisite for hardware-level generalization.

---

## 19. Data and Code Availability

All committed source code, tests, protocols, calibration snapshots (`ibm_fez`), QPY archives, frozen raw count JSON/CSVs, integrated 26-sheet Excel workbook (`reports/Grover_vs_XY_Mixers_CP20_Integrated_Workbook.xlsx`), CP-21 supplementary tables (`cp21_supplementary_material.md`), claim-to-evidence register (`cp21_claim_to_evidence_matrix.json`), and verified BibTeX (`cp21_references.bib`) reside in the project repository and are indexed by SHA-256 checksum manifests under [`results/cp20_scientific_synthesis/`](../../results/cp20_scientific_synthesis/) and [`docs/cp21_manuscript/`](README.md).

---

## 20. References

1. [Farhi2014QAOA] Farhi, E., Goldstone, J., & Gutmann, S. (2014). *A Quantum Approximate Optimization Algorithm*. `arXiv:1411.4028`.
2. [Hadfield2019Alternating] Hadfield, S., et al. (2019). *From the Quantum Approximate Optimization Algorithm to a Quantum Alternating Operator Ansatz*. *Algorithms*, 12(2), 34. `DOI:10.3390/a12020034`.
3. [Wang2020XYMixers] Wang, Z., Rubin, N. C., Dominy, J. M., & Rieffel, E. G. (2020). *XY mixers: Analytical and numerical results for the quantum alternating operator ansatz*. *Phys. Rev. A*, 101(1), 012320. `DOI:10.1103/PhysRevA.101.012320`.
4. [Bartschi2019Dicke] Bärtschi, A., & Eidenbenz, S. (2019). *Deterministic Preparation of Dicke States*. In *FCT 2019*, LNCS 11651, pp. 126–139. `DOI:10.1007/978-3-030-25027-0_9`.
5. [Cook2020kVertexCover] Cook, J., Eidenbenz, S., & Bärtschi, A. (2020). *The Quantum Alternating Operator Ansatz on Maximum k-Vertex Cover*. *IEEE QCE 2020*, pp. 83–92. `DOI:10.1109/QCE49297.2020.00021`.
6. [Chancellor2019DomainWall] Chancellor, N. (2019). *Domain wall encoding of discrete variables for quantum annealing and QAOA*. *Quantum Sci. Technol.*, 4(4), 045004. `DOI:10.1088/2058-9565/ab33c2`.
7. [Chen2021DomainWallQA] Chen, J., Stollenwerk, T., & Chancellor, N. (2021). *Performance of Domain-Wall Encoding for Quantum Annealing*. *IEEE TQE*. `DOI:10.1109/TQE.2021.3094280`.
8. [Berwald2023DomainWall] Berwald, J., Chancellor, N., & Dridi, R. (2023). *Understanding domain-wall encoding theoretically and experimentally*. *Phil. Trans. R. Soc. A*, 381(2241), 20210410. `DOI:10.1098/rsta.2021.0410`.
9. [Bartschi2020GroverMixers] Bärtschi, A., & Eidenbenz, S. (2020). *Grover Mixers for QAOA: Shifting Complexity from Mixer Design to State Preparation*. *IEEE QCE 2020*, pp. 72–82. `DOI:10.1109/QCE49297.2020.00020`.
10. [Golden2021ThresholdQAOA] Golden, J., Bärtschi, A., O'Malley, D., & Eidenbenz, S. (2021). *Threshold-Based Quantum Optimization*. *IEEE QCE 2021*, pp. 137–147. `DOI:10.1109/QCE52317.2021.00030`.
11. [Xie2024GroverBound] Xie, N., et al. (2024). *Performance Upper Bound of Grover-Mixer Quantum Alternating Operator Ansatz*. `arXiv:2405.03173`.
12. [Choi2026LocallyActing] Choi, M., Lee, D., & Ryu, J. (2026). *Locally Acting Grover Mixers for Constraint-Preserving QAOA*. `arXiv:2606.11530`.
13. [Sawaya2020DLevel] Sawaya, N. P. D., et al. (2020). *Resource-efficient digital quantum simulation of d-level systems for photonic, vibrational, and spin-s Hamiltonians*. *npj Quantum Information*. `DOI:10.1038/s41534-020-0278-0`.
14. [Harrigan2021PlanarQAOA] Harrigan, M. P., et al. (2021). *Quantum approximate optimization of non-planar graph problems on a planar superconducting processor*. *Nature Physics*, 17, 332–336. `DOI:10.1038/s41567-020-01105-y`.
15. [Weidenfeller2022ScalingQAOA] Weidenfeller, J., et al. (2022). *Scaling of the quantum approximate optimization algorithm on superconducting qubit based hardware*. *Quantum*, 6, 870. `DOI:10.22331/q-2022-12-07-870`.
16. [Pelofske2024HeavyHex] Pelofske, E., Bärtschi, A., Cincio, L., Golden, J., & Eidenbenz, S. (2024). *Scaling whole-chip QAOA for higher-order Ising spin glass models on heavy-hex graphs*. *npj Quantum Information*, 10, 109. `DOI:10.1038/s41534-024-00906-w`.
17. [StilckFranca2021Limitations] Stilck França, D., & García-Patrón, R. (2021). *Limitations of optimization algorithms on noisy quantum devices*. *Nature Physics*, 17, 1221–1227. `DOI:10.1038/s41567-021-01356-3`.
18. [Brunton2016SINDy] Brunton, S. L., Proctor, J. L., & Kutz, J. N. (2016). *Discovering governing equations from data by sparse identification of nonlinear dynamical systems*. *PNAS*, 113(15), 3932–3937. `DOI:10.1073/pnas.1517384113`.
19. [Reinbold2020WeakPDE] Reinbold, P. A. K., Gurevich, D. R., & Grigoriev, R. O. (2020). *Using noisy or incomplete data to discover models of spatiotemporal dynamics*. *Phys. Rev. E*, 101(1), 010203. `DOI:10.1103/PhysRevE.101.010203`.
20. [Messenger2021WeakSINDyODE] Messenger, D. A., & Bortz, D. M. (2021). *Weak SINDy: Galerkin-Based Data-Driven Model Selection*. *Multiscale Model. Simul.*, 19(3), 1474–1497. `DOI:10.1137/20M1343166`.
21. [Messenger2021WeakSINDyPDE] Messenger, D. A., & Bortz, D. M. (2021). *Weak SINDy for partial differential equations*. *J. Comput. Phys.*, 443, 110525. `DOI:10.1016/j.jcp.2021.110525`.
22. [Kovacic2011Duffing] Kovacic, I., & Brennan, M. J. (Eds.) (2011). *The Duffing Equation: Nonlinear Oscillators and their Behaviour*. Wiley. `DOI:10.1002/9780470977859`.
23. [Bellman1957DP] Bellman, R. (1957). *Dynamic Programming*. Princeton University Press. `ISBN:0-691-07951-X`.
24. [Powell1994COBYLA] Powell, M. J. D. (1994). *A Direct Search Optimization Method That Models the Objective and Constraint Functions by Linear Interpolation*. Springer. `DOI:10.1007/978-94-015-8330-5_4`.
25. [Holm1979HolmBonferroni] Holm, S. (1979). *A Simple Sequentially Rejective Multiple Test Procedure*. *Scand. J. Stat.*, 6(2), 65–70. `DOI:10.2307/4615733`.
26. [Kendall1939Rankings] Kendall, M. G., & Babington Smith, B. (1939). *The Problem of m Rankings*. *Ann. Math. Stat.* `DOI:10.1214/aoms/1177732186`.
27. [Newcombe1998Proportions] Newcombe, R. G. (1998). *Interval estimation for the difference between independent proportions: comparison of eleven methods*. *Stat. Med.*, 17(8), 873–890. `DOI:10.1002/(SICI)1097-0258(19980430)17:8<873::AID-SIM779>3.0.CO;2-I`.

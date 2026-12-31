# A Noise-Aware Comparison of Feasible-Subspace QAOA Mixers for Recurrent Model Identification

*(Full Research Manuscript — CP-21.1 Revised Draft; Historical Repository Title: "Grover versus XY Mixers for Recurrent Model Identification: A Noise-Aware QAOA Benchmark")*

---

## 1. Abstract

Constrained combinatorial optimization arises naturally when identifying switching dynamical regimes from noisy time-series observations. Under hardware noise on superconducting processors, penalty-free constraint-preserving Quantum Approximate Optimization Algorithm (QAOA) architectures offer an alternative to soft quadratic penalties, yet how distinct discrete encodings, approximate versus exact mixers, compiled heavy-hex routing overhead, and frozen parameter transfer interact under realistic calibration noise remains incompletely characterized. We present a controlled, noise-aware three-architecture comparison of constraint-preserving discrete QAOA designs applied to weak-form model selection in two-window switching Duffing oscillators ($M=5$ candidate models, $L=2$ windows, `25` feasible assignments): (i) `10`-qubit one-hot encoding with a first-order even–odd XY path mixer (`trotter_steps=1`), (ii) `8`-qubit domain-wall encoding with a first-order even–odd conditional-`RX` path mixer (`trotter_steps=1`), and (iii) `6`-qubit compact binary encoding with a symmetric per-window rank-one Grover-style projector mixer (exact per window, and distinct from Grover search). All three architectures share identical candidate models, benchmark instances, training/held-out splits, shot budgets, statistical testing procedures, and a frozen `ibm_fez` (`v1.3.37`) calibration-derived `AerSimulator` density-matrix noise model on physical subgraph `[140, 141, 142, 143, 144, 145, 136, 123, 124, 122]`, while differing deliberately in qubit count, mixer Hamiltonian, circuit decomposition, CZ count, and depth. Using noiseless `Statevector` COBYLA training optimization followed by frozen-policy held-out evaluation without per-instance reoptimization across two nested held-out cohorts—Plan A ($n=5$ sequence groups, $\mathrm{df}=4$, `5` Aer seeds) and Plan B ($n=10$ sequence groups, $\mathrm{df}=9$, `10` Aer seeds, kept strictly unpooled)—all six preregistered pairwise contrasts confirm `binary_grover > domain_wall > one_hot` in feasible-subspace survival at nominal depths $p \in \{1, 2\}$ under 6-test Holm–Bonferroni control (`p_holm <= 1.4050e-04` Plan A; `p_holm <= 5.5476e-10` Plan B; Kendall's $W = 1.0000$). Crucially, parameter inspection reveals policy degeneracies: at $p=1$, selected mixer angles collapse toward identity ($\tilde{\beta}_1 \le 3.34\times 10^{-18}$, leaving only diagonal cost phases active); at nominal $p=2$, Plan A and Plan B frozen binary policies set the second cost angle to zero ($\tilde{\gamma}_2 = 0.0$), reducing unitary expressivity to one cost-mixer alternation ($p_{\mathrm{eff}} = 1$) while cutting compiled CZ counts (`140` vs `284` one-hot and `337` domain-wall) and achieving higher held-out Plan B feasibility (`0.8732` vs `0.5846` and `0.5000`). Conditional solution quality decouples from feasibility (`H3`): Plan B `binary_grover` at $p=1$ retains higher feasibility (`0.8909` vs `0.5846`) yet worse normalized conditional optimality gap (`0.2751` vs `0.1917`) than `domain_wall` at $p=2$. A single-instance `B->D` physical `ibm_fez` pilot (`18,432` shots, `8` QPU seconds) qualitatively preserves feasibility ordering (`0.7563` binary vs `0.3418` one-hot and `0.3223` domain-wall at $p=2$), while exact classical $O(LM^2)$ dynamic programming solves every `25`-state instance in microseconds (`69/75 = 92.0%` dataset recovery; `0` held-out classical failures). Our findings quantify combined encoding–circuit–noise trade-offs within a small fixed benchmark rather than claiming algorithmic novelty over recent projector-mixer work or quantum computational advantage.

---

## 2. Keywords

Quantum Alternating Operator Ansatz; constraint-preserving mixers; one-hot XY mixer; domain-wall encoding; rank-one Grover-style projector mixer; switching Duffing oscillator; weak-form system identification; device-calibrated noise benchmarking.

---

## 3. Introduction

Discrete regime identification from noisy continuous-time observations is an established inverse problem in nonlinear dynamics [Kovacic2011Duffing, Brunton2016SINDy]. When governing physical parameters switch between piecewise-constant regimes and only noisy position measurements are available, weak-form integral projections suppress finite-difference derivative amplification [Reinbold2020WeakPDE, Messenger2021WeakSINDyODE] and reduce finite-library regime assignment to structured discrete optimization solvable exactly in $O(LM^2)$ time by classical dynamic programming [Bellman1957DP]. Although classical dynamic programming solves two-window problems trivially, the resulting constrained one-of-$M$ structure provides an interpretable physical testbed for investigating how discrete quantum encodings behave under device-calibrated superconducting noise.

Under the Quantum Alternating Operator Ansatz (QAOA) [Farhi2014QAOA, Hadfield2019Alternating], hard cardinality constraints may be enforced within the feasible subspace $\mathcal{F}$ through valid initial-state preparation paired with symmetry-preserving mixers [Wang2020XYMixers, Chancellor2019DomainWall, Bartschi2020GroverMixers]. Under noisy intermediate-scale quantum (NISQ) hardware constraints, nominal logical qubit compression alone does not dictate noisy survival: compilation onto sparse heavy-hex connectivity, two-qubit entangling gate counts, multi-controlled rotation decompositions, and thermal decoherence jointly govern feasibility loss and objective concentration [Harrigan2021PlanarQAOA, StilckFranca2021Limitations, Weidenfeller2022ScalingQAOA, Pelofske2024HeavyHex].

In this study, we compare three feasible-subspace QAOA architectures on two-window ($L=2$), five-model ($M=5$) weak-form switching-Duffing selection: `10`-qubit one-hot encoding with a first-order even–odd XY path mixer, `8`-qubit domain-wall encoding with a first-order even–odd conditional-`RX` path mixer, and `6`-qubit compact binary encoding with a symmetric per-window rank-one Grover-style projector mixer. We explicitly distinguish dimensions held fixed across all three architectures (objective function, benchmark instances, train/held-out partitions, calibration noise model, shot allocation, and sequence-group statistical protocol) from dimensions that intentionally differ (qubit count, mixer Hamiltonian, gate decomposition, compiled CZ count, and depth). In addition, we audit degenerate variational policy parameters uncovered at nominal depths $p=1$ and $p=2$, document a compilation inversion in domain-wall circuits at $p=2$, and anchor frozen `ibm_fez` density-matrix evaluations against isolated noise-channel ablations and one single-instance physical `ibm_fez` QPU pilot.

---

## 4. Related Work

### 4.1 Constrained QAOA, One-Hot XY, and Domain-Wall Encodings
Farhi, Goldstone, and Gutmann [Farhi2014QAOA] introduced QAOA with unconstrained single-qubit mixers, later generalized by Hadfield et al. [Hadfield2019Alternating] to constraint-preserving ansätze acting inside feasible subspaces. For one-hot cardinality blocks, deterministic Dicke/$W$-state preparation [Bartschi2019Dicke] and excitation-preserving XY Hamiltonians were characterized by Wang et al. [Wang2020XYMixers] and compared across ring versus complete graphs by Cook, Eidenbenz, and Bärtschi [Cook2020kVertexCover]. Because nearest-neighbor XY terms do not commute, standard gate implementations incur first-order product-formula discretization unless further compiled.

Chancellor [Chancellor2019DomainWall] introduced domain-wall encodings requiring $M-1$ qubits per $M$-valued discrete variable with two-body Ising constraint interactions, analyzed further in quantum annealing by Chen, Stollenwerk, and Chancellor [Chen2021DomainWallQA] and Berwald, Chancellor, and Dridi [Berwald2023DomainWall], alongside discrete-level encoding resource trade-offs in Sawaya et al. [Sawaya2020DLevel]. However, shifting domain walls cleanly in gate-model QAOA requires multi-qubit controlled rotations across interior wall boundaries, whose decomposed native two-qubit cost under heavy-hex routing differs markedly from annealing couplings.

### 4.2 Rank-One Projector Mixers and Recent Literature (`Xie et al. 2025`, `Choi et al. 2026`)
Compacting $M=5$ into $\lceil \log_2 M \rceil = 3$ qubits leaves invalid bitstrings `{101, 110, 111}` in the computational space. Bärtschi and Eidenbenz [Bartschi2020GroverMixers] introduced Grover-Mixer QAOA (`GM-QAOA`), shifting complexity from continuous-time mixer Trotterization to equal-superposition preparation $U$ via $U e^{-i\beta |0\cdots 0\rangle\langle 0\cdots 0|} U^\dagger$. Subsequent theoretical work examined threshold-based variants [Golden2021ThresholdQAOA] and analytical limits: **Xie et al. (2025)** (*Physical Review A* **111**, `012401`, `DOI:10.1103/PhysRevA.111.012401`, originally `arXiv:2405.03173`) proved analytical performance upper bounds for `GM-QAOA` [Xie2025GroverBound], establishing at best a quadratic enhancement in targeted sampling probabilities and exponential depth requirements for sustained scaling.

Directly relevant to subsystem factorization of projector mixers, **Choi, Lee, and Ryu (2026)** (*Quantum Science and Technology* **11**(4), `0450e4`, `DOI:10.1088/2058-9565/aebe5e`; `arXiv:2606.11530` v1 June 10, 2026 / v2 November 25, 2026) introduced **locally acting Grover mixers** [Choi2026LocallyActing]. Because global `GM-QAOA` uses an $N$-qubit multi-controlled phase gate across all variables, Choi et al. consider initial states factored as product states across $K$ disjoint subsystems, $|\psi_0\rangle = \bigotimes_{j=1}^K V_j |0\rangle^{\otimes n_j}$, and apply independent variational parameters $\beta^{(j)}$ per subsystem:

$$U_M^{\mathrm{Choi}}(\{\beta^{(j)}\}) = \prod_{j=1}^K V_j \big(I - (1 - e^{-i\beta^{(j)}})|0\rangle^{\otimes n_j}\langle 0|^{\otimes n_j}\big) V_j^\dagger,$$

comparing against global `GM-QAOA` and partitioned XY-ring mixers on Exact Cover and TSP with partial constraint encoding. Our `build_binary_grover_mixer` adopts an analogous subsystem tensor-product factorization across the $L=2$ time windows (`3` qubits per window, $|s_5\rangle = U|000\rangle$), differing in two concrete respects: (i) it evolves the symmetric local-projector sum $H_M^{\mathrm{bin}} = |s_5\rangle\langle s_5|_1 \otimes I_2 + I_1 \otimes |s_5\rangle\langle s_5|_2$ with a **single shared scalar angle** $\beta_l = \tilde{\beta}_l/\Delta_{\mathrm{total}}$ ($\Delta_{\mathrm{total}} = 2.0$) per QAOA layer rather than independent subsystem angles $\beta^{(j)}$, and (ii) it evaluates that construction alongside both one-hot XY and domain-wall path mixers under heavy-hex calibration noise, frozen-policy held-out evaluation, and sequence-group inference on switching Duffing identification. Because subsystem-local Grover mixers and direct comparisons with XY-ring mixers are established in Choi et al. [Choi2026LocallyActing] and Bärtschi and Eidenbenz [Bartschi2020GroverMixers], **we make no claim of algorithmic novelty for comparing Grover-style projector mixers against XY mixers or for subsystem projector factorization**.

### 4.3 Dynamical Model Selection & Noise-Aware Hardware Benchmarking
Nonlinear governing-equation discovery via SINDy [Brunton2016SINDy] and weak-form projections [Reinbold2020WeakPDE, Messenger2021WeakSINDyODE, Messenger2021WeakSINDyPDE] provides derivative-free objective residuals for candidate models such as Duffing oscillators [Kovacic2011Duffing]. Meanwhile, hardware QAOA studies on planar and heavy-hex superconducting chips [Harrigan2021PlanarQAOA, Weidenfeller2022ScalingQAOA, Pelofske2024HeavyHex] and theoretical noise bounds [StilckFranca2021Limitations] establish two-qubit gate error and routing SWAP overhead as primary NISQ bottlenecks.

---

## 5. Research Contributions and Literature Positioning

Because QAOA, XY mixers, domain-wall encodings, rank-one Grover-style projector mixers (both global and subsystem-local), weak-form ODE residuals, and Bellman DP are all **established prior art**, the project's defensible contribution is strictly that of a **systematic, reproducible, calibration-grounded empirical comparison** on a particular recurrent model-identification benchmark rather than a new quantum algorithm. Table 1 locates this benchmark relative to the closest literature.

| Prior Work | Mixer / Encoding | Application | Noise Model | Statistical Evaluation | Physical Hardware | Difference from This Project |
|---|---|---|---|---|---|---|
| Wang et al. (`2020`) [Wang2020XYMixers] | One-hot + ring/complete XY | Graph coloring / $k$-sum | Analytical + noiseless | Deterministic spectra / sims | None | No domain-wall, no binary projector, no device noise or Duffing |
| Chancellor (`2019`) [Chancellor2019DomainWall] | Domain-wall encoding & 2-body mixers | Discrete QUBO / Ising | Annealing / noiseless | Synthetic scaling | D-Wave context | Introduces domain-wall; lacks gate-model `ibm_fez` CZ/noise head-to-head |
| Bärtschi & Eidenbenz (`2020`) [Bartschi2020GroverMixers] | Global rank-one Grover mixer (`GM-QAOA`) | TSP, $k$-Vertex Cover, Portfolio | Noiseless statevector | Problem benchmarks | None | Foundational `GM-QAOA`; lacks domain-wall or calibrated heavy-hex noise |
| Berwald et al. (`2023`) [Berwald2023DomainWall] | Domain-wall vs one-hot | Annealing QUBO | Physical quantum annealer | Hardware annealing metrics | D-Wave annealer | Quantum annealing rather than gate-based QAOA mixers on heavy-hex |
| Weidenfeller et al. (`2022`) [Weidenfeller2022ScalingQAOA] & Pelofske et al. (`2024`) [Pelofske2024HeavyHex] | Standard $X$-mixer QAOA (unconstrained/QUBO) | MaxCut & higher-order spin glass | IBM heavy-hex hardware | Scaling & approximation metrics | IBM superconducting QPUs | Focuses on unconstrained heavy-hex scaling; not constraint-preserving mixers |
| Xie et al. (`2025`, *PRA*) [Xie2025GroverBound] | `GM-QAOA` theoretical bounds | Combinatorial cost distributions | Noiseless analytical bounds | Asymptotic bounds | None | Proves ideal amplitude upper bounds; lacks experimental noise benchmarking |
| Choi et al. (`2026`, *QST*) [Choi2026LocallyActing] | Local subsystem Grover mixers (independent $\beta^{(j)}$) vs partitioned XY-ring | Exact Cover, TSP (partial encoding) | Noiseless circuit/statevector analysis | Approximation ratios & gate counts | None | Precedes our local projector vs XY contrast; lacks domain-wall, heavy-hex noise model, frozen-policy held-out tests, `ibm_fez` pilot, or Duffing |
| **This Benchmark** | **One-hot XY (`10Q`), Domain-wall (`8Q`), Symmetric Binary Projector (`6Q`)** | **2-window weak-form Duffing selection ($M=5, L=2$)** | **Frozen `ibm_fez` `density_matrix` + `CP-12.1` ablations** | **Group-clustered (`df=4`, `df=9`), Holm 6-test, Kendall's $W$** | **Single `B->D` `ibm_fez` pilot (`18,432` shots)** | **Controlled empirical benchmark uniting all 3 encodings, heavy-hex routing/noise, degenerate policy audit, and classical DP baseline** |

Concretely, this project contributes:
1. A verified open codebase implementing all three architectures (`10Q`, `8Q`, `6Q`) on an identical weak-form switching-Duffing objective (`M=5, L=2`).
2. Frozen-policy held-out evaluation without per-instance reoptimization under an immutable `ibm_fez` calibration-derived noise model across two nested cohorts kept strictly unpooled (`df=4` Plan A, `df=9` Plan B).
3. Mathematical decomposition of two optimizer-selected policy degeneracies ($p=1$ mixer collapse and $p=2$ binary $\tilde{\gamma}_2 = 0$ reduction to $p_{\mathrm{eff}} = 1$ unitary depth), compilation inversion in `domain_wall` at $p=2$, `H3` feasibility–quality decoupling, and `CP-12.1` isolated noise ablations.
4. Grounding against exact $O(LM^2)$ classical DP (`Bellman1957DP`) and one `18,432`-shot physical `ibm_fez` pilot, explicitly avoiding overclaims of algorithmic novelty or quantum speedup.

---

## 6. Mathematical Problem Formulation

We consider a harmonically forced switching Duffing oscillator [Kovacic2011Duffing] governed piecewise on $t \in [0, 20]$ with interior switch at $t_s = 10.0$:

$$\ddot{x}(t) + \delta\,\dot{x}(t) + \alpha_r\,x(t) + \beta_r\,x^3(t) = F\cos(\omega t),$$

with fixed parameters $x(0)=0.5$, $\dot{x}(0)=0.0$, $\delta=0.2$, $F=2.5$, $\omega=1.4$, and five candidate regimes $\mathcal{M} = \{A, B, C, D, E\}$ defined by $(\alpha_r, \beta_r)$: `A: (0.2, 0.3)` (`soft_hardening`), `B: (1.0, 1.5)` (`moderate_hardening`), `C: (-1.0, 1.0)` (`bistable_double_well`), `D: (2.5, 3.5)` (`strong_hardening`), and `E: (4.5, 0.4)` (`linear_dominated_stiff`). Trajectories are integrated piecewise across $t_s$ via SciPy `DOP853` (`1001` samples/segment, `rtol=1e-9`, `atol=1e-11`), exposing position-only measurements $y(t) = x(t) + \varepsilon(t)$, $\varepsilon \sim \mathcal{N}(0, 0.01^2)$. Each window $t \in \{1, 2\}$ ($L=2$) is projected against $K=8$ compact-support $L^2$-normalized polynomial bump functions $\psi_k(t) \propto (1 - u_k(t)^2)^4$ (`support_fraction = 0.45`, clamped to $u_k \in [-1, 1]$) whose endpoints satisfy $\psi_k = \psi_k' = \psi_k'' = 0$ [Messenger2021WeakSINDyODE, Reinbold2020WeakPDE]. Integration by parts yields trapezoidal residuals $D_{t,m} = \frac{1}{K}\sum_{k=1}^K r_{t,m,k}^2 \in \mathbb{R}_{\ge 0}$, defining the selection objective over $s = (s_1, s_2) \in \{0,\dots,4\}^2$ (`25` assignments, no model-count or activation variables):

$$C(s_1, s_2) = D_{1, s_1} + D_{2, s_2} + \gamma_s\,\mathbf{1}(s_1 \neq s_2), \qquad \gamma_s = 0.05.$$

---

## 7. Classical Reference Method

Exact Bellman dynamic programming [Bellman1957DP] evaluates $V[0, m] = D_{1,m}$ and $V[t, m] = D_{t+1,m} + \min_{m'}\{V[t-1, m'] + \gamma_s\mathbf{1}(m' \neq m)\}$ in $O(LM^2)$ time and $O(LM)$ space, matching 25-state exhaustive enumeration identically on all `75` CP-13 instances in microseconds. Exact DP establishes the ground-truth minimum $C_{\min}$ and maximum $C_{\max}$ of the finite selection problem; QAOA provides no runtime or accuracy advantage over classical $O(LM^2)$ DP.

Across the immutable 75-instance CP-13 benchmark (`CP-13` / `CP-13.1`), exact DP recovers **`69/75` (`92.0%`)** true two-window sequences overall: **`39/45` (`86.7%`)** in training and **`30/30` (`100.0%`)** in the held-out split. All six misidentifications occur exclusively in training groups **`D->E`** (`3/3` predicted as `D->D`, min cost `0.0416`–`0.0421`) and **`E->D`** (`3/3` predicted as `E->E`, min cost `0.0294`–`0.0316`), where switching penalty $\gamma_s = 0.05$ outweighs stiff regime residual contrast under observation noise. Thus, 100% held-out classical recovery is conditional on the realized held-out groups and does not demonstrate out-of-sample recovery on `D->E` or `E->D`.

---

## 8. Feasible-State Encodings and Mixers

All three architectures represent `M=5` candidates across `L=2` windows using Qiskit little-endian qubit indexing (`model m` MSB-first codeword `b_{n-1}...b_0` places `b_0` on register qubit `0`; Fig. 2). Initial-state unitaries $U$ per window are constructed via unitary `StatePreparation` without resets (`w0`, `w1` registers), retaining $U$ and $U^\dagger$.

![Three Feasible-Subspace QAOA Architectures](figures/fig2_encoding_mixer_architectures.png)
*Figure 2. Comparison of the three feasible-subspace QAOA architectures evaluated on two-window switching-Duffing selection ($M=5, L=2$). Compiled CZ counts and depths reflect Plan B held-out means on layout `[140..122]` (`*` indicates that frozen Plan B `binary_grover` $p=2$ carries $\tilde{\gamma}_2 = 0.0$, skipping layer-2 cost unitaries to yield $p_{\mathrm{eff}} = 1$ unitary expressivity; when $\tilde{\gamma}_2 \ne 0$ in CP-10 `B->D`, compiled `binary_grover_p2` has `208` CZ and depth `457`).*

### 8.1 One-Hot Encoding + XY Path Mixer (`10` Qubits)
- **Codewords (`5` qubits/window)**: `A:10000`, `B:01000`, `C:00100`, `D:00010`, `E:00001`; initial state $|W_5\rangle \otimes |W_5\rangle$.
- **Cost unitary $U_C(\theta)$**: Exact diagonal phase gates `P(-theta * D[t, m])` plus cross-window `CP(+theta * gamma_s)` (omitting $+\gamma_s$ as global phase).
- **Approximate Mixer $U_M(\beta)$**: Nearest-neighbor XY path Hamiltonian $\sum_{k=0}^3 \frac{1}{2}(X_k X_{k+1} + Y_k Y_{k+1})$ [Wang2020XYMixers] implemented as a **first-order even–odd product-formula approximation** (`trotter_steps = 1`, even pairs `(0,1),(2,3)` then odd `(1,2),(3,4)`) via `XXPlusYYGate(2*beta)`—NOT exact continuous-time matrix exponentiation.

### 8.2 Domain-Wall Encoding + Conditional-`RX` Path Mixer (`8` Qubits)
- **Codewords (`4` qubits/window)**: Monotonic `A:0000`, `B:1000`, `C:1100`, `D:1110`, `E:1111` [Chancellor2019DomainWall]; uniform superposition over the 5 monotonic strings.
- **Cost unitary $U_C(\theta)$**: Exact telescoping local `P(-theta*(D[t,j+1]-D[t,j]))` plus exact domain-wall equality indicator cross-window `P` and bilinear `CP` couplings (omitting $\sum_t D_{t,0}$ global phase).
- **Approximate Mixer $U_M(\beta)$**: Adjacent path transitions via **first-order even–odd product-formula approximation** (`trotter_steps = 1`): 1-controlled `RX(2*beta)` at endpoints `(0,1),(3,4)` and `X`-conjugated 2-controlled `mcrx(2*beta)` for interior moves `(1,2),(2,3)`. Both path mixers share local spectral width $\Delta_{\mathrm{local}} = 2\sqrt{3}$, $\Delta_{\mathrm{total}} = 4\sqrt{3}$.

### 8.3 Compact Binary Encoding + Symmetric Rank-One Projector Mixer (`6` Qubits)
- **Codewords (`3` qubits/window)**: `A:000`, `B:001`, `C:010`, `D:011`, `E:100` (invalid `{101, 110, 111}`); initial state $|s_5\rangle \otimes |s_5\rangle = (U|000\rangle)^{\otimes 2}$.
- **Cost unitary $U_C(\theta)$**: Exact 5-state boolean polynomial `P` and `CP` gates plus an uncomputed bitwise-XOR `mcphase(+theta*gamma_s)` cross-window oracle (`sum_t D[t,A] + gamma_s` omitted as global phase).
- **Exact Per-Window Projector Mixer $U_M(\beta)$**: Implements the exact evolution of $H_M^{\mathrm{bin}} = |s_5\rangle\langle s_5|_1 \otimes I_2 + I_1 \otimes |s_5\rangle\langle s_5|_2$ ($\Delta_{\mathrm{local}} = 1.0$, $\Delta_{\mathrm{total}} = 2.0$) using a single shared parameter $\beta$ across both registers:
  $$U_M^{\mathrm{bin}}(\beta) = \big(U e^{-i\beta|000\rangle\langle 000|} U^\dagger\big) \otimes \big(U e^{-i\beta|000\rangle\langle 000|} U^\dagger\big),$$
  realized via $U^\dagger \rightarrow X^{\otimes 3} \rightarrow \mathrm{mcphase}(-\beta) \rightarrow X^{\otimes 3} \rightarrow U$ per window (exact matrix exponential with zero Trotter error, distinct from unordered Grover amplitude-amplification search and using shared $\beta$ unlike Choi et al.'s independent subsystem parameters $\beta^{(j)}$ [Choi2026LocallyActing]). Crucially, across all three `cost_layers` and `mixers` builders, an explicit exact zero scalar angle ($\theta = 0.0$ or $\beta = 0.0$) triggers an early return omitting that layer's gates (`0` gates emitted), whereas tiny non-zero machine values (`1.85e-21`, `1.67e-18`) still emit the full parameterized circuit block.

---

## 9. QAOA Methodology and Controlled Three-Architecture Protocol

Given feasible range $R_C = C_{\max} - C_{\min} > 0$ and mixer width $\Delta_{\mathrm{total}}$, COBYLA [Powell1994COBYLA] optimizes bounded dimensionless angles $(\tilde{\boldsymbol{\gamma}}, \tilde{\boldsymbol{\beta}}) \in [0, 2\pi]^{2p}$ noiselessly (`Statevector`, `max_evaluations = 250`, `rhobeg = 0.5`, `tol = 1e-4`; matched independent `SeedSequence([seed, p])` restarts: `4` Plan A, `8` Plan B) minimizing normalized cost $(\langle C \rangle - C_{\min})/R_C$. Physical circuit angles map per instance via $\gamma_{\mathrm{circuit}} = \tilde{\gamma}/R_C$ and $\beta_{\mathrm{circuit}} = \tilde{\beta}/\Delta_{\mathrm{total}}$.

Under **H6 shared-policy selection** (`CP-14.2 / CP-14.3`), candidate pools consist solely of the `N_train` individually optimized training parameter vectors plus one group-balanced Euclidean centroid, scored across training instances (`1,440` evals Plan A; `12,420` evals Plan B; `0` held-out leakage). The six selected policies ($3$ encodings $\times$ $2$ depths $p \in \{1,2\}$) are then held fixed for **frozen-policy held-out evaluation without per-instance reoptimization**; $p=0$ evaluates the parameter-free initial state $|\psi_0\rangle$.

Table 2 explicitly documents what is and is not controlled across the three-architecture comparison, confirming that observed noisy feasibility differences reflect the **combined** interplay of encoding, mixer factorization, gate decomposition, routing, and noise accumulation rather than a single isolated factor.

| Experimental Dimension | Controlled / Matched? | Evidence and Qualification |
|---|---|---|
| Candidate model-selection objective | **Yes** | Identical raw weak-form matrix $D_{\mathrm{raw}}$ (`CP-01`) and $\gamma_s = 0.05$ (`CP-02`) across all encodings (`25` assignments). |
| Underlying benchmark instances | **Yes** | Identical 30 Plan A (`CP-15/16A`) and 75 Plan B (`CP-13/17/18`) trajectories and observation seeds evaluated for all 3 encodings. |
| Training and held-out split | **Yes** | Identical sequence-group splits (`split_seed = 202613` Plan B; salted SHA-256 subset Plan A) with `0` held-out leakage in H6 selection. |
| Frozen noise-model snapshot | **Yes** | Identical `ibm_fez` (`v1.3.37`, `2026-12-19T15:26:11Z`) snapshot and `NoiseModel` (`sha256: b66e897b...`) on connected subgraph prefixes of `[140..122]`. |
| Measurement shot budget | **Yes** | Identical `2,048` shots/seed $\times$ `5` seeds Plan A (`10,240`/ckt) and $\times$ `10` seeds Plan B (`20,480`/ckt); QPU pilot `2,048` shots/ckt. |
| Statistical testing protocol | **Yes** | Identical sequence-group aggregation (`df=4` Plan A; `df=9` Plan B), two-sided paired $t$-tests, `B=2,000` bootstrap, 6-test Holm control. |
| Qubit count | **No (architectural)** | `10` (`one_hot`), `8` (`domain_wall`), `6` (`binary_grover`) logical/active physical qubits (`[140..122]` connected prefixes). |
| Circuit architecture & feasible encoding | **No (architectural)** | Dense one-of-5 (`5Q/win`), monotonic thermometer (`4Q/win`), compact binary with `3` invalid bitstrings/window (`3Q/win`). |
| Compiled CZ count | **No (architecture/policy outcome)** | Plan B means: `130/197/284` (`one_hot` $p=0/1/2`), `55/120/337` (`domain_wall`), `10/108/140` (`binary_grover`; `208` in CP-10 `p=2`). |
| Compiled circuit depth | **No (architecture/policy outcome)** | Plan B means: `343/443/601` (`one_hot`), `161/236/719` (`domain_wall`), `23/182/270` (`binary_grover`; `457` in CP-10 `p=2`). |
| Mixer Hamiltonian & evolution method | **No (architectural)** | `one_hot` XY and `domain_wall` conditional-`RX` use `trotter_steps=1` product formulas ($\Delta=4\sqrt{3}$); `binary_grover` uses exact per-window projectors ($\Delta=2.0$). |

---

## 10. Dataset and Experimental Design

Instances originate from the 75-instance CP-13 dataset (`25` true ordered pairs $\times$ `3` observation seeds), split by **sequence group** (`split_seed = 202613`) into `15` training groups (`45` instances, containing anchor `B->D` and both classical failure groups `D->E`, `E->D`) and `10` disjoint held-out groups (`30` instances; Fig. 3). **Plan A (`n=5` held-out groups, $\mathrm{df}=4$) is strictly nested inside Plan B (`n=10` held-out groups, $\mathrm{df}=9$) and the two cohorts are NEVER pooled into `n=15`**:
- **Plan A (`CP-15`, `CP-16A`, `CP-16B`, `CP-16B.1`)**: `5` training groups (`A->A, D->B, D->E, E->A, E->D`, `15` instances, `360` COBYLA restarts) and `5` held-out groups (`A->D, A->E, B->B, B->C, D->D`, `15` instances), `270` circuits $\times$ `5` Aer seeds (`2000..2004`) $\times$ `2,048` shots (`2,764,800` shots).
- **Plan B (`CP-17`, `CP-18`, `CP-18.1`, `CP-19`)**: `15` training groups (`45` instances, `2,160` restarts) and `10` held-out groups (`A->D, A->E, B->A, B->B, B->C, C->B, C->D, C->E, D->D, E->B`, `30` instances), `675` circuits $\times$ `10` Aer seeds (`2000..2009`) $\times$ `2,048` shots (`13,824,000` primary + `2,304` reconciled pre-campaign smoke-test shots).

![Overall Research Pipeline and Synthesis Workflow](../../results/cp20_scientific_synthesis/figures/cp20_research_workflow_and_design.png)
*Figure 1. Research workflow linking weak-form modelling (`CP-01`–`CP-02`), three QAOA encodings (`CP-03`–`CP-07`), nested Plan A/Plan B evaluations (`CP-15`–`CP-19`), single-instance hardware and ablation studies (`CP-10`–`CP-12.2`), and offline synthesis (`CP-20`).*

![Nested Plan A vs Plan B Experimental Design](figures/fig3_nested_plan_a_plan_b_design.png)
*Figure 3. Partitioning of the 75-instance CP-13 dataset showing Plan A's 5 held-out sequence groups strictly nested inside Plan B's 10 held-out groups, strict training placement of classical failure groups (`D->E`, `E->D`), and frozen-policy non-pooling controls.*

---

## 11. Noise Model and Simulation Methodology

Level B evaluations run strictly offline under `AerSimulator(method="density_matrix", enable_truncation=True)` constructed from `ibm_fez_calibration_cp10_20261219T154053Z.json` (`v1.3.37`, updated `2026-12-19T15:26:11Z`, `noise_model_sha256: b66e897b...`, device medians $T_1 = 139.2\ \mu\mathrm{s}$, $T_2 = 98.2\ \mu\mathrm{s}$, readout error $= 0.01196$, CZ error $= 0.002422$). Circuits compile (`optimization_level = 1`, `seed_transpiler = 42`, dynamical decoupling and twirling disabled) onto connected 6-, 8-, and 10-qubit prefixes of `[140, 141, 142, 143, 144, 145, 136, 123, 124, 122]`, verified noiselessly against statevector evolution (`tol <= 1e-10`). Density-matrix simulations model calibrated depolarizing, thermal relaxation, and assignment channels only, omitting crosstalk, drift, and leakage.

---

## 12. Plan A Results (`CP-15`, `CP-16A`, `CP-16B`, `CP-16B.1`)

### 12.1 Ideal Training Optimization & H6 Policy Selection (`CP-15`)
Across `90` training problems (`23,834` COBYLA evals), mean best training normalized costs are `0.2921` (`one_hot`, `domain_wall`) and `0.3000` (`binary_grover`) at $p=1$, improving at $p=2$ to `0.1423` (`one_hot`, `domain_wall`) and `0.0857` (`binary_grover`). Under H6 scoring (`1,440` training evals, `0` held-out leakage), all three $p=1$ policies collapse in mixer angle (`beta_tilde <= 3.34e-18`, $J_{\mathrm{train}} = 0.333452$, $P^\star = 0.040000$; Section 14.3). At $p=2$, `one_hot` and `domain_wall` select group-balanced centroids ($J_{\mathrm{train}} = 0.227484$, $P^\star = 0.040250$), while `binary_grover` selects `cp13_D_B_r1` ($\tilde{\gamma}=[2.401554, 0.0]$, $\tilde{\beta}=[5.785348, 4.218443]$, $J_{\mathrm{train}} = 0.135887$, $P^\star = 0.098102$) with layer-2 cost angle exactly zero.

### 12.2 Frozen-Policy Held-Out Feasibility and Conditional Solution Quality ($n = 5$ Groups)
| Encoding | Nominal $p$ | Eff. Unitary Depth | Mean CZ / Depth | Mean $P(\mathrm{Feas})$ | Mean $P^\star$ | Mean $E[C\mid\mathcal{F}]$ | Mean $\widetilde{C}_{\mathrm{cond}}$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `one_hot` | 0 | 0 | 130 / 343 | `0.700098` | `0.027813` | `322.32` | `0.290228` |
| `one_hot` | 1 | 0* | 197 / 443 | `0.603457` | `0.023711` | `325.26` | `0.291527` |
| `one_hot` | 2 | 2 | 284 / 601 | `0.497168` | `0.009733` | `370.99` | `0.271372` |
| `domain_wall` | 0 | 0 | 55 / 161 | `0.869824` | `0.035879` | `324.67` | `0.292579` |
| `domain_wall` | 1 | 0* | 120 / 236 | `0.791270` | `0.033398` | `323.81` | `0.294309` |
| `domain_wall` | 2 | 2 | 337 / 719 | `0.584160` | `0.013757` | `358.72` | `0.274708` |
| `binary_grover` | 0 | 0 | 10 / 23 | `0.972754` | `0.040313` | `335.75` | `0.298000` |
| `binary_grover` | 1 | 0* | 108 / 182 | `0.888066` | `0.035430` | `323.73` | `0.293689` |
| `binary_grover` | 2 | 1† | 140 / 270 | `0.867578` | `0.060716` | `299.37` | `0.201705` |

*Notes*: `*` $p=1$ active cost layer + near-identity mixer leaves ideal computational-basis probabilities unchanged (`P=1/25`). `†` Plan A `binary_grover` $p=2$ has exact $\tilde{\gamma}_2 = 0.0$ ($p_{\mathrm{eff}} = 1$ unitary depth). Objective spans $R_C$ vary `164x` (`D->D` `19.44` vs `A->E` `3190.32`), inflating raw $E[C\mid\mathcal{F}]$ at $p=2$ even as equal-weight normalized $\widetilde{C}_{\mathrm{cond}}$ declines.

---

## 13. Plan B Results (`CP-17`, `CP-18`, `CP-18.1`, `CP-19`)

### 13.1 Ideal Training Optimization & H6 Policy Selection (`CP-17`)
Across `270` training problems (`172,885` COBYLA evals), mean best training normalized costs are `0.2174` (`one_hot`, `domain_wall`) and `0.2192` (`binary_grover`) at $p=1$, improving at $p=2$ to `0.1069` and `0.0731`. Under H6 selection (`12,420` evals, `0` held-out leakage), $p=1$ again selects `cp13_A_A_r0` ($\tilde{\beta}_1 \le 3.34\times 10^{-18}$, $J_{\mathrm{train}} = 0.296289$, $P^\star = 0.040000$), while $p=2$ selects centroids for `one_hot` and `domain_wall` ($J_{\mathrm{train}} = 0.188939$, $P^\star = 0.052525$) and `cp13_A_C_r0` for `binary_grover` ($\tilde{\gamma}=[1.350388, 0.0]$, $\tilde{\beta}=[4.634760, 5.542886]$, $J_{\mathrm{train}} = 0.119110$, $P^\star = 0.067752$) with $\tilde{\gamma}_2 = 0.0$.

### 13.2 Frozen-Policy Held-Out Feasibility and Conditional Solution Quality ($n = 10$ Groups, Nested)
| Encoding | Nominal $p$ | Eff. Unitary Depth | Mean CZ / Depth | Mean $P(\mathrm{Feas}) \pm \mathrm{SD}$ | Mean $P^\star$ | Mean $E[C\mid\mathcal{F}]$ | Mean $\widetilde{C}_{\mathrm{cond}}$ | Full TVD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `one_hot` | 0 | 0 | 130 / 343 | `0.697607 +/- 0.000000` | `0.027788` | `296.99` | `0.272987` | `0.302393` |
| `one_hot` | 1 | 0* | 197 / 443 | `0.601724 +/- 0.000024` | `0.023872` | `298.06` | `0.273416` | `0.398276` |
| `one_hot` | 2 | 2 | 284 / 601 | `0.499979 +/- 0.003064` | `0.012236` | `177.72` | `0.190363` | `0.502929` |
| `domain_wall` | 0 | 0 | 55 / 161 | `0.866943 +/- 0.000000` | `0.034966` | `301.83` | `0.276267` | `0.133057` |
| `domain_wall` | 1 | 0* | 120 / 236 | `0.785640 +/- 0.000171` | `0.032021` | `298.98` | `0.275146` | `0.214360` |
| `domain_wall` | 2 | 2 | 337 / 719 | `0.584564 +/- 0.008871` | `0.016976` | `176.48` | `0.191710` | `0.439013` |
| `binary_grover` | 0 | 0 | 10 / 23 | `0.971191 +/- 0.000000` | `0.038872` | `304.32` | `0.278840` | `0.036514` |
| `binary_grover` | 1 | 0* | 108 / 182 | `0.890876 +/- 0.002781` | `0.035527` | `298.29` | `0.275128` | `0.109124` |
| `binary_grover` | 2 | 1† | 140 / 270 | `0.873237 +/- 0.002030` | `0.050951` | `104.51` | `0.131005` | `0.156505` |

![Cross-Plan Held-Out Feasibility Separation](../../results/cp20_scientific_synthesis/figures/cp20_cross_plan_feasibility_and_h2.png)
*Figure 4. Mean held-out sequence-group feasibility probabilities plotted strictly separately for Plan A ($n=5, \mathrm{df}=4$) and Plan B ($n=10, \mathrm{df}=9$, nested).*

![Depth vs Feasibility and Conditional Optimality Gap](../../results/cp20_scientific_synthesis/figures/cp20_depth_vs_feasibility_and_quality.png)
*Figure 5. Depth trade-offs across nominal $p=0 \to 1 \to 2$ showing feasibility loss alongside exploratory $p=2$ reductions in normalized conditional optimality gap.*

---

## 14. Statistical Analysis and Degenerate-Policy Audit

### 14.1 Primary Confirmatory H2 Inference (`Holm–Bonferroni` 6-Test Families)
Preregistered two-sided paired Student $t$-tests and group-cluster percentile bootstraps (`B=2,000`, `SeedSequence(2026142)`) evaluated separately for Plan A ($\mathrm{df}=4$) and Plan B ($\mathrm{df}=9$) with Holm–Bonferroni [Holm1979HolmBonferroni] familywise $\alpha = 0.05$:

| Contrast ($a - b$) | $p$ | Plan A $\bar{d}$ (`SD`) | Plan A $t$ ($\mathrm{df}=4$) | Plan A $p_{\mathrm{raw}}$ | Plan A $p_{\mathrm{holm}}$ | Plan A 95% Student-$t$ / Boot CI | Plan B $\bar{d}$ (`SD`) | Plan B $t$ ($\mathrm{df}=9$) | Plan B $p_{\mathrm{raw}}$ | Plan B $p_{\mathrm{holm}}$ | Plan B 95% Student-$t$ / Boot CI |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| `OH - DW` | 1 | `-0.187812` (`0.000327`) | `-1284.99` | `2.201e-12` | `1.320e-11` | `[-0.188218,-0.187407]` / `[-0.188047,-0.187559]` | `-0.183916` (`0.000173`) | `-3370.45` | `9.072e-29` | `5.443e-28` | `[-0.184039,-0.183793]` / `[-0.184009,-0.183809]` |
| `OH - Bin` | 1 | `-0.284609` (`0.003117`) | `-204.17` | `3.452e-09` | `1.381e-08` | `[-0.288480,-0.280739]` / `[-0.286895,-0.282227]` | `-0.289152` (`0.002804`) | `-326.11` | `1.220e-19` | `4.881e-19` | `[-0.291158,-0.287146]` / `[-0.290588,-0.287363]` |
| `DW - Bin` | 1 | `-0.096797` (`0.003257`) | `-66.44` | `3.074e-07` | `9.221e-07` | `[-0.100842,-0.092752]` / `[-0.099258,-0.094297]` | `-0.105236` (`0.002785`) | `-119.48` | `1.023e-15` | `3.070e-15` | `[-0.107228,-0.103244]` / `[-0.106669,-0.103480]` |
| `OH - DW` | 2 | `-0.086992` (`0.013642`) | `-14.26` | `1.405e-04` | `1.405e-04` | `[-0.103931,-0.070054]` / `[-0.097858,-0.076803]` | `-0.084585` (`0.009757`) | `-27.41` | `5.548e-10` | `5.548e-10` | `[-0.091565,-0.077605]` / `[-0.090101,-0.078798]` |
| `OH - Bin` | 2 | `-0.370410` (`0.003376`) | `-245.35` | `1.656e-09` | `8.278e-09` | `[-0.374602,-0.366218]` / `[-0.373047,-0.367845]` | `-0.373258` (`0.003031`) | `-389.48` | `2.468e-20` | `1.234e-19` | `[-0.375426,-0.371091]` / `[-0.375186,-0.371561]` |
| `DW - Bin` | 2 | `-0.283418` (`0.010360`) | `-61.17` | `4.278e-07` | `9.221e-07` | `[-0.296282,-0.270554]` / `[-0.291042,-0.275189]` | `-0.288674` (`0.009961`) | `-91.64` | `1.112e-14` | `2.224e-14` | `[-0.295799,-0.281548]` / `[-0.294882,-0.283082]` |

Every contrast yields uniform `0/0/5` (Plan A) and `0/0/10` (Plan B) win/tie/loss ordering. Extreme $|t|$-statistics (e.g., $t=-3370.45$ for $p=1$ `OH-DW`) arise mathematically because both architectures compile identical gate skeletons across instances at $p=1$ ($\tilde{\beta}_1 \approx 0$ eliminates instance-dependent mixing), leaving between-group SD $\sim 1.73\times 10^{-4}$ dominated by finite-shot Monte Carlo noise relative to $\bar{d}=-0.1839$. Thus, large $|t|$ reflects high simulation precision on a small fixed cohort rather than universal physical effect size.

### 14.2 Secondary Kendall's $W$ & Exploratory Metrics (`H3`, `H4`, `CP-12.1`)
Tie-corrected Kendall's $W$ [Kendall1939Rankings] equals `1.000000` (`[1.000000, 1.000000]`) at $p=1,2$ in both plans as a descriptive concordance metric. All `p=0` comparisons, $P^\star$, conditional cost metrics, `H3` decoupling (`binary_grover p=1` $P(\mathrm{Feas})=0.8909$, $\widetilde{C}_{\mathrm{cond}}=0.2751$ vs `domain_wall p=2` $0.5846$, $0.1917$; Fig. 6), and cross-strata correlation ($r=-0.8869$; Fig. 7 left) carry zero confirmatory $p$-values. Controlled `SuperOp` channel ablations (`CP-12.1`, residual `depol_error` held fixed within `1e-15`; Fig. 7 right) establish on `B->D` that removing CZ error yields the top $p=2$ feasibility recovery (`+0.1922`, `+0.1771`, `+0.0832`), thermal relaxation ranks second (`+0.0655`, `+0.0799`, `+0.0282`), and readout dominates shallow `binary_grover_p0` (`+0.0224`).

![Descriptive Feasibility vs Conditional Quality](../../results/cp19_plan_b_held_out_inference/figures/cp19_feasibility_vs_quality_decoupling.png)
*Figure 6. Exploratory feasibility versus normalized conditional optimality gap across all 9 Plan B held-out strata showing `H3` decoupling.*

![Circuit Complexity and Noise Ablations](figures/fig7_circuit_complexity_and_noise_ablation.png)
*Figure 7. Observational CZ–feasibility scaling across Plan B held-out strata (left, exploratory $r = -0.8869$) contrasted with controlled CP-12.1 leave-one-out channel ablations on single-instance `B->D` (right).*

### 14.3 Mathematical Interpretation of Degenerate QAOA Policies (`p=1` & `p=2`)
Direct inspection of [`cp21_policy_activity_table.json`](cp21_policy_activity_table.json) and `build_qaoa_circuit` against anchor `cp13_B_D_r0` ($R_C = 36.438680$, $\Delta_{\mathrm{total}} \in \{4\sqrt{3}, 2.0\}$) establishes the exact structure of all 12 frozen policies:

| Plan | Encoding | Nom. $p$ | Normalized $(\tilde{\gamma}, \tilde{\beta})$ | Anchor `B->D` Phys. $(\gamma, \beta)$ | Active Cost | Active Mixer | Unitary Action & Physical Gate Interpretation |
|---|---|---:|---|---|---:|---:|---|
| Plan A | `one_hot` | 1 | `[6.283135]`, `[1.28e-20]` | `[0.172430]`, `[1.85e-21]` | 1 | 0* | $U_M(\beta_1)\approx I$, $U_C(\gamma_1)$ active (`15` cost + `8` emitted mixer gates -> `197` CZ). |
| Plan A | `domain_wall` | 1 | `[5.783185]`, `[0.0]` | `[0.158710]`, `[0.0]` | 1 | 0 | $U_M(0)=I$ exact (`0` mixer gates emitted), $U_C(\gamma_1)$ active (`20` cost gates -> `120` CZ). |
| Plan A | `binary_grover` | 1 | `[5.783185]`, `[3.34e-18]` | `[0.158710]`, `[1.67e-18]` | 1 | 0* | $U_M(\beta_1)\approx I$, $U_C(\gamma_1)$ active (`21` cost + `18` emitted mixer gates -> `108` CZ). |
| Plan A | `one_hot` | 2 | `[4.988383, 2.218792]`, `[4.218623, 6.108652]` | `[0.136898, 0.060891]`, `[0.608906, 0.881708]` | 2 | 2 | Genuine $p_{\mathrm{eff}}=2$ (`15+8` gates $\times 2$). |
| Plan A | `domain_wall` | 2 | `[4.988381, 2.218770]`, `[4.218630, 6.108656]` | `[0.136898, 0.060891]`, `[0.608907, 0.881708]` | 2 | 2 | Genuine $p_{\mathrm{eff}}=2$ (`20+20` gates $\times 2$). |
| Plan A | `binary_grover` | 2 | `[2.401554, 0.0]`, `[5.785348, 4.218443]` | `[0.065907, 0.0]`, `[2.892674, 2.109222]` | 1 | 2 | $\gamma_2=0$ exact $\implies U_C(0)=I$ (`0` gates); unitary $U_M(\beta_1+\beta_2)U_C(\gamma_1)$, $p_{\mathrm{eff}}=1$ unitary, 2 physical mixers (`140` CZ). |
| Plan B | `one_hot` | 1 | `[6.283135]`, `[1.28e-20]` | `[0.172430]`, `[1.85e-21]` | 1 | 0* | Identical `A->A_r0` $p=1$ boundary policy; cost layer active (`197` CZ). |
| Plan B | `domain_wall` | 1 | `[5.783185]`, `[0.0]` | `[0.158710]`, `[0.0]` | 1 | 0 | Identical `A->A_r0` $p=1$ boundary policy; `0` mixer gates (`120` CZ). |
| Plan B | `binary_grover` | 1 | `[5.783185]`, `[3.34e-18]` | `[0.158710]`, `[1.67e-18]` | 1 | 0* | Identical `A->A_r0` $p=1$ boundary policy; cost + near-zero mixer emitted (`108` CZ). |
| Plan B | `one_hot` | 2 | `[4.014650, 1.678635]`, `[4.754659, 6.091024]` | `[0.110176, 0.046067]`, `[0.686276, 0.879164]` | 2 | 2 | Genuine $p_{\mathrm{eff}}=2$ (`284` CZ). |
| Plan B | `domain_wall` | 2 | `[4.014693, 1.678703]`, `[4.754666, 6.091021]` | `[0.110177, 0.046069]`, `[0.686277, 0.879163]` | 2 | 2 | Genuine $p_{\mathrm{eff}}=2$ (`337` CZ). |
| Plan B | `binary_grover` | 2 | `[1.350388, 0.0]`, `[4.634760, 5.542886]` | `[0.037059, 0.0]`, `[2.317380, 2.771443]` | 1 | 2 | $\gamma_2=0$ exact $\implies U_C(0)=I$; unitary $U_M(\beta_1+\beta_2)U_C(\gamma_1)$, $p_{\mathrm{eff}}=1$ unitary, 2 physical mixers (`140` CZ vs `208` in CP-10). |

Two essential mathematical facts emerge:
1. **$p=1$ circuits are not completely identity**: Only $U_M(\beta_1) = e^{-i0 H_M} = I$ collapses at $p=1$; $U_C(\gamma_1)$ remains non-zero ($\tilde{\gamma}_1 \in \{5.783, 6.283\}$) and injects physical cost-layer gate noise (`197/120/108` CZ vs `130/55/10` at $p=0$). In ideal noiseless simulation, computational-basis measurement commutes with diagonal $U_C(\gamma_1)$, preserving uniform probabilities $P(x)=1/25$, whereas noisy execution degrades feasibility below $p=0$ purely due to idle/cost-layer decoherence.
2. **Plan A & Plan B binary $p=2$ reduces unitarily to $p_{\mathrm{eff}} = 1$**: Setting $\tilde{\gamma}_2 = 0.0$ makes $U_C(\gamma_2 = 0) = I$ (`0` layer-2 cost gates emitted), leaving $U_M(\beta_2) I U_M(\beta_1) U_C(\gamma_1)|\psi_0\rangle$. Because `build_binary_grover_mixer` implements the exact exponential of $H_M^{\mathrm{bin}}$ per layer (`trotter_steps=1`), $[H_M^{\mathrm{bin}}, H_M^{\mathrm{bin}}] = 0$ collapses both mixers into a single unitary rotation $U_M(\beta_1 + \beta_2)$ ($\beta_1 + \beta_2 = 5.088823$ rad on Plan B `B->D`). Thus **nominal $p=2$ overstates the effective unitary cost-mixer depth ($p_{\mathrm{eff}} = 1$) while still paying hardware gate cost for two physical mixer blocks (`140` CZ vs `108` at $p=1$, and vs `208` CZ in `CP-10` when $\tilde{\gamma}_2 \ne 0$)**. Accordingly, compiled physical CZ counts—not nominal depth $p$—must interpret noise exposure, and these results cannot be cited as evidence that increasing nominal depth universally improves optimization.

---

## 15. IBM Quantum Hardware Pilot (`CP-10`, Single Instance Only)

Physical hardware evidence consists strictly of one single-instance (`B->D`) `SamplerV2` job (`dcjahae3bgfs73doqkgg`, `ibm_fez` `v1.3.37`, `9` circuits $\times$ `2,048` shots = `18,432` total shots, `8` QPU seconds = `0.118144` RU) using individually optimized CP-07 `B->D` parameters (where `binary_grover_p2` has $\gamma_2 \ne 0$, compiling to `208` CZ and depth `457`; Fig. 8). All multi-instance Plan A and Plan B evaluations ran exclusively on `AerSimulator`.

| Circuit (`B->D`) | Depth / CZ | QPU $P(\mathrm{Feas})$ | Cal.-Matched Aer $P(\mathrm{Feas})$ | QPU $P^\star$ | Cal.-Matched Aer $P^\star$ | QPU $E[C\mid\mathcal{F}]$ | Cal.-Matched Aer $E[C\mid\mathcal{F}]$ |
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

Hardware qualitatively retains feasibility separation (`0.7563` binary at $p=2$) while showing sharper QPU-vs-Aer degradation on `domain_wall_p1/p2` (`0.3223` QPU vs `0.5731` calibration-matched Aer) reflecting unmodeled crosstalk, coherent gate errors, or multi-controlled `RX` vulnerability.

![Single-Instance Pilot Aer vs Physical QPU](../../results/cp20_scientific_synthesis/figures/cp20_pilot_aer_vs_qpu.png)
*Figure 8. Single-instance `B->D` physical `ibm_fez` (`2,048` shots/circuit) versus `CP-11` calibration-matched Aer (`20,480` shots/circuit) feasibility probabilities.*

---

## 16. Discussion

In this controlled benchmark, `6`-qubit compact binary encoding with a symmetric per-window rank-one projector mixer outperforms `8`-qubit domain-wall and `10`-qubit one-hot XY architectures in noisy feasibility because of three reinforcing factors: (i) reduced qubit footprint (`6` vs `8`/`10`) avoiding intra-window routing SWAPs, (ii) absence of $p=2$ multi-controlled `RX` decomposition overhead (`domain_wall` surges from `120` CZ at $p=1$ to `337` CZ at $p=2$, exceeding `one_hot`'s `284` CZ), and (iii) the optimizer's discovery of $\tilde{\gamma}_2 = 0.0$ in frozen Plan A/B binary policies, omitting layer-2 cost unitaries (`140` vs `208` CZ) while retaining $p_{\mathrm{eff}} = 1$ unitary expressivity. At larger $M$, unstructured `StatePreparation` $U$ scales exponentially in CNOT count ($O(2^{\lceil \log_2 M \rceil})$) whereas Dicke/$W$ and domain-wall states scale linearly [Bartschi2019Dicke, Bartschi2020GroverMixers, Choi2026LocallyActing], and analytical GM-QAOA upper bounds [Xie2025GroverBound] limit scaling as $M^L$ grows. Thus our findings characterize a finite small-$M$ heavy-hex operating regime rather than an asymptotic scaling law.

---

## 17. Limitations and Threats to Validity

1. **Small Fixed Problem Scale & Classical Reference Boundaries**: Only `L=2, M=5` synthetic Duffing systems (`25` states) are tested; exact classical DP fails on `D->E` and `E->D`, both residing strictly inside training (`0` held-out test coverage).
2. **Statistical & Nested Cohort Boundaries**: Plan A ($\mathrm{df}=4$) and Plan B ($\mathrm{df}=9$) are nested cohorts, never independent replications, and extreme $|t|$ reflects low cross-group simulation variance rather than generalizable hardware superiority.
3. **Degenerate Effective Depth & Unequal Resources**: All $p=1$ policies collapse toward identity mixers ($\tilde{\beta}_1 \le 3.34\times 10^{-18}$), frozen binary $p=2$ collapses layer-2 cost ($\tilde{\gamma}_2 = 0.0$, unitary $p_{\mathrm{eff}}=1$), and the three architectures differ intentionally in qubit count, Trotterization vs exact projector evolution, and CZ exposure.
4. **Aer vs. Physical Hardware Scope**: Plan A/Plan B multi-instance campaigns are exclusively `AerSimulator` density-matrix simulations under one `ibm_fez` snapshot; physical QPU data comprises one `B->D` pilot without error mitigation.
5. **No External Generalization Claim**: Conclusions do not extrapolate automatically to $L \ge 3$, $M \ge 8$, physical experimental data, other hardware topologies, or arbitrary noise models.

---

## 18. Conclusion

Under frozen `ibm_fez` calibration-derived density-matrix noise, compact `6`-qubit binary encoding with a symmetric per-window rank-one Grover-style projector mixer retains significantly higher held-out feasible-subspace probability than `8`-qubit domain-wall conditional-`RX` and `10`-qubit one-hot XY path mixers across both Plan A ($n=5$, `p_holm <= 1.405e-04`) and Plan B ($n=10$, `p_holm <= 5.548e-10`). However, nominal depth $p=2$ masks a cost-angle collapse ($\tilde{\gamma}_2=0.0$, $p_{\mathrm{eff}}=1$) in frozen binary policies, `H3` shows feasibility preservation alone does not guarantee conditional solution optimality, and exact $O(LM^2)$ classical DP solves every problem instance deterministically in microseconds.

---

## 19. Data and Code Availability

Committed source code, tests, QPY circuit archives, `ibm_fez` snapshots, raw shot JSON/CSVs, integrated workbook (`reports/Grover_vs_XY_Mixers_CP20_Integrated_Workbook.xlsx`), CP-21 supplementary tables (`cp21_supplementary_material.md`), policy-activity audit (`cp21_policy_activity_table.json`), claim register (`cp21_claim_to_evidence_matrix.json`), and verified BibTeX (`cp21_references.bib`) reside under [`results/cp20_scientific_synthesis/`](../../results/cp20_scientific_synthesis/) and [`docs/cp21_manuscript/`](README.md).

---

## 20. References

1. [Farhi2014QAOA] Farhi, E., Goldstone, J., & Gutmann, S. (2014). *A Quantum Approximate Optimization Algorithm*. `arXiv:1411.4028`.
2. [Hadfield2019Alternating] Hadfield, S., et al. (2019). *From the Quantum Approximate Optimization Algorithm to a Quantum Alternating Operator Ansatz*. *Algorithms*, 12(2), 34. `DOI:10.3390/a12020034`.
3. [Wang2020XYMixers] Wang, Z., Rubin, N. C., Dominy, J. M., & Rieffel, E. G. (2020). *XY mixers: Analytical and numerical results for the quantum alternating operator ansatz*. *Phys. Rev. A*, 101(1), 012320. `DOI:10.1103/PhysRevA.101.012320`.
4. [Bartschi2019Dicke] Bärtschi, A., & Eidenbenz, S. (2019). *Deterministic Preparation of Dicke States*. *FCT 2019*, LNCS 11651, pp. 126–139. `DOI:10.1007/978-3-030-25027-0_9`.
5. [Cook2020kVertexCover] Cook, J., Eidenbenz, S., & Bärtschi, A. (2020). *The Quantum Alternating Operator Ansatz on Maximum k-Vertex Cover*. *IEEE QCE 2020*, pp. 83–92. `DOI:10.1109/QCE49297.2020.00021`.
6. [Chancellor2019DomainWall] Chancellor, N. (2019). *Domain wall encoding of discrete variables for quantum annealing and QAOA*. *Quantum Sci. Technol.*, 4(4), 045004. `DOI:10.1088/2058-9565/ab33c2`.
7. [Chen2021DomainWallQA] Chen, J., Stollenwerk, T., & Chancellor, N. (2021). *Performance of Domain-Wall Encoding for Quantum Annealing*. *IEEE TQE*. `DOI:10.1109/TQE.2021.3094280`.
8. [Berwald2023DomainWall] Berwald, J., Chancellor, N., & Dridi, R. (2023). *Understanding domain-wall encoding theoretically and experimentally*. *Phil. Trans. R. Soc. A*, 381(2241), 20210410. `DOI:10.1098/rsta.2021.0410`.
9. [Bartschi2020GroverMixers] Bärtschi, A., & Eidenbenz, S. (2020). *Grover Mixers for QAOA: Shifting Complexity from Mixer Design to State Preparation*. *IEEE QCE 2020*, pp. 72–82. `DOI:10.1109/QCE49297.2020.00020`.
10. [Golden2021ThresholdQAOA] Golden, J., Bärtschi, A., O'Malley, D., & Eidenbenz, S. (2021). *Threshold-Based Quantum Optimization*. *IEEE QCE 2021*, pp. 137–147. `DOI:10.1109/QCE52317.2021.00030`.
11. [Xie2025GroverBound] Xie, N., Xu, J., Chen, T., Lee, X., Saito, Y., Asai, N., & Cai, D. (2025). *Performance upper bound of a Grover-mixer quantum alternating operator ansatz*. *Phys. Rev. A*, 111(1), 012401 (`arXiv:2405.03173`). `DOI:10.1103/PhysRevA.111.012401`.
12. [Choi2026LocallyActing] Choi, M., Lee, D., & Ryu, J. (2026). *Locally Acting Grover Mixers for Constraint-Preserving QAOA*. *Quantum Sci. Technol.*, 11(4), 0450e4 (`arXiv:2606.11530`). `DOI:10.1088/2058-9565/aebe5e`.
13. [Sawaya2020DLevel] Sawaya, N. P. D., et al. (2020). *Resource-efficient digital quantum simulation of d-level systems for photonic, vibrational, and spin-s Hamiltonians*. *npj Quantum Inf.* `DOI:10.1038/s41534-020-0278-0`.
14. [Harrigan2021PlanarQAOA] Harrigan, M. P., et al. (2021). *Quantum approximate optimization of non-planar graph problems on a planar superconducting processor*. *Nature Physics*, 17, 332–336. `DOI:10.1038/s41567-020-01105-y`.
15. [Weidenfeller2022ScalingQAOA] Weidenfeller, J., et al. (2022). *Scaling of the quantum approximate optimization algorithm on superconducting qubit based hardware*. *Quantum*, 6, 870. `DOI:10.22331/q-2022-12-07-870`.
16. [Pelofske2024HeavyHex] Pelofske, E., Bärtschi, A., Cincio, L., Golden, J., & Eidenbenz, S. (2024). *Scaling whole-chip QAOA for higher-order Ising spin glass models on heavy-hex graphs*. *npj Quantum Inf.*, 10, 109. `DOI:10.1038/s41534-024-00906-w`.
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

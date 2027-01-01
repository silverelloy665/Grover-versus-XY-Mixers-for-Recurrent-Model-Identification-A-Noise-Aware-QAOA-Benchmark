# CP-22 Track A: Nested Candidate-Library Design (`M in {5, 8, 12, 16}`), Difficulty & Classical Reference

## 1. Nested Candidate-Library Specification (`A`–`P`)

The original `CP-01` five-model library $\mathcal{M}_5 = \{\text{A}, \text{B}, \text{C}, \text{D}, \text{E}\}$ in [`candidate_models.py`](../../src/qaoa_model_selection/dynamics/candidate_models.py#L98-L138) is preserved **identically** (`[Verified existing design]`). For Track A scaling, we preregister a deterministic nested hierarchy:
$$\mathcal{M}_5 \subset \mathcal{M}_8 \subset \mathcal{M}_{12} \subset \mathcal{M}_{16}$$
constructed subject to three deterministic algebraic invariants (`[Proposed new design]`):
1. **Global Coercivity Constraint ($\beta_m \ge 0.15 > 0$)**: Every candidate maintains a strictly confining quartic potential $V(x) = \frac{1}{2}\alpha_m x^2 + \frac{1}{4}\beta_m x^4 \to +\infty$ as $|x| \to \infty$, preventing finite-amplitude escape divergence under periodic forcing $F\cos(\omega t)$ (ruling out naive negative softening $\beta < 0$ distractors).
2. **Minimum Parameter-Plane Spacing**: Pairwise Euclidean separation $d_{mn} = \sqrt{(\alpha_m - \alpha_n)^2 + (\beta_m - \beta_n)^2} \ge 1.10$ across all pairs in $\mathcal{M}_{16}$ (`min_dist = 1.3892` in $\mathcal{M}_5$ & $\mathcal{M}_8$; `1.1180` in $\mathcal{M}_{12}$ & $\mathcal{M}_{16}$ between `H` and `J`), preventing duplicate or near-duplicate distractor states while spanning soft, double-well, quasi-linear, moderate-hardening, and stiff cubic corners of $(\alpha, \beta) \in [-2.5, 7.5] \times [0.15, 5.5]$.
3. **Why Nesting Is Scientifically Appropriate Here**: `CandidateLibrary` assigns indices strictly in library order, so preserving `A..E` as indices `0..4` fixes identical one-hot (`q_0..q_4`), domain-wall (`w_0..w_3`), and binary prefixes across scales for direct backward comparison, while allowing cross-scale tests of distractor crowding as $d_{\min}$ tightens from `1.3892` ($\mathcal{M}_5$) to `1.1180` ($\mathcal{M}_{12}, \mathcal{M}_{16}$). `[Proposed new design]`

### Exact Candidate Parameters (`M = 5, 8, 12, 16`)
| Index | Label | Tier | $\alpha_m$ | $\beta_m$ | Identifier | Physical Role | Status |
|---:|---|---|---:|---:|---|---|---|
| 0 | `A` | $\mathcal{M}_5$ | `0.2` | `0.3` | `soft_hardening` | Original weak linear + mild cubic | `[Verified existing design]` |
| 1 | `B` | $\mathcal{M}_5$ | `1.0` | `1.5` | `moderate_hardening` | Original classical moderate Duffing | `[Verified existing design]` |
| 2 | `C` | $\mathcal{M}_5$ | `-1.0` | `1.0` | `bistable_double_well` | Original symmetric double well | `[Verified existing design]` |
| 3 | `D` | $\mathcal{M}_5$ | `2.5` | `3.5` | `strong_hardening` | Original stiff linear + strong cubic | `[Verified existing design]` |
| 4 | `E` | $\mathcal{M}_5$ | `4.5` | `0.4` | `linear_dominated_stiff` | Original high linear + weak cubic | `[Verified existing design]` |
| 5 | `F` | $\mathcal{M}_8$ | `-2.0` | `2.5` | `deep_double_well` | Deep double-well bistability | `[Proposed new design]` |
| 6 | `G` | $\mathcal{M}_8$ | `3.5` | `2.0` | `balanced_hard_moderate_nonlin` | Intermediate stiffness–cubic corner | `[Proposed new design]` |
| 7 | `H` | $\mathcal{M}_8$ | `0.0` | `4.0` | `pure_cubic_dominant` | Pure cubic restoring ($\alpha = 0$) | `[Proposed new design]` |
| 8 | `I` | $\mathcal{M}_{12}$ | `6.0` | `1.2` | `very_stiff_linear_dominant` | High linear stiffness extension | `[Proposed new design]` |
| 9 | `J` | $\mathcal{M}_{12}$ | `-0.5` | `3.0` | `shallow_double_well_hard` | Shallow well + strong cubic wall | `[Proposed new design]` |
| 10 | `K` | $\mathcal{M}_{12}$ | `2.0` | `0.2` | `moderate_quasi_linear` | Quasi-linear oscillator | `[Proposed new design]` |
| 11 | `L` | $\mathcal{M}_{12}$ | `5.0` | `4.5` | `combined_stiff_cubic` | Upper-right high-stiffness regime | `[Proposed new design]` |
| 12 | `M` | $\mathcal{M}_{16}$ | `7.5` | `0.6` | `ultrastiff_quasi_linear` | Highest linear stiffness ($\omega_0 \approx 2.74$) | `[Proposed new design]` |
| 13 | `N` | $\mathcal{M}_{16}$ | `1.5` | `5.5` | `ultra_hardening_cubic` | Steepest cubic wall ($\beta = 5.5$) | `[Proposed new design]` |
| 14 | `O` | $\mathcal{M}_{16}$ | `-2.5` | `0.8` | `broad_double_well` | Wide bistable separation ($\pm\sqrt{3.125}$) | `[Proposed new design]` |
| 15 | `P` | $\mathcal{M}_{16}$ | `3.2` | `0.15` | `stiff_near_linear` | Near-harmonic medium-stiff bridge | `[Proposed new design]` |

*(Note: Parameter grid verification confirmed `min_dist(M5) = 1.3892`, `max_dist(M5) = 5.5326`; `min_dist(M8) = 1.3892`, `max_dist(M8) = 6.8308`; `min_dist(M12) = 1.1180`, `max_dist(M12) = 8.1049`; `min_dist(M16) = 1.1180`, `max_dist(M16) = 10.0020`.)*

---

## 2. Benchmark Difficulty & Anti-Cherry-Picking Rules

To characterize instance difficulty **without cherry-picking encoding-friendly cases** (`[Proposed new design]`):
1. **No Outcome-Based Instance Exclusion**: Finite, solver-converged trajectories are **never** excluded due to small optimality gaps or classical recovery failures (matching `CP-13` retaining `D->E` and `E->D`).
2. **Continuous Difficulty Strata (Recorded Post-Generation as Descriptive Metadata)**:
   - **Pairwise Parameter Separation** $d_{mn}$ in $(\alpha, \beta)$ space.
   - **Weak-Form Cost Margin** $\Delta D_{\min} = \min_{m \ne r_\ell^\star} (D_{\ell, m} - D_{\ell, r_\ell^\star})$ and joint objective gap $\Delta C^\star = C^{(2)} - C^{(1)}$.
   - **Design-Matrix Feature Conditioning**: On window $\ell$, the weak-form linear least-squares design matrix $G_\ell \in \mathbb{R}^{K \times 2}$ has columns $\big[\langle \psi_k, x\rangle,\, \langle \psi_k, x^3\rangle\big]$ (`K=8` rows, `2` parameters). Condition number $\kappa(G_\ell) = \sigma_{\max}(G_\ell)/\sigma_{\min}(G_\ell)$ measures whether trajectory amplitude stays nearly sinusoidal ($\kappa(G_\ell) \gg 1 \implies x^3$ collinear with $x$, causing stiff/linear ambiguity such as `D` vs `E`), vs. nonlinearly informative.
   - **Noise-Sensitivity Ratio**: Relative variance $\mathrm{std}_{\text{realizations}}(D_{\ell, m}) / \Delta D_{\min}$.

---

## 3. Ground-Truth Construction Specification

For standard Track A execution (`[Verified existing design]` inherited from [`duffing.py`](../../src/qaoa_model_selection/dynamics/duffing.py) & [`data_generation.py`](../../src/qaoa_model_selection/dynamics/data_generation.py)):
- **Domain & Switch**: $t \in [0.0, 20.0]$, interior boundary $t_s = 10.0$, $L = 2$ windows (`[0, 10]`, `[10, 20]`).
- **Initial Condition & Physics Constants**: $x(0) = 0.5$, $\dot{x}(0) = 0.0$, $\delta = 0.2$, $F = 2.5$, $\omega = 1.4$ (deterministic trajectory fixed per sequence group before observation noise).
- **Piecewise Integration**: `scipy.integrate.solve_ivp(..., method="DOP853", rtol=1e-9, atol=1e-11)` integrated separately on `[0, 10]` then `[10, 20]` passing exact `[x(t_s), v(t_s)]`, `1001` grid points/segment (`2001` total).
- **Noise Realizations**: Additive zero-mean i.i.d. Gaussian position noise $\varepsilon \sim \mathcal{N}(0, 0.01^2)$ generated via deterministic `np.random.default_rng(seed)` (`3` realizations per sequence group). Deterministic clean trajectories $x(t)$ and noisy observations $y(t)$ are stored separately.

---

## 4. Exact Classical Reference Solver Generalization (`O(L M^2)`)

For any $L \ge 1$ and $M \in \{5, 8, 12, 16\}$ with adjacent-window switching penalty $\gamma_s = 0.05$:
$$C(r_1, \dots, r_L) = \sum_{\ell=1}^{L} D_{\ell, r_\ell} + \gamma_s \sum_{\ell=2}^{L} \mathbf{1}(r_\ell \neq r_{\ell-1}).$$
Direct inspection of `solve_dynamic_programming` in [`exact_solver.py`](../../src/qaoa_model_selection/optimisation/exact_solver.py#L186-L249) confirms it **already executes** the exact arbitrary-$(L,M)$ Bellman recurrence:
- $V[0, m] = D_{0, m}$ for $m \in \{0, \dots, M-1\}$,
- $V[t, m] = D_{t, m} + \min_{n \in \{0,\dots,M-1\}}\!\big(V[t-1, n] + \gamma_s \mathbf{1}(n \neq m)\big)$ for $t = 1, \dots, L-1$,
evaluating $(L-1)M^2$ transitions (`25, 64, 144, 256` transitions at $L=2$ for `M = 5, 8, 12, 16`) in **$O(LM^2)$ time and $O(LM)$ space** (`[Verified existing design]`). *(Note: exploiting $\min_{n \ne m} V[t-1, n]$ could reduce this further to $O(LM)$, though $O(LM^2)$ is already sub-millisecond through $M=16$ and exact against `solve_exhaustive` (`max_evaluations >= M^L = 256`) at $L=2$.)* Exact classical DP solves every Track A scale deterministically; `M^L <= 256` assignments do **not** represent classical intractability or quantum advantage.

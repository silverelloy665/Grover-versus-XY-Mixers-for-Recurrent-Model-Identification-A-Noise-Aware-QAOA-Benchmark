# CP-02: Exact Classical Model-Selection Reference Solver

## 1. Mathematical Objective

Given a reconstruction-cost matrix $D \in \mathbb{R}^{L \times M}$ (with $L$ observation windows and $M$ candidate governing models) and a non-negative switching penalty $\gamma_s \ge 0$, we seek a sequence of single-model assignments $s = (s_1, s_2, \dots, s_L) \in \{0, \dots, M-1\}^L$ minimizing:

$$
C(s) = \sum_{t=1}^{L} D[t, s_t] + \gamma_s \sum_{t=2}^{L} \mathbf{1}(s_t \neq s_{t-1}).
$$

By construction:
- Every window $t \in \{1, \dots, L\}$ is assigned **exactly one** candidate model $s_t$.
- There is no global model-count penalty and no separate model-activation variable.
- The primary input is the **raw reconstruction-cost matrix** $D^{\text{raw}}$ computed in CP-01, preserving physical residual units.

## 2. Exhaustive Enumeration

Exhaustive search evaluates $C(s)$ over every element of the finite Cartesian product $\{0, \dots, M-1\}^L$ ($M^L$ assignments total; $5^2 = 25$ for the initial CP-01 benchmark). Because every assignment is evaluated explicitly, sorting by $(C(s), s)$ produces:
- the globally optimal assignment $s^\star$,
- the exact minimum objective $C(s^\star)$,
- the second-best distinct assignment and optimality gap,
- the degeneracy count (`num_optimal`) within floating-point tie tolerance, and
- the complete ranked assignment table.

A configurable `max_evaluations` guard (default `100_000`) prevents accidental exponential blowup when $M^L$ is large.

## 3. Dynamic Programming Derivation & Global Optimality

Define the optimal cost-to-go $V_t(m)$ for any prefix $s_{1:t} = (s_1, \dots, s_t)$ ending at $s_t = m$:

$$
V_t(m) = \min_{s_1, \dots, s_{t-1}} \left[ \sum_{\tau=1}^{t-1} D[\tau, s_\tau] + \gamma_s \sum_{\tau=2}^{t-1} \mathbf{1}(s_\tau \neq s_{\tau-1}) + D[t, m] + \gamma_s \mathbf{1}(m \neq s_{t-1}) \right].
$$

Because $D[t, m]$ and $\gamma_s \mathbf{1}(m \neq s_{t-1})$ depend only on $s_{t-1}$ and $m$ (Markov / nearest-neighbor structure), the minimization over $(s_1, \dots, s_{t-2})$ separates cleanly by Bellman's Principle of Optimality:

$$
V_1(m) = D[1, m],
$$

$$
V_t(m) = D[t, m] + \min_{n \in \{0,\dots,M-1\}} \Big[ V_{t-1}(n) + \gamma_s \mathbf{1}(n \neq m) \Big], \qquad t = 2, \dots, L.
$$

Taking $\min_m V_L(m)$ and backtracking through stored optimal predecessors $P_t(m) = \arg\min_n [V_{t-1}(n) + \gamma_s \mathbf{1}(n \neq m)]$ recovers an exact global minimizer $s^\star$.

## 4. Complexity Analysis & Tractability

| Method | Time Complexity | Space Complexity | Scope |
| :--- | :---: | :---: | :--- |
| Exhaustive enumeration | $\mathcal{O}(L M^L)$ | $\mathcal{O}(M^L)$ | Small benchmarks ($M^L \le 10^5$); yields full ranked spectrum and gaps |
| Dynamic programming | $\mathcal{O}(L M^2)$ | $\mathcal{O}(L M)$ | Arbitrary $L, M$; exact global optimum in polynomial time |

**Important complexity clarification**: This pairwise switching model-selection problem is **not computationally hard**. Because interactions are restricted to adjacent windows $(s_{t-1}, s_t)$ on a 1D chain, dynamic programming solves the problem to exact global optimality in $\mathcal{O}(L M^2)$ polynomial time. The CP-02 solver serves as the exact classical ground-truth reference for evaluating constrained QAOA encodings and mixers in later checkpoints.

## 5. Switching-Penalty Interpretation

The switching penalty $\gamma_s \ge 0$ balances per-window data fidelity against temporal regime persistence:
- $\gamma_s = 0$: windows decouple completely and select $\arg\min_m D[t, m]$ independently.
- Moderate $\gamma_s$: suppresses spurious switching caused by small noise perturbations while preserving genuine physical regime transitions.
- Large $\gamma_s$: once $\gamma_s$ exceeds the cumulative reconstruction advantage of switching, the optimal trajectory collapses to a single constant regime across all windows.

## 6. Raw vs. Normalised Reconstruction Costs

Raw costs $D^{\text{raw}}$ share a common physical residual scale across windows, so $\gamma_s$ has a consistent meaning across the trajectory. By contrast, independent row-max normalization divides each row $t$ by $\max_m D^{\text{raw}}[t, m]$—applying a *different* scale factor per window (e.g., $1/27.8194$ on Window 0 vs. $1/8.6194$ on Window 1 in CP-01). Using an unscaled $\gamma_s$ against row-max-normalized costs artificially inflates the switching penalty relative to data residuals and causes premature collapse to a constant regime (`E -> E` already at $\gamma_s = 0.20$ in CP-01). If global scaling is ever applied, $\gamma_s$ must be scaled by the same constant.

## 7. Reproducible CP-01 / CP-02 Benchmark Results

Run:

```powershell
$env:PYTHONPATH = "src"
python experiments/cp02_classical_reference.py
```

### Actual CP-01 Raw Reconstruction Matrix ($L=2, M=5$, columns `A, B, C, D, E`)

```text
[[9.443227e+00, 2.350811e-05, 7.819107e+00, 2.781942e+01, 2.003633e+00],
 [6.417129e+00, 2.616377e+00, 8.619367e+00, 8.412836e-05, 5.709139e-01]]
```

### Exact Reference Results ($\gamma_s = 0.05$)

- **Exhaustive optimal**: `('B', 'D')`, `min_cost = 0.05010764` (`recon = 0.00010764`, `switch = 0.0500`)
- **DP optimal**: `('B', 'D')`, `min_cost = 0.05010764` (`25` DP transitions evaluated)
- **Runner-up**: `('B', 'E')`, `cost = 0.62093738`, `optimality_gap = 0.57082975`
- **Ground-truth validation**: Matches true generating sequence `('B', 'D')`.

### Switching-Penalty Sensitivity Sweep (Raw Costs)

| $\gamma_s$ | Optimal Sequence | Minimum Cost | Runner-Up | Optimality Gap |
| :---: | :---: | :---: | :---: | :---: |
| `0.00` | `('B', 'D')` | `0.000108` | `('B', 'E')` | `0.570830` |
| `0.01` | `('B', 'D')` | `0.010108` | `('B', 'E')` | `0.570830` |
| `0.05` | `('B', 'D')` | `0.050108` | `('B', 'E')` | `0.570830` |
| `0.10` | `('B', 'D')` | `0.100108` | `('B', 'E')` | `0.570830` |
| `0.50` | `('B', 'D')` | `0.500108` | `('B', 'E')` | `0.570830` |
| `1.00` | `('B', 'D')` | `1.000108` | `('B', 'E')` | `0.570830` |
| `2.00` | `('B', 'D')` | `2.000108` | `('B', 'E')` | `0.570830` |
| `3.00` | `('E', 'E')` | `2.574547` | `('B', 'B')` | `0.041853` |
| `5.00` | `('E', 'E')` | `2.574547` | `('B', 'B')` | `0.041853` |

Because both `('B', 'D')` and `('B', 'E')` contain one transition, the gap stays constant at `0.570830` until the switching penalty crosses the exact transition threshold $\gamma_s^* = C_{\text{recon}}(E, E) - C_{\text{recon}}(B, D) \approx 2.574439$, at which point the constant assignment `('E', 'E')` becomes optimal.

## 8. Limitations of the Current Two-Window Formulation

1. **Single switching opportunity**: With $L = 2$, only 0 or 1 transitions are possible, limiting exploration of recurrent multi-switch behavior (`L >= 3`).
2. **Tractability vs. quantum motivation**: While small $L=2, M=5$ instances are trivial classically, extending the problem to larger $L$, global constraints, or multi-step couplings motivates later benchmarking of QAOA architectures on structured feasible subspaces.
3. **Aligned windows**: The objective assumes pre-segmented windows whose costs are given independently in $D[t, m]$.

# CP-22 Research Questions: Track A (Candidate-Space Scaling) & Track B (Stiff-Regime Generalization)

## 1. Scientific Motivation

Independent peer-style review in `CP-21` / `CP-21.1` (`docs/cp21_manuscript/cp21_independent_reviewer_assessment.md`) identified three structural limitations of the completed `CP-01`–`CP-20` benchmark:
1. **Small Discrete Problem Scale (`M = 5, L = 2`)**: Only `25` feasible assignments (`6`–`10` qubits) were studied, where `binary_grover` enjoys maximal relative qubit compression (`6` vs `10` qubits) and low `StatePreparation` cost (`3` qubits/window). `[Verified existing design]`
2. **Moderate Standard Dynamical Regime Only**: All `CP-13` trajectories shared identical damping ($\delta = 0.2$), forcing ($F = 2.5, \omega = 1.4$), and moderate restoring parameters ($\alpha \in [-1.0, 4.5], \beta \in [0.3, 3.5]$), leaving stiff timescale-separated or high-frequency oscillatory regimes untested. `[Verified existing design]`
3. **Single-Instance Physical QPU Pilot**: Physical hardware validation consists of one `B->D` job (`dcjahae3bgfs73doqkgg`, `18,432` shots on `ibm_fez`). `[Verified existing design]`

CP-22 designs two coordinated offline simulation tracks (Track A and Track B) to resolve Limitations 1 and 2 rigorously, plus a dedicated future multi-instance QPU specification (`cp22_future_qpu_campaign_design.md`) to prepare for Limitation 3.

---

## 2. Track A — Candidate-Space Scalability (`M in {5, 8, 12, 16}`, `L = 2`)

- **Fixed Temporal Horizon**: Hold switching windows fixed at $L = 2$ initially (`[Proposed new design]`) so candidate-space growth $M \in \{5, 8, 12, 16\}$ (`N_assignments = M^2 in {25, 64, 144, 256}`) is isolated without confounding temporal length $L$. Note: these assignment counts (`25` to `256`) represent benchmark state-space scaling, **not** claims of quantum advantage (`[Verified existing design]`).
- **Code-Verified Qubit Counts**: Direct inspection of `src/qaoa_model_selection/encodings/` confirms all three encoding classes already support arbitrary $M \ge 2$ (`[Verified existing design]`):
  - `OneHotEncoding`: $Q_{\mathrm{OH}} = L M \in \{10, 16, 24, 32\}$ qubits (`invalid/win = 2^M - M`).
  - `DomainWallEncoding`: $Q_{\mathrm{DW}} = L (M - 1) \in \{8, 14, 22, 30\}$ qubits (`invalid/win = 2^{M-1} - M`).
  - `BinaryGroverEncoding`: $Q_{\mathrm{Bin}} = L \lceil \log_2 M \rceil \in \{6, 6, 8, 8\}$ qubits (`invalid/win = 2^{\lceil \log_2 M \rceil} - M \in \{3, 0, 4, 0\}`).
- **Critical Non-Assumption Warning**: Compact qubit scaling ($6$–$8$ vs $24$–$32$ qubits) does **not** guarantee uniformly lower compiled cost across every $M$ or metric because:
  1. `BinaryGroverEncoding` at $M \in \{8, 16\}$ has **zero invalid bitstrings** per window (`P(Feas) == 1.0` structurally, turning noise errors into *in-subspace misclassification* rather than leakage). `[Proposed new design]`
  2. Non-power-of-two `M=12` requires nontrivial `4`-qubit `StatePreparation` $U, U^\dagger$ per mixer layer plus a `3`-controlled phase gate (`mcp` on 4 qubits) and generalized Boolean polynomial / `DiagonalGate` cost unitaries (`[Not currently supported by the implementation]` for `M != 5` in `build_binary_cost_layer`).
  3. Existing generic `StatePreparation` for `one_hot` and `domain_wall` scales exponentially ($O(2^M)$ / $O(2^{M-1})$ CNOTs) at $M \ge 8$ unless upgraded to structured $O(M)$ Dicke/$W_M$ and staircase circuits (`[Open decision requiring approval]`).

### Track A Research Questions
1. **RQ-A1 (Feasibility vs. Resource Scaling Across Constrained Encodings)**: How does feasible-subspace survival $P(\mathrm{Feas})$ separate `one_hot`, `domain_wall`, and `binary_grover` across $M \in \{5, 12\}$ (where invalid subspaces exist for all three encodings) and `one_hot` vs `domain_wall` across $M \in \{8, 16\}$ under calibration-derived hardware noise? `[Proposed new design]`
2. **RQ-A2 (In-Subspace Quality When Binary Has Zero Leakage at $M = 8, 16$)**: When $M \in \{8, 16\}$ removes invalid-state leakage in `binary_grover` ($P(\mathrm{Feas}) \equiv 1$), does compact binary still outperform `one_hot` and `domain_wall` on unconditional/conditional solution quality ($\widetilde{C}_{\mathrm{uncond}}$, $P^\star$), or does multi-qubit binary Boolean polynomial decomposition erode its advantage? `[Proposed new design]`
3. **RQ-A3 (Gate-Count, Routing, and Classical Simulator Scaling)**: How do compiled CZ counts, 2Q circuit depths, classical optimization wall times, and Aer memory footprints (`density_matrix` vs `statevector`/`matrix_product_state` trajectories) scale from `6` to `32` qubits? `[Proposed new design]`
4. **RQ-A4 (Optimizer Policy Transfer at Larger $M$)**: Does frozen H6 shared-policy selection degrade or exhibit higher-depth collapse ($p=1$ mixer collapse / $p=2$ binary $\tilde{\gamma}_2 = 0$) as $M$ grows from `5` to `16`, and is nominal depth $p=3$ needed for $M \ge 8$? `[Proposed new design]`

---

## 3. Track B — Out-of-Distribution Stiff-Regime Generalization

Evaluate whether weak-form model selection, exact DP ground-truth recovery, and frozen-policy QAOA ranking generalize when trajectories shift out-of-distribution from **Standard Dynamics** ($\delta = 0.2, F = 2.5, \omega = 1.4$) to quantitatively verified **Stiff / Multi-Scale Dynamics** (`[Proposed new design]`):

1. **RQ-B1 (Dissipative vs. Oscillatory Stiffness Diagnostics)**: Which measurable first-order Jacobian and explicit-vs-implicit solver diagnostics validly distinguish genuine timescale separation and stability stiffness in forced Duffing oscillators without relying on an invalid complex-eigenvalue ratio? `[Proposed new design]`
2. **RQ-B2 (Weak-Form Conditioning & Quadrature Stability Under Regime Shift)**: Do the `CP-01` eight clamped `(1-u^2)^4` test functions (`support_fraction = 0.45`, `1001` grid points, `trapezoid` quadrature) remain identifiable and well-conditioned under stiff dynamics, or do they require an explicitly separated refined-quadrature methodological variant (`WF-refined`)? `[Proposed new design]`
3. **RQ-B3 (Zero-Leakage Cross-Regime Held-Out QAOA Ranking)**: When QAOA policies are trained strictly on standard-regime training groups (`0` stiff leakage) and evaluated frozen on held-out stiff-regime sequence groups, do encoding feasibility ordering (`F1`) and solution-quality differences (`F2`) persist or invert under steeper cost-range normalization $R_C$ and altered optimality gaps? `[Proposed new design]`

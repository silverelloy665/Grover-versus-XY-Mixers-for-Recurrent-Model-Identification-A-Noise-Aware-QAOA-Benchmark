# CP-22 Preregistered Statistical Analysis Plan (`H-Scale`)

> [!IMPORTANT]
> This plan governs future `CP-22` scale-up and stiff-regime executions **only**. Historical hypotheses (`H1`–`H6`) and published analyses in `CP-14.2`, `CP-16B.1`, and `CP-19` remain **permanently frozen and unmodified**.

---

## 1. Exact Estimator Definition (`[Verified existing design]`)

Preserve the exact hierarchical estimator validated in `CP-16B.1` / `CP-19`:
1. **Circuit Pooled-Count Estimate**: For instance $i$ (realization $r \in \{0, 1, 2\}$ of group $g$), circuit encoding $e$, and depth $p$, pool raw bitstring counts across all `10` deterministic Aer noise seeds (`2,048` shots/seed $\implies N_{\mathrm{shots}} = 20,480$ total shots per circuit):
   $$\hat{P}_{e, p}(g, r) = \frac{1}{N_{\mathrm{shots}}} \sum_{x \in \mathcal{F}_e} n_{e, p}(g, r, x).$$
2. **Group-Level Mean**: Average the `3` noise realizations equally within true switching sequence group $g$:
   $$\bar{P}_{e, p}(g) = \frac{1}{3}\sum_{r=0}^{2} \hat{P}_{e, p}(g, r).$$
3. **Group-Level Paired Contrast**: For architecture pair $(a, b)$ at depth $p$, compute $d_g = \bar{P}_{a, p}(g) - \bar{P}_{b, p}(g)$ over all $n_g$ independent held-out sequence groups (`df = n_g - 1`).

---

## 2. QAOA Depth Protocol Across `M in {5, 8, 12, 16}` (`[Open decision requiring approval]`)

In `CP-21.1`, depth auditing revealed that at $M=5$:
- All $p=1$ frozen policies collapsed $\tilde{\beta}_1 \to 0$ (no mixing).
- Frozen `binary_grover` $p=2$ collapsed $\tilde{\gamma}_2 = 0.0$ ($p_{\mathrm{eff}} = 1$ unitary depth).

For larger candidate spaces ($M \in \{8, 12, 16\}$), theoretical Grover/XY mixing across $M$ orthogonal states generally demands more alternating steps as overlap $1/\sqrt{M}$ shrinks (`O(sqrt(M))` in ideal rank-one Grover mixing), while physical hardware noise degrades rapidly with CZ count. Accordingly:
- **Primary Comparable Depths**: Preregister **`p in {1, 2}`** as the primary confirmatory depths across all $M \in \{5, 8, 12, 16\}$ to maintain strict comparability with `CP-14`–`CP-21` (`[Verified existing design]`), paired with **mandatory parameter-activity auditing** (`p_eff` tracking active layers where $\tilde{\gamma}_\ell \ne 0$ and $\tilde{\beta}_\ell \ne 0$).
- **Exploratory Depth Extension**: Evaluate **`p = 3`** strictly as an **exploratory depth check** at $M \in \{8, 12, 16\}$ (`[Proposed new design]`) without admitting $p=3$ contrasts into confirmatory families `F1`/`F2`, avoiding multiplicity inflation while checking whether `p=2` plateaus in noise or ideal expressivity.

---

## 3. Confirmatory Hypothesis Families & Multiplicity Correction

### Critical Structural Adjustment for `binary_grover` at Power-of-Two $M \in \{8, 16\}$
At $M = 8$ ($n=3$, $2^3 = 8$) and $M = 16$ ($n=4$, $2^4 = 16$), `BinaryGroverEncoding` contains **zero invalid bitstrings**, so $P(\mathrm{Feas})_{\mathrm{bin}} \equiv 1.000000$ identically across all groups (`SD = 0`). Comparing leaky encodings against a zero-invalid-state register on `P(Feas)` does not measure noise resilience against leakage — instead, gate errors alias onto wrong valid models *inside* $\mathcal{F}$. Therefore, confirmatory endpoints are split cleanly into **two pre-specified families**:

1. **Primary Confirmatory Family `F1` — Feasible-Subspace Survival ($N_{\mathrm{F1}} = 32$ tests, `[Proposed new design]`)**:
   - **Scope**: Genuine constrained-subspace contrasts only, tested separately within each `(M, regime, depth)` stratum (`p in {1, 2}`, `regime in {standard, stiff}`):
     - At **$M \in \{5, 12\}$** (all 3 encodings possess invalid states): all `3` pairs (`one_hot - domain_wall`, `one_hot - binary_grover`, `domain_wall - binary_grover`) $\implies 2 \text{ scales} \times 2 \text{ regimes} \times 2 \text{ depths} \times 3 \text{ pairs} = 24$ tests.
     - At **$M \in \{8, 16\}$**: `one_hot - domain_wall` only (`2 scales x 2 regimes x 2 depths x 1 pair = 8` tests).
   - **Total F1 Family Size**: **`32` two-sided paired Student-$t$ tests** (`alpha_FWER = 0.05`).
   - **Multiplicity Procedure**: **Holm–Bonferroni step-down procedure** across all `32` tests simultaneously (`[Proposed new design]`). Why Holm–Bonferroni: strictly controls familywise Type I error rate ($\mathrm{FWER} \le 0.05$) without independence assumptions across correlated contrasts sharing encodings, and uniformly dominates single-step Bonferroni in power.
2. **Co-Primary Quality Family `F2` — Normalized Objective Gap Survival ($N_{\mathrm{F2}} = 48$ tests, `[Open decision requiring approval]`)**:
   - **Metric**: Normalized unconditional optimality gap $\widetilde{C}_{\mathrm{uncond}} = (\mathbb{E}_{\mathrm{noisy}}[C_{\mathrm{pen}} \text{ or } \widetilde{C}_{\mathrm{cond}}]$ — specifically **normalized conditional optimality gap** $\widetilde{C}_{\mathrm{cond}} = (E[C\mid\mathcal{F}] - C_{\min})/R_C$ where well-defined on non-empty feasible counts, plus exact optimal probability $P^\star$). Since $P^\star$ is always defined on `[0, 1]` unconditionally across all shots even when leakage occurs, **`P^\star` is cleanly defined across all `4` $M \times 2 \text{ regimes} \times 2 \text{ depths} \times 3 \text{ pairs} = 48$ contrasts** (`[Proposed new design]`)!
   - Wait: separating **`F1` (`32` feasibility tests, `FWER = 0.05`)** as Primary Endpoint 1 and **`F2` (`48` unconditional optimal probability $P^\star$ tests, `FWER = 0.05`)** as Co-Primary Endpoint 2 (`0.025` split each OR hierarchical gate: test `F2` if at least `1` `F1` contrast passes, or split $\alpha = 0.025$ / $0.025$) keeps FWER strictly controlled! Preregistering **hierarchical gate OR $\alpha$-splitting (`0.025` F1 + `0.025` F2)** ensures even joint FWER $\le 0.05$ (`[Open decision requiring approval]`). Here we preregister **`F1` (`32` tests at $\alpha = 0.025$) and `F2` (`48` $P^\star$ tests at $\alpha = 0.025$)**, plus report robustness under full $\alpha = 0.05 / 48$.
   - Paired uncertainty: report exact Student-$t$ 95% CIs (`df = n_g - 1`), `B = 2,000` group-cluster percentile bootstrap 95% CIs (`SeedSequence(2027142)`), and descriptive win/tie/loss (`|d_g| <= 1e-12`).

---

## 4. Strictly Descriptive & Exploratory Endpoints (`Zero Confirmatory p-Values`)

Explicitly isolated from hypothesis testing (`[Proposed new design]`):
- Descriptive feasibility contrasts `one_hot - binary_grover` and `domain_wall - binary_grover` at $M \in \{8, 16\}$ (noting $P(\mathrm{Feas})_{\mathrm{bin}} \equiv 1$ structurally).
- Depth-$p=0$ parameter-free baselines (`|psi_0>`).
- Exploratory depth $p=3$ runs.
- Conditional expected cost $E[C\mid\mathcal{F}]$ and normalized conditional gap $\widetilde{C}_{\mathrm{cond}}$.
- Feasible-subspace leakage rates $1 - P(\mathrm{Feas})$, Kendall's $W$ group concordance, compiled CZ / 2Q depth / routing overhead correlations, and `WF-orig` vs `WF-refined` comparative diagnostics.
- Classical DP runtime and QAOA optimizer evaluation overhead.

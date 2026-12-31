# CP-21 Independent Reviewer-Style Assessment

*(Self-directed skeptical pre-submission audit. This document represents an internal critical evaluation and does NOT constitute external peer review or publication acceptance.)*

---

## 1. Overall Editorial Summary

This manuscript presents a carefully engineered, computationally reproducible, and unusually transparent empirical comparison of three constraint-preserving QAOA architectures (`one_hot` XY, `domain_wall` conditional-`RX`, and `binary_grover` rank-one projector) on a synthetic two-window ($L=2$), five-model ($M=5$) switching-Duffing model-selection task under frozen `ibm_fez` calibration-derived density-matrix noise. The statistical discipline—respecting sequence-group clustering, enforcing Holm–Bonferroni correction, keeping nested Plan A (`df=4`) and Plan B (`df=9`) cohorts strictly unpooled, demoting exploratory `p=0` contrasts, and pairing observational CZ correlations with isolated `SuperOp` channel ablations—substantially exceeds typical NISQ benchmarking standards.

However, from the standpoint of a demanding referee at *Physical Review A*, *Quantum*, *Quantum Science and Technology*, or *IEEE Transactions on Quantum Engineering*, several structural limitations govern suitability for publication and must be weighed candidly before submission.

---

## 2. Criterion-by-Criterion Assessment

### A. Novelty
- **Assessment**: Moderate, application-and-benchmarking-focused novelty rather than algorithmic or theoretical novelty.
- **Strengths**: The manuscript explicitly cites foundational prior art (`Wang et al. 2020`, `Chancellor 2019`, `Bärtschi & Eidenbenz 2020`, `Choi et al. 2026`, `Messenger & Bortz 2021`) and abandons the misleading *"Grover versus XY"* framing in favor of *"rank-one Grover-style projector mixer"*.
- **Critique**: Individual encodings, mixers, weak-form Duffing projections, and Bellman DP are all known prior art; tensor-product local rank-one projector mixers versus partitioned XY mixers are already explored in recent work (`Choi et al. 2026`, `arXiv:2606.11530`). Thus, novelty rests purely on the controlled heavy-hex noise benchmark combining all three encodings (`10Q`, `8Q`, `6Q`), zero-shot parameter transfer, and channel-isolated noise diagnostics on a nonlinear dynamical selection objective.

### B. Mathematical Correctness
- **Assessment**: High.
- **Strengths**: Exact weak-form integral residuals, Bellman DP $O(LM^2)$ optimality, explicit little-endian wire bookkeeping, global-phase offset tracking, and accurate distinction between first-order product formulas (`one_hot`, `domain_wall`, `trotter_steps=1`) and exact per-window rank-one exponentiation (`binary_grover`).
- **Minor Point**: Comparing `trotter_steps=1` product-formula path mixers against an exact rank-one projector implicitly mixes **structural encoding effects** with **Trotter discretization error** in noiseless expressivity (`CP-05`), although under `ibm_fez` hardware noise larger `trotter_steps` would only inflate CZ count further.

### C. Experimental Design
- **Assessment**: Strong within a small fixed benchmark; structurally limited in problem scale.
- **Strengths**: Zero held-out leakage in H6 selection; frozen parameter transfer; deterministic layout selection (`[140..122]`).
- **Major Structural Critique**: (1) All experiments fix `M=5, L=2` (`25` states), which is trivial classically and too small to observe asymptotic scaling where `binary_grover`'s general `StatePreparation` unitary $U$ may become expensive relative to local XY swaps (`M >= 16`). (2) `p=1` H6 selection collapsed to $\tilde{\beta}_1 \approx 0$ across every encoding, meaning `p=1` tests primarily passive state preservation of $|\psi_0\rangle$ under `U_C(\gamma_1)` rather than active mixing. (3) The frozen Plan B `binary_grover` $p=2$ policy selected $\tilde{\gamma}_2 = 0$, skipping half of the cost-layer CZ gates (`140` vs `208` CZ) — a legitimate optimizer exploit that partially favors binary `p=2` depth. (4) Both classical failure groups (`D->E`, `E->D`) lie exclusively in training, leaving out-of-sample hard-regime recovery untested.

### D. Statistical Validity
- **Assessment**: Sound and transparent, with careful qualification required for sample size and precision.
- **Strengths**: Sequence-group aggregation removes `3x` realization and `10x` seed pseudoreplication; `B=2,000` cluster bootstraps and Holm adjustment across all 6 contrasts match exactly.
- **Major Critique**: Plan A (`df=4`) and Plan B (`df=9`) are small nested cohorts. While $t$-statistics up to `-3370.45` are mathematically genuine consequences of uniform circuit skeletons giving cross-group $\mathrm{SD} \sim 1.7\times 10^{-4}$, referees will rightly note that $n=10$ fixed switching-Duffing pairs from one synthetic parameter template cannot support universal claims beyond the tested distribution.

### E. Reproducibility
- **Assessment**: Exceptional. Frozen QPY archives, SHA-256 calibration snapshots, raw shot dictionaries, from-scratch audit scripts, and machine-readable claim registers leave virtually zero computational opacity.

### F. Hardware Claims
- **Assessment**: Appropriately bounded in the revised text, but empirically sparse for hardware-first venues.
- **Critique**: Only a single 18,432-shot `B->D` pilot (`dcjahae3bgfs73doqkgg`, `8` QPU seconds) ran on physical `ibm_fez` hardware. Furthermore, `domain_wall` degraded far worse on real hardware (`0.3223` vs `0.5731` matched Aer at `p=2`), leaving open hardware crosstalk/multi-controlled gate vulnerabilities that Aer density-matrix simulations did not capture, and zero error mitigation (dynamical decoupling or Pauli twirling) was tested.

### G. Presentation
- **Assessment**: Clear, concise, well-organized (21 sections), consistent symbol table, zero promotional hyperbole, and 8 cleanly formatted figures.

### H. Publication Readiness
- **Barrier to Peer-Reviewed Journal Submission**: Small problem size (`M=5, L=2`), single-job hardware evidence, absence of larger-`M` scaling cross-over experiments, and `p=1` mixer-angle collapse.

---

## 3. Categorized Findings & Actionable Revisions

### Major Concerns (Before External Journal Submission)
1. **Single problem scale (`M=5, L=2`)**: Without `M in {8, 12, 16}` or `L >= 3` resource/noise scaling (even via transpilation + tensor-product/noisy simulation benchmarks), reviewers can argue that the `6Q` binary preparation unitary wins merely because `M=5` (`3` qubits) has tiny $U$ decomposition cost.
2. **Sparse physical QPU validation**: One `2,048`-shot-per-circuit job on `B->D` cannot substantiate multi-instance QPU generalization across heterogeneous `R_C` regimes or assess stability across calibration cycles.
3. **Exploratory `H3` vs. `p=1` collapse**: At `p=1`, all encodings froze at $\tilde{\beta}_1 \approx 0$, so genuine mixer dynamics under noise are only probed at `p=2`—where `binary_grover` simultaneously skipped layer-2 cost unitaries ($\tilde{\gamma}_2 = 0$).

### Minor Concerns
1. Ensure Section 6 explicitly notes that larger `trotter_steps >= 2` would resolve XY/domain-wall Trotter error only at linearly higher CZ cost under NISQ noise.
2. Verify all tables report uniform decimal precision (`4` decimal places in main prose/tables alongside full precision in supplementary CSV/JSONs).
3. Include an explicit scaling plot or discussion bounding `StatePreparation` CX/CZ scaling ($O(2^n)$ vs Dicke $O(M)$) as $M$ increases.

### Claims Removed or Strictly Qualified
- **Removed**: "Grover search versus XY mixers", "quantum advantage over classical solvers", "15 independent held-out groups", "universal superiority of binary Grover mixers", and confirmatory `p`-values for `p=0`, `P*`, `H3`, and `H4` comparisons.
- **Strictly Qualified**: All Plan A/Plan B H2 conclusions bounded to tested synthetic Duffing distributions, frozen policies, layout `[140..122]`, and CP-10.3 Aer noise; `r = -0.8869` flagged as observational across strata; `ibm_fez` QPU pilot scoped strictly to one `B->D` job.

### Recommended Additional Research Before Target Journal Submission
1. Add a **resource-scaling experiment across $M \in \{5, 8, 12, 16\}$ and $L \in \{2, 3, 4\}$** (at minimum via transpiled CZ/depth/noise-survival scaling without new QPU runs) to locate the crossover point where compact binary `StatePreparation` ceases to beat linear Dicke + XY / domain-wall mixers.
2. Execute a **multi-instance `ibm_fez` Level C QPU campaign** covering representative low-`R_C` and high-`R_C` held-out sequence groups with Pauli twirling and dynamical decoupling ablations.
3. Construct an **out-of-sample hard-transition benchmark** containing unseen high-stiffness switching pairs analogous to `D->E` and `E->D`.

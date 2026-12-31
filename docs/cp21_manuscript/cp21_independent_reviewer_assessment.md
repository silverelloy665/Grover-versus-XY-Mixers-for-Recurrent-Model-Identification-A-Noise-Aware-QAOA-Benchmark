# CP-21 Independent Reviewer-Style Assessment (Updated CP-21.1 Audit)

*(Self-directed skeptical pre-submission audit. This document represents an internal critical evaluation and does NOT constitute external peer review or publication acceptance.)*

---

## 1. Overall Editorial Summary

This manuscript presents a carefully engineered, computationally reproducible, and unusually transparent empirical comparison of three constraint-preserving QAOA architectures (`one_hot` XY, `domain_wall` conditional-`RX`, and `binary_grover` symmetric rank-one projector) on a synthetic two-window ($L=2$), five-model ($M=5$) switching-Duffing model-selection task under frozen `ibm_fez` calibration-derived density-matrix noise. The **CP-21.1** revision resolved five critical scholarly and terminological weaknesses present in the initial draft: (1) updating **Choi, Lee, and Ryu (`2026`)** to its published journal record (*Quantum Sci. Technol.* `11(4), 0450e4`, `DOI:10.1088/2058-9565/aebe5e`) with an explicit mathematical comparison against its subsystem-local Grover mixers, and updating **Xie et al. (`2025`)** to *Phys. Rev. A* `111, 012401` (`DOI:10.1103/PhysRevA.111.012401`); (2) narrowing the novelty claim strictly to a controlled empirical benchmark rather than generic Grover-vs-XY novelty; (3) mathematically auditing `p=1` mixer-angle collapse and `p=2` binary cost-angle collapse ($\tilde{\gamma}_2 = 0$, effective unitary depth $p_{\mathrm{eff}} = 1$); (4) replacing unqualified transfer terminology with *"frozen-policy held-out evaluation without per-instance reoptimization"*; and (5) explicitly separating controlled experimental dimensions from differing architectural/compiled resources.

However, from the standpoint of a demanding referee at *Physical Review A*, *Quantum*, *Quantum Science and Technology*, or *IEEE Transactions on Quantum Engineering*, major experimental and structural barriers still preclude immediate journal submission.

---

## 2. Criterion-by-Criterion Assessment

### A. Novelty
- **Assessment**: Narrow, defensible **benchmarking** novelty; zero algorithmic or theoretical novelty.
- **Strengths**: Explicitly disclaims novelty for comparing Grover-style vs XY mixers in light of Choi et al. (`2026`, *Quantum Sci. Technol.* `11, 0450e4`) and Bärtschi & Eidenbenz (`2020`), citing Xie et al. (`2025`, *Phys. Rev. A* `111, 012401`) on analytical `GM-QAOA` depth bounds.
- **Critique**: Individual encodings, mixers, local projector factorizations, weak-form ODE residuals, and Bellman DP are all known prior art; the project's contribution rests solely on its controlled 3-way `ibm_fez` calibration-noise comparison on `L=2, M=5` switching-Duffing selection.

### B. Mathematical Correctness
- **Assessment**: High.
- **Strengths**: Exact weak-form integral residuals, Bellman DP $O(LM^2)$ optimality, accurate distinction between `trotter_steps=1` product formulas (`one_hot`, `domain_wall`) vs exact symmetric per-window rank-one exponentiation (`binary_grover`), exact contrast vs Choi et al.'s independent $\beta^{(j)}$, and exact algebraic explanation of $p=1$ (`U_M(0)=I`, $U_C(\gamma_1)$ active) and binary $p=2$ ($\gamma_2=0 \implies U_M(\beta_1+\beta_2)U_C(\gamma_1)$, $p_{\mathrm{eff}}=1$).
- **Minor Point**: Comparing `trotter_steps=1` path mixers against an exact projector mixes encoding geometry with Trotter discretization, though larger `trotter_steps` would worsen NISQ CZ counts further.

### C. Experimental Design
- **Assessment**: Rigorous within fixed `(M=5, L=2)` bounds; structurally narrow in scale and active circuit depth.
- **Major Structural Critique**: (1) All runs use `M=5, L=2` (`25` states), trivial classically and too small to observe the crossover where dense `StatePreparation` $U$ loses its CZ advantage over local Dicke/domain-wall circuits (`M >= 16`). (2) Every encoding collapses at `p=1` ($\tilde{\beta}_1 \le 3.34\times 10^{-18}$), and `binary_grover` collapses $\tilde{\gamma}_2 = 0.0$ at nominal $p=2$ (`p_eff = 1` unitary expressivity, `140` vs `208` CZ), so binary superiority at $p=2$ relies partially on skipping half the cost layer. (3) Both classical failure groups (`D->E`, `E->D`) sit exclusively inside training.

### D. Statistical Validity
- **Assessment**: Sound and transparent (`df=4` Plan A, `df=9` Plan B kept nested and unpooled; 6-test Holm control; `B=2,000` bootstrap; exploratory `p=0`/H3/H4 demoted). Large $|t|$ (`<= -3370.45`) is properly explained as tiny cross-group variance under shared `p=1` skeletons rather than universal hardware effect size.

### E. Reproducibility
- **Assessment**: Exceptional (`27/27` verified refs, frozen QPYs, SHA-256 calibration & policy-activity manifests, exact paired diffs).

### F. Hardware Claims
- **Assessment**: Scoped accurately (one single-instance `18,432`-shot `B->D` job on `ibm_fez`), though too sparse to support multi-instance hardware claims or explain hardware-only `domain_wall` degradation without error-mitigation ablations.

### G. Presentation & H. Publication Readiness
- **Assessment**: Well-structured and candid; ready for internal/supervisor review, while larger-`(M, L)` scaling and expanded hardware data remain the key gaps before journal submission.

---

## 3. Categorized Findings & Actionable Revisions

### Major Concerns (Remaining Before External Journal Submission)
1. **Single tiny problem scale (`M=5, L=2`)**: Without $M \in \{8, 12, 16\}$ or $L \ge 3$ resource/noise scaling, referees can rightly note that `3`-qubit `StatePreparation` avoids the exponential scaling bottleneck of general projector mixers.
2. **Degenerate `p=1` and binary `p=2` policies ($\tilde{\gamma}_2=0.0$)**: Nominal `p=2` binary achieves `140` CZ only by zeroing layer-2 cost (`p_eff=1` unitary depth); a fair active-2-layer comparison or constrained depth-$p=2$ sweep (`gamma_l >= eps`) would clarify whether `binary_grover` still leads when both cost layers remain active (as seen in `CP-10` where `208` CZ yielded `0.7563` QPU feasibility).
3. **Sparse physical QPU validation**: One `B->D` job (`dcjahae3bgfs73doqkgg`, `8` QPU s) cannot replace a multi-instance QPU campaign with Pauli twirling or dynamical decoupling ablations.
4. **`D->E`/`E->D` absent from held-out**: Hard regime transitions remain untested out-of-sample.

### Minor Concerns
1. Verify any subsequent TeX/journal typesetting keeps identical Section 1–20 numbering and symbol consistency.
2. Note in future multi-$M$ studies whether structured sparse Dicke/prefix prep replaces generic `StatePreparation`.

### Recommended Additional Research Before Target Journal Submission
1. Add **compiled CZ/depth and noise-survival scaling across $M \in \{5, 8, 12, 16\}$ and $L \in \{2, 3, 4\}$** to map the crossover against Choi et al. (2026) and Xie et al. (2025).
2. Execute a **multi-instance `ibm_fez` Level C QPU campaign** with randomized error mitigation (`DD`, Pauli twirling) across representative low- and high-$R_C$ held-out groups.
3. Evaluate **non-degenerate $p \ge 2$ parameter regimes** (or structured warm-starts) and an **out-of-sample hard-transition split** containing `D->E`/`E->D` analogs.

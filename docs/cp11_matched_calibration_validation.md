# CP-11 — Matched-Calibration Aer vs. Physical IBM QPU Validation (`ibm_fez`)

> [!IMPORTANT]
> **CP-11.1 & CP-11.2 Audit & Correction Notes ([`results/cp11_1_statistical_audit.json`](../results/cp11_1_statistical_audit.json), [`results/cp11_2_reporting_consistency_audit.json`](../results/cp11_2_reporting_consistency_audit.json))**:
> Original [`results/cp11_matched_calibration_validation.json`](../results/cp11_matched_calibration_validation.json) and `results/cp11_1_statistical_audit.json` are preserved unmodified as historical records. Two reporting audits resolved all statistical ambiguities:
> 1. **Estimand-Consistent TVD Intervals (Method A vs. Method B)**: CP-11 initially paired pooled point estimates (`TVD_full(Aer_pooled, QPU)`) with raw single-sample QPU bootstrap quantiles shifted upward by sparse-histogram $L_1$ Jensen bias (`+0.0069` to `+0.0381`), placing 6 of 9 point estimates outside their own lower 2.5% bound. CP-11.1/11.2 separate **Method A** (pooled `20,480`-shot Aer vs. `2,048`-shot QPU TVD with an explicitly defined bias-removed/mean-recentered two-sample bootstrap $95\%$ interval centered on the pooled point estimate) from **Method B** (mean `10`-repetition $2{,}048$-shot Aer vs. fixed QPU TVD with $df=9$ Student-$t$ $95\%$ CIs).
> 2. **Aligned Two-Proportion Inference (`binary_grover_p0` & `one_hot_p1`)**: In CP-11/11.1, a naive **unpooled two-proportion Wald $z$-test** (`hypot(se_QPU_unpooled, sem_Aer_10rep)`) gave `p = 0.0391` for `binary_grover_p0` $\Delta P(\text{Feas}) = +0.0073$ and `p = 0.0377` for `one_hot_p1` $\Delta P^\star = -0.0054$, whereas exact **Newcombe–Wilson $95\%$ CIs** (`[-0.0002, +0.0133]` and `[-0.0098, +0.0006]`) span zero. CP-11.2 replaces the unpooled Wald test with the boundary-consistent **pooled two-proportion score $z$-test** (`p_score = 0.0560` and `0.0715`) and **two-sided Fisher's exact test** (`p_fisher = 0.0582` and `0.0739`), eliminating all interval-versus-$p$-value contradictions across all 36 proportion comparisons.
> 3. **Exact `TVD_full(Ideal, Aer) == Aer(Invalid)` Identity on 4/9 Circuits**: When $P_{\text{ideal}}(I) = 0$, $\operatorname{TVD}(P_{\text{ideal}}, Q) = Q(I) + \sum_{x \in F} \max(0, Q(x) - P_{\text{ideal}}(x))$. On `one_hot_p0`, `one_hot_p1`, `domain_wall_p0`, and `binary_grover_p1`, Aer noise attenuates all `25/25` feasible bitstrings strictly below their ideal probabilities (`0/25` exceed ideal), making $\operatorname{TVD}_{\mathrm{full}}(\text{Id},\text{Aer}) = Q_{\mathrm{Aer}}(I)$ exact even while $\operatorname{TVD}_{\mathrm{cond}}(\text{Id},\text{Aer}) > 0$ (`0.018`–`0.058`).

## 1. Objective and Why CP-09 vs. CP-10 Was Confounded

In Checkpoint 10, physical `ibm_fez` measurements (job `dcjahae3bgfs73doqkgg`, `2026-12-19T15:54:16Z`) were initially compared against CP-09 Aer predictions (`results/cp09_noisy_qaoa.json`), mixing four separate factors: (1) Dec 18 vs. Dec 19 calibration epoch, (2) old `[0, 1, 2, 3, 4, 16, 5, 23, 6, 22]` vs. audited CP-10.3 `[140, 141, 142, 143, 144, 145, 136, 123, 124, 122]` physical layout, (3) freshly transpiled vs. exact submitted QPY circuits, and (4) `8,192` vs. `2,048` shots per repetition.

CP-11/11.1/11.2 remove all four confounders completely offline by driving `AerSimulator.from_backend(backend, method='density_matrix')` with the **exact December 19 calibration snapshot** (`configs/backend_snapshots/ibm_fez_calibration_cp10_20261219T154053Z.json`, canonical SHA-256 `8679a79a6323b5c07ef15acc11ef390cf1aef1899c0f780416d3f2907ee3c511`, reconstructed noise-model SHA-256 `b66e897b813a46c3f46ca9a1d26f3a6ad9ca7db7d9c934329d211bdb0268c25a`) and loading the **exact submitted QPY bundle** (`results/cp10_compiled_circuits_20261219T154053Z_layout_cp10_3.qpy`, SHA-256 `002d8e03e1877fa34917c434ec27cfd9f5ce91ff7d53bc1a2e2435def5dbe2ed`, manifest SHA-256 `8d6c9c0e8a49124d12913ce17d14eae915c76b5f4df919aba591da190599c4f6`) with zero re-transpilation (`remapped_qubits = True`, `10`/`8`/`6` active qubits, `enable_truncation = True`). Across the full 156-qubit chip snapshot, `frequency_hz` (`156`), qubit `72` `t2_seconds` (`1`), and `780` gate-error / `156` duration fields (`delay`, `reset*`, `measure_reset*`) are `null`, while `100%` of compiled QPY instructions on `[140..122]` have complete calibration coverage. Regenerated CP-01/CP-02 reference ($\gamma_s = 0.05$): optimum `('B', 'D')` ($C^\star = 0.050108$), runner-up `('B', 'E')` ($C_2 = 0.620937$).

## 2. Complete Three-Way Probability & Objective Intervals (CP-11.2 Audited)

**Important statistical distinction**: Simulated Aer values reflect **10 simulation repetitions (`seeds 2000..2009`) × `2,048` shots = `20,480` simulation shots**—not 10 independent physical hardware runs. Physical QPU values come from **one single-job `2,048`-shot campaign (`dcjahae3bgfs73doqkgg`)** and therefore capture single-run binomial/multinomial sampling uncertainty only, omitting unmeasured cross-day calibration drift and device variability.

### 2.1 Complete Probability Intervals (`P(Feas)`, `P(Inv)`, `P(B,D)`, `P(B,E)`) and QPU − Aer Inference

For each probability, QPU reports its exact `2,048`-shot **Wilson $95\%$ CI**; Aer reports its `10`-repetition **Student-$t$ ($df=9$) $95\%$ CI** (`mean = pooled 20,480-shot estimate`; pooled Wilson $95\%$ CIs agree within `0.001`–`0.002` and are saved in `cp11_2_reporting_consistency_audit.json`); differences report **Newcombe–Wilson $95\%$ CIs** paired consistently with the **pooled two-proportion score $z$-test** and **Fisher's exact test**.

| Circuit ID | Metric | Sim. Aer (`10×2048`, $t$ $95\%$ CI) | Phys. QPU (`2048`, Wilson $95\%$ CI) | $\Delta$ (`QPU − Aer`, Newcombe $95\%$ CI) | $p_{\mathrm{score}}$ / $p_{\mathrm{Fisher}}$ |
| --- | --- | --- | --- | --- | --- |
| `one_hot_p0` | $P(\text{Feas})$ | 0.6976 [0.6912, 0.7040] | 0.6743 [0.6537, 0.6943] | -0.0233 `[-0.0448, -0.0024]` | 0.0290 / 0.0303 |
| `one_hot_p0` | $P(\text{Inv})$ | 0.3024 [0.2960, 0.3088] | 0.3257 [0.3057, 0.3463] | +0.0233 `[+0.0024, +0.0448]` | 0.0290 / 0.0303 |
| `one_hot_p0` | $P(\text{B},\text{D})$ | 0.0273 [0.0250, 0.0297] | 0.0181 [0.0131, 0.0248] | -0.0093 `[-0.0147, -0.0022]` | 0.0127 / 0.0114 |
| `one_hot_p0` | $P(\text{B},\text{E})$ | 0.0263 [0.0246, 0.0281] | 0.0244 [0.0186, 0.0320] | -0.0019 `[-0.0082, +0.0060]` | 0.6066 / 0.6631 |
| `one_hot_p1` | $P(\text{Feas})$ | 0.5765 [0.5670, 0.5861] | 0.5068 [0.4852, 0.5285] | -0.0697 `[-0.0924, -0.0470]` | 1.25e-9 / 1.49e-9 |
| `one_hot_p1` | $P(\text{Inv})$ | 0.4235 [0.4139, 0.4330] | 0.4932 [0.4715, 0.5148] | +0.0697 `[+0.0470, +0.0924]` | 1.25e-9 / 1.49e-9 |
| `one_hot_p1` | $P(\text{B},\text{D})$ | 0.0176 [0.0155, 0.0198] | 0.0122 [0.0083, 0.0180] | -0.0054 `[-0.0098, +0.0006]` | **0.0715 / 0.0739** |
| `one_hot_p1` | $P(\text{B},\text{E})$ | 0.0101 [0.0084, 0.0117] | 0.0098 [0.0063, 0.0150] | -0.0003 `[-0.0040, +0.0051]` | 0.8991 / 1.0000 |
| `one_hot_p2` | $P(\text{Feas})$ | 0.5019 [0.4924, 0.5114] | 0.3418 [0.3216, 0.3626] | -0.1601 `[-0.1815, -0.1382]` | `< 1e-12` / `< 1e-12` |
| `one_hot_p2` | $P(\text{Inv})$ | 0.4981 [0.4886, 0.5076] | 0.6582 [0.6374, 0.6784] | +0.1601 `[+0.1382, +0.1815]` | `< 1e-12` / `< 1e-12` |
| `one_hot_p2` | $P(\text{B},\text{D})$ | 0.0223 [0.0197, 0.0249] | 0.0156 [0.0111, 0.0220] | -0.0067 `[-0.0117, -0.0001]` | 0.0476 / 0.0467 |
| `one_hot_p2` | $P(\text{B},\text{E})$ | 0.0184 [0.0163, 0.0205] | 0.0146 [0.0103, 0.0208] | -0.0038 `[-0.0085, +0.0027]` | 0.2232 / 0.2575 |
| `domain_wall_p0` | $P(\text{Feas})$ | 0.8669 [0.8621, 0.8718] | 0.7866 [0.7683, 0.8038] | -0.0803 `[-0.0992, -0.0625]` | `< 1e-12` / `< 1e-12` |
| `domain_wall_p0` | $P(\text{Inv})$ | 0.1331 [0.1282, 0.1379] | 0.2134 [0.1962, 0.2317] | +0.0803 `[+0.0625, +0.0992]` | `< 1e-12` / `< 1e-12` |
| `domain_wall_p0` | $P(\text{B},\text{D})$ | 0.0320 [0.0297, 0.0343] | 0.0327 [0.0258, 0.0413] | +0.0007 `[-0.0066, +0.0097]` | 0.8576 / 0.8435 |
| `domain_wall_p0` | $P(\text{B},\text{E})$ | 0.0351 [0.0324, 0.0378] | 0.0229 [0.0173, 0.0304] | -0.0122 `[-0.0184, -0.0043]` | 0.0038 / 0.0032 |
| `domain_wall_p1` | $P(\text{Feas})$ | 0.6877 [0.6814, 0.6940] | 0.4507 [0.4292, 0.4723] | -0.2370 `[-0.2594, -0.2145]` | `< 1e-12` / `< 1e-12` |
| `domain_wall_p1` | $P(\text{Inv})$ | 0.3123 [0.3060, 0.3186] | 0.5493 [0.5277, 0.5708] | +0.2370 `[+0.2145, +0.2594]` | `< 1e-12` / `< 1e-12` |
| `domain_wall_p1` | $P(\text{B},\text{D})$ | 0.0199 [0.0173, 0.0225] | 0.0107 [0.0071, 0.0162] | -0.0092 `[-0.0133, -0.0034]` | 0.0038 / 0.0029 |
| `domain_wall_p1` | $P(\text{B},\text{E})$ | 0.0101 [0.0082, 0.0120] | 0.0063 [0.0037, 0.0108] | -0.0038 `[-0.0068, +0.0009]` | 0.0990 / 0.1238 |
| `domain_wall_p2` | $P(\text{Feas})$ | 0.5731 [0.5629, 0.5834] | 0.3223 [0.3024, 0.3428] | -0.2509 `[-0.2719, -0.2292]` | `< 1e-12` / `< 1e-12` |
| `domain_wall_p2` | $P(\text{Inv})$ | 0.4269 [0.4166, 0.4371] | 0.6777 [0.6572, 0.6976] | +0.2509 `[+0.2292, +0.2719]` | `< 1e-12` / `< 1e-12` |
| `domain_wall_p2` | $P(\text{B},\text{D})$ | 0.0220 [0.0205, 0.0235] | 0.0146 [0.0103, 0.0208] | -0.0073 `[-0.0122, -0.0008]` | 0.0286 / 0.0298 |
| `domain_wall_p2` | $P(\text{B},\text{E})$ | 0.0187 [0.0166, 0.0209] | 0.0083 [0.0052, 0.0133] | -0.0104 `[-0.0141, -0.0052]` | 6.5e-4 / 2.9e-4 |
| `binary_grover_p0` | $P(\text{Feas})$ | 0.9712 [0.9677, 0.9746] | 0.9785 [0.9713, 0.9840] | +0.0073 `[-0.0002, +0.0133]` | **0.0560 / 0.0582** |
| `binary_grover_p0` | $P(\text{Inv})$ | 0.0288 [0.0254, 0.0323] | 0.0215 [0.0160, 0.0287] | -0.0073 `[-0.0133, +0.0002]` | **0.0560 / 0.0582** |
| `binary_grover_p0` | $P(\text{B},\text{D})$ | 0.0364 [0.0350, 0.0378] | 0.0317 [0.0250, 0.0403] | -0.0046 `[-0.0119, +0.0042]` | 0.2823 / 0.3190 |
| `binary_grover_p0` | $P(\text{B},\text{E})$ | 0.0391 [0.0365, 0.0418] | 0.0479 [0.0394, 0.0580] | +0.0087 `[-0.0001, +0.0192]` | 0.0540 / 0.0580 |
| `binary_grover_p1` | $P(\text{Feas})$ | 0.8946 [0.8891, 0.9002] | 0.8525 [0.8365, 0.8672] | -0.0421 `[-0.0586, -0.0268]` | 5.8e-9 / 2.3e-8 |
| `binary_grover_p1` | $P(\text{Inv})$ | 0.1054 [0.0998, 0.1109] | 0.1475 [0.1328, 0.1635] | +0.0421 `[+0.0268, +0.0586]` | 5.8e-9 / 2.3e-8 |
| `binary_grover_p1` | $P(\text{B},\text{D})$ | 0.0354 [0.0331, 0.0378] | 0.0322 [0.0254, 0.0408] | -0.0032 `[-0.0105, +0.0057]` | 0.4502 / 0.4889 |
| `binary_grover_p1` | $P(\text{B},\text{E})$ | 0.0368 [0.0337, 0.0398] | 0.0356 [0.0284, 0.0446] | -0.0011 `[-0.0088, +0.0082]` | 0.7965 / 0.8533 |
| `binary_grover_p2` | $P(\text{Feas})$ | 0.8310 [0.8260, 0.8360] | **0.7563** [0.7373, 0.7744] | -0.0746 `[-0.0943, -0.0558]` | `< 1e-12` / `< 1e-12` |
| `binary_grover_p2` | $P(\text{Inv})$ | 0.1690 [0.1640, 0.1740] | 0.2437 [0.2256, 0.2627] | +0.0746 `[+0.0558, +0.0943]` | `< 1e-12` / `< 1e-12` |
| `binary_grover_p2` | $P(\text{B},\text{D})$ | 0.0906 [0.0861, 0.0951] | **0.0820** [0.0709, 0.0947] | -0.0086 `[-0.0204, +0.0047]` | 0.1947 / 0.2089 |
| `binary_grover_p2` | $P(\text{B},\text{E})$ | 0.0902 [0.0862, 0.0943] | **0.0664** [0.0564, 0.0780] | -0.0238 `[-0.0346, -0.0116]` | 2.9e-4 / 2.0e-4 |

#### 2.1.1 Trace of Specific Boundary Inference Audits

- **`binary_grover_p0` $\Delta P(\text{Feas})$**: QPU feasible count is $2{,}004 / 2{,}048 = 0.978516$; pooled Aer feasible count is $19{,}890 / 20{,}480 = 0.971191$; $\Delta P(\text{Feas}) = +0.007324$. Earlier CP-11.1 `p = 0.03905` arose from an **unpooled two-proportion Wald $z$-test** ($\sqrt{0.9785\cdot 0.0215/2048 + \mathrm{SEM}_{10}^2} = 0.003549$, $z = +2.064$) which underestimates null variance near $P \approx 0.98$. Matched **pooled two-proportion score** ($\hat{p}_{\mathrm{pool}} = 0.971856$, $z = +1.911$, **`p_score = 0.0560`**) and **Fisher's exact test** (**`p_fisher = 0.0582`**) agree completely with the **Newcombe–Wilson $95\%$ CI (`[-0.0002, +0.0133]`)**: not statistically distinguishable at $\alpha = 0.05$.
- **`one_hot_p1` $P(\text{B},\text{D})$**: QPU exact optimum count is $25 / 2{,}048 = 0.012207$; pooled Aer count is $361 / 20{,}480 = 0.017627$; $\Delta P^\star = -0.005420$. Earlier `p = 0.03769` came from the **unpooled Wald $z$-test** ($z = -2.078$). Matched **pooled two-proportion score** ($\hat{p}_{\mathrm{pool}} = 0.017134$, $z = -1.802$, **`p_score = 0.0715`**) and **Fisher's exact test** (**`p_fisher = 0.0739`**) agree completely with the **Newcombe–Wilson $95\%$ CI (`[-0.0098, +0.0006]`)**: not statistically distinguishable at $\alpha = 0.05$.

### 2.2 Conditional Expected Objectives (`E[C | F]`) and Distribution Distances (Method A vs. Method B)

**Exact Method A Bootstrap Interval Definition**: Given pooled point estimator $\hat{T}_{\mathrm{pool}} = \operatorname{TVD}(\hat{P}_{\mathrm{Aer,pooled}}, \hat{P}_{\mathrm{QPU}})$ over $\Omega$ (`20,480`-shot Aer and `2,048`-shot QPU) and $B = 4{,}000$ independent two-sample multinomial bootstrap draws (`seed = 20261219`, $\mathbf{c}^*_{\mathrm{Aer}} \sim \mathrm{Mult}(20{,}480, \hat{P}_{\mathrm{Aer,pooled}})$, $\mathbf{c}^*_{\mathrm{QPU}} \sim \mathrm{Mult}(2{,}048, \hat{P}_{\mathrm{QPU}})$) yielding replicates $\{T^*_b\}_{b=1}^{4000}$ with mean $\overline{T^*}$, estimated finite-sample bias $\hat{b} = \overline{T^*} - \hat{T}_{\mathrm{pool}}$, and $2.5\%/97.5\%$ quantiles $Q_{0.025}(T^*), Q_{0.975}(T^*)$, the reported **bias-removed (mean-recentered) bootstrap percentile interval** is:
$$
\mathrm{CI}_{95\%}^{\text{bias-removed percentile}} = \bigl[\,\operatorname{clip}(\hat{T}_{\mathrm{pool}} - (\overline{T^*} - Q_{0.025}(T^*))),\; \operatorname{clip}(\hat{T}_{\mathrm{pool}} + (Q_{0.975}(T^*) - \overline{T^*}))\,\bigr] = \bigl[\,\operatorname{clip}(Q_{0.025}(T^*) - \hat{b}),\; \operatorname{clip}(Q_{0.975}(T^*) - \hat{b})\,\bigr]
$$
with $[0,1]$ clipping (`clip`). Unlike an uncentered raw percentile interval $[Q_{0.025}, Q_{0.975}]$ (which adds $+\hat{b}$ upward $L_1$ bias) or an unadjusted basic/pivotal interval $[2\hat{T}_{\mathrm{pool}} - Q_{0.975}, 2\hat{T}_{\mathrm{pool}} - Q_{0.025}]$ (which reflects $-\hat{b}$ downward), this bias-removed percentile interval strictly brackets $\hat{T}_{\mathrm{pool}}$ on all 9 circuits. **Limitation**: nonparametric multinomial resampling assigns zero mass to unobserved bitstrings (sparse $2^{10}=1{,}024$ support vs. `2,048` QPU shots) and therefore does not characterize probability on unseen support; $\hat{b} \in [+0.0069, +0.0381]$ reflects empirical $L_1$ shot-noise inflation. **Method B** reports the `10`-seed single-repetition mean $\bar{T}_{\mathrm{rep}} \pm t_{0.975,9}\cdot\mathrm{SEM}$, which reflects Monte Carlo Aer seed spread against the single fixed `2,048`-shot QPU sample.

| Circuit ID | Ideal $\langle C \rangle$ | Sim. Aer $\mathbb{E}[C \mid F]$ ($95\%$ $t$-CI) | Phys. QPU $\mathbb{E}[C \mid F]$ ($\pm 1.96\,\text{SE}$, Gap) | $\Delta \mathbb{E}[C \mid F]$ (Boot $95\%$ CI) | Meth A: $\mathrm{TVD}(\text{Id},\text{Aer})$ ($95\%$ CI) | Meth A: $\mathrm{TVD}(\text{Id},\text{QPU})$ ($95\%$ CI) | Meth A: $\mathrm{TVD}(\text{Aer},\text{QPU})$ ($95\%$ CI) | Meth B: Mean Rep $\mathrm{TVD}(\text{Aer},\text{QPU})$ | Meth A: $\mathrm{TVD}_{\mathrm{cond}}(\text{Aer},\text{QPU})$ ($95\%$ CI) |
| --- | ---: | --- | --- | --- | --- | --- | --- | --- | --- |
| `one_hot_p0` | 13.102 | 13.004 ± 0.177 | 12.759 ± 0.548 (12.709) | -0.245 `[-0.824, +0.325]` | 0.3024 [0.2961, 0.3086] | 0.3355 [0.3155, 0.3556] | 0.2055 [0.1859, 0.2246] | 0.2230 ± 0.0071 | 0.1085 [0.0848, 0.1321] |
| `one_hot_p1` | 13.099 | 13.268 ± 0.134 | 12.118 ± 0.608 (12.068) | -1.150 `[-1.799, -0.506]` | 0.4235 [0.4166, 0.4305] | 0.5317 [0.5117, 0.5518] | 0.3377 [0.3187, 0.3579] | 0.3597 ± 0.0029 | 0.2405 [0.2119, 0.2704] |
| `one_hot_p2` | 8.159 | 8.802 ± 0.161 | 8.923 ± 0.634 (8.872) | +0.123 `[-0.528, +0.759]` | 0.5118 [0.5050, 0.5188] | 0.6900 [0.6696, 0.7101] | 0.3444 [0.3260, 0.3634] | 0.3732 ± 0.0076 | 0.2241 [0.1932, 0.2564] |
| `domain_wall_p0` | 13.102 | 13.058 ± 0.210 | 12.693 ± 0.472 (12.643) | -0.364 `[-0.847, +0.137]` | 0.1331 [0.1284, 0.1378] | 0.2189 [0.2001, 0.2380] | 0.1366 [0.1178, 0.1564] | 0.1521 ± 0.0054 | 0.0849 [0.0640, 0.1071] |
| `domain_wall_p1` | 13.099 | 12.981 ± 0.191 | 13.937 ± 0.544 (13.887) | +0.955 `[+0.404, +1.531]` | 0.3144 [0.3081, 0.3205] | 0.5540 [0.5336, 0.5754] | 0.2823 [0.2628, 0.3022] | 0.2968 ± 0.0059 | 0.1811 [0.1541, 0.2091] |
| `domain_wall_p2` | 8.159 | 9.268 ± 0.112 | 12.122 ± 0.613 (12.072) | +2.854 `[+2.239, +3.501]` | 0.4460 [0.4392, 0.4528] | 0.7065 [0.6871, 0.7253] | 0.3210 [0.3024, 0.3399] | 0.3381 ± 0.0084 | 0.2474 [0.2128, 0.2837] |
| `binary_grover_p0` | 13.102 | 13.201 ± 0.190 | 12.776 ± 0.450 (12.726) | -0.425 `[-0.879, +0.058]` | 0.0365 [0.0314, 0.0419] | 0.0722 [0.0553, 0.0895] | 0.0697 [0.0521, 0.0877] | 0.0803 ± 0.0052 | 0.0619 [0.0442, 0.0801] |
| `binary_grover_p1` | 13.102 | 12.996 ± 0.168 | 12.213 ± 0.440 (12.163) | -0.782 `[-1.240, -0.298]` | 0.1054 [0.1013, 0.1099] | 0.1795 [0.1602, 0.1983] | 0.1100 [0.0909, 0.1287] | 0.1220 ± 0.0028 | 0.0836 [0.0639, 0.1042] |
| `binary_grover_p2` | 5.604 | **7.779 ± 0.127** | 9.914 ± 0.481 (9.864) | +2.135 `[+1.652, +2.633]` | 0.2710 [0.2645, 0.2775] | 0.4602 [0.4396, 0.4805] | 0.2282 [0.2079, 0.2491] | 0.2339 ± 0.0066 | 0.2187 [0.1955, 0.2421] |

## 3. CP-09 vs. CP-11 Confounder Separation and Scientific Interpretation ($p = 2$)

| Metric at $p = 2$ | `one_hot_p2` | `domain_wall_p2` | `binary_grover_p2` |
| --- | ---: | ---: | ---: |
| CP-09 Aer $P(\text{Feas})$ / $\mathbb{E}[C \mid F]$ | 0.3622 / 9.455 | 0.4894 / 9.992 | 0.7284 / 9.448 |
| Calibration+Layout Shift (`CP11 Aer − CP09 Aer`) | **+0.1397** / -0.652 | **+0.0838** / -0.724 | **+0.1026** / -1.670 |
| CP-11 Matched Aer $P(\text{Feas})$ / $\mathbb{E}[C \mid F]$ | 0.5019 / 8.802 | 0.5731 / 9.268 | 0.8310 / 7.779 |
| **Matched QPU − CP11 Aer** $\Delta P(\text{Feas})$ (Newcombe $95\%$ CI) | **-0.1601** `[-0.1815, -0.1382]` | **-0.2509** `[-0.2719, -0.2292]` | **-0.0746** `[-0.0943, -0.0558]` |
| **Matched QPU − CP11 Aer** $\Delta P^\star$ (Newcombe $95\%$ CI) | **-0.0067** `[-0.0117, -0.0001]` | **-0.0073** `[-0.0122, -0.0008]` | -0.0086 `[-0.0204, +0.0047]` |
| **Matched QPU − CP11 Aer** $\Delta \mathbb{E}[C \mid F]$ (Bootstrap $95\%$ CI) | +0.123 `[-0.528, +0.759]` | **+2.854** `[+2.239, +3.501]` | **+2.135** `[+1.652, +2.633]` |

1. **Confounder Resolution**: `one_hot_p2` QPU (`0.3418`) resembled CP-09 Aer (`0.3622`) only because moving to CP-10.3's cleaner layout raised matched Aer's feasibility prediction by `+0.1397` (to `0.5019`), nearly offsetting the `-0.1601` aggregate QPU deficit.
2. **Scope of Model-vs-Hardware Discrepancy**: Conditional on the fixed Dec-19 point calibration snapshot and a single `2,048`-shot QPU job (without direct probes of crosstalk, non-computational leakage, or cross-day drift), all three $p=2$ encodings show lower hardware feasible retention than matched Aer (`Newcombe 95% CIs` bounded strictly below zero), whereas shallow `binary_grover_p0` (`depth = 23`, `10` CZs) stays within finite-sample variation (`Newcombe CI` `[-0.0002, +0.0133]`, `p_score = 0.0560`, `p_fisher = 0.0582`).
3. **Metric-Separated Hardware Behaviour at $p = 2$**: `binary_grover_p2` delivers the highest feasible retention (`0.7563`) and $P^\star$ (`0.0820`, within sampling error of matched Aer `0.0906`); `one_hot_p2` attains the lowest point estimate for conditional expected cost among surviving feasible shots (`8.923 ± 0.634`, losing `65.8%` of shots outside the feasible subspace); and `domain_wall_p2` (`depth = 719`, `337` CZs) suffers the largest matched-Aer conditional-cost (`+2.854`) and feasibility (`-0.2509`) drops, while remaining indistinguishable from `one_hot_p2` on raw QPU feasibility (`0.3223`, Newcombe `[-0.0093, +0.0483]`) and $P^\star$ (`0.0146`, Newcombe `[-0.0067, +0.0087]`).

## 4. Auditable Test-Coverage Map

| Requirement | Exact Pytest Test(s) |
| --- | --- |
| Full-outcome-space TVD | `tests/test_matched_validation.py::test_three_way_tvd_invalid_accounting_conditional_cost_wilson_and_bootstrap`, `tests/test_statistical_audit.py::test_full_outcome_tvd_symmetry_bounds_and_invalid_lower_bound` |
| TVD symmetry & bounds | `tests/test_statistical_audit.py::test_full_outcome_tvd_symmetry_bounds_and_invalid_lower_bound` |
| Invalid-state lower bound | `tests/test_statistical_audit.py::test_full_outcome_tvd_symmetry_bounds_and_invalid_lower_bound` |
| Different feasible conditional distributions | `tests/test_statistical_audit.py::test_full_outcome_tvd_symmetry_bounds_and_invalid_lower_bound` |
| Multinomial bootstrap consistency | `tests/test_statistical_audit.py::test_newcombe_wilson_diff_and_two_sample_bootstrap_consistency` |
| Point-estimate & interval estimand consistency | `tests/test_statistical_audit.py::test_full_cp11_1_audit_estimand_consistency_and_artifact_immutability`, `tests/test_reporting_audit.py::test_method_a_and_method_b_interval_consistency_across_all_circuits` |
| Conditional expected objective | `tests/test_matched_validation.py::test_three_way_tvd_invalid_accounting_conditional_cost_wilson_and_bootstrap`, `tests/test_statistical_audit.py::test_full_cp11_1_audit_estimand_consistency_and_artifact_immutability` |
| Wilson & complete probability intervals | `tests/test_matched_validation.py::test_three_way_tvd_invalid_accounting_conditional_cost_wilson_and_bootstrap`, `tests/test_statistical_audit.py::test_newcombe_wilson_diff_and_two_sample_bootstrap_consistency`, `tests/test_reporting_audit.py::test_complete_probability_intervals_all_nine_circuits` |
| Aer repetition aggregation | `tests/test_matched_validation.py::test_deterministic_matched_aer_simulation_and_hardware_immutability`, `tests/test_statistical_audit.py::test_full_cp11_1_audit_estimand_consistency_and_artifact_immutability` |
| Aer-vs-QPU uncertainty & inference alignment | `tests/test_reporting_audit.py::test_binary_grover_p0_and_one_hot_p1_aligned_inference`, `tests/test_reporting_audit.py::test_report_markdown_contains_no_contradictory_inference_claims` |
| Immutable artifact hashes | `tests/test_matched_validation.py::test_cp10_immutable_artifact_hashes_qpy_ordering_and_decoding`, `tests/test_statistical_audit.py::test_full_cp11_1_audit_estimand_consistency_and_artifact_immutability`, `tests/test_reporting_audit.py::test_cp09_cp10_cp11_cp11_1_hashes_preserved` |
| Deterministic bootstrap reproducibility | `tests/test_matched_validation.py::test_three_way_tvd_invalid_accounting_conditional_cost_wilson_and_bootstrap`, `tests/test_statistical_audit.py::test_newcombe_wilson_diff_and_two_sample_bootstrap_consistency`, `tests/test_statistical_audit.py::test_full_cp11_1_audit_estimand_consistency_and_artifact_immutability` |

## 5. Offline Reproduction

```powershell
$env:PYTHONPATH = "src"
python -m pytest -v
python experiments/cp11_matched_calibration_validation.py
python experiments/cp11_1_statistical_audit.py
python experiments/cp11_2_reporting_consistency_audit.py
```

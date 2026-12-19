# CP-12.2 — Statistical Consistency, Estimator Reconciliation, and Scientific Claims Audit

## 1. Offline Scope & Immutable Evidence Verification

This checkpoint audits [`results/cp12_1_thermal_isolation_audit.json`](../results/cp12_1_thermal_isolation_audit.json) and [`docs/cp12_1_thermal_isolation_audit.md`](cp12_1_thermal_isolation_audit.md) strictly from saved CP-09 through CP-12.1 records without live IBM access, circuit modification, or simulator reruns. All **14 protected historical files** (CP-09 through CP-12.1) retained exact SHA-256 hashes, and CP-12.1's `baseline` reproduced CP-11 and CP-12 `pooled_raw_counts` bit-for-bit across all 9 circuits (`10` seeds `2000..2009` × `2,048` shots/seed = `20,480` shots per variant).

## 2. Primary Issue: Explaining the CP-12.1 Markdown Table Discrepancy

In [`docs/cp12_1_thermal_isolation_audit.md`](cp12_1_thermal_isolation_audit.md) (Section 4), readers observed apparent subtraction discrepancies across all 18 rows of `no_thermal_relaxation` and `gate_only`—for example, `one_hot_p0`: `0.7339 - 0.6798 = +0.0541` vs. reported `+0.0363`. Direct audit confirms:

1. **Cause**: Column 2 displayed **CP-12's confounded `variant` probability** (`0.6798`), **not** `baseline` (`0.6976`), while Column 3 displayed **CP-12.1's isolated `variant` probability** (`0.7339`) paired with its **baseline-relative delta** (`+0.0363 = 0.7339 - 0.6976`). Omitting the `baseline` column caused naive `(col3 - col2)` to measure the methodological shift `(CP-12.1 - CP-12)` rather than `(variant - baseline)`.
2. **Underlying JSON consistency**: Across all `9 × 8 = 72` non-baseline pairs, because every repetition uses identical shot counts ($n_s = 2,048$), the pooled probability estimator $\hat p_{\mathrm{pooled}} = \sum k_s / \sum n_s$, the mean repetition probability $\bar p = \frac{1}{10}\sum (k_s / n_s)$, and the paired seed-level mean difference $\overline{\Delta p} = \frac{1}{10}\sum (p_{s,\mathrm{var}} - p_{s,\mathrm{base}})$ coincide identically (`<= 1e-16`), and every `corrected_ablation_deltas_vs_baseline` value matches $\hat p_{\mathrm{pooled,var}} - \hat p_{\mathrm{pooled,base}}$ cleanly.

### Reconciled Feasibility Table: All 9 Circuits × Corrected Rerun Variants (Pooled = Mean-Rep `20,480` Shots)

| Circuit | Variant | Pooled `baseline` | Pooled `variant` | `Δ` (`var − base`) | Paired SD $s_d$ | Paired $95\%$ $t$-CI ($df=9$) | Shot Newcombe $95\%$ CI ($N=20{,}480$) | Consistent? |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- | :---: |
| `one_hot_p0` | `no_thermal_relaxation` | 0.6976 | 0.7339 | `+0.0363` | 0.0057 | `[+0.0322, +0.0403]` | `[+0.0275, +0.0450]` | Yes *(col omitted in CP-12.1 MD)* |
| `one_hot_p0` | `gate_only` | 0.6976 | 0.8218 | `+0.1242` | 0.0080 | `[+0.1185, +0.1299]` | `[+0.1160, +0.1324]` | Yes *(col omitted)* |
| `one_hot_p0` | `thermal_only` | 0.6976 | 0.9487 | `+0.2511` | 0.0122 | `[+0.2424, +0.2599]` | `[+0.2441, +0.2581]` | Yes |
| `one_hot_p1` | `no_thermal_relaxation` | 0.5765 | 0.6388 | `+0.0623` | 0.0152 | `[+0.0515, +0.0732]` | `[+0.0529, +0.0717]` | Yes *(col omitted)* |
| `one_hot_p1` | `gate_only` | 0.5765 | 0.7119 | `+0.1354` | 0.0184 | `[+0.1222, +0.1485]` | `[+0.1262, +0.1445]` | Yes *(col omitted)* |
| `one_hot_p1` | `thermal_only` | 0.5765 | 0.8972 | `+0.3207` | 0.0128 | `[+0.3115, +0.3299]` | `[+0.3127, +0.3286]` | Yes |
| `one_hot_p2` | `no_thermal_relaxation` | 0.5019 | 0.5674 | `+0.0655` | 0.0125 | `[+0.0565, +0.0744]` | `[+0.0558, +0.0751]` | Yes *(col omitted)* |
| `one_hot_p2` | `gate_only` | 0.5019 | 0.6277 | `+0.1258` | 0.0146 | `[+0.1154, +0.1362]` | `[+0.1162, +0.1353]` | Yes *(col omitted)* |
| `one_hot_p2` | `thermal_only` | 0.5019 | 0.8542 | `+0.3522` | 0.0149 | `[+0.3416, +0.3629]` | `[+0.3438, +0.3606]` | Yes |
| `domain_wall_p0` | `no_thermal_relaxation` | 0.8669 | 0.8850 | `+0.0181` | 0.0040 | `[+0.0152, +0.0209]` | `[+0.0117, +0.0244]` | Yes *(col omitted)* |
| `domain_wall_p0` | `gate_only` | 0.8669 | 0.9416 | `+0.0747` | 0.0054 | `[+0.0708, +0.0785]` | `[+0.0690, +0.0803]` | Yes *(col omitted)* |
| `domain_wall_p0` | `thermal_only` | 0.8669 | 0.9809 | `+0.1140` | 0.0080 | `[+0.1083, +0.1197]` | `[+0.1090, +0.1190]` | Yes |
| `domain_wall_p1` | `no_thermal_relaxation` | 0.6877 | 0.7476 | `+0.0599` | 0.0110 | `[+0.0520, +0.0677]` | `[+0.0512, +0.0686]` | Yes *(col omitted)* |
| `domain_wall_p1` | `gate_only` | 0.6877 | 0.7958 | `+0.1082` | 0.0087 | `[+0.1019, +0.1144]` | `[+0.0997, +0.1166]` | Yes *(col omitted)* |
| `domain_wall_p1` | `thermal_only` | 0.6877 | 0.9134 | `+0.2257` | 0.0130 | `[+0.2165, +0.2350]` | `[+0.2183, +0.2331]` | Yes |
| `domain_wall_p2` | `no_thermal_relaxation` | 0.5731 | 0.6530 | `+0.0799` | 0.0124 | `[+0.0710, +0.0888]` | `[+0.0705, +0.0893]` | Yes *(col omitted)* |
| `domain_wall_p2` | `gate_only` | 0.5731 | 0.6921 | `+0.1189` | 0.0137 | `[+0.1092, +0.1287]` | `[+0.1097, +0.1282]` | Yes *(col omitted)* |
| `domain_wall_p2` | `thermal_only` | 0.5731 | 0.8581 | `+0.2850` | 0.0153 | `[+0.2740, +0.2959]` | `[+0.2766, +0.2932]` | Yes |
| `binary_grover_p0` | `no_thermal_relaxation` | 0.9712 | 0.9725 | `+0.0013` | 0.0011 | `[+0.0005, +0.0021]` | `[-0.0019, +0.0045]` | Yes *(col omitted)* |
| `binary_grover_p0` | `gate_only` | 0.9712 | 0.9948 | `+0.0236` | 0.0042 | `[+0.0206, +0.0266]` | `[+0.0211, +0.0261]` | Yes *(col omitted)* |
| `binary_grover_p0` | `thermal_only` | 0.9712 | 0.9988 | `+0.0276` | 0.0048 | `[+0.0242, +0.0311]` | `[+0.0254, +0.0300]` | Yes |
| `binary_grover_p1` | `no_thermal_relaxation` | 0.8946 | 0.9119 | `+0.0172` | 0.0048 | `[+0.0138, +0.0207]` | `[+0.0115, +0.0230]` | Yes *(col omitted)* |
| `binary_grover_p1` | `gate_only` | 0.8946 | 0.9343 | `+0.0397` | 0.0057 | `[+0.0356, +0.0438]` | `[+0.0343, +0.0451]` | Yes *(col omitted)* |
| `binary_grover_p1` | `thermal_only` | 0.8946 | 0.9801 | `+0.0854` | 0.0086 | `[+0.0793, +0.0916]` | `[+0.0809, +0.0901]` | Yes |
| `binary_grover_p2` | `no_thermal_relaxation` | 0.8310 | 0.8591 | `+0.0282` | 0.0062 | `[+0.0238, +0.0326]` | `[+0.0212, +0.0352]` | Yes *(col omitted)* |
| `binary_grover_p2` | `gate_only` | 0.8310 | 0.8775 | `+0.0466` | 0.0060 | `[+0.0423, +0.0509]` | `[+0.0398, +0.0534]` | Yes *(col omitted)* |
| `binary_grover_p2` | `thermal_only` | 0.8310 | 0.9579 | `+0.1270` | 0.0069 | `[+0.1220, +0.1319]` | `[+0.1211, +0.1328]` | Yes |

*(Complete 72-row tables for `feasible_probability`, `invalid_probability`, `optimal_probability`, `runner_up_probability`, `conditional_expected_cost`, `tvd_full_vs_ideal`, and `tvd_conditional_vs_ideal` are stored in [`results/cp12_2_statistical_consistency_audit.json`](../results/cp12_2_statistical_consistency_audit.json).)*

## 3. Estimand & Confidence Interval Audit

1. **Conditional expected objective $\mathbb{E}[C\mid F]$**:
   - Pooled feasible-weighted $\hat\mu_{\mathrm{pooled}} = \frac{\sum k_{s,\mathrm{feas}} \bar C_s}{\sum k_{s,\mathrm{feas}}}$ differs from the unweighted 10-seed mean $\bar\mu_{\mathrm{rep}} = \frac{1}{10}\sum \bar C_s$ because $k_{s,\mathrm{feas}}$ fluctuates across seeds (by up to `-0.0027` on `one_hot_p2`). CP-12.1's `delta_conditional_expected_cost` and its two-sample multinomial bootstrap (`B=2,000`, `seed=20261219`) both evaluate $\hat\mu_{\mathrm{pooled}}$ (internally consistent), whereas CP-12.2 supplies the companion unweighted paired $df=9$ Student-$t$ CIs (e.g., `one_hot_p2 / no_thermal_relaxation`: pooled `-0.222` Boot `[-0.392, -0.055]` vs. paired rep `-0.222` $t$-CI `[-0.316, -0.128]`).
2. **TVD estimands (`TVD_full` vs. `TVD_cond`)**:
   - Method A (pooled histogram) matches raw `pooled_raw_counts` (`< 1e-10`). On conditional distributions, Method B ($\frac{1}{10}\sum \mathrm{TVD}_{\mathrm{cond},s}$) exceeds Method A by up to `+0.0205` (`0.0717` vs. `0.0512` on `one_hot_p2 / no_thermal_relaxation`) due to positive finite-sample $L^1$ bias per seed (~`1,000`–`1,160` feasible shots over 25 states).
   - CP-12.1 omitted intervals on `delta_tvd_full_vs_ideal` and `delta_tvd_conditional_vs_ideal`; CP-12.2 adds paired $df=9$ Student-$t$ intervals (e.g., `one_hot_p2 / no_thermal_relaxation` $\Delta\mathrm{TVD}_{\mathrm{full}} = -0.0684$ `[-0.0777, -0.0590]`).
3. **Independent experimental unit**: Newcombe–Wilson CIs and pooled score $p$-values treat `20,480` shots as independent Bernoulli trials (ignoring seed pairing), while paired Student-$t$ intervals ($df = 9$) leverage the 10 matched seeds (`2000..2009`) as the independent repetition unit.

## 4. Audit of the 72 Benjamini–Hochberg Comparisons

1. **Exact recalculation**: Independently recomputing $q_{(i)} = \min_{j\ge i} \min(1, \frac{m}{j}p_{(j)})$ matches CP-12.1's `72`-test `feasible_probability` family (`max diff = 0.0`) with **70/72 rejected** at $q < 0.05$ (non-rejected: `binary_grover_p0 / no_thermal_relaxation` $q=0.4258$ and `no_1q_error` $q=0.5922$). A second `72`-test `optimal_probability` family also exists in JSON (`max diff = 0.0`, `32/72` rejected) though omitted from CP-12.1 Markdown.
2. **Family-scope critique & corrected families**: The 72-test family mixes `9` deterministic `ideal` baselines and `27` single-component-only conditions with the `36` single-component removal hypotheses (`no_1q`, `no_cz`, `no_readout`, `no_thermal` × `9` circuits). Evaluating the cleaner `36`-test single-ablation family gives `34/36` rejected under shot-level score tests (`N=20,480`), whereas paired $df=9$ Student-$t$ BH rejects **`36/36`** (because matched-seed common random numbers shrink between-seed variance even on `+0.0013` `binary_grover_p0`, giving paired $p = 0.0044$).

## 5. Ranking, QPU TVD, and Non-Additivity Reassessment

1. **Thermal relaxation as `#2` $p=2$ contributor (`feasible_probability`)**: Paired $df=9$ contrasts confirm `no_cz_error > no_thermal_relaxation > max(no_readout_error, no_1q_error)` across **all three** $p=2$ encodings within the frozen Aer model:
   - `one_hot_p2`: `no_thermal - no_readout = +0.0142 [+0.0064, +0.0220]` ($p = 0.00264$); note unpaired shot-level Newcombe CIs overlap!
   - `domain_wall_p2`: `no_thermal - no_readout = +0.0471 [+0.0375, +0.0567]` ($p = 1.51\times 10^{-6}$).
   - `binary_grover_p2`: `no_thermal - no_1q = +0.0098 [+0.0077, +0.0118]` ($p = 1.76\times 10^{-6}$); unpaired Newcombe CIs overlap.
   - Ranking does **not** hold for $\mathbb{E}[C\mid F]$ on `one_hot_p2` (`no_cz` `-0.272 [-0.434, -0.102]` overlaps `no_thermal` `-0.222 [-0.392, -0.055]`), nor between ranks `#3`/`#4` (`no_readout` vs `no_1q`) on `domain_wall_p2` and `binary_grover_p2`.
2. **Physical QPU full-space TVD ($p=2$)**: Independently recomputed from raw `pooled_raw_counts` (`20,480` shots) and `cp10_qpu_hardware_results.json` (`2,048` shots) including invalid bitstrings (`< 1e-12`). Every non-baseline variant strictly exceeds `baseline` (`0.3444`, `0.3210`, `0.2282`). Applies solely to one 2,048-shot `ibm_fez` job and one frozen snapshot.
3. **Non-additivity ($p=2$ feasibility)**: Because pooled = mean-rep for $n_s = 2048$, exact residuals $R_4 = +0.1484, +0.1049, +0.0228$ and $R_3 = +0.1300, +0.0851, +0.0205$ match under both estimands, reflecting multiplicative survival saturation, post-selection, and Monte Carlo variance.

## 6. Scientific Claims Verdict

- **Supported within frozen model**: (1) CP-12's thermal inversion arose from depolarizing inflation; (3) CZ errors dominate modeled $p=2$ feasibility loss; (4) Readout dominates shallow `binary_grover_p0` feasibility loss; (8) Corrected `baseline` reproduces CP-11 and CP-12 bit-for-bit.
- **Supported with explicit qualification**: (2) Thermal relaxation lowers feasibility across all 9 circuits (on `binary_grover_p0`, significant under paired seeds $p=0.0044$, non-significant under unpaired shots $q_{\mathrm{BH}}=0.426$); (5) Thermal relaxation is `#2` for $p=2$ feasibility loss under paired contrasts (not `<C|F>` on `one_hot_p2`, and unpaired Newcombe CIs overlap on two encodings); (6) All non-baseline variants increase QPU TVD on one $p=2$ job (`dcjahae3bgfs73doqkgg`); (7) $R_3, R_4$ increase with depth for `feasible_probability` (not monotonically for `<C|F>`).

## 7. Offline Reproduction

```powershell
$env:PYTHONPATH = "src"
python -m pytest tests/test_cp12_2_statistical_consistency.py -v
python experiments/cp12_2_statistical_consistency_audit.py
```

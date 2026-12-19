# CP-11 — Matched-Calibration Aer vs. Physical IBM QPU Validation (`ibm_fez`)

> [!IMPORTANT]
> **CP-11.1 Statistical Audit & Correction Note (`results/cp11_1_statistical_audit.json`)**:
> The original CP-11 JSON ([`results/cp11_matched_calibration_validation.json`](../results/cp11_matched_calibration_validation.json)) is preserved unmodified as the historical record. CP-11.1 independently audited the stored counts and distributions and corrected two statistical reporting issues:
> 1. **Estimand-Consistent Bootstrap CIs (Method A vs. Method B Separation)**: CP-11 previously reported pooled empirical point estimates (`TVD_full(Aer_pooled, QPU)`) paired with raw uncentered single-sample QPU bootstrap quantiles whose mean is upward-biased by sparse-histogram $L_1$ Jensen bias (`+0.0069` to `+0.0381`), causing 6 of 9 point estimates (`one_hot` and `domain_wall`) to fall below their reported lower 2.5% bound. CP-11.1 separates **Method A** (pooled `20,480`-shot Aer vs. `2,048`-shot QPU TVD with two-sample independent multinomial bootstrap $95\%$ CIs strictly centered on the pooled estimator) from **Method B** (mean `10`-repetition $2{,}048$-shot Aer vs. QPU TVD with $df=9$ Student-$t$ $95\%$ CIs).
> 2. **Boundary-Aware Difference Intervals & Qualified Hypothesis Tests**: Naive Wald $z$-tests produced unbounded tail $p$-values (`1.4e-109`) ignoring calibration-parameter uncertainty and inter-run hardware drift, and flagged `binary_grover_p0` $P(\text{Feas})$ (`+0.0073`) and `one_hot_p1` $P^\star$ (`-0.0054`) at $p < 0.05$, whereas exact Newcombe–Wilson $95\%$ CIs (`[-0.0002, +0.0133]` and `[-0.0098, +0.0006]`) span zero. CP-11.1 emphasizes effect sizes with Newcombe–Wilson and two-sample bootstrap $95\%$ CIs and bounds asymptotic $p$-values cleanly (`< 1e-12`).
> 3. **Exact `TVD_full(Ideal, Aer) == Aer(Invalid)` Identity on 4/9 Circuits**: When $P_{\text{ideal}}(I) = 0$, $\operatorname{TVD}(P_{\text{ideal}}, Q) = Q(I) + \sum_{x \in F} \max(0, Q(x) - P_{\text{ideal}}(x))$. On `one_hot_p0`, `one_hot_p1`, `domain_wall_p0`, and `binary_grover_p1`, Aer noise attenuates every feasible bitstring below its ideal probability (`0/25` states exceed ideal), making $\operatorname{TVD}_{\mathrm{full}}(\text{Id},\text{Aer}) = Q_{\mathrm{Aer}}(I)$ exact even while $\operatorname{TVD}_{\mathrm{cond}}(\text{Id},\text{Aer}) > 0$ (`0.018`–`0.058`).

## 1. Objective and Why CP-09 vs. CP-10 Was Confounded

In Checkpoint 10, the physical `ibm_fez` measurements (job `dcjahae3bgfs73doqkgg`, executed `2026-12-19T15:54:16Z`) were informally compared against CP-09 Aer predictions (`results/cp09_noisy_qaoa.json`). However, that comparison mixed **four separate factors**:

1. **Calibration epoch**: CP-09 used the December 18 (`2026-12-18T05:52:52Z`) snapshot (`ibm_fez_calibration_20261218T061346Z.json`, SHA-256 `e7396ed4...`), whereas CP-10 ran under December 19 calibration (`2026-12-19T15:26:11Z`, `ibm_fez_calibration_cp10_20261219T154053Z.json`).
2. **Physical qubit subgraph**: CP-09 used `[0, 1, 2, 3, 4, 16, 5, 23, 6, 22]` (which later developed `0.056641` readout error on `q22`), whereas CP-10.3 audited and executed `[140, 141, 142, 143, 144, 145, 136, 123, 124, 122]`.
3. **Compiled circuits**: Re-transpiling vs. executing the exact submitted circuits (`depth` / `CZ` counts changed across the two regions).
4. **Shot count**: CP-09 used `8,192` shots per repetition, whereas CP-10 executed `2,048` shots per circuit.

CP-11 eliminates all four confounders completely offline by driving `AerSimulator.from_backend(backend, method='density_matrix')` with the **exact December 19 calibration snapshot** and the **exact immutable QPY bundle** submitted to `ibm_fez`, matching `2,048` shots per repetition (`10` independent seeds `2000..2009`). Zero QPU jobs were submitted and zero fresh calibrations were retrieved.

## 2. Verified Immutable Inputs & Offline Model Reconstruction

- **Immutable CP-10 Evidence**:
  - Physical job ID: `dcjahae3bgfs73doqkgg` (`ibm_fez` `v1.3.37`, `DONE`, `9` PUBs × `2,048` shots = `18,432` total shots, `8` quantum seconds)
  - Executed manifest: `results/cp10_qpu_preflight_20261219T154053Z_layout_cp10_3.json` (canonical SHA-256 `8d6c9c0e8a49124d12913ce17d14eae915c76b5f4df919aba591da190599c4f6`)
  - Exact QPY bundle: `results/cp10_compiled_circuits_20261219T154053Z_layout_cp10_3.qpy` (SHA-256 `002d8e03e1877fa34917c434ec27cfd9f5ce91ff7d53bc1a2e2435def5dbe2ed`, loaded directly via `qpy.load()` with zero re-transpilation)
  - Hardware counts & receipt: `results/cp10_qpu_hardware_results.json` and `results/cp10_submitted_job_receipt.json` (verified unmodified)
- **Offline December 19 Noise Model**:
  - Snapshot: `configs/backend_snapshots/ibm_fez_calibration_cp10_20261219T154053Z.json` (canonical SHA-256 `8679a79a6323b5c07ef15acc11ef390cf1aef1899c0f780416d3f2907ee3c511`)
  - Reconstructed via `FrozenSnapshotBackend` + `AerSimulator.from_backend(backend, method='density_matrix')` (`enable_truncation = True`)
  - Canonical Noise-Model SHA-256: `b66e897b813a46c3f46ca9a1d26f3a6ad9ca7db7d9c934329d211bdb0268c25a` (`156` qubits, `1912` error entries: `1404` 1Q, `352` 2Q `cz`, `156` readout; `RelaxationNoisePass` active)
  - **Unavailable snapshot fields**: across all `156` chip qubits, `frequency_hz` is `null` (`156`), `t2_seconds` is `null` on qubit `72` (`1`), and `780` gate-error / `156` duration entries are missing (`delay`, `reset`, `reset_2`, `measure_reset`, `measure_reset_2`). `audit_transpiled_gate_calibration()` confirmed `100%` of compiled instructions (`cz`, `sx`, `x`, virtual `rz`, `measure`) on `[140, 141, 142, 143, 144, 145, 136, 123, 124, 122]` have complete error, duration, $T_1$, $T_2$, and readout coverage.
- **Aer Active-Subsystem Truncation**: All `156`-wire QPY circuits reported `remapped_qubits = True` and truncated cleanly to `10` active qubits (`16 MB`, `one_hot`), `8` active qubits (`1 MB`, `domain_wall`), and `6` active qubits (`1 MB`, `binary_grover`).
- **Classical Reference (CP-01/CP-02, $\gamma_s = 0.05$)**: optimum `('B', 'D')` ($C^\star = 0.050108$), runner-up `('B', 'E')` ($C_2 = 0.620937$). All 9 QPY circuits passed exact ideal statevector verification (`max_feasible_probability_diff` from `1.04e-16` to `6.05e-15`).

## 3. Corrected Three-Way Comparison (CP-11.1 Audited)

### 3.1 Probabilities and Conditional Objectives

Aer values summarize `10` repetitions (`seeds 2000..2009`) × `2,048` shots (Student-$t$ $95\%$ CI across repetitions; mean equals pooled `20,480`-shot estimate). Hardware values reflect `2,048` physical shots from job `dcjahae3bgfs73doqkgg` (Wilson $95\%$ CIs for proportions; $\pm 1.96\cdot\text{SE}$ for conditional expected cost).

| Circuit ID | Ideal $\langle C \rangle$ / $P^\star$ | Sim. Aer $P(\text{Feas})$ ($95\%$ $t$-CI) | Phys. QPU $P(\text{Feas})$ ($95\%$ WCI) | Sim. Aer $P^\star$ | Phys. QPU $P^\star$ ($95\%$ WCI) | Phys. QPU $P(\text{B},\text{E})$ | Sim. Aer $\mathbb{E}[C \mid F]$ | Phys. QPU $\mathbb{E}[C \mid F]$ (Gap) |
| --- | --- | --- | --- | ---: | --- | ---: | --- | --- |
| `one_hot_p0` | 13.102 / 0.0400 | 0.6976 ± 0.0064 | 0.6743 [0.6537, 0.6943] | 0.0273 | 0.0181 [0.0131, 0.0248] | 0.0244 | 13.004 ± 0.177 | 12.759 ± 0.548 (12.709) |
| `one_hot_p1` | 13.099 / 0.0253 | 0.5765 ± 0.0095 | 0.5068 [0.4852, 0.5285] | 0.0176 | 0.0122 [0.0083, 0.0180] | 0.0098 | 13.268 ± 0.134 | 12.118 ± 0.608 (12.068) |
| `one_hot_p2` | 8.159 / 0.0401 | 0.5019 ± 0.0095 | 0.3418 [0.3216, 0.3626] | 0.0223 | 0.0156 [0.0111, 0.0220] | 0.0146 | 8.802 ± 0.161 | 8.923 ± 0.634 (8.872) |
| `domain_wall_p0` | 13.102 / 0.0400 | 0.8669 ± 0.0049 | 0.7866 [0.7683, 0.8038] | 0.0320 | 0.0327 [0.0258, 0.0413] | 0.0229 | 13.058 ± 0.210 | 12.693 ± 0.472 (12.643) |
| `domain_wall_p1` | 13.099 / 0.0253 | 0.6877 ± 0.0063 | 0.4507 [0.4292, 0.4723] | 0.0199 | 0.0107 [0.0071, 0.0162] | 0.0063 | 12.981 ± 0.191 | 13.937 ± 0.544 (13.887) |
| `domain_wall_p2` | 8.159 / 0.0401 | 0.5731 ± 0.0103 | 0.3223 [0.3024, 0.3428] | 0.0220 | 0.0146 [0.0103, 0.0208] | 0.0083 | 9.268 ± 0.112 | 12.122 ± 0.613 (12.072) |
| `binary_grover_p0` | 13.102 / 0.0400 | 0.9712 ± 0.0035 | 0.9785 [0.9713, 0.9840] | 0.0364 | 0.0317 [0.0250, 0.0403] | 0.0479 | 13.201 ± 0.190 | 12.776 ± 0.450 (12.726) |
| `binary_grover_p1` | 13.102 / 0.0400 | 0.8946 ± 0.0056 | 0.8525 [0.8365, 0.8672] | 0.0354 | 0.0322 [0.0254, 0.0408] | 0.0356 | 12.996 ± 0.168 | 12.213 ± 0.440 (12.163) |
| `binary_grover_p2` | 5.604 / 0.1407 | 0.8310 ± 0.0050 | **0.7563** [0.7373, 0.7744] | **0.0906** | **0.0820** [0.0709, 0.0947] | **0.0664** | **7.779 ± 0.127** | 9.914 ± 0.481 (9.864) |

### 3.2 Estimand-Consistent Distribution Distances (Method A Pooled vs. Method B Repetition)

- **Method A (Pooled-Distribution TVD)**: Computes $\operatorname{TVD}$ over the complete outcome space $\Omega \subseteq \{0,1\}^n$ using the pooled `20,480`-shot Aer distribution and `2,048`-shot QPU distribution, with independent two-sample multinomial bootstrap ($B = 4{,}000$, `seed = 20261219`) $95\%$ CIs centered on the pooled point estimate.
- **Method B (Mean Repetition TVD)**: Computes the mean across the `10` single-seed `2,048`-shot Aer runs against the fixed `2,048`-shot QPU sample ($\pm t_{0.975,9}\cdot\text{SEM}$). Method B exceeds Method A because single-repetition `2,048`-shot Aer histograms add finite-sample $L_1$ variance.

| Circuit ID | Meth A: $\mathrm{TVD}_{\mathrm{full}}(\text{Id},\text{Aer})$ ($95\%$ CI) | Meth A: $\mathrm{TVD}_{\mathrm{full}}(\text{Id},\text{QPU})$ ($95\%$ CI) | Meth A: $\mathrm{TVD}_{\mathrm{full}}(\text{Aer},\text{QPU})$ ($95\%$ CI) | Meth B: Mean Rep $\mathrm{TVD}_{\mathrm{full}}(\text{Aer},\text{QPU})$ | Meth A: $\mathrm{TVD}_{\mathrm{cond}}(\text{Aer},\text{QPU})$ ($95\%$ CI) |
| --- | --- | --- | --- | --- | --- |
| `one_hot_p0` | 0.3024 [0.2961, 0.3086] | 0.3355 [0.3155, 0.3556] | 0.2055 [0.1859, 0.2246] | 0.2230 ± 0.0071 | 0.1085 [0.0848, 0.1321] |
| `one_hot_p1` | 0.4235 [0.4166, 0.4305] | 0.5317 [0.5117, 0.5518] | 0.3377 [0.3187, 0.3579] | 0.3597 ± 0.0029 | 0.2405 [0.2119, 0.2704] |
| `one_hot_p2` | 0.5118 [0.5050, 0.5188] | 0.6900 [0.6696, 0.7101] | 0.3444 [0.3260, 0.3634] | 0.3732 ± 0.0076 | 0.2241 [0.1932, 0.2564] |
| `domain_wall_p0` | 0.1331 [0.1284, 0.1378] | 0.2189 [0.2001, 0.2380] | 0.1366 [0.1178, 0.1564] | 0.1521 ± 0.0054 | 0.0849 [0.0640, 0.1071] |
| `domain_wall_p1` | 0.3144 [0.3081, 0.3205] | 0.5540 [0.5336, 0.5754] | 0.2823 [0.2628, 0.3022] | 0.2968 ± 0.0059 | 0.1811 [0.1541, 0.2091] |
| `domain_wall_p2` | 0.4460 [0.4392, 0.4528] | 0.7065 [0.6871, 0.7253] | 0.3210 [0.3024, 0.3399] | 0.3381 ± 0.0084 | 0.2474 [0.2128, 0.2837] |
| `binary_grover_p0` | 0.0365 [0.0314, 0.0419] | 0.0722 [0.0553, 0.0895] | 0.0697 [0.0521, 0.0877] | 0.0803 ± 0.0052 | 0.0619 [0.0442, 0.0801] |
| `binary_grover_p1` | 0.1054 [0.1013, 0.1099] | 0.1795 [0.1602, 0.1983] | 0.1100 [0.0909, 0.1287] | 0.1220 ± 0.0028 | 0.0836 [0.0639, 0.1042] |
| `binary_grover_p2` | 0.2710 [0.2645, 0.2775] | 0.4602 [0.4396, 0.4805] | 0.2282 [0.2079, 0.2491] | 0.2339 ± 0.0066 | 0.2187 [0.1955, 0.2421] |

## 4. Separating Calibration/Layout Shifts from Matched Hardware Residuals ($p = 2$)

| Metric at $p = 2$ | `one_hot_p2` | `domain_wall_p2` | `binary_grover_p2` |
| --- | ---: | ---: | ---: |
| CP-09 Aer $P(\text{Feas})$ / $\mathbb{E}[C \mid F]$ | 0.3622 / 9.455 | 0.4894 / 9.992 | 0.7284 / 9.448 |
| Calibration+Layout Shift (`CP11 Aer − CP09 Aer`) | **+0.1397** / -0.652 | **+0.0838** / -0.724 | **+0.1026** / -1.670 |
| CP-11 Matched Aer $P(\text{Feas})$ / $\mathbb{E}[C \mid F]$ | 0.5019 / 8.802 | 0.5731 / 9.268 | 0.8310 / 7.779 |
| **Matched QPU − CP11 Aer** $\Delta P(\text{Feas})$ (Newcombe $95\%$ CI) | **-0.1601** `[-0.1815, -0.1382]` | **-0.2509** `[-0.2719, -0.2292]` | **-0.0746** `[-0.0943, -0.0558]` |
| **Matched QPU − CP11 Aer** $\Delta P^\star$ (Newcombe $95\%$ CI) | **-0.0067** `[-0.0117, -0.0001]` | **-0.0073** `[-0.0122, -0.0008]` | -0.0086 `[-0.0204, +0.0047]` |
| **Matched QPU − CP11 Aer** $\Delta \mathbb{E}[C \mid F]$ (Bootstrap $95\%$ CI) | +0.123 `[-0.528, +0.759]` | **+2.854** `[+2.239, +3.501]` | **+2.135** `[+1.652, +2.633]` |

### Audited Scientific Conclusions

1. **Confounder Illusion Resolved**: `one_hot_p2` hardware (`0.3418`) only looked close to CP-09 Aer (`0.3622`) because moving to CP-10.3's cleaner region increased matched Aer's prediction by `+0.1397` (to `0.5019`), nearly cancelling the `-0.1601` unmodeled hardware deficit.
2. **Excess Hardware Leakage at $p = 2$**: Under fixed Dec-19 calibration parameters, all three $p=2$ circuits exhibit lower hardware feasible probability than matched Aer (`Newcombe 95% CIs` bounded strictly below zero), whereas shallow `binary_grover_p0` (`depth = 23`, `10` CZs) stays within sampling variation (`Newcombe 95% CI` `[-0.0002, +0.0133]`). Because our snapshot does not directly probe crosstalk or leakage rates, these residuals measure aggregate unmodeled hardware effects rather than isolating a single physical channel.
3. **Encoding Performance Split by Metric on `ibm_fez` at $p = 2$**:
   - **Binary Grover-style (`binary_grover_p2`)** preserves the highest feasible retention (`0.7563` vs. `0.3418` one-hot and `0.3223` domain-wall, Newcombe differences `+0.4146 [0.3863, 0.4417]` and `+0.4341 [0.4060, 0.4610]`) and highest $P^\star$ (`0.0820 ± 0.0061`, statistically consistent with matched Aer `0.0906`, Newcombe `[-0.0204, +0.0047]`).
   - **One-Hot XY (`one_hot_p2`)** has the lowest point estimate for conditional expected objective among surviving feasible shots (`8.923 ± 0.634`, consistent with matched Aer `8.802`, `[-0.528, +0.759]`; `-0.992 ± 0.406 SE` lower than `binary_grover_p2` and `-3.200 ± 0.450 SE` lower than `domain_wall_p2`), while losing `65.8%` of shots to invalid states.
   - **Domain-Wall (`domain_wall_p2`)** suffers the largest hardware-to-Aer degradation (`-0.2509` feasibility, `+2.854` conditional cost), consistent with its deeper compiled CZ circuit (`depth = 719`, `337` CZs), though its hardware feasibility (`0.3223`) and $P^\star$ (`0.0146`) are statistically indistinguishable from `one_hot_p2` (`Newcombe CIs` `[-0.0093, +0.0483]` and `[-0.0067, +0.0087]`).

## 5. Offline Reproduction

```powershell
$env:PYTHONPATH = "src"
python -m pytest -v
python experiments/cp11_matched_calibration_validation.py
python experiments/cp11_1_statistical_audit.py
```
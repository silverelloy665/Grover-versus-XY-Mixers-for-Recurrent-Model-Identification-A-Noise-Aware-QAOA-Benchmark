# CP-11 — Matched-Calibration Aer vs. Physical IBM QPU Validation (`ibm_fez`)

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
  - Snapshot: `configs/backend_snapshots/ibm_fez_calibration_cp10_20261219T154053Z.json` (SHA-256 `8679a79a6323b5c07ef15acc11ef390cf1aef1899c0f780416d3f2907ee3c511`)
  - Reconstructed via `FrozenSnapshotBackend` + `AerSimulator.from_backend(backend, method='density_matrix')` (`enable_truncation = True`)
  - Canonical Noise-Model SHA-256: `b66e897b813a46c3f46ca9a1d26f3a6ad9ca7db7d9c934329d211bdb0268c25a` (`156` qubits, `1912` error entries: `1404` 1Q, `352` 2Q `cz`, `156` readout; `RelaxationNoisePass` active)
  - **Unavailable snapshot fields**: across all `156` chip qubits, `frequency_hz` is `null` (`156`), `t2_seconds` is `null` on qubit `72` (`1`), and `780` gate-error / `156` duration entries are missing (`delay`, `reset`, `reset_2`, `measure_reset`, `measure_reset_2`). `audit_transpiled_gate_calibration()` confirmed `100%` of compiled instructions (`cz`, `sx`, `x`, virtual `rz`, `measure`) on `[140, 141, 142, 143, 144, 145, 136, 123, 124, 122]` have complete error, duration, $T_1$, $T_2$, and readout coverage.
- **Aer Active-Subsystem Truncation**: All `156`-wire QPY circuits reported `remapped_qubits = True` and truncated cleanly to `10` active qubits (`16 MB`, `one_hot`), `8` active qubits (`1 MB`, `domain_wall`), and `6` active qubits (`1 MB`, `binary_grover`).
- **Classical Reference (CP-01/CP-02, $\gamma_s = 0.05$)**: optimum `('B', 'D')` ($C^\star = 0.050108$), runner-up `('B', 'E')` ($C_2 = 0.620937$). All 9 QPY circuits passed exact ideal statevector verification (`max_feasible_probability_diff` from `1.04e-16` to `6.05e-15`).

## 3. Three-Way Comparison: Ideal SV vs. Matched Dec-19 Aer vs. `ibm_fez` QPU

Aer values report mean $\pm$ $95\%$ Student-$t$ CI ($10$ seeds `2000..2009` × `2,048` shots). Hardware values report `2,048`-shot point estimates, Wilson $95\%$ CIs for proportions, and binomial SE ($\pm 1.96\cdot\text{SE}$) or `2,000`-resample multinomial bootstrap CIs for conditional cost and TVDs. TVD is computed over the **complete bitstring space** (`TVD_full`), with `TVD_cond` reported over the `25`-state conditional feasible distribution.

| Circuit ID | Ideal $\langle C \rangle$ / $P^\star$ | Aer $P(\text{Feas})$ ($95\%$ CI) | QPU $P(\text{Feas})$ ($95\%$ WCI) | Aer $P^\star$ | QPU $P^\star$ | QPU $P(\text{B},\text{E})$ | Aer $\mathbb{E}[C \mid F]$ | QPU $\mathbb{E}[C \mid F]$ | $\mathrm{TVD}_{\mathrm{full}}(\text{Id},\text{Aer})$ | $\mathrm{TVD}_{\mathrm{full}}(\text{Id},\text{QPU})$ | $\mathrm{TVD}_{\mathrm{full}}(\text{Aer},\text{QPU})$ | $\mathrm{TVD}_{\mathrm{cond}}(\text{Aer},\text{QPU})$ |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: |
| `one_hot_p0` | 13.102 / 0.0400 | 0.6976 ± 0.0064 | 0.6743 [0.6537, 0.6943] | 0.0273 | 0.0181 | 0.0244 | 13.004 ± 0.177 | 12.759 ± 0.548 | 0.3024 | 0.3355 | 0.2055 | 0.1085 |
| `one_hot_p1` | 13.099 / 0.0253 | 0.5765 ± 0.0095 | 0.5068 [0.4852, 0.5285] | 0.0176 | 0.0122 | 0.0098 | 13.268 ± 0.134 | 12.118 ± 0.608 | 0.4235 | 0.5317 | 0.3377 | 0.2405 |
| `one_hot_p2` | 8.159 / 0.0401 | 0.5019 ± 0.0095 | 0.3418 [0.3216, 0.3626] | 0.0223 | 0.0156 | 0.0146 | 8.802 ± 0.161 | 8.923 ± 0.634 | 0.5118 | 0.6900 | 0.3444 | 0.2241 |
| `domain_wall_p0` | 13.102 / 0.0400 | 0.8669 ± 0.0049 | 0.7866 [0.7683, 0.8038] | 0.0320 | 0.0327 | 0.0229 | 13.058 ± 0.210 | 12.693 ± 0.472 | 0.1331 | 0.2189 | 0.1366 | 0.0849 |
| `domain_wall_p1` | 13.099 / 0.0253 | 0.6877 ± 0.0063 | 0.4507 [0.4292, 0.4723] | 0.0199 | 0.0107 | 0.0063 | 12.981 ± 0.191 | 13.937 ± 0.544 | 0.3144 | 0.5540 | 0.2823 | 0.1811 |
| `domain_wall_p2` | 8.159 / 0.0401 | 0.5731 ± 0.0103 | 0.3223 [0.3024, 0.3428] | 0.0220 | 0.0146 | 0.0083 | 9.268 ± 0.112 | 12.122 ± 0.613 | 0.4460 | 0.7065 | 0.3210 | 0.2474 |
| `binary_grover_p0` | 13.102 / 0.0400 | 0.9712 ± 0.0035 | 0.9785 [0.9713, 0.9840] | 0.0364 | 0.0317 | 0.0479 | 13.201 ± 0.190 | 12.776 ± 0.450 | 0.0365 | 0.0722 | 0.0697 | 0.0619 |
| `binary_grover_p1` | 13.102 / 0.0400 | 0.8946 ± 0.0056 | 0.8525 [0.8365, 0.8672] | 0.0354 | 0.0322 | 0.0356 | 12.996 ± 0.168 | 12.213 ± 0.440 | 0.1054 | 0.1795 | 0.1100 | 0.0836 |
| `binary_grover_p2` | 5.604 / 0.1407 | 0.8310 ± 0.0050 | **0.7563** [0.7373, 0.7744] | **0.0906** | **0.0820** | **0.0664** | **7.779 ± 0.127** | 9.914 ± 0.481 | 0.2710 | 0.4602 | 0.2282 | 0.2187 |

## 4. Separating Calibration/Layout Shifts from True Model Residuals (CP-09 vs. CP-11)

Comparing legacy **CP-09 Aer** (Dec 18, `[0..22]`) $\to$ **CP-11 Matched Aer** (Dec 19, `[140..122]`) $\to$ **CP-10 `ibm_fez` QPU** reveals what the confounded CP-09 comparison previously obscured at $p=2$:

| Metric at $p = 2$ | `one_hot_p2` | `domain_wall_p2` | `binary_grover_p2` |
| --- | ---: | ---: | ---: |
| CP-09 Aer $P(\text{Feas})$ / $\mathbb{E}[C \mid F]$ | 0.3622 / 9.455 | 0.4894 / 9.992 | 0.7284 / 9.448 |
| Calibration+Layout Shift (`CP11 Aer - CP09 Aer`) | **+0.1397** / -0.652 | **+0.0838** / -0.724 | **+0.1026** / -1.670 |
| CP-11 Matched Aer $P(\text{Feas})$ / $\mathbb{E}[C \mid F]$ | 0.5019 / 8.802 | 0.5731 / 9.268 | 0.8310 / 7.779 |
| **Matched Hardware Residual** (`QPU - CP11 Aer`) | **-0.1601** / +0.120 | **-0.2509** / **+2.855** | **-0.0746** / **+2.135** |
| Two-sided $z$ ($p$-value) for QPU − CP11 Aer $P(\text{Feas})$ | $-14.19$ ($1.1\times 10^{-45}$) | $-22.24$ ($1.4\times 10^{-109}$) | $-7.66$ ($1.9\times 10^{-14}$) |
| Two-sided $z$ ($p$-value) for QPU − CP11 Aer $\mathbb{E}[C \mid F]$ | $+0.36$ ($p = 0.717$) | $+9.02$ ($1.9\times 10^{-19}$) | $+8.49$ ($2.1\times 10^{-17}$) |

### Key Conclusions

1. **Why `one_hot_p2` previously looked "close" to CP-09 Aer was an illusion of opposing errors**: Switching from CP-09's older region/calibration to CP-10.3's cleaner region increased matched Aer feasibility by `+0.1397` (to `0.5019`), nearly identical in magnitude to the `-0.1601` unmodeled hardware loss down to `0.3418`.
2. **All three $p=2$ circuits leak substantially more outside the feasible subspace on `ibm_fez` than matched Aer predicts** ($z \le -7.66$ across all three encodings), consistent with unmodeled crosstalk, coherent errors, state leakage, and control/idle noise across `208`–`337` CZ gates, whereas shallow `binary_grover_p0` (`23` depth, `10` CZs) stays within `0.0073` of matched Aer feasibility (`TVD_full = 0.0697`).
3. **Different metrics pick different $p=2$ leaders on real hardware**:
   - **Binary Grover-style (`binary_grover_p2`)** wins decisively on hardware feasible retention (`0.7563` vs. `0.3418` and `0.3223`) and optimal-state probability (`P* = 0.0820 ± 0.0061`, >5× higher than both path mixers, statistically indistinguishable from matched Aer `0.0906`, $p = 0.178$), though its conditional cost (`9.914`) degraded by `+2.135` relative to matched Aer (`7.779`).
   - **One-Hot XY (`one_hot_p2`)** retains the lowest conditional expected cost among surviving feasible shots (`8.923 ± 0.634`, consistent with matched Aer `8.802`, $p = 0.717$), despite losing `65.8%` of total shots to Hamming-weight leakage.
   - **Domain-Wall (`domain_wall_p2`)** matches `one_hot_p2` ideally (`8.159`), yet its deeper decomposed conditional-`RX` chains (`depth = 719`, `337` CZs) suffer the worst hardware feasible retention (`0.3223`) and worst conditional cost degradation (`12.122`, `+2.855` above matched Aer).

## 5. Statistical & Modeling Limitations

- `10` Aer repetitions quantify Monte Carlo shot variation under the fixed Aer noise channel; they are **not** 10 independent QPU hardware experiments.
- The `2,048`-shot QPU run provides single-campaign multinomial sampling error (Wilson / bootstrap intervals) and does not capture day-to-day or hour-to-hour `ibm_fez` calibration drift.
- Empirical finite-sample TVD estimates carry positive Jensen/$L_1$ bias across high-dimensional bitstring spaces (`1024` outcomes for 10Q vs. `64` for 6Q), even for identical underlying distributions; bootstrap CIs measure sampling spread around the observed empirical histogram.

## 6. Offline Reproduction

```powershell
$env:PYTHONPATH = "src"
python -m pytest -v
python experiments/cp11_matched_calibration_validation.py
```
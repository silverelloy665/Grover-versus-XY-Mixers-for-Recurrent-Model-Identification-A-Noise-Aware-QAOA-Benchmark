# CP-12.1 — Thermal Channel Isolation and Ablation Validity Audit

## 1. Methodological Defect Diagnosed in CP-12

In [`docs/cp12_noise_component_ablation.md`](cp12_noise_component_ablation.md), disabling thermal relaxation by calling `NoiseModel.from_backend(..., thermal_relaxation=False)` invoked Qiskit Aer's `_basic_device_target_gate_errors` with `relax_error = None`. Internally, Aer calculates each gate's depolarizing error probability from the difference between total `Target` gate infidelity $e_{\mathrm{total}}$ and the gate-duration thermal-relaxation infidelity $e_{\mathrm{relax}}$:

$$
p_{\mathrm{dep}} = \frac{d\,(e_{\mathrm{total}} - e_{\mathrm{relax}})}{d\,(1 - e_{\mathrm{relax}}) - 1}, \qquad d = 2^{n_q}.
$$

Consequently, passing `thermal_relaxation=False` set $e_{\mathrm{relax}} = 0$ and inflated $p_{\mathrm{dep}}$ to absorb the **entire** target infidelity $e_{\mathrm{total}}$ (for example, on active `sx (140,)` residual depolarizing error $1 - p_I = 0.000186$ doubled to $0.000379$, and on active `cz (140, 141)` $0.001409$ inflated to $0.002293$). This confounded `no_thermal_relaxation` and `gate_only` in CP-12 by simultaneously removing asymmetric $T_1/T_2$ relaxation and **increasing** symmetric Pauli depolarizing noise.

## 2. CP-10 Channel Audit & Component-Preserving Decomposition

Direct inspection of `NoiseModel.from_backend(backend)` on [`ibm_fez_calibration_cp10_20261219T154053Z.json`](../configs/backend_snapshots/ibm_fez_calibration_cp10_20261219T154053Z.json) (`noise_model_sha256 = b66e897b813a46c3f46ca9a1d26f3a6ad9ca7db7d9c934329d211bdb0268c25a`, `1,912` error entries) establishes the exact channel structure:

1. **Sequential composition order**: For unitary 1Q/2Q `Gate` operations with $e_{\mathrm{total}} > e_{\mathrm{relax}}$ (`754` entries across `id`, `sx`, `x`, `cz`), Aer composes `depol_error.compose(relax_error)` — i.e., **depolarizing Pauli error first, gate-duration thermal relaxation second**, verified by `SuperOp` matrix equality $\max |S(\mathcal{E}_{\mathrm{relax}} \circ \mathcal{E}_{\mathrm{depol}}) - S(\mathcal{E}_{\mathrm{base}})| < 10^{-12}$ across all `754` entries.
2. **Thermal-only instructions**: `66` calibrated `Gate` pairs/qubits have $0 < e_{\mathrm{total}} \le e_{\mathrm{relax}}$ (no residual depolarizing channel in baseline), plus `936` non-`Gate` `Instruction` entries (`xslow`, `reset`, `reset_2`, `measure_2`, `measure_reset`, `measure_reset_2`) receive duration-based thermal relaxation (`1,002` thermal-only `qerror` entries; total `754 + 1002 = 1756` `qerror`s).
3. **Readout (`measure`) & `Delay` pass**: `156` independent `roerror` entries on `measure` (no overlap with gate `qerror`s), plus `RelaxationNoisePass` targeting `Delay` (`0` `delay` instructions in submitted CP-10 QPY circuits).

To isolate thermal relaxation without compensation, `_extract_baseline_noise_components` in [`noise_ablation.py`](../src/qaoa_model_selection/simulation/noise_ablation.py) extracts the original baseline `depol_error`, `relax_error`, `readout_error`, and `RelaxationNoisePass` once, and `build_ablation_noise_model` retains the exact frozen residual Pauli `depol_error` parameters (`1e-15` tolerance) across `no_thermal_relaxation` (`sha256: c39f316ce089... -> 1adbb0aa4ad8...`) and `gate_only` (`20f7c9c9ee9e... -> b84ea68ad1cb...`). The six non-confounded variants (`baseline`, `ideal`, `no_1q_error`, `no_cz_error`, `no_readout_error`, `readout_only`, `thermal_only`) retain **identical** `NoiseModel` SHA-256 hashes (`b66e897b813a...`, `3404e6674366...`, `a05f537c5466...`, `8be04cdfda85...`, `22f976b2f710...`, `81daa70f34e1...`).

## 3. Rerun & Parity Verification (`4 × 9 × 10 × 2,048 = 737,280` Shots)

Using [`experiments/cp12_1_thermal_isolation_audit.py`](../experiments/cp12_1_thermal_isolation_audit.py) with untouched CP-10 QPY circuits (`retranspiled = False`), `method = density_matrix`, and seeds `2000..2009` (`2,048` shots/seed):

- `baseline` reproduced **both** CP-11 and original CP-12 `pooled_raw_counts` bit-for-bit on all 9 circuits (`exact_pooled_counts_match = True`).
- `thermal_only` reproduced original CP-12 `pooled_raw_counts` bit-for-bit on all 9 circuits (`exact_pooled_counts_match = True`).
- All 12 historical CP-09–CP-12 artifact SHA-256 hashes remained strictly unchanged (`results/cp12_noise_component_ablation.json` and `docs/cp12_noise_component_ablation.md` preserved).

## 4. Original CP-12 vs. Corrected CP-12.1 (`no_thermal_relaxation` & `gate_only`)

Table entries give pooled probabilities/expectations over `20,480` shots; $\Delta M = M_{\mathrm{variant}} - M_{\mathrm{baseline}}$ uses Newcombe–Wilson $95\%$ CIs (`72`-test BH-FDR $q_{\mathrm{BH}}$) and two-sample multinomial bootstrap $95\%$ CIs (`B = 2,000`, `seed = 20261219`).

### `no_thermal_relaxation` (CP-12 Confounded $\rightarrow$ CP-12.1 Isolated)

| Circuit | CP-12 $P(\text{Feas})$ | CP-12.1 $P(\text{Feas})$ ($\Delta$ vs. base, $q_{\mathrm{BH}}$) | CP-12.1 $P^\star$ | CP-12 $\rightarrow$ CP-12.1 $\mathbb{E}[C\mid F]$ ($\Delta$ Boot CI) | CP-12 $\rightarrow$ CP-12.1 $\mathrm{TVD}_{\mathrm{full}}$ | CP-12.1 $\mathrm{TVD}_{\mathrm{cond}}$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `one_hot_p0` | 0.6798 | **0.7339** (`+0.0363`, `5.21e-16`) | 0.0293 | 13.000 $\rightarrow$ **13.006** (`+0.002 [-0.238,+0.236]`) | 0.3202 $\rightarrow$ **0.2661** | 0.0172 |
| `one_hot_p1` | 0.5557 | **0.6388** (`+0.0623`, `5.40e-38`) | 0.0177 | 13.277 $\rightarrow$ **13.096** (`-0.173 [-0.411,+0.061]`) | 0.4443 $\rightarrow$ **0.3612** | 0.0354 |
| `one_hot_p2` | 0.4791 | **0.5674** (`+0.0655`, `4.22e-40`) | 0.0247 | 8.803 $\rightarrow$ **8.578** (`-0.222 [-0.392,-0.055]`) | 0.5334 $\rightarrow$ **0.4432** | 0.0512 |
| `domain_wall_p0` | 0.8643 | **0.8850** (`+0.0181`, `3.33e-08`) | 0.0329 | 13.075 $\rightarrow$ **13.035** (`-0.023 [-0.240,+0.200]`) | 0.1357 $\rightarrow$ **0.1150** | 0.0180 |
| `domain_wall_p1` | 0.6853 | **0.7476** (`+0.0599`, `4.29e-41`) | 0.0189 | 13.023 $\rightarrow$ **13.055** (`+0.072 [-0.135,+0.278]`) | 0.3180 $\rightarrow$ **0.2548** | 0.0462 |
| `domain_wall_p2` | 0.5698 | **0.6530** (`+0.0799`, `1.19e-61`) | 0.0252 | 9.230 $\rightarrow$ **8.994** (`-0.274 [-0.436,-0.118]`) | 0.4505 $\rightarrow$ **0.3641** | 0.0738 |
| `binary_grover_p0` | 0.9706 | **0.9725** (`+0.0013`, `0.426`) | 0.0366 | 13.197 $\rightarrow$ **13.211** (`+0.010 [-0.197,+0.224]`) | 0.0365 $\rightarrow$ **0.0354** | 0.0181 |
| `binary_grover_p1` | 0.8869 | **0.9119** (`+0.0172`, `4.22e-09`) | 0.0360 | 13.031 $\rightarrow$ **13.046** (`+0.051 [-0.162,+0.259]`) | 0.1131 $\rightarrow$ **0.0881** | 0.0215 |
| `binary_grover_p2` | 0.8195 | **0.8591** (`+0.0282`, `4.25e-15`) | 0.0993 | 7.763 $\rightarrow$ **7.161** (`-0.618 [-0.781,-0.459]`) | 0.2819 $\rightarrow$ **0.2192** | 0.1062 |

### `gate_only` (CP-12 Confounded $\rightarrow$ CP-12.1 Isolated)

| Circuit | CP-12 $P(\text{Feas})$ | CP-12.1 $P(\text{Feas})$ ($\Delta$ vs. base, $q_{\mathrm{BH}}$) | CP-12.1 $P^\star$ | CP-12 $\rightarrow$ CP-12.1 $\mathbb{E}[C\mid F]$ ($\Delta$ Boot CI) | CP-12 $\rightarrow$ CP-12.1 $\mathrm{TVD}_{\mathrm{full}}$ | CP-12.1 $\mathrm{TVD}_{\mathrm{cond}}$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `one_hot_p0` | 0.7586 | **0.8218** (`+0.1242`, `7.73e-190`) | 0.0325 | 13.050 $\rightarrow$ **13.027** (`+0.023 [-0.201,+0.246]`) | 0.2414 $\rightarrow$ **0.1782** | 0.0168 |
| `one_hot_p1` | 0.6151 | **0.7119** (`+0.1354`, `1.30e-179`) | 0.0192 | 13.284 $\rightarrow$ **13.120** (`-0.148 [-0.384,+0.084]`) | 0.3849 $\rightarrow$ **0.2882** | 0.0337 |
| `one_hot_p2` | 0.5285 | **0.6277** (`+0.1258`, `5.29e-145`) | 0.0274 | 8.760 $\rightarrow$ **8.534** (`-0.266 [-0.430,-0.100]`) | 0.4848 $\rightarrow$ **0.3831** | 0.0491 |
| `domain_wall_p0` | 0.9192 | **0.9416** (`+0.0747`, `4.79e-145`) | 0.0351 | 13.157 $\rightarrow$ **13.110** (`+0.052 [-0.171,+0.263]`) | 0.0808 $\rightarrow$ **0.0597** | 0.0162 |
| `domain_wall_p1` | 0.7278 | **0.7958** (`+0.1082`, `1.09e-137`) | 0.0210 | 12.967 $\rightarrow$ **12.984** (`+0.002 [-0.216,+0.219]`) | 0.2754 $\rightarrow$ **0.2079** | 0.0438 |
| `domain_wall_p2` | 0.6010 | **0.6921** (`+0.1189`, `2.87e-137`) | 0.0266 | 9.024 $\rightarrow$ **8.766** (`-0.502 [-0.662,-0.347]`) | 0.4174 $\rightarrow$ **0.3223** | 0.0678 |
| `binary_grover_p0` | 0.9926 | **0.9948** (`+0.0236`, `8.94e-76`) | 0.0375 | 13.186 $\rightarrow$ **13.196** (`-0.005 [-0.215,+0.201]`) | 0.0205 $\rightarrow$ **0.0198** | 0.0173 |
| `binary_grover_p1` | 0.9087 | **0.9343** (`+0.0397`, `1.39e-46`) | 0.0368 | 13.034 $\rightarrow$ **13.034** (`+0.039 [-0.177,+0.249]`) | 0.0913 $\rightarrow$ **0.0659** | 0.0196 |
| `binary_grover_p2` | 0.8352 | **0.8775** (`+0.0466`, `1.58e-40`) | 0.1025 | 7.665 $\rightarrow$ **7.052** (`-0.727 [-0.891,-0.567]`) | 0.2647 $\rightarrow$ **0.1988** | 0.0982 |

*(Complete baseline, `thermal_only`, per-repetition `mean ± std`, $95\%$ $t$-CIs, and all `737,280`-shot counts are recorded in [`results/cp12_1_thermal_isolation_audit.json`](../results/cp12_1_thermal_isolation_audit.json).)*

## 5. Revised Conclusions & Non-Additivity Analysis

1. **Major revision — thermal relaxation is strictly deleterious**: CP-12's claim that removing thermal relaxation slightly lowers feasibility (`-0.0229`, `-0.0033`, `-0.0115` at $p=2$) was an artifact of Aer inflating `depol_param` to total `error_param`. Under true component isolation, removing thermal relaxation **strictly improves** feasibility on every circuit (`+0.0655` on `one_hot_p2`, `+0.0799` on `domain_wall_p2`, `+0.0282` on `binary_grover_p2`), lowers $\mathbb{E}[C\mid F]$ (`-0.222`, `-0.274`, `-0.618`), and reduces both $\mathrm{TVD}_{\mathrm{full}}$ and $\mathrm{TVD}_{\mathrm{cond}}$. On $p=2$, thermal relaxation is the **second-largest** single contributor to feasibility loss after CZ depolarizing errors (ahead of 1Q depolarizing and readout errors).
2. **Unchanged — CZ dominance at $p=2$ & readout dominance at shallow $p=0$**: `no_cz_error` and `no_readout_error` channels did not change, so CZ residual depolarizing error remains the largest driver at $p=2$ (`+0.1922`, `+0.1771`, `+0.0832` feasibility gains), and readout remains dominant on `binary_grover_p0` (`+0.0224` vs. `+0.0013` for isolated thermal removal).
3. **Revised non-additivity (`p = 2` feasibility)**: Under CP-12.1, removing CP-12's thermal double-counting substantially tightens the single-component residual:
   - `one_hot_p2`: `Ideal - Base = +0.4981` vs. $\sum \Delta_{\mathrm{4-abl}} = +0.3497$ (residual `+0.1484`); single-component loss sum `-0.3723 (gate_only) - 0.1100 (readout_only) - 0.1458 (thermal_only) = -0.6281` vs. `-0.4981` (`res = +0.1300`, down from CP-12's `+0.2292`).
   - `domain_wall_p2`: `+0.4269` vs. `+0.3220` (`res = +0.1049`); single-component `-0.3079 - 0.0621 - 0.1419 = -0.5119` vs. `-0.4269` (`res = +0.0851`, down from `+0.1762`).
   - `binary_grover_p2`: `+0.1690` vs. `+0.1463` (`res = +0.0228`); single-component `-0.1225 - 0.0250 - 0.0421 = -0.1896` vs. `-0.1690` (`res = +0.0205`, down from `+0.0628`).
   Remaining non-additivity grows smoothly with circuit depth/error magnitude (from `res3 = +0.0001` on `binary_grover_p0` to `+0.1300` on `one_hot_p2`) and reflects sequential multiplicative survival saturation ($1 - \prod s_i < \sum (1 - s_i)$), conditional feasible post-selection for $\mathbb{E}[C\mid F]$, and finite-shot Monte Carlo variance.

## 6. Revised Exploratory $p=2$ Comparison vs. Physical QPU (`dcjahae3bgfs73doqkgg`)

| Encoding ($p=2$) | Physical QPU ($P(\text{Feas})$ / $\langle C\mid F\rangle$) | CP-12 & CP-12.1 `baseline` $\mathrm{TVD}_{\mathrm{QPU}}$ | Corrected `no_thermal_relaxation` $\mathrm{TVD}_{\mathrm{QPU}}$ | Corrected `gate_only` $\mathrm{TVD}_{\mathrm{QPU}}$ | Corrected `thermal_only` $\mathrm{TVD}_{\mathrm{QPU}}$ |
| --- | --- | ---: | ---: | ---: | ---: |
| `one_hot_p2` | 0.3418 / 8.923 | **0.3444** | 0.3840 *(was 0.3479)* | 0.4151 *(was 0.3684)* | 0.5535 |
| `domain_wall_p2` | 0.3223 / 12.122 | **0.3210** | 0.3790 *(was 0.3165)* | 0.4104 *(was 0.3356)* | 0.5595 |
| `binary_grover_p2` | 0.7563 / 9.914 | **0.2282** | 0.2670 *(was 0.2212)* | 0.2807 *(was 0.2311)* | 0.3849 |

With true thermal isolation, **every** single noise ablation across all three $p=2$ encodings strictly **increases** distance from `ibm_fez` (`baseline` has the lowest $\mathrm{TVD}_{\mathrm{QPU}}$ in all three cases), confirming that CP-12's marginal proximity (`0.3165`, `0.2212`) was an artifact of inflated symmetric depolarizing noise rather than physical evidence. Exploratory single-job comparison does not identify omitted hardware mechanisms (crosstalk, coherent errors, leakage, drift).

## 7. Offline Reproduction

```powershell
$env:PYTHONPATH = "src"
python -m pytest tests/test_noise_ablation.py -v
python experiments/cp12_1_thermal_isolation_audit.py
```

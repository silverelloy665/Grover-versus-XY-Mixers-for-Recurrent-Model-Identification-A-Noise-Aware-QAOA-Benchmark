# CP-12 — Noise-Component Sensitivity and Controlled Ablation Analysis

## 1. Objective and Research Question

Checkpoint 12 investigates how strongly each modeled error component in the frozen December 19 `ibm_fez` Qiskit Aer `NoiseModel` drives feasibility loss and objective degradation across the nine exact CP-10 compiled circuits (`one_hot`, `domain_wall`, `binary_grover` at $p \in \{0, 1, 2\}$):

> **How much does each modeled noise component contribute to feasibility loss and objective degradation across one-hot XY, domain-wall XY, and binary Grover-style QAOA circuits?**

This is a strictly offline, controlled simulator sensitivity study (`10` matched seeds `2000..2009` × `2,048` shots/seed = `20,480` simulation shots per variant; zero IBM access, zero QPU jobs, zero re-transpilation). Because Aer gate errors and thermal relaxation interact multiplicatively and structurally, component contributions are **not additive**, and ablation agreement with single-job QPU data is strictly exploratory rather than causal identification of omitted physical mechanisms.

## 2. Noise-Model Channel Audit & Controlled Variant Construction

From [`configs/backend_snapshots/ibm_fez_calibration_cp10_20261219T154053Z.json`](../configs/backend_snapshots/ibm_fez_calibration_cp10_20261219T154053Z.json) (`snapshot_sha256 = 8679a79a6323b5c07ef15acc11ef390cf1aef1899c0f780416d3f2907ee3c511`), the baseline `NoiseModel.from_backend(backend)` (`noise_model_sha256 = b66e897b813a46c3f46ca9a1d26f3a6ad9ca7db7d9c934329d211bdb0268c25a`, `1,912` entries across `156` qubits) represents noise through:

1. **One-qubit gates (`sx`, `x`, `id`; `rz` is virtual zero-error)**: 4-term depolarizing Pauli channel composed sequentially with 3-term gate-duration thermal relaxation (`12` branches total per qubit/op), calibrated so combined process infidelity matches snapshot gate error.
2. **Two-qubit `cz` gates**: 16-term 2Q Pauli depolarizing channel composed sequentially with per-qubit `cz`-duration thermal relaxation (`48` branches), matched to snapshot `cz` error.
3. **Readout (`measure`)**: Independent single-qubit symmetric assignment error matrix `[[1-e, e], [e, 1-e]]` applied only to `measure` (zero overlap with `qerror`).
4. **Thermal relaxation & delays**: `RelaxationNoisePass` targets `Delay` instructions only (`T1`, `T2`, `dt = 4 ns`). Because the submitted CP-10 QPY circuits contain **zero `delay` instructions**, `RelaxationNoisePass` never fires; modeled $T_1/T_2$ relaxation enters solely through the gate-duration thermal channels inside `sx`, `x`, and `cz` `qerror`s. Active qubits `[140, 141, 142, 143, 144, 145, 136, 123, 124, 122]` have $100\%$ calibration coverage ($T_1 \in [85.7, 232.6]\text{ }\mu\text{s}$, $T_2 \in [63.4, 206.9]\text{ }\mu\text{s}$, readout error $\in [0.0044, 0.0278]$); chip-wide unavailable fields (`frequency_hz`, `q72` `t2_seconds`, `delay`/`reset*`/`measure_reset*` missing errors) never touch any active circuit instruction.
5. **Crucial `from_backend` composition behavior**: When `thermal_relaxation=False` (`no_thermal_relaxation` and `gate_only`), Aer allocates the **entire** snapshot `gate_error` infidelity to pure symmetric depolarizing noise rather than fixing the smaller residual Pauli parameter `p_dep`. Conversely, `no_1q_error` and `no_cz_error` clear target unitary `error` values to `None` on only that gate family (preserving `measure`, `duration_seconds`, and thermal relaxation), isolating the residual depolarizing channel on that gate family.

### Nine Independently Constructed Variants

| Code | Variant ID | 1Q Error | CZ Error | Readout | Thermal | `NoiseModel` SHA-256 (prefix) | Errors / Passes |
| --- | --- | :---: | :---: | :---: | :---: | --- | ---: |
| A | `baseline` | Yes | Yes | Yes | Yes | `b66e897b813a46c3...` (exact CP-10) | `1912` / `1` |
| B | `ideal` | No | No | No | No | Noiseless (`None`) | `0` / `0` |
| C | `no_1q_error` | No | Yes | Yes | Yes | `3404e6674366...` | `1912` / `1` |
| D | `no_cz_error` | Yes | No | Yes | Yes | `a05f537c5466...` | `1912` / `1` |
| E | `no_readout_error` | Yes | Yes | No | Yes | `8be04cdfda85...` | `1756` / `1` |
| F | `no_thermal_relaxation` | Yes | Yes | Yes | No | `c39f316ce089...` | `976` / `0` |
| G | `gate_only` | Yes | Yes | No | No | `20f7c9c9ee9e...` | `820` / `0` |
| H | `readout_only` | No | No | Yes | No | `22f976b2f710...` | `156` / `0` |
| I | `thermal_only` | No | No | No | Yes | `81daa70f34e1...` | `1756` / `1` |

`baseline` reproduced CP-11's `pooled_raw_counts` **bit-for-bit (`exact_pooled_counts_match = True`, `feasible_prob_diff = 0.0`)** on all 9 circuits.

## 3. $p = 2$ Sensitivity Results ($\Delta M = M_{\mathrm{ablation}} - M_{\mathrm{baseline}}$)

**Sign convention**: Positive $\Delta P(\text{Feas})$ and $\Delta P(\text{B},\text{D})$ indicate **improvement** over baseline; negative $\Delta \mathbb{E}[C \mid F]$, $\Delta \mathrm{TVD}_{\mathrm{full}}$, and $\Delta \mathrm{TVD}_{\mathrm{cond}}$ indicate **improvement** (lower cost / closer to ideal). Parentheses show $\Delta$ with Newcombe–Wilson $95\%$ CIs (probabilities, adjusted across all 72 non-baseline tests via Benjamini–Hochberg FDR $q_{\mathrm{BH}}$) or two-sample bootstrap $95\%$ CIs (`B = 2,000`, `seed = 20261219`, bias-removed mean-recentered percentiles for $\Delta \mathbb{E}[C \mid F]$).

| Circuit | Variant | $P(\text{Feas})$ ($\Delta$, Newcombe $95\%$ CI) | $P^\star$ ($\Delta$) | $\mathbb{E}[C \mid F]$ ($\Delta$, Boot $95\%$ CI) | $\mathrm{TVD}_{\mathrm{full}}$ ($\Delta$) | $\mathrm{TVD}_{\mathrm{cond}}$ ($\Delta$) |
| --- | --- | --- | --- | --- | --- | --- |
| `one_hot_p2` | `baseline` | 0.5019 | 0.0223 | 8.800 | 0.5118 | 0.0731 |
| (`284` CZs) | `ideal` | 1.0000 (`+0.4981 [+0.4912,+0.5049]`) | 0.0421 (`+0.0198`) | 8.119 (`-0.681 [-0.821,-0.540]`) | 0.0129 (`-0.4988`) | 0.0129 (`-0.0602`) |
| | `no_cz_error` | 0.6941 (`+0.1922 [+0.1829,+0.2015]`) | 0.0292 (`+0.0069`) | 8.528 (`-0.272 [-0.434,-0.102]`) | 0.3152 (`-0.1965`) | 0.0377 (`-0.0354`) |
| | `no_readout_error` | 0.5532 (`+0.0513 [+0.0417,+0.0610]`) | 0.0248 (`+0.0025`) | 8.744 (`-0.056 [-0.231,+0.121]`) | 0.4609 (`-0.0508`) | 0.0688 (`-0.0043`) |
| | `no_1q_error` | 0.5426 (`+0.0407 [+0.0311,+0.0504]`) | 0.0239 (`+0.0016`) | 8.711 (`-0.089 [-0.258,+0.078]`) | 0.4705 (`-0.0413`) | 0.0650 (`-0.0081`) |
| | `no_thermal_relaxation` | 0.4791 (`-0.0229 [-0.0325,-0.0132]`) | 0.0206 (`-0.0017`) | 8.803 (`+0.003 [-0.176,+0.189]`) | 0.5334 (`+0.0217`) | 0.0733 (`+0.0002`) |
| | `gate_only` | 0.5285 (`+0.0266 [+0.0169,+0.0363]`) | 0.0231 (`+0.0008`) | 8.760 (`-0.039 [-0.207,+0.136]`) | 0.4848 (`-0.0270`) | 0.0700 (`-0.0031`) |
| | `readout_only` | 0.8900 (`+0.3881 [+0.3800,+0.3962]`) | 0.0372 (`+0.0148`) | 8.134 (`-0.666 [-0.814,-0.520]`) | 0.1103 (`-0.4014`) | 0.0120 (`-0.0611`) |
| | `thermal_only` | 0.8542 (`+0.3522 [+0.3438,+0.3606]`) | 0.0363 (`+0.0140`) | 8.319 (`-0.481 [-0.627,-0.328]`) | 0.1532 (`-0.3586`) | 0.0250 (`-0.0481`) |
| `domain_wall_p2` | `baseline` | 0.5731 | 0.0220 | 9.268 | 0.4460 | 0.0932 |
| (`337` CZs) | `ideal` | 1.0000 (`+0.4269 [+0.4201,+0.4336]`) | 0.0405 (`+0.0185`) | 8.182 (`-1.086 [-1.225,-0.951]`) | 0.0103 (`-0.4357`) | 0.0103 (`-0.0829`) |
| | `no_cz_error` | 0.7503 (`+0.1771 [+0.1681,+0.1861]`) | 0.0301 (`+0.0081`) | 8.877 (`-0.391 [-0.554,-0.232]`) | 0.2640 (`-0.1820`) | 0.0571 (`-0.0361`) |
| | `no_readout_error` | 0.6059 (`+0.0328 [+0.0232,+0.0423]`) | 0.0234 (`+0.0014`) | 9.060 (`-0.208 [-0.372,-0.040]`) | 0.4111 (`-0.0349`) | 0.0887 (`-0.0045`) |
| | `no_1q_error` | 0.6053 (`+0.0322 [+0.0227,+0.0417]`) | 0.0218 (`-0.0001`) | 9.192 (`-0.076 [-0.244,+0.082]`) | 0.4120 (`-0.0339`) | 0.0833 (`-0.0098`) |
| | `no_thermal_relaxation` | 0.5698 (`-0.0033 [-0.0129,+0.0063]`) | 0.0221 (`+0.0001`) | 9.230 (`-0.038 [-0.211,+0.130]`) | 0.4505 (`+0.0045`) | 0.0927 (`-0.0005`) |
| | `gate_only` | 0.6010 (`+0.0278 [+0.0183,+0.0374]`) | 0.0238 (`+0.0018`) | 9.024 (`-0.244 [-0.413,-0.073]`) | 0.4174 (`-0.0286`) | 0.0895 (`-0.0037`) |
| | `readout_only` | 0.9379 (`+0.3647 [+0.3572,+0.3723]`) | 0.0373 (`+0.0153`) | 8.383 (`-0.885 [-1.031,-0.746]`) | 0.0675 (`-0.3784`) | 0.0191 (`-0.0741`) |
| | `thermal_only` | 0.8581 (`+0.2850 [+0.2766,+0.2932]`) | 0.0373 (`+0.0153`) | 8.479 (`-0.789 [-0.931,-0.648]`) | 0.1487 (`-0.2973`) | 0.0367 (`-0.0565`) |
| `binary_grover_p2` | `baseline` | 0.8310 | 0.0906 | 7.779 | 0.2710 | 0.1428 |
| (`208` CZs) | `ideal` | 1.0000 (`+0.1690 [+0.1640,+0.1742]`) | 0.1365 (`+0.0459`) | 5.707 (`-2.072 [-2.213,-1.928]`) | 0.0136 (`-0.2574`) | 0.0136 (`-0.1292`) |
| | `no_cz_error` | 0.9141 (`+0.0832 [+0.0767,+0.0896]`) | 0.1114 (`+0.0208`) | 6.709 (`-1.070 [-1.225,-0.912]`) | 0.1414 (`-0.1296`) | 0.0749 (`-0.0679`) |
| | `no_1q_error` | 0.8494 (`+0.0184 [+0.0113,+0.0255]`) | 0.0956 (`+0.0049`) | 7.433 (`-0.346 [-0.516,-0.179]`) | 0.2416 (`-0.0294`) | 0.1242 (`-0.0185`) |
| | `no_readout_error` | 0.8475 (`+0.0166 [+0.0094,+0.0237]`) | 0.0935 (`+0.0028`) | 7.675 (`-0.104 [-0.284,+0.061]`) | 0.2532 (`-0.0179`) | 0.1347 (`-0.0080`) |
| | `no_thermal_relaxation` | 0.8195 (`-0.0115 [-0.0188,-0.0041]`) | 0.0892 (`-0.0015`) | 7.763 (`-0.016 [-0.189,+0.151]`) | 0.2819 (`+0.0108`) | 0.1435 (`+0.0007`) |
| | `gate_only` | 0.8352 (`+0.0042 [-0.0030,+0.0115]`) | 0.0918 (`+0.0012`) | 7.665 (`-0.114 [-0.283,+0.057]`) | 0.2647 (`-0.0063`) | 0.1363 (`-0.0064`) |
| | `readout_only` | 0.9750 (`+0.1440 [+0.1385,+0.1496]`) | 0.1316 (`+0.0410`) | 5.861 (`-1.918 [-2.063,-1.765]`) | 0.0393 (`-0.2317`) | 0.0218 (`-0.1209`) |
| | `thermal_only` | 0.9579 (`+0.1270 [+0.1211,+0.1328]`) | 0.1228 (`+0.0321`) | 6.315 (`-1.464 [-1.616,-1.309]`) | 0.0789 (`-0.1921`) | 0.0450 (`-0.0977`) |

*(Full 9-circuit × 9-variant metrics, $p=0$ and $p=1$ tables, and per-repetition records are stored in [`results/cp12_noise_component_ablation.json`](../results/cp12_noise_component_ablation.json).)*

## 4. Non-Additivity, Interaction Structure, and Depth Scaling

1. **Shallow ($p=0$) vs. Deep ($p=2$) Regime Shift**: On shallow `binary_grover_p0` (`depth = 23`, `10` CZs), readout dominates (`no_readout_error` recovers `+0.0224` of `+0.0288` total feasibility loss vs. `+0.0038` for `no_cz_error` and `+0.0009` for `no_1q_error`, $q_{\mathrm{BH}} = 0.603$). By $p=2$ (`208`–`337` CZs), **CZ gate errors dominate every metric across all three encodings** (`no_cz_error` recovers `+0.1922`, `+0.1771`, and `+0.0832` feasibility, and `-1.070` expected cost on `binary_grover_p2`).
2. **Quantified Non-Additivity**:
   - Individual ablation gains systematically **undershoot** total `ideal - baseline` recovery: for $P(\text{Feas})$ at $p=2$, $\sum \Delta_{\mathrm{4-abl}}$ equals `+0.2614` vs `+0.4981` (`one_hot_p2`, interaction `+0.2367`), `+0.2388` vs `+0.4269` (`domain_wall_p2`, `+0.1881`), and `+0.1066` vs `+0.1690` (`binary_grover_p2`, `+0.0624`). For $\mathbb{E}[C \mid F]$, interactions are `-0.267`, `-0.373`, and `-0.535`.
   - Single-component degradations from ideal **overshoot** baseline loss (`gate_only + readout_only + thermal_only` sum to `-0.7273` vs `-0.4981` baseline loss on `one_hot_p2`; `-0.6030` vs `-0.4269` on `domain_wall_p2`; `-0.2319` vs `-0.1690` on `binary_grover_p2`). This reflects (a) multiplicative survival probability saturation ($1 - \prod s_i < \sum (1 - s_i)$ and $\sum (1 - s_i)\prod_{j\ne i} s_j < 1 - \prod s_i$), (b) double-counted gate thermal infidelity inside `gate_only` (`thermal_relaxation=False`), and (c) post-selection amplification on conditional costs.
3. **Why `no_thermal_relaxation` Slightly Lowers Feasibility**: Replacing asymmetric $T_1$ decay ($1 \to 0$ only at $T=0$) + reduced residual Pauli error with symmetric depolarizing noise matched to the full `Target` infidelity increases unwanted $0 \to 1$ excitations on sparse-ones encodings (`-0.0229`, $q_{\mathrm{BH}} = 4.7\times 10^{-6}$ on `one_hot_p2`; `-0.0115`, $q_{\mathrm{BH}} = 0.0025$ on `binary_grover_p2`), while leaving `domain_wall_p2` unchanged within sampling error (`-0.0033`, $q_{\mathrm{BH}} = 0.519$).

## 5. Exploratory $p=2$ Comparison with Physical QPU (`dcjahae3bgfs73doqkgg`)

| Encoding ($p=2$) | Physical QPU ($P(\text{Feas})$ / $P^\star$ / $\langle C|F\rangle$) | `baseline` $\mathrm{TVD}_{\mathrm{QPU}}$ | Best-Single-Ablation $\mathrm{TVD}_{\mathrm{QPU}}$ | All Other Variants $\mathrm{TVD}_{\mathrm{QPU}}$ |
| --- | --- | ---: | ---: | --- |
| `one_hot_p2` | 0.3418 / 0.0156 / 8.923 | **0.3444** | `no_thermal_relaxation` 0.3479 | `0.3596` – `0.6897` |
| `domain_wall_p2` | 0.3223 / 0.0146 / 12.122 | 0.3210 | `no_thermal_relaxation` 0.3165 | `0.3356` – `0.7068` |
| `binary_grover_p2` | 0.7563 / 0.0820 / 9.914 | 0.2282 | `no_thermal_relaxation` 0.2212 | `0.2311` – `0.4593` |

Turning off any positive error source (`no_1q`, `no_cz`, `no_readout`, `gate_only`, `readout_only`, `thermal_only`) strictly moves Aer **away** from `ibm_fez` on all three encodings, confirming that real `ibm_fez` experiences stronger effective degradation than the frozen baseline model. `no_thermal_relaxation`'s marginal (`0.0045`–`0.0070`) proximity is exploratory only (within single-job sampling noise and caused by symmetric depolarizing reallocation) and does not identify a physical mechanism.

## 6. Offline Reproduction

```powershell
$env:PYTHONPATH = "src"
python -m pytest -v
python experiments/cp12_noise_component_ablation.py
```
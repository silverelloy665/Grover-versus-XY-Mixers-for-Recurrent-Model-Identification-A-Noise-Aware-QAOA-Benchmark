# CP-10 — Physical IBM QPU Pilot and Hardware Validation (`ibm_fez`)

## 1. Hardware Backend, Calibration & Layout Audit

- **Target Hardware**: IBM Quantum `ibm_fez` (`backend_version = 1.3.37`, `156` physical qubits, Heron-architecture `cz`/`rz`/`sx`/`x` basis, `dt = 4e-09` s, `is_simulator = False`).
- **Calibration Snapshot Used for Execution**:
  - Snapshot file: `configs/backend_snapshots/ibm_fez_calibration_cp10_20261219T154053Z.json`
  - Snapshot SHA-256: `8679a79a6323b5c07ef15acc11ef390cf1aef1899c0f780416d3f2907ee3c511`
  - Retrieval UTC: `2026-12-19T15:40:53.805432+00:00`
  - Device Calibration Last-Update UTC: `2026-12-19T15:26:11+00:00`
  - Earlier superseded CP-10 snapshot (`configs/backend_snapshots/ibm_fez_calibration_cp10_20261219T100557Z.json`, `2026-12-19T10:00:40+00:00`) and CP-08 snapshot (`configs/backend_snapshots/ibm_fez_calibration_20261218T061346Z.json`) are preserved unchanged.
- **Physical Layout (CP-10.3 Calibration-Only Audit)**:
  - Ordered 10-qubit connected-prefix subgraph: **`[140, 141, 142, 143, 144, 145, 136, 123, 124, 122]`**
  - Prefix mappings: `one_hot` (10Q) uses all 10 qubits; `domain_wall` (8Q) uses `[140, 141, 142, 143, 144, 145, 136, 123]`; `binary_grover` (6Q) uses `[140, 141, 142, 143, 144, 145]`.
  - Selected over CP-09's `[0, 1, 2, 3, 4, 16, 5, 23, 6, 22]` strictly from `ibm_fez_calibration_cp10_20261219T154053Z.json` using coherence filtering ($T_1, T_2 \ge 55\text{ }\mu\text{s}$, $0$ missing fields) and fixed composite error score $\overline{e}_{\mathrm{ro}} + 2\overline{e}_{\mathrm{cz}} + \max e_{\mathrm{ro}} + 2\max e_{\mathrm{cz}}$ (`0.050473` vs. `0.099204`, lowering max readout error from `0.056641` on `q22` to `0.027832` on `q123`, max `cz` error from `0.008501` to `0.003274`, and raising minimum $T_1 / T_2$ from `52.9 / 50.6 us` to `85.7 / 63.4 us`).

## 2. Transpilation, Equivalence Gate & Job Configuration

- **Transpiler Settings**: `optimization_level = 1`, `seed_transpiler = 42`, live/snapshot `ibm_fez` `Target`, `measure_all()` before routing.
- **Noiseless Validation Gate**: All 9 compiled circuits matched CP-06/CP-07 ideal statevector probabilities to `1.04e-16`–`6.05e-15` (`atol = 1e-10`) prior to submission.
- **Approved Submission Manifest**: `results/cp10_qpu_preflight_20261219T154053Z_layout_cp10_3.json`
  - Manifest SHA-256: `8d6c9c0e8a49124d12913ce17d14eae915c76b5f4df919aba591da190599c4f6`
  - Compiled QPY SHA-256: `002d8e03e1877fa34917c434ec27cfd9f5ce91ff7d53bc1a2e2435def5dbe2ed`
- **IBM QPU Job Execution (`qiskit-ibm-runtime == 0.45.1`)**:
  - **Job ID**: `dcjahae3bgfs73doqkgg` (`final_job_status = DONE`)
  - **API & Mode**: `SamplerV2(mode=backend)` in direct `job_mode` (`session_used = False`)
  - **Sampler Options**: `default_shots = 2048`, `dynamical_decoupling.enable = False`, `twirling.enable_gates = False`, `twirling.enable_measure = False`
  - **Submitted Workload**: `9` circuits × `2,048` shots = `18,432` total shots in `1` job
  - **Timestamps (UTC)**: submitted `2026-12-19T15:54:16.467325+00:00`, IBM `created` `15:54:17.511448Z`, `running` `15:54:19.28315Z`, `finished` `15:54:28.482438Z`, retrieved `2026-12-19T15:54:29.750753+00:00` (`10.97 s` IBM job lifetime, `9.20 s` running wall-clock interval)
  - **Reported QPU Usage**: **`8` quantum seconds** (`0.118144` RU out of `10` RU; `usage_consumed_seconds = 8s / 600s`, **`592s` remaining** on `open-instance`).

## 3. Compiled Circuit Resources & Measured Hardware Results (`ibm_fez`)

Classical reference (regenerated CP-01 switching Duffing instance, $\gamma_s = 0.05$): optimum `('B', 'D')` ($C^\star = 0.050108$), runner-up `('B', 'E')` ($C_2 = 0.620937$). Values below report actual `2,048`-shot physical `ibm_fez` measurements with single-run binomial standard errors (SE) and Wilson $95\%$ CIs:

| Circuit ID | Depth | `CZ` / SWAP | $P(\text{Feas})$ ($95\%$ CI) | $P(\text{Invalid})$ | $P^\star = P(\text{B},\text{D})$ ($\pm$ SE) | $P(\text{B},\text{E})$ ($\pm$ SE) | $\mathbb{E}[C \mid F]$ ($\pm$ SE) | Cond. Gap | $\mathrm{TVD}_{\mathrm{SV}}$ | $\mathrm{TVD}_{\mathrm{CP09}}$ |
| --- | ---: | ---: | --- | ---: | --- | --- | --- | ---: | ---: | ---: |
| `one_hot_p0` | 343 | 130 / 26 | 0.6743 `[0.6537, 0.6943]` | 0.3257 | 0.0181 (`±0.0029`) | 0.0244 (`±0.0034`) | 12.759 (`±0.280`) | 12.709 | 0.3355 | 0.0950 |
| `one_hot_p1` | 488 | 213 / 45 | 0.5068 `[0.4852, 0.5285]` | 0.4932 | 0.0122 (`±0.0024`) | 0.0098 (`±0.0022`) | 12.118 (`±0.310`) | 12.068 | 0.5317 | 0.1370 |
| `one_hot_p2` | 601 | 284 / 60 | 0.3418 `[0.3216, 0.3626]` | 0.6582 | 0.0156 (`±0.0027`) | 0.0146 (`±0.0027`) | 8.923 (`±0.323`) | 8.872 | 0.6900 | 0.0882 |
| `domain_wall_p0` | 161 | 55 / 11 | 0.7866 `[0.7683, 0.8038]` | 0.2134 | 0.0327 (`±0.0039`) | 0.0229 (`±0.0033`) | 12.693 (`±0.241`) | 12.643 | 0.2189 | 0.1018 |
| `domain_wall_p1` | 464 | 202 / 40 | 0.4507 `[0.4292, 0.4723]` | 0.5493 | 0.0107 (`±0.0023`) | 0.0063 (`±0.0018`) | 13.937 (`±0.277`) | 13.887 | 0.5540 | 0.1935 |
| `domain_wall_p2` | 719 | 337 / 65 | 0.3223 `[0.3024, 0.3428]` | 0.6777 | 0.0146 (`±0.0027`) | 0.0083 (`±0.0020`) | 12.122 (`±0.313`) | 12.072 | 0.7065 | 0.1949 |
| `binary_grover_p0` | 23 | 10 / 2 | 0.9785 `[0.9713, 0.9840]` | 0.0215 | 0.0317 (`±0.0039`) | 0.0479 (`±0.0047`) | 12.776 (`±0.230`) | 12.726 | 0.0722 | 0.0756 |
| `binary_grover_p1` | 175 | 106 / 24 | 0.8525 `[0.8365, 0.8672]` | 0.1475 | 0.0322 (`±0.0039`) | 0.0356 (`±0.0041`) | 12.213 (`±0.224`) | 12.163 | 0.1795 | 0.0840 |
| `binary_grover_p2` | 457 | 208 / 44 | 0.7563 `[0.7373, 0.7744]` | 0.2437 | **0.0820** (`±0.0061`) | 0.0664 (`±0.0055`) | 9.914 (`±0.245`) | 9.864 | 0.4602 | 0.1527 |

## 4. Comparison Against CP-07 Ideal & CP-09 Frozen Aer Predictions

1. **Binary Grover-style (`binary_grover_p2`)**:
   - Retains the highest feasible mass (`0.7563` vs. `0.3418` one-hot and `0.3223` domain-wall) and the highest unconditional optimal-state probability **`P* = 0.0820`** (`±0.0061`, CI `[0.0709, 0.0947]`), exceeding both `one_hot_p2` (`0.0156`) and `domain_wall_p2` (`0.0146`) by over $5\times$.
   - Compared to CP-09 Aer (`P(Feas) = 0.7284`, `P* = 0.0667`, `<C|F> = 9.448`), physical `ibm_fez` achieved slightly higher feasibility (`+0.0280`) and higher `P*` (`+0.0153`) on the cleaner CP-10.3 subgraph, with slightly higher conditional cost (`+0.466`). Both remain substantially degraded vs. CP-07 ideal statevector (`<C> = 5.604`, `P* = 0.1407`).
2. **One-Hot XY (`one_hot_p2`)**:
   - Closely tracks CP-09 Aer (`TVD_CP09 = 0.0882`, `P(Feas) = 0.3418` vs. `0.3622`, `P* = 0.0156` vs. `0.0157`). Conditioned on the surviving `34.2%` (`700/2048`) feasible shots, `<C|F> = 8.923 ± 0.323` is lower than `binary_grover_p2` (`9.914 ± 0.245`), though `65.8%` of `one_hot_p2` shots leave the feasible subspace.
3. **Domain-Wall (`domain_wall_p1`, `domain_wall_p2`) Divergence from CP-09 Aer**:
   - While CP-09 Aer predicted `P(Feas) = 0.4894` and `<C|F> = 9.992` for `domain_wall_p2`, physical `ibm_fez` yielded **`P(Feas) = 0.3223`** (`-0.1671` vs. CP-09) and **`<C|F> = 12.122`** (`+2.131` worse than CP-09; `TVD_CP09 = 0.1949`), with `domain_wall_p1` showing a similar excess degradation (`P(Feas) = 0.4507`, `-0.1607` vs. CP-09).
   - This hardware gap reflects deep decomposed multi-controlled-`RX` chains (`depth = 719`, `337` CZs across `8` qubits) accumulating unmodeled physical effects (coherent gate/Z-phase errors, inter-qubit crosstalk, leakage, and temporal calibration drift) that first-order depolarizing + thermal relaxation Aer models omit.

## 5. Statistical Limitations & Scientific Caveats

- This pilot executes **one** 2,048-shot campaign per circuit (`18,432` total shots); reported SEs and Wilson intervals capture single-run binomial sampling noise only and do **not** bound calibration drift across separate days or runs.
- Neither parameter optimization under noise nor error mitigation (DD / Pauli twirling) was applied.
- No quantum advantage or speedup is claimed; the 2-window switching Duffing instance has an exact $O(LM^2)$ classical dynamic programming solution (CP-02).

## 6. Reproduction Instructions

- **Offline test suite** (zero IBM credentials or job submission):
  ```powershell
  $env:PYTHONPATH = "src"
  python -m pytest -v
  ```
- **Offline hardware results analysis** (re-analyzes saved QPU counts without submitting any job):
  ```powershell
  $env:PYTHONPATH = "src"
  python experiments/cp10_qpu_hardware_pilot.py analyze --preflight-json results/cp10_qpu_preflight_20261219T154053Z_layout_cp10_3.json --hardware-json results/cp10_qpu_hardware_results.json
  ```
- **Preflight & explicitly approved execution**:
  - `python experiments/cp10_qpu_hardware_pilot.py preflight`
  - `python experiments/cp10_qpu_hardware_pilot.py execute --preflight-json <manifest> --approve --manifest-hash <sha256>`

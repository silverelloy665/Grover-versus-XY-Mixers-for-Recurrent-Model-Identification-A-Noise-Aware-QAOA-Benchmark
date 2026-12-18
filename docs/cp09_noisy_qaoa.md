# CP-09 — Noisy QAOA Simulation and Finite-Shot Benchmarking Using Frozen IBM Calibration

## 1. Objective and Scientific Boundaries

Checkpoint 09 benchmarks the three QAOA encodings (`one_hot`, `domain_wall`, `binary_grover`) at depths $p \in \{0, 1, 2\}$ under **local finite-shot Aer simulation** driven by the **frozen CP-08 `ibm_fez` calibration snapshot**, compared directly against ideal finite-shot simulation and exact CP-06/CP-07 statevector expectations.

Explicit scope boundaries:

- **Offline frozen calibration only**: Reconstructs `FrozenSnapshotBackend` and `AerSimulator.from_backend(..., method="density_matrix")` purely from the committed CP-08 snapshot; `QiskitRuntimeService` is never instantiated and zero hardware jobs are submitted.
- **No noise-aware parameter retuning**: Reuses the fixed CP-07 ideal-statevector COBYLA schedules unchanged.
- **Local simulator results only**: All noisy numbers reflect Aer's first-order Markovian calibration approximation, not actual `ibm_fez` QPU measurements. The underlying two-window switching Duffing problem remains efficiently solvable classically in $O(LM^2)$ via CP-02 dynamic programming.

## 2. Frozen Calibration & Offline Noise-Model Reconstruction

- **Calibration Snapshot**: `configs/backend_snapshots/ibm_fez_calibration_20261218T061346Z.json`
  - Snapshot SHA-256: `e7396ed44fa11547bc3ed06cb4c621409daf2af4ac2d228a3f6b6599055c394d`
  - Retrieval UTC: `2026-12-18T06:13:46.898466+00:00` | Hardware calibration last-update UTC: `2026-12-18T05:52:52+00:00`
- **Noise Manifest**: `configs/backend_snapshots/ibm_fez_noise_manifest_20261218T061346Z.json`
  - Manifest SHA-256: `e21934224ce11111e1aff09b5bf43b47c9437aa87541240c977e1983f160ec9f`
- **Reconstructed Noise Model**: `AerSimulator.from_backend(backend, method='density_matrix')`
  - Canonical Noise-Model SHA-256 (sorted error dictionaries without random Aer entry UUIDs): `5f8f49ed13e9b0770b5d751778265b81fa7c823e2333277cba76e4bcbe07b76e`
  - Exact manifest parity verified: `156` qubits, `1912` error entries (`1404` 1-qubit `qerror`, `352` 2-qubit `cz` `qerror`, `156` readout `roerror`), `RelaxationNoisePass` thermal relaxation enabled.
- **Native Gate Calibration Audit**:
  - In the full `ibm_fez` snapshot, `780` gate-error fields (`delay`, `reset`, `reset_2`, `measure_reset`, `measure_reset_2`) and `156` duration fields (`delay`) are unavailable, and qubit `72` has `t2_seconds = null`.
  - None of those uncalibrated operations appear in any CP-09 transpiled circuit: `audit_transpiled_gate_calibration()` confirmed `100%` of compiled gates belong to `cz`, `sx`, `x`, `measure` (all calibrated with finite error and duration) and virtual `rz` (`error = 0.0`, `duration = 0.0`), on physical qubits with complete $T_1$, $T_2$, and readout calibrations.

## 3. Reused Classical Reference & CP-07 Ideal Parameters

From the regenerated CP-01 switching Duffing instance ($\gamma_s = 0.05$):

- **Exact classical optimum**: $(\text{B}, \text{D})$, $C^\star = 0.050108$ (`0.050107636472650464`)
- **Exact classical runner-up**: $(\text{B}, \text{E})$, $C_2 = 0.620937$ (`0.620937384398313`), gap $= 0.570830$

CP-07 COBYLA ideal parameters (`seed = 42`, `8` restarts, `250` evals/restart) were reproduced identically (`max_circuit_angle_diff = 0.0` vs. CP-07):

- `one_hot` ($p=1$, restart `1`): $\gamma = [0.172432]$, $\beta = [0.906900]$
- `one_hot` ($p=2$, restart `2`): $\gamma = [0.106690, 0.093044]$, $\beta = [0.396681, 0.906900]$
- `domain_wall` ($p=1$, restart `1`): $\gamma = [0.172432]$, $\beta = [0.906900]$
- `domain_wall` ($p=2$, restart `7`): $\gamma = [0.106692, 0.093042]$, $\beta = [0.396686, 0.906900]$
- `binary_grover` ($p=1$, restart `5`): $\gamma = [2.436 \times 10^{-20}]$, $\beta = [0.285990]$
- `binary_grover` ($p=2$, restart `2`): $\gamma = [0.172432, 0.172432]$, $\beta = [1.182143, 3.141593]$

## 4. Shared Connected-Prefix Subgraph, Transpilation, and Equivalence Gate

- **Deterministic 10-Qubit Connected Prefix** (BFS from physical qubit `0` over calibrated qubits, ascending neighbor tie-breaking):
  - `[0, 1, 2, 3, 4, 16, 5, 23, 6, 22]`
  - `one_hot` (`10Q`): `[0, 1, 2, 3, 4, 16, 5, 23, 6, 22]`
  - `domain_wall` (`8Q`): `[0, 1, 2, 3, 4, 16, 5, 23]`
  - `binary_grover` (`6Q`): `[0, 1, 2, 3, 4, 16]`
- **Transpiler Settings**: `optimization_level = 1`, `seed_transpiler = 42`, fixed `initial_layout`, frozen `ibm_fez` `Target`.
- **Aer Active Subsystem Truncation**: All `156`-wire compiled circuits ran with `method = "density_matrix"` and `remapped_qubits = True`, automatically truncating to `10` active qubits (`16 MB`), `8` active qubits (`1 MB`), and `6` active qubits (`1 MB`).
- **Compiled Correctness Gate**: Every compiled unitary passed exact active-subsystem statevector verification (`max_feasible_probability_diff` between `1.87e-16` and `6.61e-15`, `compiled_invalid_probability < 1e-10`).

| Encoding | $p$ | Active Qubits | Depth | 1Q Gates | 2Q (`CZ`) | Routing SWAPs | Gate Diff vs. SV |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `one_hot` | 0 | 10 | 429 | 548 | 160 | 36 | `1.05e-15` |
| `one_hot` | 1 | 10 | 577 | 884 | 258 | 60 | `3.16e-15` |
| `one_hot` | 2 | 10 | 656 | 1163 | 326 | 74 | `5.02e-15` |
| `domain_wall` | 0 | 8 | 177 | 229 | 58 | 12 | `6.04e-16` |
| `domain_wall` | 1 | 8 | 531 | 751 | 211 | 43 | `3.25e-15` |
| `domain_wall` | 2 | 8 | 869 | 1248 | 349 | 69 | `6.61e-15` |
| `binary_grover` | 0 | 6 | 23 | 53 | 10 | 2 | `1.87e-16` |
| `binary_grover` | 1 | 6 | 168 | 325 | 97 | 21 | `5.48e-16` |
| `binary_grover` | 2 | 6 | 377 | 715 | 202 | 42 | `3.89e-15` |

## 5. Finite-Shot Results (`8192` Shots × `10` Seeds: `1000..1009`)

Uncertainty intervals report mean $\pm$ $t_{0.975, 9}\cdot\text{SEM}$ (Student-$t$ $95\%$ CI across $N=10$ independent repetitions). Conditional expected cost $\mathbb{E}[C \mid s \in F]$ is conditioned on feasible outcomes; invalid-codeword probability $P(\text{Invalid})$ is reported alongside it.

### 5.1 Ideal Finite-Shot vs. Noisy Frozen-Calibration Finite-Shot

| Encoding | $p$ | SV $\langle C \rangle$ | Ideal Shots $\langle C \rangle$ ($95\%$ CI) | Noisy $\mathbb{E}[C \mid F]$ ($95\%$ CI) | Noisy $P(\text{Feas})$ | Noisy $P(\text{Invalid})$ | Ideal $P^\star$ | Noisy $P^\star$ | Noisy $P(\text{B},\text{E})$ | Pooled TVD (Id vs Noisy) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `one_hot` | 0 | 13.102 | $13.054 \pm 0.104$ | $12.915 \pm 0.100$ | 0.6262 | 0.3738 | 0.0407 | 0.0247 | 0.0263 | 0.3738 |
| `one_hot` | 1 | 13.099 | $13.045 \pm 0.072$ | $13.186 \pm 0.084$ | 0.4539 | 0.5461 | 0.0247 | 0.0122 | 0.0073 | 0.5461 |
| `one_hot` | 2 | 8.159 | $8.151 \pm 0.033$ | $9.455 \pm 0.076$ | 0.3622 | 0.6378 | 0.0414 | 0.0157 | 0.0122 | 0.6531 |
| `domain_wall` | 0 | 13.102 | $13.146 \pm 0.104$ | $13.074 \pm 0.078$ | 0.8395 | 0.1605 | 0.0395 | 0.0343 | 0.0340 | 0.1605 |
| `domain_wall` | 1 | 13.099 | $13.104 \pm 0.047$ | $13.149 \pm 0.098$ | 0.6114 | 0.3886 | 0.0259 | 0.0166 | 0.0096 | 0.3898 |
| `domain_wall` | 2 | 8.159 | $8.177 \pm 0.027$ | $9.992 \pm 0.096$ | 0.4894 | 0.5106 | 0.0398 | 0.0207 | 0.0170 | 0.5427 |
| `binary_grover` | 0 | 13.102 | $13.160 \pm 0.091$ | $13.217 \pm 0.115$ | 0.9540 | 0.0460 | 0.0392 | 0.0371 | 0.0406 | 0.0462 |
| `binary_grover` | 1 | 13.102 | $13.080 \pm 0.063$ | $12.975 \pm 0.119$ | 0.8223 | 0.1777 | 0.0396 | 0.0314 | 0.0340 | 0.1777 |
| `binary_grover` | 2 | 5.604 | $5.632 \pm 0.042$ | $9.448 \pm 0.075$ | 0.7284 | 0.2716 | 0.1389 | 0.0667 | 0.0624 | 0.4173 |

## 6. Statistical Interpretation at $p = 2$

1. **Binary vs. One-Hot vs. Domain-Wall Conditional Objective**: Under frozen noise at $p=2$, `binary_grover` ($\mathbb{E}[C \mid F] = 9.448 \pm 0.075$) and `one_hot` ($9.455 \pm 0.076$) have an indistinguishable conditional expected cost (difference $-0.006 \pm 0.047\text{ SE}$), despite `binary_grover` holding a $2.52$ advantage under ideal shots. Both achieve lower conditional cost than `domain_wall` ($9.992 \pm 0.096$, difference $\approx -0.54 \pm 0.05\text{ SE}$).
2. **Feasibility and Optimal-State Probability**: `binary_grover` preserves higher feasible probability ($0.7284$ vs. $0.4894$ domain-wall and $0.3622$ one-hot at $p=2$) and delivers the highest noisy optimal-state probability ($P^\star = 0.0667$ vs. $0.0207$ domain-wall and $0.0157$ one-hot), reflecting its shorter compiled depth ($377$ vs. $656$ and $869$) and fewer qubits ($6$ vs. $10$ and $8$). Still, noise substantially degrades `binary_grover` relative to its ideal statevector ($P^\star$ drops by $-0.0722$, $\mathbb{E}[C \mid F]$ rises by $+3.817$).
3. **One-Hot vs. Domain-Wall Divergence Under Hardware Topology**: Although `one_hot` and `domain_wall` produce matching ideal distributions at $p=2$, their noisy physical outcomes diverge because Domain-Wall's multi-controlled-`RX` mixer decomposes into deeper `CZ` chains (`349` CZs, depth `869`) than One-Hot's two-qubit XY mixer (`326` CZs, depth `656`), raising Domain-Wall's conditional expected cost while retaining higher feasible mass due to having fewer qubits and denser valid subspace fraction ($5/16$ vs. $5/32$).

## 7. Reproduction & Limitations

- Run fast offline tests: `$env:PYTHONPATH = "src"; python -m pytest -v`
- Run full CP-09 benchmark (`results/cp09_noisy_qaoa.json`): `$env:PYTHONPATH = "src"; python experiments/cp09_noisy_qaoa.py`
- Limitations: Ideal-optimized CP-07 angles are not retuned for noise; Aer noise omits coherent errors, crosstalk, leakage, and temporal drift; hardware runs on `ibm_fez` remain for future work.

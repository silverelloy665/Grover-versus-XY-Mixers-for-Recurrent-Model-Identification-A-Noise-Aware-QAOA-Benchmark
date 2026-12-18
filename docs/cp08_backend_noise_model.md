# CP-08 — IBM Backend Calibration Snapshot and Device Noise-Model Construction

## 1. Backend Selection and Scope

Checkpoint 08 establishes the reproducible device-calibration and Qiskit Aer noise-model infrastructure for subsequent noise-aware QAOA benchmarks.

- **Selected Backend**: `ibm_fez` (`backend_version = 1.3.37`, `156` physical qubits, status `operational = True`, `status_msg = "active"`).
- **Retired Backend Exclusion**: `ibm_marrakesh` is explicitly rejected in `retrieve_ibm_backend()` following IBM's December 2026 retirement announcement.
- **Read-Only Access**: Calibration data was retrieved solely via `QiskitRuntimeService().backend("ibm_fez")` metadata, `Target`, and `BackendProperties`. No quantum circuits were submitted or executed on physical hardware, and no CP-07 QAOA circuits were evaluated under noise in this checkpoint.

## 2. Calibration Retrieval and Timestamps

To ensure reproducibility without confusing measurement time with hardware calibration age, the snapshot preserves both timestamps in UTC ISO-8601 format:

- **Calibration Retrieval Timestamp (UTC)**: `2026-12-18T06:13:46.898466+00:00`
- **Device Calibration Last-Update Timestamp (UTC)**: `2026-12-18T05:52:52+00:00`
- **Native Basis Gates**: `['cz', 'delay', 'id', 'if_else', 'measure', 'measure_2', 'measure_reset', 'measure_reset_2', 'reset', 'reset_2', 'rz', 'sx', 'x', 'xslow']`
- **Reference Clock (`dt`)**: `4e-09` s ($4\text{ ns}$)

## 3. Sanitized Calibration Snapshot Schema

The retrieved calibration data is saved in version control at:

- `configs/backend_snapshots/ibm_fez_calibration_20261218T061346Z.json`
- **Canonical SHA-256**: `e7396ed44fa11547bc3ed06cb4c621409daf2af4ac2d228a3f6b6599055c394d`

Key schema properties:

1. **Sanitization**: Credentials, tokens, API keys, account names, and user-specific filesystem paths are never stored; `validate_calibration_snapshot()` explicitly rejects sensitive key fragments.
2. **Explicit Missingness**: Unavailable numeric fields are serialized as JSON `null` (`None` in Python) and counted under `calibration_availability` (`total_qubits = 156`, `missing_t1_qubits = 0`, `missing_t2_qubits = 1`, `missing_frequency_qubits = 156`, `missing_readout_error_qubits = 0`, `total_1q_2q_gate_entries = 2224`, `missing_gate_error_entries = 780`, `missing_gate_duration_entries = 156`).
3. **Finite Numeric Guarantee**: Serialization uses `allow_nan=False`, and validation rejects `NaN`, `±Inf`, negative durations/times, or out-of-range error probabilities.
4. **Canonical Digest**: `snapshot_sha256` is computed over canonical compact JSON (`sort_keys=True`, `separators=(",", ":")`) excluding the `snapshot_sha256` field itself.

## 4. Aer Noise-Model Construction and Manifest

- **Construction Route**: `AerSimulator.from_backend(backend, method='density_matrix')` using `qiskit == 2.3.1`, `qiskit-aer == 0.17.2`, and `qiskit-ibm-runtime == 0.45.1`.
- **Model Manifest**: `configs/backend_snapshots/ibm_fez_noise_manifest_20261218T061346Z.json`
- **Manifest SHA-256**: `e21934224ce11111e1aff09b5bf43b47c9437aa87541240c977e1983f160ec9f`

### Noise Model Inspection Summary

- `is_ideal`: `False`
- `noise_qubit_count`: `156`
- `total_error_entries`: `1912`
  - **One-qubit quantum errors (`qerror`)**: `1404` (`id`: 156, `measure_2`: 156, `measure_reset`: 156, `measure_reset_2`: 156, `reset`: 156, `reset_2`: 156, `sx`: 156, `x`: 156, `xslow`: 156)
  - **Two-qubit quantum errors (`qerror`)**: `352` (`cz`: 352 directed edges)
  - **Readout assignment errors (`roerror`)**: `156` (`measure`: 156)
- **Thermal Relaxation**: Enabled (`has_thermal_relaxation = True`), including `RelaxationNoisePass` for `delay` operations alongside gate depolarizing + thermal relaxation error composition.

### Serialization Note

Although `NoiseModel.to_dict()` is available in Qiskit Aer `0.17.2`, `NoiseModel.from_dict()` has been deprecated since `qiskit-aer 0.15.0` and does not preserve exact equality (`basis_gates` and serialized error dictionaries differ after round-trip). Therefore, reproducible noise-model reconstruction relies on preserving the version-controlled calibration snapshot JSON together with the manifest and `AerSimulator.from_backend(backend)` construction procedure.

## 5. Diagnostic Circuit Validation

To verify that the backend-derived simulator reproduces calibration-consistent noise on physical qubits without exceeding memory, four diagnostic circuits were transpiled directly onto `ibm_fez` (`compiled_width = 156` physical qubits) and simulated using explicit `method='density_matrix'` (`shots = 4096`, `seed = 42`). Qiskit Aer's active-qubit density-matrix reduction simulates only the active `1`- or `2`-qubit subsystem while retaining full backend topology, basis gates, and per-qubit/per-edge noise parameters.

- **Verified Connected Physical Pair**: `(140, 141)` (selected deterministically from `ibm_fez` `cz` edges; snapshot reports `q140` readout error `0.010986`, `q141` readout error `0.016357`, and `cz(140, 141)` error `0.001429` with duration `68 ns`).

| Circuit | Physical Qubits | Compiled Width / Depth | Ideal Probabilities | Noisy Probabilities | Key Diagnostic Metric |
| --- | --- | --- | --- | --- | --- |
| `prep_zero` ($\lvert 0\rangle$) | `[140]` | 156 / 1 | `0`: 1.0000 | `0`: 0.9885, `1`: 0.0115 | Assignment error `0.011475` |
| `prep_one` ($\lvert 1\rangle = X\lvert 0\rangle$) | `[140]` | 156 / 2 | `1`: 1.0000 | `0`: 0.0115, `1`: 0.9885 | Assignment error `0.011475` |
| `prep_plus` ($\lvert +\rangle = H\lvert 0\rangle$) | `[140]` | 156 / 4 | `0`: 0.4937, `1`: 0.5063 | `0`: 0.4917, `1`: 0.5083 | TVD vs. ideal sim `0.001953` |
| `bell_pair` ($\lvert \Phi^+\rangle$) | `[140, 141]` | 156 / 8 | `00`: 0.4937, `11`: 0.5063 | `00`: 0.4785, `01`: 0.0166, `10`: 0.0139, `11`: 0.4910 | Correlated `0.969482`, parity error `0.030518` |

## 6. Reproduction Instructions

1. **Offline unit tests** (no IBM credentials or network required):

   ```powershell
   $env:PYTHONPATH = "src"
   python -m pytest -v
   ```

2. **Live backend metadata retrieval & local Aer validation** (requires local authenticated `QiskitRuntimeService` configuration; submits zero hardware jobs):

   ```powershell
   $env:PYTHONPATH = "src"
   python experiments/cp08_backend_noise_model.py
   ```

## 7. Limitations: Approximate Device Model vs. Hardware Reality

The `AerSimulator.from_backend(backend)` noise model is a **first-order Markovian calibration approximation**, **not** an exact digital twin or full physical replica of `ibm_fez`:

- Gate errors are modeled per gate as depolarizing channels composed with single-qubit $T_1/T_2$ thermal relaxation; measurement noise uses uncorrelated single-qubit assignment error matrices.
- Coherent over-/under-rotation errors, ZZ/microwave crosstalk, leakage out of the computational $\{|0\rangle, |1\rangle\}$ subspace, correlated readout errors, and time-dependent calibration drift between calibration cycles are not captured.
- Full QAOA benchmark evaluations under this noise model belong to future checkpoints.

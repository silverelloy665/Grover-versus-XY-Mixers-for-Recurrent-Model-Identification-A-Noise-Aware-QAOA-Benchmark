"""IBM backend calibration snapshot, manifest, and Aer noise-model utilities.

This module implements CP-08 infrastructure for:

1. Retrieving read-only backend calibration metadata from Qiskit IBM Runtime
   (never submitting hardware jobs).
2. Creating sanitized, JSON-serializable calibration snapshots with SHA-256
   integrity verification and explicit handling of missing fields.
3. Constructing backend-derived Qiskit Aer ``NoiseModel`` and
   ``AerSimulator`` instances using ``AerSimulator.from_backend(backend)``.
4. Producing reproducible noise-model manifests documenting construction
   assumptions, active noise channels, and serialization capabilities.
5. Validating the resulting noisy simulator on small diagnostic circuits
   transpiled to verified connected physical qubits.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
from typing import Any, Mapping, Sequence

import numpy as np
import qiskit
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Delay, IfElseOp, Instruction, Measure, Parameter, Reset
from qiskit.circuit.library import CXGate, CZGate, ECRGate, IGate, RZGate, SXGate, XGate
from qiskit.providers import BackendV2, Options
from qiskit.transpiler import InstructionProperties, QubitProperties, Target
import qiskit_aer
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel
import qiskit_ibm_runtime
from qiskit_ibm_runtime import QiskitRuntimeService

SNAPSHOT_SCHEMA_VERSION = "1.0.0"
MANIFEST_SCHEMA_VERSION = "1.0.0"
PREFERRED_BACKEND_NAME = "ibm_fez"
RETIRED_BACKENDS = frozenset({"ibm_marrakesh"})

_SENSITIVE_KEY_FRAGMENTS = (
    "token",
    "apikey",
    "api_key",
    "secret",
    "password",
    "credential",
    "authorization",
)


@dataclass(frozen=True)
class BackendNoiseModelBundle:
    """Container holding a backend-derived Aer simulator, noise model, and summary."""

    simulator: AerSimulator
    noise_model: NoiseModel
    construction_method: str
    inspection: dict[str, Any]


@dataclass(frozen=True)
class DiagnosticCircuitResult:
    """Ideal vs. noisy diagnostic comparison for a single small circuit."""

    name: str
    description: str
    physical_qubits: tuple[int, ...]
    transpiled_num_qubits: int
    transpiled_depth: int
    transpiled_gate_counts: dict[str, int]
    simulation_method: str
    shots: int
    seed: int
    ideal_counts: dict[str, int]
    noisy_counts: dict[str, int]
    ideal_probabilities: dict[str, float]
    noisy_probabilities: dict[str, float]
    metrics: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "name": self.name,
            "description": self.description,
            "physical_qubits": list(self.physical_qubits),
            "transpiled_num_qubits": self.transpiled_num_qubits,
            "transpiled_depth": self.transpiled_depth,
            "transpiled_gate_counts": dict(self.transpiled_gate_counts),
            "simulation_method": self.simulation_method,
            "shots": self.shots,
            "seed": self.seed,
            "ideal_counts": dict(self.ideal_counts),
            "noisy_counts": dict(self.noisy_counts),
            "ideal_probabilities": dict(self.ideal_probabilities),
            "noisy_probabilities": dict(self.noisy_probabilities),
            "metrics": dict(self.metrics),
        }


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _to_utc_iso(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        dt_val = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        return dt_val.astimezone(timezone.utc).isoformat()
    if isinstance(value, str):
        parsed = datetime.fromisoformat(value)
        dt_val = parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)
        return dt_val.astimezone(timezone.utc).isoformat()
    raise ValueError(f"Unsupported datetime value for UTC conversion: {value!r}")


def _validate_optional_nonnegative_float(
    value: Any,
    field_name: str,
    *,
    max_value: float | None = None,
) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Field '{field_name}' must be numeric or None, got {type(value).__name__}.")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"Field '{field_name}' must be finite, got {value!r}.")
    if numeric < 0.0:
        raise ValueError(f"Field '{field_name}' must be non-negative, got {numeric}.")
    if max_value is not None and numeric > max_value:
        raise ValueError(f"Field '{field_name}' must be <= {max_value}, got {numeric}.")
    return numeric


def _assert_no_sensitive_keys(obj: Any, path: str = "root") -> None:
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            key_str = str(key).lower()
            for fragment in _SENSITIVE_KEY_FRAGMENTS:
                if fragment in key_str:
                    raise ValueError(
                        f"Potentially sensitive key {key!r} found at {path}; refusing to serialize."
                    )
            _assert_no_sensitive_keys(value, f"{path}.{key}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_no_sensitive_keys(item, f"{path}[{idx}]")


def _canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def compute_snapshot_sha256(snapshot: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 hex digest of a snapshot excluding ``snapshot_sha256``."""
    cleaned = {k: v for k, v in snapshot.items() if k != "snapshot_sha256"}
    return hashlib.sha256(_canonical_json_bytes(cleaned)).hexdigest()


def compute_manifest_sha256(manifest: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 hex digest of a manifest excluding ``manifest_sha256``."""
    cleaned = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    return hashlib.sha256(_canonical_json_bytes(cleaned)).hexdigest()


def retrieve_ibm_backend(
    backend_name: str = PREFERRED_BACKEND_NAME,
    *,
    instance: str | None = None,
    account_name: str | None = None,
) -> BackendV2:
    """Retrieve a read-only IBM Runtime ``BackendV2`` object without submitting jobs.

    Raises
    ------
    ValueError
        If a retired backend (e.g., ``ibm_marrakesh``) is requested or no operational
        status/target can be verified.
    RuntimeError
        If authentication or backend retrieval fails, or the backend is non-operational.
    """
    if backend_name in RETIRED_BACKENDS:
        raise ValueError(
            f"Backend {backend_name!r} is retired (announced December 2026) and must not be used. "
            f"Use {PREFERRED_BACKEND_NAME!r} instead."
        )

    service_kwargs: dict[str, Any] = {}
    if instance is not None:
        service_kwargs["instance"] = instance
    if account_name is not None:
        service_kwargs["name"] = account_name

    service = QiskitRuntimeService(**service_kwargs)
    backend = service.backend(backend_name)
    if not isinstance(backend, BackendV2):
        raise RuntimeError(f"Expected BackendV2 instance for {backend_name!r}, got {type(backend).__name__}.")

    status = backend.status()
    if not getattr(status, "operational", False):
        status_msg = getattr(status, "status_msg", "unknown")
        raise RuntimeError(
            f"Backend {backend_name!r} is not operational (status_msg={status_msg!r})."
        )
    if backend.target is None:
        raise RuntimeError(f"Backend {backend_name!r} returned no Target calibration object.")

    return backend


def extract_calibration_snapshot(
    backend: BackendV2,
    *,
    retrieval_timestamp_utc: str | None = None,
) -> dict[str, Any]:
    """Extract a sanitized calibration snapshot from a ``BackendV2`` object.

    All missing numerical fields are represented explicitly as ``None`` (unavailable),
    and all present numerical values are validated to be finite and physically bounded.
    """
    if not isinstance(backend, BackendV2):
        raise TypeError(f"Expected BackendV2 instance, got {type(backend).__name__}.")

    target = getattr(backend, "target", None)
    if target is None:
        raise ValueError(f"Backend {getattr(backend, 'name', '<unknown>')!r} has no target.")

    num_qubits = int(backend.num_qubits)
    if num_qubits <= 0:
        raise ValueError(f"Backend num_qubits must be positive, got {num_qubits}.")

    retrieval_ts = _to_utc_iso(retrieval_timestamp_utc) if retrieval_timestamp_utc else _utc_now_iso()

    # Safely inspect optional operational status (online IBMBackend supports it; offline fakes may not).
    operational: bool | None = None
    status_msg: str | None = None
    pending_jobs: int | None = None
    status_fn = getattr(backend, "status", None)
    if callable(status_fn):
        try:
            status_obj = status_fn()
            operational_val = getattr(status_obj, "operational", None)
            operational = bool(operational_val) if operational_val is not None else None
            msg_val = getattr(status_obj, "status_msg", None)
            status_msg = str(msg_val) if msg_val is not None else None
            pj_val = getattr(status_obj, "pending_jobs", None)
            pending_jobs = int(pj_val) if pj_val is not None else None
        except Exception:
            operational = None
            status_msg = "unavailable"
            pending_jobs = None

    # Safely inspect optional BackendProperties for calibration last_update_date & readout fallbacks.
    properties_obj: Any = None
    last_update_utc: str | None = None
    props_fn = getattr(backend, "properties", None)
    if callable(props_fn):
        try:
            properties_obj = props_fn()
            if properties_obj is not None:
                last_update_utc = _to_utc_iso(getattr(properties_obj, "last_update_date", None))
        except Exception:
            properties_obj = None
            last_update_utc = None

    dt_seconds = _validate_optional_nonnegative_float(getattr(target, "dt", None), "target.dt")
    native_basis_gates = sorted(str(op) for op in target.operation_names)

    coupling_map_obj = getattr(backend, "coupling_map", None)
    if coupling_map_obj is not None:
        coupling_map = sorted([int(u), int(v)] for (u, v) in coupling_map_obj.get_edges())
    else:
        coupling_map = []

    target_qubit_props = getattr(target, "qubit_properties", None)
    measure_map = target["measure"] if "measure" in target.operation_names else {}

    qubits_data: list[dict[str, Any]] = []
    missing_t1 = 0
    missing_t2 = 0
    missing_freq = 0
    missing_readout = 0

    for q in range(num_qubits):
        q_prop = (
            target_qubit_props[q]
            if target_qubit_props is not None and q < len(target_qubit_props)
            else None
        )
        t1_val = getattr(q_prop, "t1", None) if q_prop is not None else None
        t2_val = getattr(q_prop, "t2", None) if q_prop is not None else None
        freq_val = getattr(q_prop, "frequency", None) if q_prop is not None else None

        if t1_val is None and properties_obj is not None and hasattr(properties_obj, "t1"):
            try:
                t1_val = properties_obj.t1(q)
            except Exception:
                t1_val = None
        if t2_val is None and properties_obj is not None and hasattr(properties_obj, "t2"):
            try:
                t2_val = properties_obj.t2(q)
            except Exception:
                t2_val = None
        if freq_val is None and properties_obj is not None and hasattr(properties_obj, "frequency"):
            try:
                freq_val = properties_obj.frequency(q)
            except Exception:
                freq_val = None

        meas_prop = measure_map.get((q,)) if isinstance(measure_map, Mapping) else None
        ro_error_val = getattr(meas_prop, "error", None) if meas_prop is not None else None
        ro_dur_val = getattr(meas_prop, "duration", None) if meas_prop is not None else None
        if ro_error_val is None and properties_obj is not None and hasattr(properties_obj, "readout_error"):
            try:
                ro_error_val = properties_obj.readout_error(q)
            except Exception:
                ro_error_val = None

        t1_clean = _validate_optional_nonnegative_float(t1_val, f"qubits[{q}].t1_seconds")
        t2_clean = _validate_optional_nonnegative_float(t2_val, f"qubits[{q}].t2_seconds")
        freq_clean = _validate_optional_nonnegative_float(freq_val, f"qubits[{q}].frequency_hz")
        ro_error_clean = _validate_optional_nonnegative_float(
            ro_error_val, f"qubits[{q}].readout_error", max_value=1.0
        )
        ro_dur_clean = _validate_optional_nonnegative_float(
            ro_dur_val, f"qubits[{q}].readout_duration_seconds"
        )

        if t1_clean is None:
            missing_t1 += 1
        if t2_clean is None:
            missing_t2 += 1
        if freq_clean is None:
            missing_freq += 1
        if ro_error_clean is None:
            missing_readout += 1

        qubits_data.append(
            {
                "qubit": q,
                "t1_seconds": t1_clean,
                "t2_seconds": t2_clean,
                "frequency_hz": freq_clean,
                "readout_error": ro_error_clean,
                "readout_duration_seconds": ro_dur_clean,
            }
        )

    gates_data: list[dict[str, Any]] = []
    missing_gate_errors = 0
    missing_gate_durations = 0

    for op_name in native_basis_gates:
        op_map = target[op_name]
        valid_items = [
            (tuple(qargs), inst_prop)
            for qargs, inst_prop in op_map.items()
            if qargs is not None and 1 <= len(qargs) <= 2
        ]
        for qargs, inst_prop in sorted(valid_items, key=lambda item: item[0]):
            error_val = getattr(inst_prop, "error", None) if inst_prop is not None else None
            dur_val = getattr(inst_prop, "duration", None) if inst_prop is not None else None

            error_clean = _validate_optional_nonnegative_float(
                error_val, f"gates[{op_name}{list(qargs)}].error", max_value=1.0
            )
            dur_clean = _validate_optional_nonnegative_float(
                dur_val, f"gates[{op_name}{list(qargs)}].duration_seconds"
            )
            if error_clean is None:
                missing_gate_errors += 1
            if dur_clean is None:
                missing_gate_durations += 1

            gates_data.append(
                {
                    "gate": str(op_name),
                    "qubits": [int(q) for q in qargs],
                    "num_qubits": int(len(qargs)),
                    "error": error_clean,
                    "duration_seconds": dur_clean,
                }
            )

    backend_version_raw = getattr(backend, "backend_version", None)
    backend_version = str(backend_version_raw) if backend_version_raw is not None else "unavailable"

    snapshot: dict[str, Any] = {
        "schema_version": SNAPSHOT_SCHEMA_VERSION,
        "backend_name": str(backend.name),
        "backend_version": backend_version,
        "operational": operational,
        "status_msg": status_msg,
        "pending_jobs": pending_jobs,
        "num_qubits": num_qubits,
        "dt_seconds": dt_seconds,
        "native_basis_gates": native_basis_gates,
        "coupling_map": coupling_map,
        "retrieval_timestamp_utc": retrieval_ts,
        "calibration_last_update_utc": last_update_utc,
        "calibration_last_update_status": "available" if last_update_utc is not None else "unavailable",
        "software_versions": {
            "python": platform.python_version(),
            "qiskit": qiskit.__version__,
            "qiskit_aer": qiskit_aer.__version__,
            "qiskit_ibm_runtime": qiskit_ibm_runtime.__version__,
        },
        "calibration_availability": {
            "total_qubits": num_qubits,
            "missing_t1_qubits": missing_t1,
            "missing_t2_qubits": missing_t2,
            "missing_frequency_qubits": missing_freq,
            "missing_readout_error_qubits": missing_readout,
            "total_1q_2q_gate_entries": len(gates_data),
            "missing_gate_error_entries": missing_gate_errors,
            "missing_gate_duration_entries": missing_gate_durations,
        },
        "qubits": qubits_data,
        "gates": gates_data,
    }
    snapshot["snapshot_sha256"] = compute_snapshot_sha256(snapshot)
    validate_calibration_snapshot(snapshot)
    return snapshot


def validate_calibration_snapshot(
    snapshot: Mapping[str, Any],
    *,
    verify_hash: bool = True,
) -> None:
    """Validate snapshot schema, finite numeric constraints, and optional SHA-256 digest."""
    required_keys = (
        "schema_version",
        "backend_name",
        "backend_version",
        "num_qubits",
        "native_basis_gates",
        "coupling_map",
        "retrieval_timestamp_utc",
        "calibration_last_update_utc",
        "calibration_availability",
        "qubits",
        "gates",
        "snapshot_sha256",
    )
    for key in required_keys:
        if key not in snapshot:
            raise ValueError(f"Calibration snapshot missing required key: {key!r}")

    _assert_no_sensitive_keys(snapshot)

    num_qubits = snapshot["num_qubits"]
    if isinstance(num_qubits, bool) or not isinstance(num_qubits, int) or num_qubits <= 0:
        raise ValueError(f"Snapshot num_qubits must be a positive int, got {num_qubits!r}")

    _validate_optional_nonnegative_float(snapshot.get("dt_seconds"), "dt_seconds")

    qubits = snapshot["qubits"]
    if not isinstance(qubits, list) or len(qubits) != num_qubits:
        raise ValueError(
            f"Snapshot qubits list length ({len(qubits) if isinstance(qubits, list) else 'invalid'}) "
            f"must equal num_qubits ({num_qubits})."
        )

    for idx, q_entry in enumerate(qubits):
        if not isinstance(q_entry, Mapping):
            raise ValueError(f"qubits[{idx}] must be a mapping.")
        if q_entry.get("qubit") != idx:
            raise ValueError(f"qubits[{idx}].qubit must equal {idx}, got {q_entry.get('qubit')!r}.")
        _validate_optional_nonnegative_float(q_entry.get("t1_seconds"), f"qubits[{idx}].t1_seconds")
        _validate_optional_nonnegative_float(q_entry.get("t2_seconds"), f"qubits[{idx}].t2_seconds")
        _validate_optional_nonnegative_float(q_entry.get("frequency_hz"), f"qubits[{idx}].frequency_hz")
        _validate_optional_nonnegative_float(
            q_entry.get("readout_error"), f"qubits[{idx}].readout_error", max_value=1.0
        )
        _validate_optional_nonnegative_float(
            q_entry.get("readout_duration_seconds"), f"qubits[{idx}].readout_duration_seconds"
        )

    gates = snapshot["gates"]
    if not isinstance(gates, list):
        raise ValueError("Snapshot gates must be a list.")
    for idx, g_entry in enumerate(gates):
        if not isinstance(g_entry, Mapping):
            raise ValueError(f"gates[{idx}] must be a mapping.")
        qargs = g_entry.get("qubits")
        if not isinstance(qargs, list) or not (1 <= len(qargs) <= 2):
            raise ValueError(f"gates[{idx}].qubits must be a 1- or 2-element list, got {qargs!r}")
        for q in qargs:
            if isinstance(q, bool) or not isinstance(q, int) or not (0 <= q < num_qubits):
                raise ValueError(f"gates[{idx}] contains invalid qubit index {q!r}")
        _validate_optional_nonnegative_float(
            g_entry.get("error"), f"gates[{idx}].error", max_value=1.0
        )
        _validate_optional_nonnegative_float(
            g_entry.get("duration_seconds"), f"gates[{idx}].duration_seconds"
        )

    # Ensure pure JSON serialization without NaN/Infinity anywhere in snapshot.
    _canonical_json_bytes(snapshot)

    if verify_hash:
        expected = compute_snapshot_sha256(snapshot)
        actual = snapshot["snapshot_sha256"]
        if actual != expected:
            raise ValueError(
                f"Calibration snapshot SHA-256 mismatch: expected {expected}, got {actual!r}."
            )


def save_calibration_snapshot(snapshot: Mapping[str, Any], path: str | Path) -> Path:
    """Validate and write a sanitized calibration snapshot JSON file."""
    validate_calibration_snapshot(snapshot, verify_hash=True)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(snapshot, indent=2, sort_keys=False, allow_nan=False) + "\n"
    out_path.write_text(text, encoding="utf-8")
    return out_path


def load_calibration_snapshot(path: str | Path, *, verify_hash: bool = True) -> dict[str, Any]:
    """Load and validate a calibration snapshot JSON file."""
    in_path = Path(path)
    data = json.loads(in_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Snapshot file {in_path} did not contain a JSON object.")
    validate_calibration_snapshot(data, verify_hash=verify_hash)
    return data


def inspect_noise_model(noise_model: NoiseModel) -> dict[str, Any]:
    """Inspect a Qiskit Aer ``NoiseModel`` and summarize active error channels."""
    nm_dict = noise_model.to_dict()
    errors = nm_dict.get("errors", [])
    qerror_ops: dict[str, int] = {}
    roerror_ops: dict[str, int] = {}
    qerror_1q_count = 0
    qerror_2q_count = 0
    roerror_count = 0

    for entry in errors:
        etype = entry.get("type")
        ops = entry.get("operations", [])
        gate_qubits = entry.get("gate_qubits", [])
        n_qubits = len(gate_qubits[0]) if gate_qubits else 0
        if etype == "qerror":
            if n_qubits == 1:
                qerror_1q_count += 1
            elif n_qubits >= 2:
                qerror_2q_count += 1
            for op in ops:
                qerror_ops[str(op)] = qerror_ops.get(str(op), 0) + 1
        elif etype == "roerror":
            roerror_count += 1
            for op in ops:
                roerror_ops[str(op)] = roerror_ops.get(str(op), 0) + 1

    custom_passes = [type(p).__name__ for p in getattr(noise_model, "_custom_noise_passes", [])]
    has_relaxation_pass = any("Relaxation" in name for name in custom_passes)

    # Check whether thermal relaxation / Kraus instructions exist inside qerror definitions.
    has_thermal_in_qerrors = False
    for entry in errors:
        if entry.get("type") == "qerror":
            for instr in entry.get("instructions", []):
                if instr and instr[0].get("name") in {"kraus", "roerror"}:
                    has_thermal_in_qerrors = True
                    break
        if has_thermal_in_qerrors:
            break

    return {
        "is_ideal": bool(noise_model.is_ideal()),
        "basis_gates": sorted(str(g) for g in noise_model.basis_gates),
        "noise_instructions": sorted(str(g) for g in noise_model.noise_instructions),
        "noise_qubit_count": len(noise_model.noise_qubits),
        "total_error_entries": len(errors),
        "quantum_error_entries": qerror_1q_count + qerror_2q_count,
        "one_qubit_quantum_error_entries": qerror_1q_count,
        "two_qubit_quantum_error_entries": qerror_2q_count,
        "readout_error_entries": roerror_count,
        "quantum_errors_by_operation": dict(sorted(qerror_ops.items())),
        "readout_errors_by_operation": dict(sorted(roerror_ops.items())),
        "custom_noise_passes": custom_passes,
        "has_one_qubit_gate_errors": qerror_1q_count > 0,
        "has_two_qubit_gate_errors": qerror_2q_count > 0,
        "has_readout_errors": roerror_count > 0,
        "has_thermal_relaxation": bool(has_relaxation_pass or has_thermal_in_qerrors),
        "serialization": {
            "to_dict_available": hasattr(noise_model, "to_dict"),
            "from_dict_deprecated_in_aer_0_17": True,
            "roundtrip_reliable": False,
            "reproducibility_strategy": (
                "Version-controlled calibration snapshot JSON + "
                "AerSimulator.from_backend(backend) construction manifest."
            ),
        },
    }


def build_backend_noise_model(
    backend: BackendV2,
    *,
    simulation_method: str = "density_matrix",
) -> BackendNoiseModelBundle:
    """Build a backend-derived ``AerSimulator`` and inspect its ``NoiseModel``."""
    if not isinstance(backend, BackendV2):
        raise TypeError(f"Expected BackendV2 instance, got {type(backend).__name__}.")

    simulator = AerSimulator.from_backend(backend, method=simulation_method)
    construction_method = f"AerSimulator.from_backend(backend, method={simulation_method!r})"
    noise_model = getattr(simulator.options, "noise_model", None)
    if noise_model is None:
        noise_model = NoiseModel.from_backend(backend)
        construction_method = (
            f"NoiseModel.from_backend(backend) + AerSimulator(method={simulation_method!r})"
        )
        simulator.set_options(noise_model=noise_model)

    if noise_model.is_ideal():
        raise RuntimeError(
            f"Constructed Aer NoiseModel for {backend.name!r} is ideal (contains zero noise channels)."
        )

    inspection = inspect_noise_model(noise_model)
    return BackendNoiseModelBundle(
        simulator=simulator,
        noise_model=noise_model,
        construction_method=construction_method,
        inspection=inspection,
    )


def build_noise_model_manifest(
    snapshot: Mapping[str, Any],
    snapshot_filename: str,
    bundle: BackendNoiseModelBundle,
    *,
    manifest_created_utc: str | None = None,
) -> dict[str, Any]:
    """Create a reproducible noise-model manifest referencing the calibration snapshot."""
    validate_calibration_snapshot(snapshot, verify_hash=True)
    created_ts = _to_utc_iso(manifest_created_utc) if manifest_created_utc else _utc_now_iso()

    mechanisms = []
    if bundle.inspection["has_one_qubit_gate_errors"] or bundle.inspection["has_two_qubit_gate_errors"]:
        mechanisms.append("depolarizing_gate_error")
    if bundle.inspection["has_thermal_relaxation"]:
        mechanisms.append("thermal_relaxation_t1_t2")
    if bundle.inspection["has_readout_errors"]:
        mechanisms.append("single_qubit_readout_assignment_error")
    if bundle.inspection["custom_noise_passes"]:
        mechanisms.append("delay_thermal_relaxation_pass")

    manifest: dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "calibration_snapshot_filename": str(snapshot_filename).replace("\\", "/"),
        "calibration_snapshot_sha256": snapshot["snapshot_sha256"],
        "backend_identifier": snapshot["backend_name"],
        "backend_version": snapshot["backend_version"],
        "aer_version": qiskit_aer.__version__,
        "qiskit_version": qiskit.__version__,
        "qiskit_ibm_runtime_version": qiskit_ibm_runtime.__version__,
        "construction_method": bundle.construction_method,
        "native_basis_gates": list(snapshot["native_basis_gates"]),
        "coupling_map": list(snapshot["coupling_map"]),
        "num_qubits": int(snapshot["num_qubits"]),
        "enabled_noise_mechanisms": mechanisms,
        "omitted_hardware_effects_note": (
            "Approximate device noise model derived from calibration snapshot. "
            "Does not model coherent over-rotation errors, inter-qubit crosstalk, "
            "leakage outside the computational subspace, or time-dependent drift."
        ),
        "noise_model_inspection": bundle.inspection,
        "manifest_created_utc": created_ts,
    }
    manifest["manifest_sha256"] = compute_manifest_sha256(manifest)
    validate_noise_model_manifest(manifest, expected_snapshot_sha256=snapshot["snapshot_sha256"])
    return manifest


def validate_noise_model_manifest(
    manifest: Mapping[str, Any],
    *,
    expected_snapshot_sha256: str | None = None,
) -> None:
    """Validate manifest schema, SHA-256 digest, and snapshot binding."""
    required_keys = (
        "schema_version",
        "calibration_snapshot_filename",
        "calibration_snapshot_sha256",
        "backend_identifier",
        "backend_version",
        "aer_version",
        "construction_method",
        "native_basis_gates",
        "coupling_map",
        "num_qubits",
        "enabled_noise_mechanisms",
        "noise_model_inspection",
        "manifest_created_utc",
        "manifest_sha256",
    )
    for key in required_keys:
        if key not in manifest:
            raise ValueError(f"Noise-model manifest missing required key: {key!r}")

    _assert_no_sensitive_keys(manifest)
    _canonical_json_bytes(manifest)

    if expected_snapshot_sha256 is not None:
        if manifest["calibration_snapshot_sha256"] != expected_snapshot_sha256:
            raise ValueError("Manifest calibration_snapshot_sha256 does not match snapshot digest.")

    expected_digest = compute_manifest_sha256(manifest)
    if manifest["manifest_sha256"] != expected_digest:
        raise ValueError(
            f"Manifest SHA-256 mismatch: expected {expected_digest}, got {manifest['manifest_sha256']!r}."
        )


def save_noise_model_manifest(manifest: Mapping[str, Any], path: str | Path) -> Path:
    """Validate and save a noise-model manifest JSON file."""
    validate_noise_model_manifest(manifest)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(manifest, indent=2, sort_keys=False, allow_nan=False) + "\n"
    out_path.write_text(text, encoding="utf-8")
    return out_path


def select_connected_physical_pair(
    snapshot: Mapping[str, Any],
    *,
    two_qubit_gate: str | None = None,
) -> tuple[int, int]:
    """Select a verified connected physical qubit pair from the snapshot coupling map.

    Prefers the calibrated two-qubit edge with the lowest reported gate error
    (deterministic tie-break by ``(q0, q1)``) so physical connectivity and
    calibration data are directly verified rather than assumed.
    """
    edges_raw = snapshot.get("coupling_map", [])
    if not edges_raw:
        raise ValueError("Snapshot coupling_map is empty; cannot select a connected physical pair.")
    edge_set = {(int(e[0]), int(e[1])) for e in edges_raw}

    two_q_candidates: list[tuple[float, int, int]] = []
    for g_entry in snapshot.get("gates", []):
        if g_entry.get("num_qubits") != 2:
            continue
        if two_qubit_gate is not None and g_entry.get("gate") != two_qubit_gate:
            continue
        q0, q1 = int(g_entry["qubits"][0]), int(g_entry["qubits"][1])
        if (q0, q1) in edge_set or (q1, q0) in edge_set:
            err = g_entry.get("error")
            score = float(err) if err is not None else float("inf")
            if math.isfinite(score):
                two_q_candidates.append((score, q0, q1))

    if two_q_candidates:
        two_q_candidates.sort(key=lambda item: (item[0], item[1], item[2]))
        _, q0, q1 = two_q_candidates[0]
        return (q0, q1)

    first_edge = sorted(edge_set)[0]
    return first_edge


def _counts_to_probabilities(counts: Mapping[str, int], shots: int) -> dict[str, float]:
    return {bitstring: float(count) / float(shots) for bitstring, count in sorted(counts.items())}


def _total_variation_distance(p: Mapping[str, float], q: Mapping[str, float]) -> float:
    keys = set(p.keys()) | set(q.keys())
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in keys)


def run_diagnostic_validation(
    bundle: BackendNoiseModelBundle,
    snapshot: Mapping[str, Any],
    *,
    shots: int = 4096,
    seed: int = 42,
    physical_pair: tuple[int, int] | None = None,
    simulation_method: str = "density_matrix",
) -> list[DiagnosticCircuitResult]:
    """Run ideal vs. noisy validation on four small diagnostic circuits.

    Circuits tested:
    1. ``prep_zero``: prepare and measure |0> on physical qubit ``q0``.
    2. ``prep_one``: apply X and measure |1> on physical qubit ``q0``.
    3. ``prep_plus``: apply H and measure |+> on physical qubit ``q0``.
    4. ``bell_pair``: prepare Bell state on a verified connected pair ``(q0, q1)``.
    """
    if shots <= 0:
        raise ValueError(f"shots must be positive, got {shots}.")

    pair = physical_pair if physical_pair is not None else select_connected_physical_pair(snapshot)
    q0, q1 = int(pair[0]), int(pair[1])
    edge_set = {(int(e[0]), int(e[1])) for e in snapshot["coupling_map"]}
    if (q0, q1) not in edge_set and (q1, q0) not in edge_set:
        raise ValueError(f"Physical qubit pair {(q0, q1)} is not connected in coupling_map.")

    ideal_simulator = AerSimulator(method=simulation_method)
    noisy_simulator = bundle.simulator

    def _build_prep_zero() -> QuantumCircuit:
        qc = QuantumCircuit(1, 1, name="prep_zero")
        qc.measure(0, 0)
        return qc

    def _build_prep_one() -> QuantumCircuit:
        qc = QuantumCircuit(1, 1, name="prep_one")
        qc.x(0)
        qc.measure(0, 0)
        return qc

    def _build_prep_plus() -> QuantumCircuit:
        qc = QuantumCircuit(1, 1, name="prep_plus")
        qc.h(0)
        qc.measure(0, 0)
        return qc

    def _build_bell() -> QuantumCircuit:
        qc = QuantumCircuit(2, 2, name="bell_pair")
        qc.h(0)
        qc.cx(0, 1)
        qc.measure([0, 1], [0, 1])
        return qc

    specs: list[tuple[str, str, QuantumCircuit, tuple[int, ...], dict[str, float]]] = [
        (
            "prep_zero",
            f"Prepare and measure |0> on physical qubit {q0}",
            _build_prep_zero(),
            (q0,),
            {"0": 1.0, "1": 0.0},
        ),
        (
            "prep_one",
            f"Prepare X|0> = |1> and measure on physical qubit {q0}",
            _build_prep_one(),
            (q0,),
            {"0": 0.0, "1": 1.0},
        ),
        (
            "prep_plus",
            f"Prepare H|0> = |+> and measure on physical qubit {q0}",
            _build_prep_plus(),
            (q0,),
            {"0": 0.5, "1": 0.5},
        ),
        (
            "bell_pair",
            f"Prepare Bell state (|00>+|11>)/sqrt(2) on connected pair {(q0, q1)}",
            _build_bell(),
            (q0, q1),
            {"00": 0.5, "11": 0.5},
        ),
    ]

    results: list[DiagnosticCircuitResult] = []
    for name, description, logical_qc, layout, exact_ref in specs:
        compiled = transpile(
            logical_qc,
            backend=noisy_simulator,
            initial_layout=list(layout),
            optimization_level=1,
            seed_transpiler=seed,
        )
        gate_counts = {str(k): int(v) for k, v in compiled.count_ops().items()}

        ideal_job = ideal_simulator.run(compiled, shots=shots, seed_simulator=seed)
        noisy_job = noisy_simulator.run(compiled, shots=shots, seed_simulator=seed)
        ideal_res = ideal_job.result()
        noisy_res = noisy_job.result()

        ideal_counts = {str(k): int(v) for k, v in sorted(ideal_res.get_counts().items())}
        noisy_counts = {str(k): int(v) for k, v in sorted(noisy_res.get_counts().items())}
        ideal_probs = _counts_to_probabilities(ideal_counts, shots)
        noisy_probs = _counts_to_probabilities(noisy_counts, shots)

        metrics: dict[str, float] = {
            "tvd_noisy_vs_ideal_sim": _total_variation_distance(noisy_probs, ideal_probs),
            "tvd_noisy_vs_exact_theory": _total_variation_distance(noisy_probs, exact_ref),
        }
        if name == "prep_zero":
            metrics["assignment_error_rate"] = noisy_probs.get("1", 0.0)
            metrics["ideal_error_rate"] = ideal_probs.get("1", 0.0)
        elif name == "prep_one":
            metrics["assignment_error_rate"] = noisy_probs.get("0", 0.0)
            metrics["ideal_error_rate"] = ideal_probs.get("0", 0.0)
        elif name == "prep_plus":
            metrics["noisy_bias_abs"] = abs(noisy_probs.get("0", 0.0) - noisy_probs.get("1", 0.0))
            metrics["ideal_bias_abs"] = abs(ideal_probs.get("0", 0.0) - ideal_probs.get("1", 0.0))
        elif name == "bell_pair":
            noisy_corr = noisy_probs.get("00", 0.0) + noisy_probs.get("11", 0.0)
            ideal_corr = ideal_probs.get("00", 0.0) + ideal_probs.get("11", 0.0)
            metrics["noisy_correlated_probability"] = noisy_corr
            metrics["noisy_parity_error_rate"] = 1.0 - noisy_corr
            metrics["ideal_correlated_probability"] = ideal_corr
            metrics["ideal_parity_error_rate"] = 1.0 - ideal_corr

        actual_method = str(
            noisy_res.results[0].metadata.get("method", simulation_method)
        )
        results.append(
            DiagnosticCircuitResult(
                name=name,
                description=description,
                physical_qubits=layout,
                transpiled_num_qubits=int(compiled.num_qubits),
                transpiled_depth=int(compiled.depth()),
                transpiled_gate_counts=gate_counts,
                simulation_method=actual_method,
                shots=shots,
                seed=seed,
                ideal_counts=ideal_counts,
                noisy_counts=noisy_counts,
                ideal_probabilities=ideal_probs,
                noisy_probabilities=noisy_probs,
                metrics=metrics,
            )
        )

    return results


def parse_diagnostic_summary(results: Sequence[DiagnosticCircuitResult]) -> dict[str, Any]:
    """Summarize diagnostic validation outcomes into a compact mapping."""
    summary: dict[str, Any] = {}
    for res in results:
        summary[res.name] = {
            "physical_qubits": list(res.physical_qubits),
            "transpiled_num_qubits": res.transpiled_num_qubits,
            "transpiled_depth": res.transpiled_depth,
            "simulation_method": res.simulation_method,
            "shots": res.shots,
            "metrics": dict(res.metrics),
        }
    return summary


class FrozenSnapshotBackend(BackendV2):
    """Offline ``BackendV2`` reconstructed solely from a frozen CP-08 calibration snapshot."""

    def __init__(
        self,
        *,
        target: Target,
        name: str,
        backend_version: str,
        coupling_map_edges: Sequence[tuple[int, int]] | None = None,
    ) -> None:
        super().__init__(name=name, backend_version=backend_version)
        self._target = target
        self._coupling_map_edges = list(coupling_map_edges) if coupling_map_edges else None

    @property
    def target(self) -> Target:
        return self._target

    @property
    def max_circuits(self) -> int | None:
        return None

    @classmethod
    def _default_options(cls) -> Options:
        return Options()

    def run(self, run_input: Any, **options: Any) -> Any:
        raise NotImplementedError(
            "FrozenSnapshotBackend is an offline calibration model only and cannot execute jobs."
        )


def _to_json_clean(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _to_json_clean(v) for k, v in sorted(value.items(), key=lambda x: str(x[0]))}
    if isinstance(value, np.ndarray):
        return [_to_json_clean(v) for v in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [_to_json_clean(v) for v in value]
    if isinstance(value, np.generic):
        return _to_json_clean(value.item())
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float encountered in noise model: {value!r}")
        return float(value)
    if isinstance(value, complex):
        return {"real": float(value.real), "imag": float(value.imag)}
    return value


def compute_noise_model_sha256(noise_model: NoiseModel) -> str:
    """Compute a deterministic SHA-256 hash of an Aer ``NoiseModel``.

    Strips random per-entry ``id`` UUIDs produced internally by Qiskit Aer's
    ``to_dict()`` and sorts error records canonically so identical snapshots
    produce identical hashes across runs.
    """
    nm_dict = noise_model.to_dict()
    cleaned_errors: list[dict[str, Any]] = []
    for entry in nm_dict.get("errors", []):
        clean_entry = {k: _to_json_clean(v) for k, v in entry.items() if k != "id"}
        cleaned_errors.append(clean_entry)

    cleaned_errors.sort(
        key=lambda e: (
            str(e.get("type", "")),
            tuple(str(op) for op in e.get("operations", [])),
            tuple(tuple(int(q) for q in qargs) for qargs in e.get("gate_qubits", [])),
        )
    )
    payload = {
        "basis_gates": sorted(str(g) for g in noise_model.basis_gates),
        "custom_noise_passes": [
            type(p).__name__ for p in getattr(noise_model, "_custom_noise_passes", [])
        ],
        "errors": cleaned_errors,
    }
    return hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()


def build_backend_from_snapshot(snapshot: Mapping[str, Any]) -> FrozenSnapshotBackend:
    """Reconstruct an offline ``FrozenSnapshotBackend`` from a validated snapshot."""
    validate_calibration_snapshot(snapshot, verify_hash=True)

    num_qubits = int(snapshot["num_qubits"])
    dt_seconds = snapshot.get("dt_seconds")

    qprops: list[QubitProperties] = []
    for q_entry in snapshot["qubits"]:
        qprops.append(
            QubitProperties(
                t1=q_entry.get("t1_seconds"),
                t2=q_entry.get("t2_seconds"),
                frequency=q_entry.get("frequency_hz"),
            )
        )

    target = Target(num_qubits=num_qubits, dt=dt_seconds, qubit_properties=qprops)

    std_ops: dict[str, Any] = {
        "cx": CXGate(),
        "cz": CZGate(),
        "ecr": ECRGate(),
        "id": IGate(),
        "rz": RZGate(Parameter("theta")),
        "sx": SXGate(),
        "x": XGate(),
        "measure": Measure(),
        "reset": Reset(),
        "delay": Delay(Parameter("duration")),
    }

    by_op: dict[str, dict[tuple[int, ...], InstructionProperties]] = {}
    for g_entry in snapshot["gates"]:
        op_name = str(g_entry["gate"])
        qargs = tuple(int(q) for q in g_entry["qubits"])
        prop = InstructionProperties(
            duration=g_entry.get("duration_seconds"),
            error=g_entry.get("error"),
        )
        by_op.setdefault(op_name, {})[qargs] = prop

    for op_name in snapshot["native_basis_gates"]:
        op_str = str(op_name)
        if op_str == "if_else":
            target.add_instruction(IfElseOp, name="if_else")
            continue
        prop_map = by_op.get(op_str, {})
        if op_str in std_ops:
            target.add_instruction(std_ops[op_str], prop_map, name=op_str)
        else:
            inferred_qubits = len(next(iter(prop_map.keys()))) if prop_map else 1
            target.add_instruction(
                Instruction(op_str, inferred_qubits, 0, []),
                prop_map,
                name=op_str,
            )

    edges = [(int(e[0]), int(e[1])) for e in snapshot.get("coupling_map", [])]
    return FrozenSnapshotBackend(
        target=target,
        name=str(snapshot["backend_name"]),
        backend_version=str(snapshot["backend_version"]),
        coupling_map_edges=edges,
    )


def reconstruct_frozen_backend_and_noise_model(
    snapshot_path: str | Path,
    *,
    manifest_path: str | Path | None = None,
    simulation_method: str = "density_matrix",
) -> tuple[FrozenSnapshotBackend, BackendNoiseModelBundle, dict[str, Any], str]:
    """Reconstruct a frozen backend and Aer noise model purely offline.

    Never instantiates ``QiskitRuntimeService`` or queries a live IBM backend.
    Optionally checks full inspection parity against a CP-08 manifest JSON.
    """
    snapshot = load_calibration_snapshot(snapshot_path, verify_hash=True)
    frozen_backend = build_backend_from_snapshot(snapshot)
    bundle = build_backend_noise_model(frozen_backend, simulation_method=simulation_method)
    noise_sha256 = compute_noise_model_sha256(bundle.noise_model)

    if manifest_path is not None:
        manifest_data = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        validate_noise_model_manifest(
            manifest_data,
            expected_snapshot_sha256=snapshot["snapshot_sha256"],
        )
        expected_insp = manifest_data["noise_model_inspection"]
        keys_to_check = (
            "is_ideal",
            "basis_gates",
            "noise_instructions",
            "noise_qubit_count",
            "total_error_entries",
            "quantum_error_entries",
            "one_qubit_quantum_error_entries",
            "two_qubit_quantum_error_entries",
            "readout_error_entries",
            "quantum_errors_by_operation",
            "readout_errors_by_operation",
            "custom_noise_passes",
            "has_one_qubit_gate_errors",
            "has_two_qubit_gate_errors",
            "has_readout_errors",
            "has_thermal_relaxation",
        )
        for key in keys_to_check:
            if bundle.inspection[key] != expected_insp[key]:
                raise ValueError(
                    f"Reconstructed noise model mismatch vs manifest on {key!r}: "
                    f"got {bundle.inspection[key]!r}, expected {expected_insp[key]!r}."
                )

    return frozen_backend, bundle, snapshot, noise_sha256


def _is_subgraph_connected(
    nodes: Sequence[int],
    adj: Mapping[int, set[int]],
) -> bool:
    if not nodes:
        return False
    allowed = set(nodes)
    visited = {nodes[0]}
    queue = deque([nodes[0]])
    while queue:
        curr = queue.popleft()
        for nxt in adj.get(curr, ()):
            if nxt in allowed and nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
    return len(visited) == len(allowed)


def select_connected_prefix_subgraph(
    snapshot: Mapping[str, Any],
    *,
    max_qubits: int = 10,
    start_qubit: int | None = None,
    require_calibrated_qubits: bool = True,
) -> tuple[int, ...]:
    """Deterministically select an ordered ``max_qubits`` connected physical subgraph.

    Uses breadth-first search (BFS) with ascending neighbor index tie-breaking so
    every prefix ``result[:k]`` (for ``1 <= k <= max_qubits``) forms a connected
    subgraph of the frozen coupling map. If ``require_calibrated_qubits`` is True,
    candidate qubits must have finite ``t1_seconds``, ``t2_seconds``, and
    ``readout_error`` in the snapshot.
    """
    if max_qubits < 1:
        raise ValueError(f"max_qubits must be >= 1, got {max_qubits}.")
    num_qubits = int(snapshot["num_qubits"])
    if max_qubits > num_qubits:
        raise ValueError(
            f"Requested max_qubits={max_qubits} exceeds backend num_qubits={num_qubits}."
        )

    calibrated_set: set[int] = set()
    for q_entry in snapshot["qubits"]:
        q_idx = int(q_entry["qubit"])
        if not require_calibrated_qubits or (
            q_entry.get("t1_seconds") is not None
            and q_entry.get("t2_seconds") is not None
            and q_entry.get("readout_error") is not None
        ):
            calibrated_set.add(q_idx)

    adj: dict[int, set[int]] = {q: set() for q in range(num_qubits)}
    for u, v in snapshot["coupling_map"]:
        u_i, v_i = int(u), int(v)
        adj[u_i].add(v_i)
        adj[v_i].add(u_i)

    root = (
        int(start_qubit)
        if start_qubit is not None
        else min(calibrated_set) if calibrated_set else 0
    )
    if root not in calibrated_set:
        raise ValueError(
            f"Start qubit {root} does not satisfy calibration requirements ({require_calibrated_qubits=})."
        )

    ordered: list[int] = []
    seen = {root}
    queue = deque([root])
    while queue and len(ordered) < max_qubits:
        curr = queue.popleft()
        ordered.append(curr)
        for nxt in sorted(adj[curr]):
            if nxt not in seen and nxt in calibrated_set:
                seen.add(nxt)
                queue.append(nxt)

    if len(ordered) < max_qubits:
        raise ValueError(
            f"Could not find {max_qubits} connected calibrated qubits starting from {root}; "
            f"found only {len(ordered)}."
        )

    for k in range(1, max_qubits + 1):
        if not _is_subgraph_connected(ordered[:k], adj):
            raise RuntimeError(f"Internal error: prefix length {k} ({ordered[:k]}) is disconnected.")

    return tuple(ordered)


def audit_transpiled_gate_calibration(
    compiled_circuit: QuantumCircuit,
    snapshot: Mapping[str, Any],
) -> dict[str, Any]:
    """Audit every instruction in a compiled circuit against frozen calibration coverage.

    Categorizes every executed physical instruction as either:
    - ``calibrated_noisy``: finite error and duration present in snapshot,
    - ``virtual_zero_error``: virtual gate (e.g., ``rz``) with documented zero duration/error,
    - ``uncalibrated_or_missing``: missing calibration fields on an active instruction.
    """
    gate_lookup: dict[tuple[str, tuple[int, ...]], Mapping[str, Any]] = {}
    for g_entry in snapshot["gates"]:
        key = (str(g_entry["gate"]), tuple(int(q) for q in g_entry["qubits"]))
        gate_lookup[key] = g_entry

    qubit_lookup = {int(q["qubit"]): q for q in snapshot["qubits"]}

    calibrated_noisy: dict[str, int] = {}
    virtual_zero_error: dict[str, int] = {}
    uncalibrated: list[dict[str, Any]] = []
    used_qubits: set[int] = set()

    for inst in compiled_circuit.data:
        op_name = str(inst.operation.name)
        if op_name == "barrier":
            continue
        qargs = tuple(compiled_circuit.find_bit(q).index for q in inst.qubits)
        used_qubits.update(qargs)

        g_rec = gate_lookup.get((op_name, qargs))
        if g_rec is None:
            uncalibrated.append({"gate": op_name, "qubits": list(qargs), "reason": "not_in_snapshot"})
            continue

        err = g_rec.get("error")
        dur = g_rec.get("duration_seconds")
        if op_name == "rz" and err == 0.0 and dur == 0.0:
            virtual_zero_error[op_name] = virtual_zero_error.get(op_name, 0) + 1
        elif err is not None and dur is not None:
            calibrated_noisy[op_name] = calibrated_noisy.get(op_name, 0) + 1
        else:
            uncalibrated.append(
                {
                    "gate": op_name,
                    "qubits": list(qargs),
                    "error": err,
                    "duration_seconds": dur,
                    "reason": "missing_calibration_field",
                }
            )

    missing_qubit_relaxation = [
        q
        for q in sorted(used_qubits)
        if qubit_lookup[q].get("t1_seconds") is None
        or qubit_lookup[q].get("t2_seconds") is None
        or qubit_lookup[q].get("readout_error") is None
    ]

    return {
        "all_used_instructions_covered": (
            len(uncalibrated) == 0 and len(missing_qubit_relaxation) == 0
        ),
        "used_physical_qubits": sorted(used_qubits),
        "calibrated_noisy_counts": dict(sorted(calibrated_noisy.items())),
        "virtual_zero_error_counts": dict(sorted(virtual_zero_error.items())),
        "uncalibrated_instructions": uncalibrated,
        "qubits_missing_relaxation_or_readout": missing_qubit_relaxation,
    }

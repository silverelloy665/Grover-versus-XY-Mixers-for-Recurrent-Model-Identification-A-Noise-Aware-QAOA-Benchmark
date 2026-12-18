"""CP-08 experiment: retrieve IBM backend calibration, build Aer noise model, and validate."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import platform
from typing import Any

import matplotlib
import numpy
import pytest
import qiskit
import qiskit_aer
import qiskit_ibm_runtime
import scipy

from qaoa_model_selection.simulation.noise_model import (
    PREFERRED_BACKEND_NAME,
    build_backend_noise_model,
    build_noise_model_manifest,
    extract_calibration_snapshot,
    parse_diagnostic_summary,
    retrieve_ibm_backend,
    run_diagnostic_validation,
    save_calibration_snapshot,
    save_noise_model_manifest,
    select_connected_physical_pair,
)


def _compact_utc_stamp(iso_utc: str) -> str:
    dt_val = datetime.fromisoformat(iso_utc)
    return dt_val.strftime("%Y%m%dT%H%M%SZ")


def run_cp08_backend_noise_experiment(
    *,
    backend_name: str = PREFERRED_BACKEND_NAME,
    shots: int = 4096,
    seed: int = 42,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Run live calibration retrieval (no job submission) and local Aer validation."""
    root = repo_root or Path(__file__).resolve().parents[1]
    snapshots_dir = root / "configs" / "backend_snapshots"
    results_dir = root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # Retrieve backend metadata/calibration only (never submits any hardware job).
    backend = retrieve_ibm_backend(backend_name)
    snapshot = extract_calibration_snapshot(backend)
    utc_stamp = _compact_utc_stamp(snapshot["retrieval_timestamp_utc"])

    snapshot_rel = f"configs/backend_snapshots/{backend_name}_calibration_{utc_stamp}.json"
    manifest_rel = f"configs/backend_snapshots/{backend_name}_noise_manifest_{utc_stamp}.json"
    snapshot_path = root / snapshot_rel
    manifest_path = root / manifest_rel

    save_calibration_snapshot(snapshot, snapshot_path)

    # Construct AerSimulator.from_backend(backend) and manifest.
    bundle = build_backend_noise_model(backend, simulation_method="density_matrix")
    manifest = build_noise_model_manifest(snapshot, snapshot_rel, bundle)
    save_noise_model_manifest(manifest, manifest_path)

    # Select a verified connected physical pair (prefer native 2Q gate if present).
    two_q_gate = "cz" if "cz" in snapshot["native_basis_gates"] else None
    physical_pair = select_connected_physical_pair(snapshot, two_qubit_gate=two_q_gate)

    diagnostics = run_diagnostic_validation(
        bundle,
        snapshot,
        shots=shots,
        seed=seed,
        physical_pair=physical_pair,
        simulation_method="density_matrix",
    )

    validation_payload: dict[str, Any] = {
        "backend_name": snapshot["backend_name"],
        "backend_version": snapshot["backend_version"],
        "operational": snapshot["operational"],
        "status_msg": snapshot["status_msg"],
        "num_qubits": snapshot["num_qubits"],
        "native_basis_gates": snapshot["native_basis_gates"],
        "retrieval_timestamp_utc": snapshot["retrieval_timestamp_utc"],
        "calibration_last_update_utc": snapshot["calibration_last_update_utc"],
        "snapshot_file": snapshot_rel,
        "snapshot_sha256": snapshot["snapshot_sha256"],
        "manifest_file": manifest_rel,
        "manifest_sha256": manifest["manifest_sha256"],
        "construction_method": bundle.construction_method,
        "noise_model_inspection": bundle.inspection,
        "selected_physical_pair": list(physical_pair),
        "shots": shots,
        "seed": seed,
        "software_versions": {
            "python": platform.python_version(),
            "qiskit": qiskit.__version__,
            "qiskit-aer": qiskit_aer.__version__,
            "qiskit-ibm-runtime": qiskit_ibm_runtime.__version__,
            "numpy": numpy.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
            "pytest": pytest.__version__,
        },
        "diagnostics": [d.to_dict() for d in diagnostics],
        "diagnostic_summary": parse_diagnostic_summary(diagnostics),
    }

    validation_path = results_dir / "cp08_backend_noise_validation.json"
    validation_path.write_text(
        json.dumps(validation_payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    return validation_payload


def main() -> None:
    payload = run_cp08_backend_noise_experiment()
    print("=== CP-08 IBM Backend Calibration Snapshot & Aer Noise-Model Validation ===")
    print(f"Backend:            {payload['backend_name']} (v{payload['backend_version']})")
    print(f"Operational status: {payload['operational']} ({payload['status_msg']})")
    print(f"Physical qubits:    {payload['num_qubits']}")
    print(f"Native basis gates: {payload['native_basis_gates']}")
    print(f"Retrieved (UTC):    {payload['retrieval_timestamp_utc']}")
    print(f"Calib updated (UTC):{payload['calibration_last_update_utc']}")
    print(f"Snapshot file:      {payload['snapshot_file']}")
    print(f"Snapshot SHA-256:   {payload['snapshot_sha256']}")
    print(f"Manifest file:      {payload['manifest_file']}")
    print(f"Manifest SHA-256:   {payload['manifest_sha256']}")
    print(f"Construction route: {payload['construction_method']}")
    insp = payload["noise_model_inspection"]
    print(
        f"Noise inspection:   is_ideal={insp['is_ideal']}, "
        f"1Q_qerrors={insp['one_qubit_quantum_error_entries']}, "
        f"2Q_qerrors={insp['two_qubit_quantum_error_entries']}, "
        f"roerrors={insp['readout_error_entries']}, "
        f"thermal_relaxation={insp['has_thermal_relaxation']}"
    )
    print(f"Selected physical pair: {tuple(payload['selected_physical_pair'])}")
    print("")
    print("--- Diagnostic Circuit Validation (Ideal vs. Backend-Derived AerSimulator) ---")
    for d in payload["diagnostics"]:
        print(
            f"{d['name']:10s} | qubits={d['physical_qubits']} | compiled_width={d['transpiled_num_qubits']} "
            f"| depth={d['transpiled_depth']} | method={d['simulation_method']} | shots={d['shots']}"
        )
        print(f"             ideal={d['ideal_probabilities']} | noisy={d['noisy_probabilities']}")
        print(f"             metrics={d['metrics']}")
    print("")
    print("Saved validation summary to results/cp08_backend_noise_validation.json")


if __name__ == "__main__":
    main()

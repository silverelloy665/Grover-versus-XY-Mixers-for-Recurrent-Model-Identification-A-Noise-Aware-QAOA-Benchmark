"""Offline tests for CP-08 calibration snapshot, manifest, and Aer noise model."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.transpiler import CouplingMap

from qaoa_model_selection.simulation.noise_model import (
    build_backend_noise_model,
    build_noise_model_manifest,
    compute_manifest_sha256,
    compute_snapshot_sha256,
    extract_calibration_snapshot,
    load_calibration_snapshot,
    parse_diagnostic_summary,
    retrieve_ibm_backend,
    run_diagnostic_validation,
    save_calibration_snapshot,
    save_noise_model_manifest,
    select_connected_physical_pair,
    validate_calibration_snapshot,
    validate_noise_model_manifest,
)


def _make_offline_backend(num_qubits: int = 5, seed: int = 42) -> GenericBackendV2:
    # Deliberately exclude (0, 1) from a simple line-like topology starting with disconnected 0-2
    # Wait: connect 0-2, 2-1, 1-3, 3-4 so (0, 1) is NOT directly connected!
    edges = [[0, 2], [2, 0], [2, 1], [1, 2], [1, 3], [3, 1], [3, 4], [4, 3]]
    cm = CouplingMap(edges)
    return GenericBackendV2(num_qubits=num_qubits, coupling_map=cm, control_flow=True, seed=seed)


def test_snapshot_extraction_serialization_and_sha256(tmp_path: Path) -> None:
    backend = _make_offline_backend()
    snapshot = extract_calibration_snapshot(
        backend, retrieval_timestamp_utc="2026-12-18T06:00:00+00:00"
    )
    validate_calibration_snapshot(snapshot, verify_hash=True)

    assert snapshot["num_qubits"] == 5
    assert snapshot["retrieval_timestamp_utc"] == "2026-12-18T06:00:00+00:00"
    assert snapshot["calibration_last_update_utc"] is None
    assert snapshot["calibration_last_update_status"] == "unavailable"
    assert snapshot["calibration_availability"]["total_qubits"] == 5
    assert len(snapshot["qubits"]) == 5
    assert len(snapshot["gates"]) > 0

    out_file = tmp_path / "snapshot.json"
    save_calibration_snapshot(snapshot, out_file)
    reloaded = load_calibration_snapshot(out_file, verify_hash=True)
    assert reloaded == snapshot
    assert reloaded["snapshot_sha256"] == compute_snapshot_sha256(reloaded)


def test_snapshot_sha256_tamper_and_missing_values_handling(tmp_path: Path) -> None:
    backend = _make_offline_backend()
    snapshot = extract_calibration_snapshot(backend)

    # Missing values (None) must be supported explicitly without raising.
    modified = copy.deepcopy(snapshot)
    modified["qubits"][0]["t1_seconds"] = None
    modified["qubits"][0]["frequency_hz"] = None
    modified["gates"][0]["error"] = None
    modified["snapshot_sha256"] = compute_snapshot_sha256(modified)
    validate_calibration_snapshot(modified, verify_hash=True)

    # Tampering without updating hash must fail verification.
    tampered = copy.deepcopy(modified)
    tampered["qubits"][1]["readout_error"] = 0.25
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        validate_calibration_snapshot(tampered, verify_hash=True)

    bad_file = tmp_path / "tampered.json"
    bad_file.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_calibration_snapshot(bad_file, verify_hash=True)


@pytest.mark.parametrize(
    "field_path,bad_value",
    [
        ("t1_seconds", float("nan")),
        ("t2_seconds", float("inf")),
        ("t1_seconds", -1.0e-5),
        ("readout_error", 1.2),
        ("readout_error", float("-inf")),
    ],
)
def test_snapshot_rejects_invalid_and_non_finite_values(field_path: str, bad_value: float) -> None:
    backend = _make_offline_backend()
    snapshot = extract_calibration_snapshot(backend)
    broken = copy.deepcopy(snapshot)
    broken["qubits"][0][field_path] = bad_value
    with pytest.raises(ValueError):
        validate_calibration_snapshot(broken, verify_hash=False)


def test_snapshot_rejects_sensitive_keys() -> None:
    backend = _make_offline_backend()
    snapshot = extract_calibration_snapshot(backend)
    leaked = copy.deepcopy(snapshot)
    leaked["api_token"] = "should-not-exist"
    with pytest.raises(ValueError, match="sensitive key"):
        validate_calibration_snapshot(leaked, verify_hash=False)


def test_noise_model_manifest_and_diagnostic_validation(tmp_path: Path) -> None:
    backend = _make_offline_backend(num_qubits=5, seed=7)
    snapshot = extract_calibration_snapshot(backend)
    bundle = build_backend_noise_model(backend, simulation_method="density_matrix")

    assert not bundle.noise_model.is_ideal()
    assert bundle.inspection["is_ideal"] is False
    assert bundle.inspection["has_one_qubit_gate_errors"] is True
    assert bundle.inspection["has_two_qubit_gate_errors"] is True
    assert bundle.inspection["has_readout_errors"] is True
    assert bundle.inspection["has_thermal_relaxation"] is True

    manifest = build_noise_model_manifest(
        snapshot,
        "configs/backend_snapshots/fake_snapshot.json",
        bundle,
    )
    assert manifest["manifest_sha256"] == compute_manifest_sha256(manifest)
    manifest_file = tmp_path / "manifest.json"
    save_noise_model_manifest(manifest, manifest_file)
    loaded_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    validate_noise_model_manifest(
        loaded_manifest, expected_snapshot_sha256=snapshot["snapshot_sha256"]
    )

    with pytest.raises(ValueError, match="does not match snapshot digest"):
        validate_noise_model_manifest(loaded_manifest, expected_snapshot_sha256="0" * 64)

    pair = select_connected_physical_pair(snapshot)
    edge_set = {(e[0], e[1]) for e in snapshot["coupling_map"]}
    assert pair in edge_set or (pair[1], pair[0]) in edge_set
    # Confirm (0, 1) was genuinely excluded in _make_offline_backend
    assert (0, 1) not in edge_set and pair != (0, 1)

    diagnostics = run_diagnostic_validation(
        bundle, snapshot, shots=512, seed=42, physical_pair=pair
    )
    assert [d.name for d in diagnostics] == ["prep_zero", "prep_one", "prep_plus", "bell_pair"]
    for d in diagnostics:
        assert d.simulation_method == "density_matrix"
        assert sum(d.ideal_counts.values()) == 512
        assert sum(d.noisy_counts.values()) == 512
        assert math.isclose(sum(d.noisy_probabilities.values()), 1.0, abs_tol=1e-9)

    summary = parse_diagnostic_summary(diagnostics)
    assert set(summary.keys()) == {"prep_zero", "prep_one", "prep_plus", "bell_pair"}
    assert summary["bell_pair"]["physical_qubits"] == list(pair)

    # Disconnected physical pair must raise ValueError.
    with pytest.raises(ValueError, match="not connected"):
        run_diagnostic_validation(bundle, snapshot, shots=128, physical_pair=(0, 1))


def test_error_handling_for_unavailable_and_retired_backends() -> None:
    with pytest.raises(ValueError, match="retired"):
        retrieve_ibm_backend("ibm_marrakesh")

    with pytest.raises(TypeError, match="BackendV2"):
        extract_calibration_snapshot(SimpleNamespace(name="not_a_backend"))  # type: ignore[arg-type]

    no_target_backend = GenericBackendV2(num_qubits=2)
    no_target_backend._target = None  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="no target"):
        extract_calibration_snapshot(no_target_backend)

    # Zero-noise BackendV2 should trigger RuntimeError in build_backend_noise_model.
    ideal_like = GenericBackendV2(
        num_qubits=2,
        noise_info=False,
    )
    with pytest.raises(RuntimeError, match="ideal"):
        build_backend_noise_model(ideal_like)

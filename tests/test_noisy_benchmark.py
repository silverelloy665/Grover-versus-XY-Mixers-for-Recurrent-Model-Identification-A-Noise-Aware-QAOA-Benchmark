"""Offline unit and regression tests for CP-09 noisy QAOA benchmarking."""

from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.transpiler import CouplingMap

from qaoa_model_selection.circuits.qaoa import build_qaoa_circuit
from qaoa_model_selection.dynamics import generate_switching_duffing_benchmark
from qaoa_model_selection.encodings import (
    BinaryGroverEncoding,
    DomainWallEncoding,
    OneHotEncoding,
)
from qaoa_model_selection.optimisation import solve_dynamic_programming
from qaoa_model_selection.simulation.noise_model import (
    audit_transpiled_gate_calibration,
    compute_noise_model_sha256,
    extract_calibration_snapshot,
    reconstruct_frozen_backend_and_noise_model,
    select_connected_prefix_subgraph,
)
from qaoa_model_selection.simulation.noisy_benchmark import (
    compile_qaoa_circuit_for_backend,
    compute_ideal_vs_noisy_paired_comparison,
    decode_bitstring_to_labels,
    evaluate_counts_metrics,
    run_finite_shot_repetitions,
    validate_compiled_circuit_equivalence,
)
from qaoa_model_selection.simulation.statevector import evaluate_qaoa_statevector

REPO_ROOT = Path(__file__).resolve().parents[1]
FROZEN_SNAPSHOT = REPO_ROOT / "configs/backend_snapshots/ibm_fez_calibration_20261218T061346Z.json"
FROZEN_MANIFEST = REPO_ROOT / "configs/backend_snapshots/ibm_fez_noise_manifest_20261218T061346Z.json"


def _make_line_backend(num_qubits: int = 12, seed: int = 42) -> GenericBackendV2:
    edges = []
    for i in range(num_qubits - 1):
        edges.append([i, i + 1])
        edges.append([i + 1, i])
    return GenericBackendV2(
        num_qubits=num_qubits,
        coupling_map=CouplingMap(edges),
        basis_gates=["cz", "id", "rz", "sx", "x"],
        seed=seed,
    )


def test_frozen_snapshot_offline_reconstruction_matches_cp08_manifest() -> None:
    if not FROZEN_SNAPSHOT.exists() or not FROZEN_MANIFEST.exists():
        pytest.skip("Frozen CP-08 snapshot/manifest files not present.")

    fb, bundle, snapshot, noise_sha = reconstruct_frozen_backend_and_noise_model(
        FROZEN_SNAPSHOT,
        manifest_path=FROZEN_MANIFEST,
        simulation_method="density_matrix",
    )
    assert snapshot["snapshot_sha256"] == (
        "e7396ed44fa11547bc3ed06cb4c621409daf2af4ac2d228a3f6b6599055c394d"
    )
    assert fb.num_qubits == 156
    assert bundle.inspection["total_error_entries"] == 1912
    assert bundle.inspection["one_qubit_quantum_error_entries"] == 1404
    assert bundle.inspection["two_qubit_quantum_error_entries"] == 352
    assert bundle.inspection["readout_error_entries"] == 156
    assert bundle.inspection["has_thermal_relaxation"] is True
    assert len(noise_sha) == 64

    # Deterministic hash check across independent reconstructions.
    assert noise_sha == compute_noise_model_sha256(bundle.noise_model)

    # Prefix subgraph selection on frozen topology avoids qubit 72 (missing T2).
    prefix = select_connected_prefix_subgraph(snapshot, max_qubits=10, start_qubit=0)
    assert len(prefix) == 10
    assert len(set(prefix)) == 10
    assert 72 not in prefix
    for q in prefix:
        assert snapshot["qubits"][q]["t1_seconds"] is not None
        assert snapshot["qubits"][q]["t2_seconds"] is not None
        assert snapshot["qubits"][q]["readout_error"] is not None


def test_connected_prefix_selection_and_missing_calibration_handling() -> None:
    backend = _make_line_backend(num_qubits=6, seed=9)
    snap = extract_calibration_snapshot(backend)
    # Mark qubit 2 missing readout error; line 0-1-2-3-4-5 cannot reach 4 qubits from 0.
    snap_missing = copy.deepcopy(snap)
    snap_missing["qubits"][2]["readout_error"] = None

    prefix_from_3 = select_connected_prefix_subgraph(
        snap_missing, max_qubits=3, start_qubit=3, require_calibrated_qubits=True
    )
    assert prefix_from_3 == (3, 4, 5)

    with pytest.raises(ValueError, match="Could not find 4 connected calibrated qubits"):
        select_connected_prefix_subgraph(
            snap_missing, max_qubits=4, start_qubit=0, require_calibrated_qubits=True
        )


def test_compiled_circuit_validation_gate_and_bit_order_decoding() -> None:
    backend = _make_line_backend(num_qubits=10, seed=42)
    snap = extract_calibration_snapshot(backend)
    ds = generate_switching_duffing_benchmark()
    raw_costs = ds.cost_result.raw_costs
    gamma_s = 0.05

    prefix = select_connected_prefix_subgraph(
        snap, max_qubits=10, start_qubit=0, require_calibrated_qubits=False
    )

    for enc, gammas, betas in (
        (OneHotEncoding(), [0.10], [0.40]),
        (DomainWallEncoding(), [0.10], [0.40]),
        (BinaryGroverEncoding(), [0.12], [0.80]),
    ):
        art = build_qaoa_circuit(enc, raw_costs, gamma_s, gammas, betas)
        sv_ref = evaluate_qaoa_statevector(art)
        compiled_art = compile_qaoa_circuit_for_backend(
            art,
            backend=backend,
            physical_qubits_prefix=prefix[: enc.qubits_per_window * 2],
            snapshot=snap,
            optimization_level=1,
            seed_transpiler=42,
        )
        # On a 1D line, multi-qubit encodings require SWAP routing; gate must still pass.
        gate_res = validate_compiled_circuit_equivalence(
            compiled_art, enc, sv_ref, num_windows=2, atol=1e-10
        )
        assert gate_res["passed"] is True
        assert gate_res["max_feasible_probability_diff"] < 1e-10
        assert gate_res["compiled_invalid_probability"] < 1e-10


def test_calibration_audit_detects_missing_gate_error() -> None:
    backend = _make_line_backend(num_qubits=4, seed=42)
    snap = extract_calibration_snapshot(backend)
    qc = QuantumCircuit(2, 2)
    qc.sx(0)
    qc.cz(0, 1)
    qc.measure([0, 1], [0, 1])

    clean_audit = audit_transpiled_gate_calibration(qc, snap)
    assert clean_audit["all_used_instructions_covered"] is True

    broken_snap = copy.deepcopy(snap)
    for g in broken_snap["gates"]:
        if g["gate"] == "cz" and g["qubits"] == [0, 1]:
            g["error"] = None
    bad_audit = audit_transpiled_gate_calibration(qc, broken_snap)
    assert bad_audit["all_used_instructions_covered"] is False
    assert len(bad_audit["uncalibrated_instructions"]) == 1


def test_decode_bitstrings_invalid_and_conditional_objective_metrics() -> None:
    ds = generate_switching_duffing_benchmark()
    raw_costs = ds.cost_result.raw_costs
    gamma_s = 0.05
    enc = BinaryGroverEncoding()
    dp_ref = solve_dynamic_programming(
        raw_costs,
        switching_penalty=gamma_s,
        candidate_labels=ds.cost_result.candidate_labels,
    )
    opt_labels = dp_ref.best_labels
    assert opt_labels == ("B", "D")
    runner_up_labels = ("B", "E")

    # BinaryGrover: B=001, D=011 => w0=001 (bits 0..2), w1=011 (bits 3..5) => bitstring "011001"
    # Invalid codeword example: w0=111, w1=000 => "000111"
    assert decode_bitstring_to_labels("011001", enc, num_windows=2) == ("B", "D")
    assert decode_bitstring_to_labels("100001", enc, num_windows=2) == ("B", "E")
    assert decode_bitstring_to_labels("000111", enc, num_windows=2) is None

    ideal_probs = {
        (a, b): 0.0
        for a in enc.candidate_labels
        for b in enc.candidate_labels
    }
    ideal_probs[("B", "D")] = 1.0

    counts = {
        "011001": 60,  # (B, D) optimal
        "100001": 20,  # (B, E) runner-up
        "000111": 20,  # invalid
    }
    metrics = evaluate_counts_metrics(
        counts=counts,
        encoding=enc,
        cost_matrix=raw_costs,
        switching_penalty=gamma_s,
        ideal_feasible_distribution=ideal_probs,
        optimal_labels=opt_labels,
        runner_up_labels=runner_up_labels,
        classical_min_cost=dp_ref.min_cost,
    )
    assert metrics["total_shots"] == 100
    assert metrics["feasible_shots"] == 80
    assert metrics["invalid_shots"] == 20
    assert math.isclose(metrics["feasible_probability"], 0.8)
    assert math.isclose(metrics["invalid_probability"], 0.2)
    assert math.isclose(metrics["optimal_probability"], 0.6)
    assert math.isclose(metrics["runner_up_probability"], 0.2)

    # Conditional expected cost = 0.75 * C(B,D) + 0.25 * C(B,E).
    c_bd = dp_ref.min_cost
    c_be = float(raw_costs[0, 1] + raw_costs[1, 4] + gamma_s)
    expected_cond = 0.75 * c_bd + 0.25 * c_be
    assert math.isclose(metrics["conditional_expected_cost"], expected_cond, rel_tol=1e-12)
    assert math.isclose(metrics["conditional_optimality_gap"], expected_cond - c_bd, rel_tol=1e-12)
    assert math.isclose(metrics["tvd_full_vs_ideal_statevector"], 0.4, rel_tol=1e-12)
    assert math.isclose(metrics["tvd_conditional_feasible_vs_ideal_statevector"], 0.25, rel_tol=1e-12)


def test_repetitions_aggregation_ci_and_reproducibility() -> None:
    from qiskit_aer import AerSimulator
    from qaoa_model_selection.simulation.noise_model import build_backend_noise_model

    backend = _make_line_backend(num_qubits=6, seed=42)
    snap = extract_calibration_snapshot(backend)
    bundle = build_backend_noise_model(backend, simulation_method="density_matrix")
    ideal_sim = AerSimulator(method="density_matrix")

    ds = generate_switching_duffing_benchmark()
    raw_costs = ds.cost_result.raw_costs
    gamma_s = 0.05
    enc = BinaryGroverEncoding()
    art = build_qaoa_circuit(enc, raw_costs, gamma_s, [0.15], [0.8])
    sv_ref = evaluate_qaoa_statevector(art)

    prefix = select_connected_prefix_subgraph(
        snap, max_qubits=6, start_qubit=0, require_calibrated_qubits=False
    )
    compiled = compile_qaoa_circuit_for_backend(
        art, backend=backend, physical_qubits_prefix=prefix, snapshot=snap
    )

    common_kwargs = dict(
        encoding=enc,
        cost_matrix=raw_costs,
        switching_penalty=gamma_s,
        ideal_sv_result=sv_ref,
        optimal_labels=("B", "D"),
        runner_up_labels=("B", "E"),
        shots=256,
        seed_schedule=(10, 11, 12),
    )

    id_run = run_finite_shot_repetitions(compiled, ideal_sim, condition="ideal", **common_kwargs)
    no_run_1 = run_finite_shot_repetitions(
        compiled, bundle.simulator, condition="noisy", **common_kwargs
    )
    no_run_2 = run_finite_shot_repetitions(
        compiled, bundle.simulator, condition="noisy", **common_kwargs
    )

    assert id_run["aggregates"]["invalid_probability"]["mean"] == 0.0
    assert no_run_1["aggregates"]["invalid_probability"]["mean"] > 0.0
    assert no_run_1["repetitions"] == no_run_2["repetitions"]
    assert no_run_1["aer_execution_metadata"]["active_simulated_qubits"] == 6

    ci_hw = no_run_1["aggregates"]["conditional_expected_cost"]["ci95_halfwidth"]
    sem = no_run_1["aggregates"]["conditional_expected_cost"]["sem"]
    # For N=3 (df=2), t_{0.975, 2} ~ 4.30265
    assert math.isclose(ci_hw, 4.302652729911275 * sem, rel_tol=1e-9)

    paired = compute_ideal_vs_noisy_paired_comparison(id_run, no_run_1)
    assert paired["tvd_pooled_noisy_vs_ideal_finite_shot"] > 0.0

"""Tests for equivalent QAOA cost-layer circuits across all three encodings."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from qiskit.quantum_info import Operator, Statevector

from qaoa_model_selection.circuits import (
    build_cost_layer,
    measure_cost_layer_resources,
)
from qaoa_model_selection.dynamics import generate_switching_duffing_benchmark
from qaoa_model_selection.encodings import (
    BinaryGroverEncoding,
    DomainWallEncoding,
    OneHotEncoding,
    joint_codewords_to_qiskit_index,
)
from qaoa_model_selection.optimisation import evaluate_objective


ENCODINGS = [
    OneHotEncoding(),
    DomainWallEncoding(),
    BinaryGroverEncoding(),
]
ANGLES = [0.1, 0.37, 0.8]


@pytest.fixture(scope="module")
def cp01_raw_costs() -> tuple[np.ndarray, tuple[str, ...]]:
    """Regenerate the live CP-01 raw reconstruction matrix without hardcoding."""
    dataset = generate_switching_duffing_benchmark()
    return dataset.cost_result.raw_costs, dataset.cost_result.candidate_labels


@pytest.mark.parametrize("encoding", ENCODINGS, ids=lambda e: e.name)
@pytest.mark.parametrize("theta", ANGLES)
def test_all_25_feasible_phases_and_energies_match_classical_objective(
    encoding,
    theta: float,
    cp01_raw_costs: tuple[np.ndarray, tuple[str, ...]],
) -> None:
    """Checks 1-4, 6-8: Exact energies, relative phases, diagonal preservation, unitarity."""
    raw_costs, labels = cp01_raw_costs
    gamma_s = 0.05

    artifact = build_cost_layer(
        encoding=encoding,
        cost_matrix=raw_costs,
        switching_penalty=gamma_s,
        theta_qaoa=theta,
    )
    circuit = artifact.circuit
    assert "measure" not in circuit.count_ops()

    # Check 4: Unitarity and Check 3: Purely diagonal in computational basis.
    u_mat = Operator(circuit).data
    dim = 1 << circuit.num_qubits
    np.testing.assert_allclose(u_mat.conj().T @ u_mat, np.eye(dim), atol=1e-12)
    diag = np.diag(u_mat)
    np.testing.assert_allclose(u_mat, np.diag(diag), atol=1e-12)

    # Verify all 25 feasible pairs (i, j) against exact classical C(i, j).
    ref_idx = joint_codewords_to_qiskit_index(encoding.encode_sequence(("B", "D")))
    ref_classical = evaluate_objective(
        raw_costs, (1, 3), switching_penalty=gamma_s, candidate_labels=labels
    ).total_cost
    ref_phase = diag[ref_idx]

    for i, j in itertools.product(range(5), repeat=2):
        seq_labels = (labels[i], labels[j])
        joint_idx = joint_codewords_to_qiskit_index(encoding.encode_sequence(seq_labels))
        classical_cost = evaluate_objective(
            raw_costs, (i, j), switching_penalty=gamma_s, candidate_labels=labels
        ).total_cost

        # Evolve computational basis ket |i, j> directly.
        ket = np.zeros(dim, dtype=np.complex128)
        ket[joint_idx] = 1.0
        sv_out = Statevector(ket).evolve(circuit)
        assert float(np.abs(sv_out.data[joint_idx]) ** 2) == pytest.approx(1.0, abs=1e-12)

        # Check exact phase including documented omitted global-phase offset.
        shifted_amp = np.exp(-1j * theta * artifact.omitted_global_phase_energy) * sv_out.data[joint_idx]
        expected_amp = np.exp(-1j * theta * classical_cost)
        assert shifted_amp == pytest.approx(expected_amp, abs=1e-11)

        # Check 2: Encoding-independent relative phase relative to reference |B, D>.
        rel_circuit = sv_out.data[joint_idx] / ref_phase
        rel_expected = np.exp(-1j * theta * (classical_cost - ref_classical))
        assert rel_circuit == pytest.approx(rel_expected, abs=1e-11)

        # Checks 6 & 7: Extract implied effective energy difference vs (0, 0).
        idx_00 = joint_codewords_to_qiskit_index(encoding.encode_sequence(("A", "A")))
        cost_00 = evaluate_objective(raw_costs, (0, 0), switching_penalty=gamma_s).total_cost
        rel_angle = np.angle(sv_out.data[joint_idx] / diag[idx_00])
        expected_rel_angle = np.angle(np.exp(-1j * theta * (classical_cost - cost_00)))
        assert rel_angle == pytest.approx(expected_rel_angle, abs=1e-11)


@pytest.mark.parametrize("encoding", ENCODINGS, ids=lambda e: e.name)
def test_zero_switching_penalty_produces_data_only_phases(
    encoding,
    cp01_raw_costs: tuple[np.ndarray, tuple[str, ...]],
) -> None:
    """Check 5: gamma_switch = 0 yields data-only phases and no switching contribution."""
    raw_costs, labels = cp01_raw_costs
    theta = 0.37

    art_zero = build_cost_layer(
        encoding=encoding,
        cost_matrix=raw_costs,
        switching_penalty=0.0,
        theta_qaoa=theta,
    )
    art_nonzero = build_cost_layer(
        encoding=encoding,
        cost_matrix=raw_costs,
        switching_penalty=0.05,
        theta_qaoa=theta,
    )

    diag_zero = np.diag(Operator(art_zero.circuit).data)
    diag_nonzero = np.diag(Operator(art_nonzero.circuit).data)

    # At gamma_s = 0, (i, j) and (i, i) differ purely by D[1, j] - D[1, i].
    for i, j in itertools.product(range(5), repeat=2):
        idx_ij = joint_codewords_to_qiskit_index(
            encoding.encode_sequence((labels[i], labels[j]))
        )
        idx_ii = joint_codewords_to_qiskit_index(
            encoding.encode_sequence((labels[i], labels[i]))
        )

        # With gamma_s = 0, relative phase between (i, j) and (i, i) is purely data-only.
        rel_zero = diag_zero[idx_ij] / diag_zero[idx_ii]
        expected_data = np.exp(-1j * theta * (raw_costs[1, j] - raw_costs[1, i]))
        assert rel_zero == pytest.approx(expected_data, abs=1e-11)

        # With gamma_s = 0.05, unequal pairs (i != j) carry extra e^{-i * theta * 0.05}.
        rel_nonzero = diag_nonzero[idx_ij] / diag_nonzero[idx_ii]
        expected_switch = (
            expected_data if i == j else expected_data * np.exp(-1j * theta * 0.05)
        )
        assert rel_nonzero == pytest.approx(expected_switch, abs=1e-11)


@pytest.mark.parametrize("encoding", ENCODINGS, ids=lambda e: e.name)
def test_three_window_cost_layer_generalization_and_metrics(encoding) -> None:
    """Verify L=3 multi-window cost layers and consistent fixed-basis resource metrics."""
    rng = np.random.default_rng(123)
    d_mat = rng.uniform(0.1, 1.5, size=(3, 5))
    gamma_s = 0.2
    theta = 0.37

    artifact = build_cost_layer(encoding, d_mat, switching_penalty=gamma_s, theta_qaoa=theta)
    metrics = measure_cost_layer_resources(artifact, basis_gates=("u", "cx"))

    assert metrics.encoding_name == encoding.name
    assert metrics.logical_qubits == 3 * encoding.qubits_per_window
    assert metrics.decomposed_basis == ("u", "cx")
    assert metrics.optimization_level == 0
    assert metrics.decomposed_two_qubit_gate_count == metrics.decomposed_cnot_count
    assert metrics.decomposed_depth > 0

    # Sample 15 feasible 3-window assignments via Statevector (avoids 2^15x2^15 Operator).
    dim = 1 << artifact.circuit.num_qubits
    for combo in list(itertools.product(range(5), repeat=3))[::9]:
        seq = tuple(encoding.candidate_labels[idx] for idx in combo)
        joint_idx = joint_codewords_to_qiskit_index(encoding.encode_sequence(seq))
        classical = evaluate_objective(d_mat, combo, switching_penalty=gamma_s).total_cost
        ket = np.zeros(dim, dtype=np.complex128)
        ket[joint_idx] = 1.0
        sv_out = Statevector(ket).evolve(artifact.circuit)
        shifted = np.exp(-1j * theta * artifact.omitted_global_phase_energy) * sv_out.data[joint_idx]
        assert shifted == pytest.approx(np.exp(-1j * theta * classical), abs=1e-11)

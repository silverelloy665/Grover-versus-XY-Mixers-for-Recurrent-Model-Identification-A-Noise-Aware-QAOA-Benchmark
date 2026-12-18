"""Tests for switching-cost interactions and the 64-state binary XOR oracle."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.quantum_info import Operator, Statevector

from qaoa_model_selection.circuits import (
    apply_domain_wall_switching_interaction,
    apply_one_hot_switching_interaction,
    build_binary_switching_oracle_circuit,
)
from qaoa_model_selection.encodings import (
    DomainWallEncoding,
    OneHotEncoding,
    joint_codewords_to_qiskit_index,
)


@pytest.mark.parametrize("theta", [0.1, 0.37, 0.8])
def test_binary_xor_oracle_all_64_pairs(theta: float) -> None:
    """Verify binary XOR equality oracle on all 64 pairs including invalid states."""
    gamma_s = 0.05
    oracle = build_binary_switching_oracle_circuit(
        switching_penalty=gamma_s,
        theta_qaoa=theta,
        num_qubits_per_window=3,
    )
    assert "measure" not in oracle.count_ops()

    op_matrix = Operator(oracle).data
    assert op_matrix.shape == (64, 64)
    np.testing.assert_allclose(op_matrix.conj().T @ op_matrix, np.eye(64), atol=1e-12)

    # Purely diagonal in computational basis (input bitstrings preserved).
    diag = np.diag(op_matrix)
    np.testing.assert_allclose(op_matrix, np.diag(diag), atol=1e-12)

    # Verify all 64 computational basis pairs (x0, x1) in {0..7}^2.
    for x0, x1 in itertools.product(range(8), repeat=2):
        joint_idx = x0 + (x1 << 3)
        basis_in = np.zeros(64, dtype=np.complex128)
        basis_in[joint_idx] = 1.0
        sv_out = Statevector(basis_in).evolve(oracle)

        # Output must remain on the exact same basis index.
        probs = np.abs(sv_out.data) ** 2
        assert probs[joint_idx] == pytest.approx(1.0, abs=1e-12)

        expected_oracle_phase = np.exp(1j * theta * gamma_s) if x0 == x1 else 1.0 + 0.0j
        assert sv_out.data[joint_idx] == pytest.approx(expected_oracle_phase, abs=1e-12)

        # Including global phase e^{-i * theta * gamma_s}: implements e^{-i*theta*gamma_s*1(x0 != x1)}.
        with_global = np.exp(-1j * theta * gamma_s) * sv_out.data[joint_idx]
        expected_switching = 1.0 + 0.0j if x0 == x1 else np.exp(-1j * theta * gamma_s)
        assert with_global == pytest.approx(expected_switching, abs=1e-12)


@pytest.mark.parametrize("theta", [0.1, 0.37, 0.8])
def test_one_hot_and_domain_wall_switching_interactions(theta: float) -> None:
    """Verify exact switching phases on all 25 feasible pairs for one-hot and domain-wall."""
    gamma_s = 0.05

    # One-hot: phase e^{+i * theta * gamma_s} when equal, 1 when unequal.
    oh_enc = OneHotEncoding()
    r0_oh = QuantumRegister(5, "w0")
    r1_oh = QuantumRegister(5, "w1")
    qc_oh = QuantumCircuit(r0_oh, r1_oh)
    apply_one_hot_switching_interaction(qc_oh, r0_oh, r1_oh, gamma_s, theta)
    sv_diag_oh = np.diag(Operator(qc_oh).data)

    for m0, m1 in itertools.product(oh_enc.candidate_labels, repeat=2):
        idx = joint_codewords_to_qiskit_index(oh_enc.encode_sequence((m0, m1)))
        expected = np.exp(1j * theta * gamma_s) if m0 == m1 else 1.0 + 0.0j
        assert sv_diag_oh[idx] == pytest.approx(expected, abs=1e-12)

    # Domain-wall: phase 1 when equal, e^{-i * theta * gamma_s} when unequal.
    dw_enc = DomainWallEncoding()
    r0_dw = QuantumRegister(4, "w0")
    r1_dw = QuantumRegister(4, "w1")
    qc_dw = QuantumCircuit(r0_dw, r1_dw)
    apply_domain_wall_switching_interaction(qc_dw, r0_dw, r1_dw, gamma_s, theta)
    sv_diag_dw = np.diag(Operator(qc_dw).data)

    for m0, m1 in itertools.product(dw_enc.candidate_labels, repeat=2):
        idx = joint_codewords_to_qiskit_index(dw_enc.encode_sequence((m0, m1)))
        expected = 1.0 + 0.0j if m0 == m1 else np.exp(-1j * theta * gamma_s)
        assert sv_diag_dw[idx] == pytest.approx(expected, abs=1e-12)


def test_zero_switching_penalty_emits_no_switching_gates() -> None:
    """Test 5: Zero switching penalty produces exact identity and zero gates."""
    oracle_zero = build_binary_switching_oracle_circuit(
        switching_penalty=0.0,
        theta_qaoa=0.37,
    )
    assert len(oracle_zero.data) == 0
    np.testing.assert_allclose(Operator(oracle_zero).data, np.eye(64), atol=1e-12)


def test_switching_oracle_invalid_inputs() -> None:
    """Reject mismatched registers, negative penalty, or non-finite parameters."""
    r_a = QuantumRegister(3, "a")
    r_b = QuantumRegister(4, "b")
    qc = QuantumCircuit(r_a, r_b)
    with pytest.raises(ValueError, match="identical non-zero length"):
        apply_one_hot_switching_interaction(qc, r_a, r_b, 0.05, 0.3)

    with pytest.raises(ValueError, match="switching_penalty"):
        build_binary_switching_oracle_circuit(-0.01, 0.3)
    with pytest.raises(ValueError, match="theta_qaoa"):
        build_binary_switching_oracle_circuit(0.05, np.nan)

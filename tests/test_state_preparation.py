"""Tests for unitary initial-state preparation, support, and inverses."""

from __future__ import annotations

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector

from qaoa_model_selection.circuits import (
    prepare_binary_initial_state,
    prepare_domain_wall_initial_state,
    prepare_one_hot_initial_state,
)


PREPARERS = [
    ("one_hot", prepare_one_hot_initial_state),
    ("domain_wall", prepare_domain_wall_initial_state),
    ("binary_grover", prepare_binary_initial_state),
]


@pytest.mark.parametrize(("name", "preparer"), PREPARERS)
def test_single_window_normalization_and_feasible_support(name: str, preparer) -> None:
    """Tests C & D: Unit norm, 5 feasible states at 1/5 probability, zero invalid weight."""
    artifact = preparer(num_windows=1)
    assert artifact.encoding.name == name

    # Confirm strictly unitary preparation (no reset or measurement instructions).
    ops = set(artifact.circuit.count_ops().keys())
    assert "reset" not in ops
    assert "measure" not in ops

    sv = Statevector.from_instruction(artifact.circuit)
    probs = np.abs(sv.data) ** 2

    # Test C: normalization
    assert float(np.sum(probs)) == pytest.approx(1.0, abs=1e-12)
    assert float(np.vdot(sv.data, sv.data).real) == pytest.approx(1.0, abs=1e-12)

    # Test D: feasible support
    valid_indices = set(artifact.encoding.valid_indices())
    assert len(valid_indices) == 5

    nonzero_indices = {i for i, p in enumerate(probs) if p > 1e-12}
    assert nonzero_indices == valid_indices

    for idx in valid_indices:
        assert probs[idx] == pytest.approx(0.2, abs=1e-12)
        assert sv.data[idx].real == pytest.approx(1.0 / np.sqrt(5.0), abs=1e-12)
        assert abs(sv.data[idx].imag) < 1e-12

    for idx in range(probs.size):
        if idx not in valid_indices:
            assert probs[idx] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize(("_name", "preparer"), PREPARERS)
def test_two_window_preparation_support_and_uniformity(
    _name: str,
    preparer,
) -> None:
    """Test E: Two-window tensor product has 25 feasible states each with prob 1/25."""
    artifact = preparer(num_windows=2)
    sv = Statevector.from_instruction(artifact.circuit)
    probs = np.abs(sv.data) ** 2

    assert float(np.sum(probs)) == pytest.approx(1.0, abs=1e-12)

    feasible_joint = set(artifact.encoding.joint_feasible_indices(num_windows=2))
    assert len(feasible_joint) == 25

    nonzero_indices = {i for i, p in enumerate(probs) if p > 1e-12}
    assert nonzero_indices == feasible_joint

    for idx in feasible_joint:
        assert probs[idx] == pytest.approx(1.0 / 25.0, abs=1e-12)

    invalid_prob_sum = sum(
        float(probs[i]) for i in range(probs.size) if i not in feasible_joint
    )
    assert invalid_prob_sum == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize(("_name", "preparer"), PREPARERS)
def test_unitary_inverse_and_zero_state_roundtrip(
    _name: str,
    preparer,
) -> None:
    """Test F: Verify U^dagger U = I and U^dagger U |0> = |0> for every U."""
    artifact = preparer(num_windows=1)
    n = artifact.encoding.qubits_per_window
    dim = 1 << n

    u_op = Operator(artifact.single_window_unitary).data
    u_dg_op = Operator(artifact.single_window_inverse).data

    # Matrix unitarity: U^dagger U = I and U_inv @ U = I.
    np.testing.assert_allclose(u_op.conj().T @ u_op, np.eye(dim), atol=1e-12)
    np.testing.assert_allclose(u_dg_op @ u_op, np.eye(dim), atol=1e-12)

    # Circuit round-trip on |0...0>.
    rt_circuit = QuantumCircuit(n)
    rt_circuit.append(artifact.single_window_unitary, range(n))
    rt_circuit.append(artifact.single_window_inverse, range(n))

    rt_sv = Statevector.from_instruction(rt_circuit)
    expected_zero = np.zeros(dim, dtype=np.complex128)
    expected_zero[0] = 1.0
    np.testing.assert_allclose(rt_sv.data, expected_zero, atol=1e-12)

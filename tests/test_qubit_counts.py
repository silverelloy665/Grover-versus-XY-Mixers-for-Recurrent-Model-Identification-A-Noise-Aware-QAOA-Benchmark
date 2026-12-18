"""Tests for logical qubit counts and preparation resource metrics."""

from __future__ import annotations

import pytest

from qaoa_model_selection.circuits import (
    measure_preparation_resources,
    prepare_binary_initial_state,
    prepare_domain_wall_initial_state,
    prepare_one_hot_initial_state,
)


EXPECTED_QUBIT_COUNTS = [
    ("one_hot", prepare_one_hot_initial_state, 5, 10),
    ("domain_wall", prepare_domain_wall_initial_state, 4, 8),
    ("binary_grover", prepare_binary_initial_state, 3, 6),
]


@pytest.mark.parametrize(
    ("name", "preparer", "one_win_qubits", "two_win_qubits"),
    EXPECTED_QUBIT_COUNTS,
)
def test_logical_qubit_counts(
    name: str,
    preparer,
    one_win_qubits: int,
    two_win_qubits: int,
) -> None:
    """Test G: Exact qubit counts (5/10, 4/8, 3/6) with no ancilla or activation bits."""
    art_1 = preparer(num_windows=1)
    art_2 = preparer(num_windows=2)

    assert art_1.encoding.name == name
    assert art_1.encoding.qubits_per_window == one_win_qubits
    assert art_1.circuit.num_qubits == one_win_qubits
    assert art_2.circuit.num_qubits == two_win_qubits

    metrics_1 = measure_preparation_resources(art_1)
    metrics_2 = measure_preparation_resources(art_2)

    assert metrics_1.logical_qubits == one_win_qubits
    assert metrics_2.logical_qubits == two_win_qubits
    assert metrics_1.depth_before_transpilation == 1
    assert metrics_2.depth_before_transpilation == 1
    assert metrics_1.decomposed_depth > 0
    assert metrics_2.two_qubit_gate_count == 2 * metrics_1.two_qubit_gate_count
    assert metrics_1.method == "qiskit.circuit.library.StatePreparation"

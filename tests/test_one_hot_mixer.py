"""Tests for the one-hot XY path mixer."""

from __future__ import annotations

import numpy as np
import pytest
from qiskit.quantum_info import Operator

from qaoa_model_selection.circuits import (
    build_one_hot_xy_mixer,
    exact_hamiltonian_evolution,
    path_graph_hamiltonian_matrix,
)
from qaoa_model_selection.encodings import OneHotEncoding


BETAS = [0.0, 0.1, 0.25, 0.5, 1.0]


@pytest.mark.parametrize("beta", BETAS)
def test_one_hot_xy_mixer_unitarity_and_subspace_invariance(beta: float) -> None:
    """Tests A, B, G, I: Unitarity, zero leakage, and beta=0 identity."""
    enc = OneHotEncoding()
    art = build_one_hot_xy_mixer(enc, beta=beta, num_windows=1)
    assert "measure" not in art.circuit.count_ops()
    assert "reset" not in art.circuit.count_ops()

    u_mat = Operator(art.circuit).data
    assert u_mat.shape == (32, 32)
    np.testing.assert_allclose(u_mat.conj().T @ u_mat, np.eye(32), atol=1e-12)

    if beta == 0.0:
        assert len(art.circuit.data) == 0
        np.testing.assert_allclose(u_mat, np.eye(32), atol=1e-12)

    valid_idx = list(enc.valid_indices())
    invalid_idx = [i for i in range(32) if i not in valid_idx]
    leakage = float(np.max(np.abs(u_mat[np.ix_(invalid_idx, valid_idx)])))
    assert leakage < 1e-12


def test_one_hot_xy_mixer_against_exact_path_hamiltonian() -> None:
    """Test E: Compare even-odd product formula against exact exp(-i*beta*H_path)."""
    enc = OneHotEncoding()
    valid_idx = list(enc.valid_indices())
    h_path = path_graph_hamiltonian_matrix(num_models=5)

    prev_err = -1.0
    for beta in (0.1, 0.25, 0.5, 1.0):
        u_exact = exact_hamiltonian_evolution(h_path, beta)
        art_1 = build_one_hot_xy_mixer(enc, beta=beta, num_windows=1, trotter_steps=1)
        u_circ_1 = Operator(art_1.circuit).data[np.ix_(valid_idx, valid_idx)]
        err_1 = float(np.linalg.norm(u_circ_1 - u_exact, ord=2))

        # Product-formula error is nonzero for non-commuting edges at beta > 0 and grows with beta.
        assert err_1 > 0.0
        assert err_1 > prev_err
        prev_err = err_1

        # Higher Trotter step count reduces approximation error.
        art_4 = build_one_hot_xy_mixer(enc, beta=beta, num_windows=1, trotter_steps=4)
        u_circ_4 = Operator(art_4.circuit).data[np.ix_(valid_idx, valid_idx)]
        err_4 = float(np.linalg.norm(u_circ_4 - u_exact, ord=2))
        assert err_4 < err_1


def test_one_hot_xy_mixer_connects_all_five_models() -> None:
    """Verify adjacent coupling and full path connectivity across A-B-C-D-E."""
    enc = OneHotEncoding()
    valid_idx = list(enc.valid_indices())
    art = build_one_hot_xy_mixer(enc, beta=0.35, num_windows=1)
    u_sub = Operator(art.circuit).data[np.ix_(valid_idx, valid_idx)]
    # Every adjacent path edge (j, j+1) has direct nonzero transition amplitude.
    for j in range(4):
        assert abs(u_sub[j, j + 1]) > 1e-6
        assert abs(u_sub[j + 1, j]) > 1e-6
    # Three even-odd sweeps suffice to couple all pairs on the 5-node path.
    assert np.all(np.abs(np.linalg.matrix_power(u_sub, 3)) > 1e-6)

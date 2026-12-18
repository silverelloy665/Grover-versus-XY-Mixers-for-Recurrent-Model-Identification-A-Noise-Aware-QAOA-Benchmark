"""Tests for the binary rank-one Grover-style mixer."""

from __future__ import annotations

import numpy as np
import pytest
from qiskit.quantum_info import Operator

from qaoa_model_selection.circuits import (
    binary_grover_hamiltonian_matrix,
    build_binary_grover_mixer,
    exact_hamiltonian_evolution,
    prepare_binary_initial_state,
)
from qaoa_model_selection.encodings import BinaryGroverEncoding


BETAS = [0.0, 0.1, 0.25, 0.5, 1.0]


@pytest.mark.parametrize("beta", BETAS)
def test_binary_grover_mixer_exact_projector_equivalence(beta: float) -> None:
    """Tests A, B, D, G, I: Unitarity, exact rank-1 projector match, zero leakage."""
    enc = BinaryGroverEncoding()
    prep = prepare_binary_initial_state(num_windows=1, encoding=enc)
    art = build_binary_grover_mixer(
        enc, beta=beta, num_windows=1, preparation_artifact=prep
    )
    assert "measure" not in art.circuit.count_ops()
    assert "reset" not in art.circuit.count_ops()

    u_mat = Operator(art.circuit).data
    assert u_mat.shape == (8, 8)
    np.testing.assert_allclose(u_mat.conj().T @ u_mat, np.eye(8), atol=1e-12)

    h_grover = binary_grover_hamiltonian_matrix(enc)
    u_expected = exact_hamiltonian_evolution(h_grover, beta)
    np.testing.assert_allclose(u_mat, u_expected, atol=1e-12)

    if beta == 0.0:
        assert len(art.circuit.data) == 0
        np.testing.assert_allclose(u_mat, np.eye(8), atol=1e-12)

    valid_idx = list(enc.valid_indices())
    invalid_idx = [i for i in range(8) if i not in valid_idx]
    assert np.max(np.abs(u_mat[np.ix_(invalid_idx, valid_idx)])) < 1e-12

    # Invalid states (101, 110, 111) are orthogonal to |s_5> and receive phase 1.
    np.testing.assert_allclose(
        u_mat[np.ix_(invalid_idx, invalid_idx)], np.eye(3), atol=1e-12
    )


def test_binary_grover_mixer_is_beta_dependent_not_fixed_grover_step() -> None:
    """Confirm rank-1 mixer varies continuously with beta and fixes |s_5> up to phase."""
    enc = BinaryGroverEncoding()
    s5 = enc.uniform_feasible_amplitudes()

    art_small = build_binary_grover_mixer(enc, beta=0.1, num_windows=1)
    art_large = build_binary_grover_mixer(enc, beta=0.5, num_windows=1)
    u_small = Operator(art_small.circuit).data
    u_large = Operator(art_large.circuit).data

    assert not np.allclose(u_small, u_large)
    np.testing.assert_allclose(u_small @ s5, np.exp(-1j * 0.1) * s5, atol=1e-12)
    np.testing.assert_allclose(u_large @ s5, np.exp(-1j * 0.5) * s5, atol=1e-12)

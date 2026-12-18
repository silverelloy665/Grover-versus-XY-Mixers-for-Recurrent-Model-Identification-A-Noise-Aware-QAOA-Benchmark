"""Tests for the domain-wall conditional-RX path mixer."""

from __future__ import annotations

import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.quantum_info import Operator

from qaoa_model_selection.circuits import (
    apply_domain_wall_transition,
    build_domain_wall_mixer,
    exact_hamiltonian_evolution,
    path_graph_hamiltonian_matrix,
)
from qaoa_model_selection.encodings import DomainWallEncoding


BETAS = [0.0, 0.1, 0.25, 0.5, 1.0]


@pytest.mark.parametrize("transition_idx", [0, 1, 2, 3])
def test_individual_domain_wall_transitions_preserve_subspace(
    transition_idx: int,
) -> None:
    """Verify each conditional bit-flip transition acts cleanly on |w_j> <-> |w_{j+1}>."""
    enc = DomainWallEncoding()
    valid_idx = list(enc.valid_indices())
    invalid_idx = [i for i in range(16) if i not in valid_idx]
    beta = 0.37

    reg = QuantumRegister(4, "w")
    qc = QuantumCircuit(reg)
    apply_domain_wall_transition(qc, reg, transition_idx=transition_idx, beta=beta)

    u_mat = Operator(qc).data
    np.testing.assert_allclose(u_mat.conj().T @ u_mat, np.eye(16), atol=1e-12)
    assert np.max(np.abs(u_mat[np.ix_(invalid_idx, valid_idx)])) < 1e-12

    # Restricted to 5 valid states, must match exact exp(-i * beta * (|w_j><w_{j+1}| + h.c.)).
    h_single = np.zeros((5, 5), dtype=np.float64)
    h_single[transition_idx, transition_idx + 1] = 1.0
    h_single[transition_idx + 1, transition_idx] = 1.0
    u_expected = exact_hamiltonian_evolution(h_single, beta)
    u_sub = u_mat[np.ix_(valid_idx, valid_idx)]
    np.testing.assert_allclose(u_sub, u_expected, atol=1e-12)


@pytest.mark.parametrize("beta", BETAS)
def test_domain_wall_mixer_unitarity_and_subspace_invariance(beta: float) -> None:
    """Tests A, B, G, I: Unitarity, zero leakage, and beta=0 identity."""
    enc = DomainWallEncoding()
    art = build_domain_wall_mixer(enc, beta=beta, num_windows=1)
    assert "measure" not in art.circuit.count_ops()
    assert "reset" not in art.circuit.count_ops()

    u_mat = Operator(art.circuit).data
    assert u_mat.shape == (16, 16)
    np.testing.assert_allclose(u_mat.conj().T @ u_mat, np.eye(16), atol=1e-12)

    if beta == 0.0:
        assert len(art.circuit.data) == 0
        np.testing.assert_allclose(u_mat, np.eye(16), atol=1e-12)

    valid_idx = list(enc.valid_indices())
    invalid_idx = [i for i in range(16) if i not in valid_idx]
    assert np.max(np.abs(u_mat[np.ix_(invalid_idx, valid_idx)])) < 1e-12


def test_domain_wall_mixer_against_exact_path_hamiltonian() -> None:
    """Test F: Compare product-formula circuit against exact 5D path Hamiltonian."""
    enc = DomainWallEncoding()
    valid_idx = list(enc.valid_indices())
    h_path = path_graph_hamiltonian_matrix(num_models=5)

    for beta in (0.1, 0.25, 0.5, 1.0):
        u_exact = exact_hamiltonian_evolution(h_path, beta)
        art_1 = build_domain_wall_mixer(enc, beta=beta, num_windows=1, trotter_steps=1)
        u_circ_1 = Operator(art_1.circuit).data[np.ix_(valid_idx, valid_idx)]
        err_1 = float(np.linalg.norm(u_circ_1 - u_exact, ord=2))

        art_4 = build_domain_wall_mixer(enc, beta=beta, num_windows=1, trotter_steps=4)
        u_circ_4 = Operator(art_4.circuit).data[np.ix_(valid_idx, valid_idx)]
        err_4 = float(np.linalg.norm(u_circ_4 - u_exact, ord=2))
        assert err_1 > 0.0
        assert err_4 < err_1

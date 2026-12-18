"""Cross-encoding two-window invariance, compatibility, and resource tests."""

from __future__ import annotations

import numpy as np
import pytest
from qiskit.quantum_info import Operator, Statevector

from qaoa_model_selection.circuits import (
    build_cost_layer,
    build_initial_state_circuit,
    build_mixer,
    build_preparation_plus_mixer_circuit,
    measure_stage_resources,
)
from qaoa_model_selection.dynamics import generate_switching_duffing_benchmark
from qaoa_model_selection.encodings import (
    BinaryGroverEncoding,
    DomainWallEncoding,
    OneHotEncoding,
)


ENCODINGS = [
    OneHotEncoding(),
    DomainWallEncoding(),
    BinaryGroverEncoding(),
]


@pytest.mark.parametrize("encoding", ENCODINGS, ids=lambda e: e.name)
@pytest.mark.parametrize("beta", [0.0, 0.25, 0.5])
def test_two_window_feasible_subspace_invariance_all_25_states(
    encoding,
    beta: float,
) -> None:
    """Tests C, H, I: All 25 valid joint states and |psi_0> remain strictly feasible."""
    mixer = build_mixer(encoding, beta=beta, num_windows=2)
    n_total = encoding.total_qubits(2)
    dim = 1 << n_total

    feasible = set(encoding.joint_feasible_indices(num_windows=2))
    assert len(feasible) == 25
    invalid_mask = np.array([i not in feasible for i in range(dim)], dtype=bool)

    # Check every one of the 25 feasible basis states individually via Statevector.
    for basis_idx in feasible:
        ket = np.zeros(dim, dtype=np.complex128)
        ket[basis_idx] = 1.0
        sv_out = Statevector(ket).evolve(mixer.circuit)
        probs = np.abs(sv_out.data) ** 2
        assert float(np.sum(probs)) == pytest.approx(1.0, abs=1e-12)
        assert float(np.sum(probs[invalid_mask])) == pytest.approx(0.0, abs=1e-12)

    # Initial state |psi_0> compatibility + repeated mixer applications.
    prep, _, prep_plus_mixer = build_preparation_plus_mixer_circuit(
        encoding, beta=beta, num_windows=2
    )
    sv = Statevector.from_instruction(prep_plus_mixer)
    probs = np.abs(sv.data) ** 2
    assert float(np.sum(probs)) == pytest.approx(1.0, abs=1e-12)
    assert float(np.sum(probs[invalid_mask])) == pytest.approx(0.0, abs=1e-12)

    # Repeated application (5 rounds) maintains zero leakage.
    sv_rep = Statevector.from_instruction(prep.circuit)
    for _ in range(5):
        sv_rep = sv_rep.evolve(mixer.circuit)
    probs_rep = np.abs(sv_rep.data) ** 2
    assert float(np.sum(probs_rep)) == pytest.approx(1.0, abs=1e-12)
    assert float(np.sum(probs_rep[invalid_mask])) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("encoding", ENCODINGS, ids=lambda e: e.name)
def test_two_window_unitarity_and_cp04_cost_layer_compatibility(encoding) -> None:
    """Verify two-window mixer unitarity and composition with CP-04 cost layer."""
    mixer = build_mixer(encoding, beta=0.35, num_windows=2)
    if encoding.total_qubits(2) <= 8:
        dim = 1 << encoding.total_qubits(2)
        u_mat = Operator(mixer.circuit).data
        np.testing.assert_allclose(u_mat.conj().T @ u_mat, np.eye(dim), atol=1e-12)

    # Compose Prep -> CP-04 Cost Layer -> Mixer as a consistency check (not optimization).
    dataset = generate_switching_duffing_benchmark()
    raw_costs = dataset.cost_result.raw_costs
    prep = build_initial_state_circuit(encoding, num_windows=2)
    cost = build_cost_layer(encoding, raw_costs, switching_penalty=0.05, theta_qaoa=0.37)

    sv = (
        Statevector.from_instruction(prep.circuit)
        .evolve(cost.circuit)
        .evolve(mixer.circuit)
    )
    probs = np.abs(sv.data) ** 2
    feasible = set(encoding.joint_feasible_indices(num_windows=2))
    invalid_prob = sum(float(probs[i]) for i in range(probs.size) if i not in feasible)
    assert float(np.sum(probs)) == pytest.approx(1.0, abs=1e-12)
    assert invalid_prob == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("encoding", ENCODINGS, ids=lambda e: e.name)
def test_three_stage_resource_measurement_reporting(encoding) -> None:
    """Verify independent stage resource reporting for preparation, mixer, and combined."""
    prep, mixer, combined = build_preparation_plus_mixer_circuit(
        encoding, beta=0.25, num_windows=2
    )
    m_prep = measure_stage_resources(
        prep.circuit, "preparation", encoding.name, 2, "StatePreparation"
    )
    m_mix = measure_stage_resources(
        mixer.circuit, "mixer", encoding.name, 2, mixer.interaction_structure
    )
    m_comb = measure_stage_resources(
        combined, "preparation_plus_mixer", encoding.name, 2, mixer.interaction_structure
    )

    assert m_prep.logical_qubits == m_mix.logical_qubits == m_comb.logical_qubits
    assert m_comb.decomposed_cnot_count == (
        m_prep.decomposed_cnot_count + m_mix.decomposed_cnot_count
    )
    assert m_comb.decomposed_u_count == (
        m_prep.decomposed_u_count + m_mix.decomposed_u_count
    )

"""Ideal statevector simulation and reduced feasible-subspace verification."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import itertools

import numpy as np
from numpy.typing import ArrayLike, NDArray
from qiskit.quantum_info import Statevector
from scipy.linalg import expm

from qaoa_model_selection.circuits.qaoa import (
    QAOACircuitArtifact,
    _validate_angle_sequence,
)
from qaoa_model_selection.encodings.base import (
    BaseDiscreteEncoding,
    joint_codewords_to_qiskit_index,
)
from qaoa_model_selection.encodings.binary_grover import BinaryGroverEncoding
from qaoa_model_selection.encodings.domain_wall import DomainWallEncoding
from qaoa_model_selection.encodings.one_hot import OneHotEncoding
from qaoa_model_selection.optimisation.exact_solver import solve_dynamic_programming
from qaoa_model_selection.optimisation.objective import (
    evaluate_objective,
    validate_cost_matrix,
    validate_switching_penalty,
)


@dataclass(frozen=True, slots=True)
class IdealQAOASimulationResult:
    """Outputs of ideal statevector simulation for a complete QAOA circuit.

    Attributes:
        encoding_name: Name of the discrete encoding.
        depth_p: QAOA circuit depth ``p``.
        gammas: Cost-layer phase angles ``(gamma_1, ..., gamma_p)``.
        betas: Mixer-layer rotation angles ``(beta_1, ..., beta_p)``.
        total_norm: Statevector squared norm ``<psi|psi>``.
        normalization_error: ``|<psi|psi> - 1.0|``.
        feasible_probability: Total probability mass on valid computational basis states.
        invalid_probability: Total probability mass outside the feasible subspace.
        feasible_distribution: Mapping from decoded window-label tuples to probability.
        optimal_assignment_labels: Exact classical optimal assignment from CP-02.
        optimal_assignment_probability: Statevector probability of ``optimal_assignment_labels``.
        expected_objective: Expected objective ``<C> = sum_s P(s) C(s)`` over feasible states.
        classical_min_cost: Exact classical minimum objective ``C(s*)``.
        expected_objective_gap: Excess ``<C> - C(s*)``.
        statevector: Full-precision Qiskit ``Statevector``.
    """

    encoding_name: str
    depth_p: int
    gammas: tuple[float, ...]
    betas: tuple[float, ...]
    total_norm: float
    normalization_error: float
    feasible_probability: float
    invalid_probability: float
    feasible_distribution: dict[tuple[str, ...], float]
    optimal_assignment_labels: tuple[str, ...]
    optimal_assignment_probability: float
    expected_objective: float
    classical_min_cost: float
    expected_objective_gap: float
    statevector: Statevector


def evaluate_qaoa_statevector(
    artifact: QAOACircuitArtifact,
) -> IdealQAOASimulationResult:
    """Simulate an integrated QAOA circuit with Qiskit's ideal ``Statevector``.

    Decodes probabilities strictly through CP-03's ``joint_codewords_to_qiskit_index``
    and computes the classical optimum dynamically via CP-02's exact DP solver.
    """
    sv = Statevector.from_instruction(artifact.circuit)
    probs = np.abs(sv.data) ** 2

    total_norm = float(np.sum(probs))
    normalization_error = abs(total_norm - 1.0)

    encoding = artifact.encoding
    labels = encoding.candidate_labels
    num_windows, num_models = artifact.cost_matrix.shape

    dp_ref = solve_dynamic_programming(
        artifact.cost_matrix,
        switching_penalty=artifact.switching_penalty,
        candidate_labels=labels,
    )
    assert dp_ref.best_labels is not None
    optimal_labels = dp_ref.best_labels

    feasible_distribution: dict[tuple[str, ...], float] = {}
    feasible_indices: set[int] = set()
    expected_objective = 0.0

    for combo in itertools.product(range(num_models), repeat=num_windows):
        seq_labels = tuple(labels[idx] for idx in combo)
        joint_idx = joint_codewords_to_qiskit_index(encoding.encode_sequence(seq_labels))
        feasible_indices.add(joint_idx)

        prob = float(probs[joint_idx])
        feasible_distribution[seq_labels] = prob

        cost_val = evaluate_objective(
            artifact.cost_matrix,
            assignment=combo,
            switching_penalty=artifact.switching_penalty,
            candidate_labels=labels,
        ).total_cost
        expected_objective += prob * cost_val

    feasible_probability = float(sum(feasible_distribution.values()))
    invalid_probability = float(
        sum(float(probs[i]) for i in range(probs.size) if i not in feasible_indices)
    )
    optimal_prob = feasible_distribution[optimal_labels]
    expected_gap = expected_objective - dp_ref.min_cost

    return IdealQAOASimulationResult(
        encoding_name=encoding.name,
        depth_p=artifact.depth_p,
        gammas=artifact.gammas,
        betas=artifact.betas,
        total_norm=total_norm,
        normalization_error=normalization_error,
        feasible_probability=feasible_probability,
        invalid_probability=invalid_probability,
        feasible_distribution=feasible_distribution,
        optimal_assignment_labels=optimal_labels,
        optimal_assignment_probability=optimal_prob,
        expected_objective=expected_objective,
        classical_min_cost=dp_ref.min_cost,
        expected_objective_gap=expected_gap,
        statevector=sv,
    )


def _single_window_reduced_mixer(
    encoding: BaseDiscreteEncoding,
    beta: float,
    trotter_steps: int = 1,
) -> NDArray[np.complex128]:
    """Construct the ``M x M`` reduced feasible-subspace mixer matrix."""
    m_count = encoding.num_models
    if beta == 0.0:
        return np.eye(m_count, dtype=np.complex128)

    if isinstance(encoding, (OneHotEncoding, DomainWallEncoding)):
        # Both one-hot XY and domain-wall conditional-RX implement the even-odd
        # Lie-Trotter product formula on the M-node path graph.
        h_even = np.zeros((m_count, m_count), dtype=np.float64)
        h_odd = np.zeros((m_count, m_count), dtype=np.float64)
        for j in range(0, m_count - 1, 2):
            h_even[j, j + 1] = 1.0
            h_even[j + 1, j] = 1.0
        for j in range(1, m_count - 1, 2):
            h_odd[j, j + 1] = 1.0
            h_odd[j + 1, j] = 1.0

        step_beta = beta / trotter_steps
        step_u = expm(-1j * step_beta * h_odd) @ expm(-1j * step_beta * h_even)
        return np.asarray(np.linalg.matrix_power(step_u, trotter_steps), dtype=np.complex128)

    if isinstance(encoding, BinaryGroverEncoding):
        # Exact rank-one projector H_M^B = |s_M><s_M| on the M feasible states.
        s_vec = np.ones(m_count, dtype=np.complex128) / np.sqrt(m_count)
        projector = np.outer(s_vec, s_vec.conj())
        return np.asarray(expm(-1j * beta * projector), dtype=np.complex128)

    raise TypeError(f"Unsupported encoding type: {type(encoding).__name__}.")


def reduced_feasible_subspace_evolution(
    encoding: BaseDiscreteEncoding,
    cost_matrix: ArrayLike,
    switching_penalty: float,
    gammas: Sequence[float],
    betas: Sequence[float],
    trotter_steps: int = 1,
) -> NDArray[np.complex128]:
    """Independent ``M^L``-dimensional reduced feasible-subspace QAOA statevector.

    Constructed directly from classical ``M x M`` matrices and ``evaluate_objective``
    without building any Qiskit circuits, providing an independent mathematical
    reference ordered by ``itertools.product(range(M), repeat=L)``.
    """
    matrix = validate_cost_matrix(cost_matrix)
    gamma_s = validate_switching_penalty(switching_penalty)
    gamma_tuple = _validate_angle_sequence(gammas, "gammas")
    beta_tuple = _validate_angle_sequence(betas, "betas")
    if len(gamma_tuple) != len(beta_tuple):
        raise ValueError("gammas and betas must have identical length.")

    num_windows, num_models = matrix.shape
    dim = num_models**num_windows
    state = np.ones(dim, dtype=np.complex128) / np.sqrt(dim)

    costs = np.array(
        [
            evaluate_objective(matrix, combo, switching_penalty=gamma_s).total_cost
            for combo in itertools.product(range(num_models), repeat=num_windows)
        ],
        dtype=np.float64,
    )

    for gamma_l, beta_l in zip(gamma_tuple, beta_tuple):
        state = state * np.exp(-1j * gamma_l * costs)
        u_local = _single_window_reduced_mixer(
            encoding, beta=beta_l, trotter_steps=trotter_steps
        )
        u_joint = u_local
        for _ in range(1, num_windows):
            u_joint = np.kron(u_joint, u_local)
        state = u_joint @ state

    return state

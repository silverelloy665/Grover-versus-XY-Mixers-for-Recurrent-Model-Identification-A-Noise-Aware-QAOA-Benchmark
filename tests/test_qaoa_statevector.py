"""Ideal statevector verification and 25D reduced-subspace tests for QAOA."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from qaoa_model_selection.circuits import build_qaoa_circuit
from qaoa_model_selection.dynamics import generate_switching_duffing_benchmark
from qaoa_model_selection.encodings import (
    BinaryGroverEncoding,
    DomainWallEncoding,
    OneHotEncoding,
    joint_codewords_to_qiskit_index,
)
from qaoa_model_selection.optimisation import (
    evaluate_objective,
    solve_dynamic_programming,
)
from qaoa_model_selection.simulation import (
    evaluate_qaoa_statevector,
    reduced_feasible_subspace_evolution,
)


ENCODINGS = [
    OneHotEncoding(),
    DomainWallEncoding(),
    BinaryGroverEncoding(),
]

SMOKE_SCHEDULES: list[tuple[int, tuple[float, ...], tuple[float, ...]]] = [
    (0, (), ()),
    (1, (0.20,), (0.30,)),
    (2, (0.15, 0.25), (0.35, 0.20)),
]


@pytest.fixture(scope="module")
def cp01_cp02_reference() -> tuple[np.ndarray, tuple[str, ...], float, float]:
    """Regenerate live CP-01 raw matrix and CP-02 classical optimum."""
    dataset = generate_switching_duffing_benchmark()
    raw_costs = dataset.cost_result.raw_costs
    labels = dataset.cost_result.candidate_labels
    gamma_s = 0.05

    dp_res = solve_dynamic_programming(
        raw_costs, switching_penalty=gamma_s, candidate_labels=labels
    )
    assert dp_res.best_labels is not None

    all_costs = [
        evaluate_objective(raw_costs, combo, switching_penalty=gamma_s).total_cost
        for combo in itertools.product(range(5), repeat=2)
    ]
    uniform_mean = float(np.mean(all_costs))
    return raw_costs, dp_res.best_labels, dp_res.min_cost, uniform_mean


@pytest.mark.parametrize("encoding", ENCODINGS, ids=lambda e: e.name)
@pytest.mark.parametrize(("depth_p", "gammas", "betas"), SMOKE_SCHEDULES)
def test_ideal_statevector_feasibility_normalization_and_objective(
    encoding,
    depth_p: int,
    gammas: tuple[float, ...],
    betas: tuple[float, ...],
    cp01_cp02_reference: tuple[np.ndarray, tuple[str, ...], float, float],
) -> None:
    """Verify norm, feasibility, p=0 uniformity, objective, and 25D equivalence."""
    raw_costs, opt_labels, min_cost, uniform_mean = cp01_cp02_reference
    gamma_s = 0.05

    artifact = build_qaoa_circuit(
        encoding=encoding,
        cost_matrix=raw_costs,
        switching_penalty=gamma_s,
        gammas=gammas,
        betas=betas,
    )
    result = evaluate_qaoa_statevector(artifact)

    assert result.depth_p == depth_p
    assert result.optimal_assignment_labels == opt_labels
    assert result.classical_min_cost == pytest.approx(min_cost, abs=1e-15)

    # Normalization & feasible-subspace invariance.
    assert result.total_norm == pytest.approx(1.0, abs=1e-12)
    assert result.normalization_error < 1e-12
    assert result.feasible_probability == pytest.approx(1.0, abs=1e-12)
    assert result.invalid_probability < 1e-12
    assert len(result.feasible_distribution) == 25

    # Expected objective bounds & p=0 uniform check.
    assert result.expected_objective >= min_cost - 1e-12
    assert result.expected_objective_gap >= -1e-12
    if depth_p == 0:
        for prob in result.feasible_distribution.values():
            assert prob == pytest.approx(1.0 / 25.0, abs=1e-12)
        assert result.optimal_assignment_probability == pytest.approx(
            1.0 / 25.0, abs=1e-12
        )
        assert result.expected_objective == pytest.approx(uniform_mean, abs=1e-12)

    # Independent 25-dimensional reduced feasible-subspace amplitude & probability check.
    psi_25 = reduced_feasible_subspace_evolution(
        encoding=encoding,
        cost_matrix=raw_costs,
        switching_penalty=gamma_s,
        gammas=gammas,
        betas=betas,
    )
    labels = encoding.candidate_labels
    circuit_amps_25 = np.zeros(25, dtype=np.complex128)
    for row_idx, (i, j) in enumerate(itertools.product(range(5), repeat=2)):
        joint_idx = joint_codewords_to_qiskit_index(
            encoding.encode_sequence((labels[i], labels[j]))
        )
        circuit_amps_25[row_idx] = result.statevector.data[joint_idx]

    phase_aligned = (
        np.exp(-1j * artifact.omitted_global_phase_energy_sum) * circuit_amps_25
    )
    np.testing.assert_allclose(phase_aligned, psi_25, atol=1e-11)
    np.testing.assert_allclose(np.abs(circuit_amps_25) ** 2, np.abs(psi_25) ** 2, atol=1e-11)


def test_one_hot_and_domain_wall_match_each_other_and_differ_from_grover(
    cp01_cp02_reference: tuple[np.ndarray, tuple[str, ...], float, float],
) -> None:
    """Confirm OH & DW share identical 25D product-formula evolution while Grover differs."""
    raw_costs, _, _, _ = cp01_cp02_reference
    gammas = (0.15, 0.25)
    betas = (0.35, 0.20)

    res_oh = evaluate_qaoa_statevector(
        build_qaoa_circuit(OneHotEncoding(), raw_costs, 0.05, gammas, betas)
    )
    res_dw = evaluate_qaoa_statevector(
        build_qaoa_circuit(DomainWallEncoding(), raw_costs, 0.05, gammas, betas)
    )
    res_bg = evaluate_qaoa_statevector(
        build_qaoa_circuit(BinaryGroverEncoding(), raw_costs, 0.05, gammas, betas)
    )

    for key in res_oh.feasible_distribution:
        assert res_oh.feasible_distribution[key] == pytest.approx(
            res_dw.feasible_distribution[key], abs=1e-12
        )

    assert not np.isclose(
        res_oh.optimal_assignment_probability,
        res_bg.optimal_assignment_probability,
        atol=1e-6,
    )

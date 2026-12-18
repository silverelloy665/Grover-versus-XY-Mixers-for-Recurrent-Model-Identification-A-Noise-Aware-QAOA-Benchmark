"""Equivalence tests between one-hot XY and domain-wall path mixers."""

from __future__ import annotations

import numpy as np
import pytest

from qaoa_model_selection.circuits import build_qaoa_circuit
from qaoa_model_selection.dynamics import generate_switching_duffing_benchmark
from qaoa_model_selection.encodings import (
    BinaryGroverEncoding,
    DomainWallEncoding,
    OneHotEncoding,
)
from qaoa_model_selection.optimisation import (
    COBYLAOptimizerConfig,
    compute_cost_normalization,
    mixer_spectral_width,
    normalized_to_circuit_angles,
    optimize_qaoa_parameters,
)
from qaoa_model_selection.simulation import evaluate_qaoa_statevector


@pytest.mark.parametrize(
    ("norm_gammas", "norm_betas"),
    [
        ((1.25,), (2.40,)),
        ((4.10,), (0.85,)),
        ((0.75, 3.10), (1.90, 4.45)),
        ((5.20, 1.40), (2.75, 0.60)),
    ],
)
def test_one_hot_and_domain_wall_equivalence_under_normalized_angles(
    norm_gammas: tuple[float, ...],
    norm_betas: tuple[float, ...],
) -> None:
    """Section 6: OH and DW yield identical feasible distributions under matched angles."""
    raw_costs = generate_switching_duffing_benchmark().cost_result.raw_costs
    gamma_s = 0.05
    norm_info = compute_cost_normalization(raw_costs, gamma_s)

    oh_enc = OneHotEncoding()
    dw_enc = DomainWallEncoding()
    bg_enc = BinaryGroverEncoding()

    _, w_oh = mixer_spectral_width(oh_enc, num_windows=2)
    _, w_dw = mixer_spectral_width(dw_enc, num_windows=2)
    _, w_bg = mixer_spectral_width(bg_enc, num_windows=2)

    g_oh, b_oh = normalized_to_circuit_angles(
        norm_gammas, norm_betas, norm_info.cost_range, w_oh
    )
    g_dw, b_dw = normalized_to_circuit_angles(
        norm_gammas, norm_betas, norm_info.cost_range, w_dw
    )
    g_bg, b_bg = normalized_to_circuit_angles(
        norm_gammas, norm_betas, norm_info.cost_range, w_bg
    )

    res_oh = evaluate_qaoa_statevector(
        build_qaoa_circuit(oh_enc, raw_costs, gamma_s, g_oh, b_oh)
    )
    res_dw = evaluate_qaoa_statevector(
        build_qaoa_circuit(dw_enc, raw_costs, gamma_s, g_dw, b_dw)
    )
    res_bg = evaluate_qaoa_statevector(
        build_qaoa_circuit(bg_enc, raw_costs, gamma_s, g_bg, b_bg)
    )

    assert res_oh.expected_objective == pytest.approx(res_dw.expected_objective, abs=1e-12)
    assert res_oh.optimal_assignment_probability == pytest.approx(
        res_dw.optimal_assignment_probability, abs=1e-12
    )
    for key in res_oh.feasible_distribution:
        assert res_oh.feasible_distribution[key] == pytest.approx(
            res_dw.feasible_distribution[key], abs=1e-12
        )

    # Binary rank-one projector is a distinct mixer Hamiltonian and differs.
    assert not np.isclose(
        res_oh.expected_objective, res_bg.expected_objective, atol=1e-6
    )


def test_matched_optimization_produces_equivalent_oh_and_dw_trajectories() -> None:
    """Confirm OH and DW agree across matched COBYLA optimization restarts."""
    raw_costs = generate_switching_duffing_benchmark().cost_result.raw_costs
    cfg = COBYLAOptimizerConfig(num_restarts=2, max_evaluations=60, seed=42)

    sum_oh = optimize_qaoa_parameters(
        OneHotEncoding(), raw_costs, switching_penalty=0.05, depth_p=1, config=cfg
    )
    sum_dw = optimize_qaoa_parameters(
        DomainWallEncoding(), raw_costs, switching_penalty=0.05, depth_p=1, config=cfg
    )

    assert sum_oh.best_expected_cost == pytest.approx(sum_dw.best_expected_cost, abs=1e-10)
    assert sum_oh.best_optimal_probability == pytest.approx(
        sum_dw.best_optimal_probability, abs=1e-10
    )
    for r_oh, r_dw in zip(sum_oh.restarts, sum_dw.restarts):
        assert r_oh.num_evaluations == r_dw.num_evaluations
        assert r_oh.final_expected_cost == pytest.approx(r_dw.final_expected_cost, abs=1e-10)

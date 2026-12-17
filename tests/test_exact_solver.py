"""Tests for exhaustive enumeration, dynamic programming, and CP-01 integration."""

from __future__ import annotations

import numpy as np
import pytest

from qaoa_model_selection.dynamics import (
    DuffingConfig,
    ObservationConfig,
    generate_switching_duffing_benchmark,
)
from qaoa_model_selection.optimisation import (
    evaluate_objective,
    solve_dynamic_programming,
    solve_exhaustive,
)


def test_exhaustive_enumeration_completeness_and_safety_limit() -> None:
    """Verify M^L=25 exhaustive evaluation, sorted table, and safety guard."""
    rng = np.random.default_rng(7)
    cost_matrix = rng.uniform(0.1, 2.0, size=(2, 5))
    labels = ("A", "B", "C", "D", "E")

    result = solve_exhaustive(cost_matrix, switching_penalty=0.05, candidate_labels=labels)
    assert result.total_evaluated == 25
    assert len(result.sorted_assignments) == 25
    assert result.second_best_assignment is not None
    assert result.runner_up_cost is not None
    assert result.optimality_gap is not None
    assert result.optimality_gap == pytest.approx(
        result.runner_up_cost - result.min_cost, abs=1e-15
    )

    costs = [entry.total_cost for entry in result.sorted_assignments]
    assert all(costs[i] <= costs[i + 1] + 1e-15 for i in range(len(costs) - 1))

    # Safety guard against accidental large enumerations (e.g., 5^8 = 390,625).
    large_matrix = np.ones((8, 5), dtype=np.float64)
    with pytest.raises(ValueError, match="exceeds max_evaluations"):
        solve_exhaustive(large_matrix, max_evaluations=100_000)


def test_dynamic_programming_tables_and_complexity() -> None:
    """Verify DP value table, predecessors, backtracking, and complexity metadata."""
    cost_matrix = np.array(
        [
            [2.0, 0.1, 1.5],
            [1.8, 1.2, 0.2],
            [0.3, 1.4, 0.4],
        ],
        dtype=np.float64,
    )
    dp_res = solve_dynamic_programming(
        cost_matrix, switching_penalty=0.3, candidate_labels=("A", "B", "C")
    )
    ex_res = solve_exhaustive(
        cost_matrix, switching_penalty=0.3, candidate_labels=("A", "B", "C")
    )

    assert dp_res.dp_values.shape == (3, 3)
    assert dp_res.predecessors.shape == (3, 3)
    assert np.all(dp_res.predecessors[0, :] == -1)
    assert dp_res.dp_transitions_evaluated == 2 * 3 * 3
    assert dp_res.time_complexity == "O(L * M^2)"
    assert dp_res.min_cost == pytest.approx(ex_res.min_cost, abs=1e-14)
    assert dp_res.best_assignment in ex_res.optimal_assignments


def test_multiple_optima_and_deterministic_tie_breaking() -> None:
    """Verify multi-optimum detection and deterministic lexicographic tie-breaking."""
    # All assignments have equal switching-free cost: (0,0) and (1,1) tie at 0.4.
    tied_matrix = np.array(
        [
            [0.3, 0.1, 5.0],
            [0.1, 0.3, 5.0],
        ],
        dtype=np.float64,
    )
    ex_res = solve_exhaustive(tied_matrix, switching_penalty=0.5)
    dp_res = solve_dynamic_programming(tied_matrix, switching_penalty=0.5)

    assert ex_res.num_optimal == 2
    assert ex_res.optimal_assignments == ((0, 0), (1, 1))
    assert ex_res.best_assignment == (0, 0)
    assert ex_res.second_best_assignment == (1, 1)
    assert ex_res.optimality_gap == pytest.approx(0.0, abs=1e-15)
    assert ex_res.strict_optimality_gap is not None
    assert ex_res.strict_optimality_gap > 0.0
    assert dp_res.best_assignment in ex_res.optimal_assignments
    assert dp_res.min_cost == pytest.approx(ex_res.min_cost, abs=1e-15)


def test_structural_edge_cases_uniform_distinct_zero_and_large_gamma() -> None:
    """Verify behavior for uniform preference, all-distinct preference, gamma=0, and large gamma."""
    # 1. All windows strongly prefer the same model (index 2).
    same_pref = np.array(
        [
            [2.0, 2.0, 0.05, 2.0, 2.0],
            [3.0, 3.0, 0.02, 3.0, 3.0],
            [1.5, 1.5, 0.04, 1.5, 1.5],
        ],
        dtype=np.float64,
    )
    for gamma in (0.0, 0.5, 100.0):
        ex_s = solve_exhaustive(same_pref, switching_penalty=gamma)
        dp_s = solve_dynamic_programming(same_pref, switching_penalty=gamma)
        assert ex_s.best_assignment == (2, 2, 2)
        assert dp_s.best_assignment == (2, 2, 2)
        assert dp_s.min_cost == pytest.approx(ex_s.min_cost, abs=1e-14)

    # 2. Each window prefers a different model: 0 -> 1 -> 2 -> 3.
    diff_pref = np.array(
        [
            [0.01, 2.0, 2.0, 2.0],
            [2.0, 0.01, 2.0, 2.0],
            [2.0, 2.0, 0.01, 2.0],
            [2.0, 2.0, 2.0, 0.01],
        ],
        dtype=np.float64,
    )
    ex_zero = solve_exhaustive(diff_pref, switching_penalty=0.0)
    dp_zero = solve_dynamic_programming(diff_pref, switching_penalty=0.0)
    assert ex_zero.best_assignment == (0, 1, 2, 3)
    assert dp_zero.best_assignment == (0, 1, 2, 3)

    # Large gamma collapses all windows to a single constant regime.
    ex_large = solve_exhaustive(diff_pref, switching_penalty=50.0)
    dp_large = solve_dynamic_programming(diff_pref, switching_penalty=50.0)
    assert len(set(ex_large.best_assignment)) == 1
    assert dp_large.best_assignment in ex_large.optimal_assignments
    assert dp_large.min_cost == pytest.approx(ex_large.min_cost, abs=1e-14)


def test_random_instances_exhaustive_vs_dp_agreement() -> None:
    """Verify exact agreement between exhaustive enumeration and DP over random matrices."""
    rng = np.random.default_rng(2026)
    gammas = (0.0, 0.05, 0.5, 2.0, 10.0)

    for _ in range(25):
        num_windows = int(rng.integers(2, 6))
        num_models = int(rng.integers(2, 6))
        matrix = rng.uniform(0.0, 5.0, size=(num_windows, num_models))
        gamma = float(rng.choice(gammas))

        ex_res = solve_exhaustive(matrix, switching_penalty=gamma)
        dp_res = solve_dynamic_programming(matrix, switching_penalty=gamma)

        assert dp_res.min_cost == pytest.approx(ex_res.min_cost, rel=1e-12, abs=1e-14)
        assert dp_res.best_assignment in ex_res.optimal_assignments
        # Verify DP returned assignment evaluates identically under objective.
        check = evaluate_objective(matrix, dp_res.best_assignment, switching_penalty=gamma)
        assert check.total_cost == pytest.approx(dp_res.min_cost, abs=1e-15)


def test_cp01_pipeline_integration_and_penalty_sensitivity() -> None:
    """Connect exact solvers to live CP-01 raw costs and verify sensitivity behavior."""
    ds_a = generate_switching_duffing_benchmark(
        duffing_config=DuffingConfig(regime_labels=("B", "D")),
        observation_config=ObservationConfig(noise_std=0.01, seed=42),
    )
    ds_b = generate_switching_duffing_benchmark(
        duffing_config=DuffingConfig(regime_labels=("B", "D")),
        observation_config=ObservationConfig(noise_std=0.01, seed=42),
    )
    raw_costs = ds_a.cost_result.raw_costs
    labels = ds_a.cost_result.candidate_labels

    ex_default = solve_exhaustive(raw_costs, switching_penalty=0.05, candidate_labels=labels)
    dp_default = solve_dynamic_programming(
        raw_costs, switching_penalty=0.05, candidate_labels=labels
    )
    ex_repeat = solve_exhaustive(
        ds_b.cost_result.raw_costs, switching_penalty=0.05, candidate_labels=labels
    )

    assert ex_default.best_labels == ("B", "D")
    assert dp_default.best_labels == ("B", "D")
    assert ex_default.min_cost == pytest.approx(dp_default.min_cost, abs=1e-15)
    assert ex_default.min_cost == pytest.approx(ex_repeat.min_cost, abs=1e-15)
    assert ex_default.best_assignment == ex_repeat.best_assignment

    # Sensitivity sweep: switching persists up to 2.0 and collapses once gamma exceeds gap.
    prev_switches = None
    for gamma in (0.0, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0):
        ex_g = solve_exhaustive(raw_costs, switching_penalty=gamma, candidate_labels=labels)
        dp_g = solve_dynamic_programming(
            raw_costs, switching_penalty=gamma, candidate_labels=labels
        )
        assert dp_g.min_cost == pytest.approx(ex_g.min_cost, abs=1e-14)
        assert dp_g.best_assignment in ex_g.optimal_assignments
        n_sw = ex_g.sorted_assignments[0].num_switches
        if prev_switches is not None:
            # Optimal number of switches is monotonically non-increasing in gamma_s.
            assert n_sw <= prev_switches
        prev_switches = n_sw

    assert prev_switches == 0


def test_single_window_edge_case_and_invalid_inputs() -> None:
    """Verify L=1 edge case and solver rejection of invalid inputs."""
    single_row = np.array([[0.4, 0.1, 0.9]], dtype=np.float64)
    ex_one = solve_exhaustive(single_row, switching_penalty=1.0, candidate_labels=("A", "B", "C"))
    dp_one = solve_dynamic_programming(
        single_row, switching_penalty=1.0, candidate_labels=("A", "B", "C")
    )
    assert ex_one.best_labels == ("B",)
    assert dp_one.best_labels == ("B",)
    assert dp_one.dp_transitions_evaluated == 0
    assert ex_one.min_cost == pytest.approx(0.1)

    with pytest.raises(ValueError):
        solve_exhaustive(np.array([[1.0, np.nan]]), switching_penalty=0.0)
    with pytest.raises(ValueError):
        solve_dynamic_programming(np.array([[1.0, 2.0]]), switching_penalty=-0.1)

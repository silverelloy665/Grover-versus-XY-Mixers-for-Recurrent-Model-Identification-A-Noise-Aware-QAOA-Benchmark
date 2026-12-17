"""Exact classical solvers (exhaustive enumeration and dynamic programming)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import itertools

import numpy as np
from numpy.typing import ArrayLike, NDArray

from qaoa_model_selection.optimisation.objective import (
    ObjectiveBreakdown,
    evaluate_objective,
    validate_cost_matrix,
    validate_switching_penalty,
)


@dataclass(frozen=True, slots=True)
class ExhaustiveSolverResult:
    """Complete output from exact exhaustive enumeration of all ``M^L`` assignments.

    Attributes:
        best_assignment: Lexicographically smallest optimal assignment tuple.
        best_labels: Candidate labels for ``best_assignment``, if provided.
        min_cost: Minimum objective value ``C(s*)``.
        second_best_assignment: Second entry in the sorted assignment table
            (``None`` only when ``M^L == 1``).
        second_best_labels: Candidate labels for ``second_best_assignment``.
        runner_up_cost: Objective value of ``second_best_assignment``.
        optimality_gap: ``runner_up_cost - min_cost`` (``0.0`` if degenerate).
        next_strictly_higher_cost: Smallest objective strictly greater than
            the optimal level, or ``None`` if all assignments share the minimum cost.
        strict_optimality_gap: ``next_strictly_higher_cost - min_cost``, if any.
        num_optimal: Number of distinct assignments achieving the minimum objective.
        optimal_assignments: All optimal assignments sorted lexicographically.
        sorted_assignments: All ``M^L`` assignments sorted by objective and index.
        total_evaluated: Total number of assignments evaluated (``M^L``).
    """

    best_assignment: tuple[int, ...]
    best_labels: tuple[str, ...] | None
    min_cost: float
    second_best_assignment: tuple[int, ...] | None
    second_best_labels: tuple[str, ...] | None
    runner_up_cost: float | None
    optimality_gap: float | None
    next_strictly_higher_cost: float | None
    strict_optimality_gap: float | None
    num_optimal: int
    optimal_assignments: tuple[tuple[int, ...], ...]
    sorted_assignments: tuple[ObjectiveBreakdown, ...]
    total_evaluated: int


@dataclass(frozen=True, slots=True)
class DynamicProgrammingResult:
    """Exact output from ``O(L * M^2)`` Bellman dynamic programming.

    Attributes:
        best_assignment: Optimal assignment sequence ``(s_0, ..., s_{L-1})``.
        best_labels: Candidate labels for ``best_assignment``, if provided.
        min_cost: Exact minimum objective value ``C(s*)``.
        objective_breakdown: Full objective decomposition of ``best_assignment``.
        dp_values: Value table ``V[t, m]`` of shape ``(L, M)``.
        predecessors: Backtracking index table ``P[t, m]`` of shape ``(L, M)``
            with ``P[0, :] == -1``.
        num_windows: Number of observation windows ``L``.
        num_models: Number of candidate models ``M``.
        dp_transitions_evaluated: Exact transition evaluations ``(L - 1) * M^2``.
        time_complexity: Asymptotic time complexity string.
        space_complexity: Asymptotic space complexity string.
    """

    best_assignment: tuple[int, ...]
    best_labels: tuple[str, ...] | None
    min_cost: float
    objective_breakdown: ObjectiveBreakdown
    dp_values: NDArray[np.float64]
    predecessors: NDArray[np.int64]
    num_windows: int
    num_models: int
    dp_transitions_evaluated: int
    time_complexity: str = "O(L * M^2)"
    space_complexity: str = "O(L * M)"


def solve_exhaustive(
    cost_matrix: ArrayLike,
    switching_penalty: float = 0.0,
    candidate_labels: Sequence[str] | None = None,
    max_evaluations: int = 100_000,
    tie_rel_tol: float = 1e-12,
    tie_abs_tol: float = 1e-15,
) -> ExhaustiveSolverResult:
    """Solve the recurrent model-selection problem by exhaustive enumeration.

    Enumerates all ``M^L`` valid assignments (subject to ``max_evaluations``),
    ranks them deterministically, and returns optimality gap and degeneracy data.

    Args:
        cost_matrix: Reconstruction-cost matrix ``D`` of shape ``(L, M)``.
        switching_penalty: Non-negative switching penalty ``gamma_s``.
        candidate_labels: Optional ordered candidate labels of length ``M``.
        max_evaluations: Safety limit on ``M^L`` to prevent accidental blowup.
        tie_rel_tol: Relative tolerance for detecting tied optimal costs.
        tie_abs_tol: Absolute tolerance for detecting tied optimal costs.

    Returns:
        ``ExhaustiveSolverResult`` containing the full sorted table and summaries.

    Raises:
        ValueError: If inputs are invalid or ``M^L > max_evaluations``.
    """
    matrix = validate_cost_matrix(cost_matrix, candidate_labels=candidate_labels)
    gamma_s = validate_switching_penalty(switching_penalty)
    if max_evaluations < 1:
        raise ValueError(f"max_evaluations must be >= 1, got {max_evaluations!r}.")

    num_windows, num_models = matrix.shape
    total_space = num_models**num_windows
    if total_space > max_evaluations:
        raise ValueError(
            f"Search space size M^L = {num_models}^{num_windows} = {total_space} "
            f"exceeds max_evaluations={max_evaluations}. Use solve_dynamic_programming "
            "or increase max_evaluations explicitly."
        )

    labels_tuple = tuple(candidate_labels) if candidate_labels is not None else None
    evaluations = [
        evaluate_objective(
            matrix,
            assignment=assignment,
            switching_penalty=gamma_s,
            candidate_labels=labels_tuple,
        )
        for assignment in itertools.product(range(num_models), repeat=num_windows)
    ]

    raw_min = min(entry.total_cost for entry in evaluations)
    opt_tol = max(tie_abs_tol, tie_rel_tol * abs(raw_min))

    def _sort_key(entry: ObjectiveBreakdown) -> tuple[int, float, tuple[int, ...]]:
        if entry.total_cost <= raw_min + opt_tol:
            return (0, 0.0, entry.assignment)
        return (1, entry.total_cost, entry.assignment)

    sorted_entries = tuple(sorted(evaluations, key=_sort_key))
    best_entry = sorted_entries[0]
    min_cost = best_entry.total_cost

    optimal_entries = tuple(
        entry for entry in sorted_entries if entry.total_cost <= raw_min + opt_tol
    )
    optimal_assignments = tuple(entry.assignment for entry in optimal_entries)

    second_best_assignment: tuple[int, ...] | None = None
    second_best_labels: tuple[str, ...] | None = None
    runner_up_cost: float | None = None
    optimality_gap: float | None = None
    if len(sorted_entries) > 1:
        runner_up = sorted_entries[1]
        second_best_assignment = runner_up.assignment
        second_best_labels = runner_up.labels
        runner_up_cost = runner_up.total_cost
        optimality_gap = max(0.0, runner_up_cost - min_cost)

    non_optimal = [
        entry for entry in sorted_entries if entry.total_cost > raw_min + opt_tol
    ]
    next_strictly_higher_cost: float | None = None
    strict_optimality_gap: float | None = None
    if non_optimal:
        next_strictly_higher_cost = non_optimal[0].total_cost
        strict_optimality_gap = next_strictly_higher_cost - min_cost

    return ExhaustiveSolverResult(
        best_assignment=best_entry.assignment,
        best_labels=best_entry.labels,
        min_cost=min_cost,
        second_best_assignment=second_best_assignment,
        second_best_labels=second_best_labels,
        runner_up_cost=runner_up_cost,
        optimality_gap=optimality_gap,
        next_strictly_higher_cost=next_strictly_higher_cost,
        strict_optimality_gap=strict_optimality_gap,
        num_optimal=len(optimal_entries),
        optimal_assignments=optimal_assignments,
        sorted_assignments=sorted_entries,
        total_evaluated=len(sorted_entries),
    )


def solve_dynamic_programming(
    cost_matrix: ArrayLike,
    switching_penalty: float = 0.0,
    candidate_labels: Sequence[str] | None = None,
    tie_rel_tol: float = 1e-12,
    tie_abs_tol: float = 1e-15,
) -> DynamicProgrammingResult:
    """Solve the recurrent model-selection problem via exact dynamic programming.

    Uses the ``O(L * M^2)`` Bellman recurrence:
        ``V_0(m) = D[0, m]``
        ``V_t(m) = D[t, m] + min_n [ V_{t-1}(n) + gamma_s * 1(n != m) ]``

    Because the switching cost depends only on adjacent pairs ``(s_{t-1}, s_t)``,
    the problem satisfies Bellman's principle of optimality and yields the exact
    global minimum in polynomial time.

    Args:
        cost_matrix: Reconstruction-cost matrix ``D`` of shape ``(L, M)``.
        switching_penalty: Non-negative switching penalty ``gamma_s``.
        candidate_labels: Optional ordered candidate labels of length ``M``.
        tie_rel_tol: Relative tolerance for deterministic tie-breaking.
        tie_abs_tol: Absolute tolerance for deterministic tie-breaking.

    Returns:
        ``DynamicProgrammingResult`` with optimal assignment, DP tables, and metadata.
    """
    matrix = validate_cost_matrix(cost_matrix, candidate_labels=candidate_labels)
    gamma_s = validate_switching_penalty(switching_penalty)
    num_windows, num_models = matrix.shape

    dp_values = np.zeros((num_windows, num_models), dtype=np.float64)
    predecessors = np.full((num_windows, num_models), -1, dtype=np.int64)

    dp_values[0, :] = matrix[0, :]
    model_indices = np.arange(num_models, dtype=np.int64)

    for t_idx in range(1, num_windows):
        prev_row = dp_values[t_idx - 1, :]
        for m_idx in range(num_models):
            transition_costs = prev_row + gamma_s * (model_indices != m_idx)
            min_prev = float(np.min(transition_costs))
            tol = max(tie_abs_tol, tie_rel_tol * abs(min_prev))
            # Pick the smallest predecessor index achieving the minimum within tol.
            best_prev = int(np.argmax(transition_costs <= min_prev + tol))
            predecessors[t_idx, m_idx] = best_prev
            dp_values[t_idx, m_idx] = matrix[t_idx, m_idx] + transition_costs[best_prev]

    last_row = dp_values[num_windows - 1, :]
    min_terminal = float(np.min(last_row))
    terminal_tol = max(tie_abs_tol, tie_rel_tol * abs(min_terminal))
    best_last = int(np.argmax(last_row <= min_terminal + terminal_tol))

    assignment_rev = [best_last]
    current = best_last
    for t_idx in range(num_windows - 1, 0, -1):
        current = int(predecessors[t_idx, current])
        assignment_rev.append(current)
    best_assignment = tuple(reversed(assignment_rev))

    breakdown = evaluate_objective(
        matrix,
        assignment=best_assignment,
        switching_penalty=gamma_s,
        candidate_labels=candidate_labels,
    )

    return DynamicProgrammingResult(
        best_assignment=best_assignment,
        best_labels=breakdown.labels,
        min_cost=breakdown.total_cost,
        objective_breakdown=breakdown,
        dp_values=dp_values,
        predecessors=predecessors,
        num_windows=num_windows,
        num_models=num_models,
        dp_transitions_evaluated=(num_windows - 1) * num_models * num_models,
    )

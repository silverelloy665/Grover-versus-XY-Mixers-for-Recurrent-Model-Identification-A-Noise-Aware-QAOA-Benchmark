"""Exact classical reference solvers for recurrent model selection."""

from qaoa_model_selection.optimisation.exact_solver import (
    DynamicProgrammingResult,
    ExhaustiveSolverResult,
    solve_dynamic_programming,
    solve_exhaustive,
)
from qaoa_model_selection.optimisation.objective import (
    ObjectiveBreakdown,
    evaluate_objective,
    validate_assignment,
    validate_cost_matrix,
    validate_switching_penalty,
)

__all__ = [
    "DynamicProgrammingResult",
    "ExhaustiveSolverResult",
    "ObjectiveBreakdown",
    "evaluate_objective",
    "solve_dynamic_programming",
    "solve_exhaustive",
    "validate_assignment",
    "validate_cost_matrix",
    "validate_switching_penalty",
]

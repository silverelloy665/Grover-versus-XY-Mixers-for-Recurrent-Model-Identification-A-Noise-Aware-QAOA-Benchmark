"""Exact classical reference solvers and variational QAOA optimization."""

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
from qaoa_model_selection.optimisation.qaoa_optimizer import (
    COBYLAOptimizerConfig,
    CostNormalizationInfo,
    OptimizationBenchmarkSummary,
    RestartOptimizationResult,
    compute_cost_normalization,
    generate_matched_initial_points,
    mixer_spectral_width,
    normalize_expected_cost,
    normalized_to_circuit_angles,
    optimize_qaoa_parameters,
)

__all__ = [
    "COBYLAOptimizerConfig",
    "CostNormalizationInfo",
    "DynamicProgrammingResult",
    "ExhaustiveSolverResult",
    "ObjectiveBreakdown",
    "OptimizationBenchmarkSummary",
    "RestartOptimizationResult",
    "compute_cost_normalization",
    "evaluate_objective",
    "generate_matched_initial_points",
    "mixer_spectral_width",
    "normalize_expected_cost",
    "normalized_to_circuit_angles",
    "optimize_qaoa_parameters",
    "solve_dynamic_programming",
    "solve_exhaustive",
    "validate_assignment",
    "validate_cost_matrix",
    "validate_switching_penalty",
]

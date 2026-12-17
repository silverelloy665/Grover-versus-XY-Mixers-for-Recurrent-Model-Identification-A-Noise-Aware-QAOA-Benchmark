"""Switching nonlinear dynamical systems and weak-form reconstruction."""

from qaoa_model_selection.dynamics.candidate_models import (
    CandidateLibrary,
    CandidateModel,
    default_candidate_library,
)
from qaoa_model_selection.dynamics.data_generation import (
    BenchmarkDataset,
    ObservationConfig,
    ObservationWindow,
    add_gaussian_position_noise,
    generate_switching_duffing_benchmark,
)
from qaoa_model_selection.dynamics.duffing import (
    DuffingConfig,
    DuffingTrajectory,
    RegimeSegment,
    SolverDiagnostics,
    simulate_switching_duffing,
)
from qaoa_model_selection.dynamics.weak_form import (
    ReconstructionCostResult,
    TestFunctionBasis,
    WeakFormConfig,
    build_polynomial_bump_basis,
    compute_reconstruction_cost_matrix,
    compute_window_weak_residuals,
)

__all__ = [
    "BenchmarkDataset",
    "CandidateLibrary",
    "CandidateModel",
    "DuffingConfig",
    "DuffingTrajectory",
    "ObservationConfig",
    "ObservationWindow",
    "ReconstructionCostResult",
    "RegimeSegment",
    "SolverDiagnostics",
    "TestFunctionBasis",
    "WeakFormConfig",
    "add_gaussian_position_noise",
    "build_polynomial_bump_basis",
    "compute_reconstruction_cost_matrix",
    "compute_window_weak_residuals",
    "default_candidate_library",
    "generate_switching_duffing_benchmark",
    "simulate_switching_duffing",
]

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
from qaoa_model_selection.dynamics.multi_instance import (
    CP13_ARRAYS_REL,
    CP13_AUDIT_RESULTS_REL,
    CP13_CANONICAL_SEED,
    CP13_DATASET_VERSION,
    CP13_MANIFEST_REL,
    CP13_REALIZATIONS_PER_SEQUENCE,
    CP13_SPLIT_SEED,
    assign_grouped_train_test_split,
    deterministic_instance_seed,
    generate_and_audit_cp13_dataset,
)
from qaoa_model_selection.dynamics.multi_instance_audit import (
    EXPECTED_CP13_ARRAYS_SHA256,
    EXPECTED_CP13_MANIFEST_SHA256,
    compute_cp13_clarified_recovery_metrics,
    run_cp13_1_reporting_audit,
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
    "CP13_ARRAYS_REL",
    "CP13_AUDIT_RESULTS_REL",
    "CP13_CANONICAL_SEED",
    "CP13_DATASET_VERSION",
    "CP13_MANIFEST_REL",
    "CP13_REALIZATIONS_PER_SEQUENCE",
    "CP13_SPLIT_SEED",
    "CandidateLibrary",
    "CandidateModel",
    "DuffingConfig",
    "DuffingTrajectory",
    "EXPECTED_CP13_ARRAYS_SHA256",
    "EXPECTED_CP13_MANIFEST_SHA256",
    "ObservationConfig",
    "ObservationWindow",
    "ReconstructionCostResult",
    "RegimeSegment",
    "SolverDiagnostics",
    "TestFunctionBasis",
    "WeakFormConfig",
    "add_gaussian_position_noise",
    "assign_grouped_train_test_split",
    "build_polynomial_bump_basis",
    "compute_reconstruction_cost_matrix",
    "compute_cp13_clarified_recovery_metrics",
    "compute_window_weak_residuals",
    "default_candidate_library",
    "deterministic_instance_seed",
    "generate_and_audit_cp13_dataset",
    "generate_switching_duffing_benchmark",
    "run_cp13_1_reporting_audit",
    "simulate_switching_duffing",
]

"""Tests for objective formulation and input validation."""

from __future__ import annotations

import numpy as np
import pytest

from qaoa_model_selection.optimisation import (
    evaluate_objective,
    validate_assignment,
    validate_cost_matrix,
    validate_switching_penalty,
)


def test_evaluate_objective_decomposition() -> None:
    """Verify reconstruction cost, switching cost, and total objective calculation."""
    cost_matrix = np.array(
        [
            [0.5, 0.1, 0.9],
            [0.2, 0.8, 0.4],
            [0.3, 0.3, 0.1],
        ],
        dtype=np.float64,
    )
    labels = ("A", "B", "C")

    # Sequence (1, 1, 2) -> B -> B -> C: 1 switch, reconstruction 0.1 + 0.8 + 0.1 = 1.0
    breakdown = evaluate_objective(
        cost_matrix,
        assignment=(1, 1, 2),
        switching_penalty=0.25,
        candidate_labels=labels,
    )
    assert breakdown.assignment == (1, 1, 2)
    assert breakdown.labels == ("B", "B", "C")
    assert breakdown.num_switches == 1
    assert breakdown.reconstruction_cost == pytest.approx(1.0)
    assert breakdown.switching_cost == pytest.approx(0.25)
    assert breakdown.total_cost == pytest.approx(1.25)

    # Constant sequence (0, 0, 0) -> 0 switches
    constant_breakdown = evaluate_objective(
        cost_matrix, assignment=(0, 0, 0), switching_penalty=10.0
    )
    assert constant_breakdown.num_switches == 0
    assert constant_breakdown.switching_cost == pytest.approx(0.0)
    assert constant_breakdown.total_cost == pytest.approx(1.0)


@pytest.mark.parametrize(
    "bad_matrix",
    [
        np.array([1.0, 2.0, 3.0]),  # 1D
        np.zeros((2, 2, 2)),  # 3D
        np.empty((0, 3)),  # 0 windows
        np.empty((2, 0)),  # 0 models
        np.array([[1.0, np.nan], [0.2, 0.3]]),  # NaN
        np.array([[1.0, np.inf], [0.2, 0.3]]),  # +Inf
        np.array([[1.0, -np.inf], [0.2, 0.3]]),  # -Inf
    ],
)
def test_invalid_cost_matrix_rejected(bad_matrix: np.ndarray) -> None:
    """Reject non-2D, empty, or non-finite reconstruction matrices."""
    with pytest.raises(ValueError):
        validate_cost_matrix(bad_matrix)


def test_invalid_candidate_labels_rejected() -> None:
    """Reject mismatched, duplicate, or blank candidate labels."""
    mat = np.ones((2, 3), dtype=np.float64)
    with pytest.raises(ValueError, match="must match"):
        validate_cost_matrix(mat, candidate_labels=("A", "B"))
    with pytest.raises(ValueError, match="unique"):
        validate_cost_matrix(mat, candidate_labels=("A", "B", "A"))
    with pytest.raises(ValueError, match="empty"):
        validate_cost_matrix(mat, candidate_labels=("A", "", "C"))


@pytest.mark.parametrize("bad_gamma", [-1e-9, -1.0, np.nan, np.inf, -np.inf])
def test_invalid_switching_penalty_rejected(bad_gamma: float) -> None:
    """Reject negative or non-finite switching penalties."""
    with pytest.raises(ValueError):
        validate_switching_penalty(bad_gamma)


def test_invalid_assignment_rejected() -> None:
    """Reject invalid assignment lengths, types, or out-of-range indices."""
    with pytest.raises(ValueError, match="Assignment length"):
        validate_assignment((0,), num_windows=2, num_models=5)
    with pytest.raises(ValueError, match="out of bounds"):
        validate_assignment((0, 5), num_windows=2, num_models=5)
    with pytest.raises(ValueError, match="out of bounds"):
        validate_assignment((-1, 0), num_windows=2, num_models=5)
    with pytest.raises(ValueError, match="integer"):
        validate_assignment((True, 0), num_windows=2, num_models=5)  # type: ignore[arg-type]

"""Objective formulation and input validation for classical model selection."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True, slots=True)
class ObjectiveBreakdown:
    """Decomposed objective value for a candidate sequence of regime assignments.

    Attributes:
        assignment: Zero-based candidate model indices ``(s_0, ..., s_{L-1})``.
        labels: Candidate labels corresponding to ``assignment``, if provided.
        total_cost: Total objective ``reconstruction_cost + switching_cost``.
        reconstruction_cost: Sum of per-window reconstruction errors ``sum_t D[t, s_t]``.
        switching_cost: Penalty ``gamma_s * num_switches``.
        num_switches: Number of adjacent regime transitions ``s_t != s_{t-1}``.
        switching_penalty: Switching penalty parameter ``gamma_s``.
    """

    assignment: tuple[int, ...]
    labels: tuple[str, ...] | None
    total_cost: float
    reconstruction_cost: float
    switching_cost: float
    num_switches: int
    switching_penalty: float


def validate_cost_matrix(
    cost_matrix: ArrayLike,
    candidate_labels: Sequence[str] | None = None,
) -> NDArray[np.float64]:
    """Validate and coerce a reconstruction-cost matrix ``D`` of shape ``(L, M)``.

    Args:
        cost_matrix: 2D array-like of shape ``(L, M)`` with finite entries.
        candidate_labels: Optional ordered candidate labels of length ``M``.

    Returns:
        Validated ``float64`` NumPy array of shape ``(L, M)``.

    Raises:
        ValueError: If dimensions are not 2D, empty, contain non-finite entries,
            or ``candidate_labels`` does not match ``M`` with unique names.
    """
    matrix = np.asarray(cost_matrix, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError(
            f"cost_matrix must be a 2D array of shape (L, M), got ndim={matrix.ndim}."
        )
    num_windows, num_models = matrix.shape
    if num_windows < 1 or num_models < 1:
        raise ValueError(
            f"cost_matrix must have at least 1 window and 1 model, got shape {matrix.shape}."
        )
    if not np.all(np.isfinite(matrix)):
        raise ValueError("cost_matrix must contain only finite values (no NaN or Inf).")

    if candidate_labels is not None:
        labels = tuple(candidate_labels)
        if len(labels) != num_models:
            raise ValueError(
                f"candidate_labels length ({len(labels)}) must match number of "
                f"columns M={num_models}."
            )
        if len(set(labels)) != len(labels):
            raise ValueError("candidate_labels must contain unique labels.")
        if any(not label or not label.strip() for label in labels):
            raise ValueError("candidate_labels must not contain empty strings.")

    return matrix


def validate_switching_penalty(switching_penalty: float) -> float:
    """Validate that switching penalty ``gamma_s`` is finite and non-negative."""
    gamma_s = float(switching_penalty)
    if not math.isfinite(gamma_s) or gamma_s < 0.0:
        raise ValueError(
            f"switching_penalty must be finite and >= 0, got {switching_penalty!r}."
        )
    return gamma_s


def validate_assignment(
    assignment: Sequence[int],
    num_windows: int,
    num_models: int,
) -> tuple[int, ...]:
    """Validate a sequence of zero-based model indices of length ``L``."""
    if len(assignment) != num_windows:
        raise ValueError(
            f"Assignment length ({len(assignment)}) must match L={num_windows}."
        )

    validated: list[int] = []
    for t_idx, raw_idx in enumerate(assignment):
        if isinstance(raw_idx, (bool, np.bool_)) or not isinstance(
            raw_idx, (int, np.integer)
        ):
            raise ValueError(
                f"Assignment index at position {t_idx} must be an integer, got {raw_idx!r}."
            )
        idx = int(raw_idx)
        if idx < 0 or idx >= num_models:
            raise ValueError(
                f"Assignment index {idx} at position {t_idx} is out of bounds for M={num_models}."
            )
        validated.append(idx)
    return tuple(validated)


def evaluate_objective(
    cost_matrix: ArrayLike,
    assignment: Sequence[int],
    switching_penalty: float = 0.0,
    candidate_labels: Sequence[str] | None = None,
) -> ObjectiveBreakdown:
    """Evaluate ``C(s) = sum_t D[t, s_t] + gamma_s * sum_{t>=1} 1(s_t != s_{t-1})``.

    Args:
        cost_matrix: Raw (or explicitly chosen) reconstruction-cost matrix ``(L, M)``.
        assignment: Sequence of ``L`` zero-based candidate model indices.
        switching_penalty: Non-negative switching penalty ``gamma_s``.
        candidate_labels: Optional candidate labels of length ``M``.

    Returns:
        ``ObjectiveBreakdown`` detailing reconstruction and switching terms.
    """
    matrix = validate_cost_matrix(cost_matrix, candidate_labels=candidate_labels)
    gamma_s = validate_switching_penalty(switching_penalty)
    num_windows, num_models = matrix.shape
    indices = validate_assignment(assignment, num_windows=num_windows, num_models=num_models)

    reconstruction_cost = float(
        sum(matrix[t_idx, model_idx] for t_idx, model_idx in enumerate(indices))
    )
    num_switches = sum(
        1 for t_idx in range(1, num_windows) if indices[t_idx] != indices[t_idx - 1]
    )
    switching_cost = float(gamma_s * num_switches)
    total_cost = reconstruction_cost + switching_cost

    labels: tuple[str, ...] | None = None
    if candidate_labels is not None:
        label_tuple = tuple(candidate_labels)
        labels = tuple(label_tuple[idx] for idx in indices)

    return ObjectiveBreakdown(
        assignment=indices,
        labels=labels,
        total_cost=total_cost,
        reconstruction_cost=reconstruction_cost,
        switching_cost=switching_cost,
        num_switches=num_switches,
        switching_penalty=gamma_s,
    )

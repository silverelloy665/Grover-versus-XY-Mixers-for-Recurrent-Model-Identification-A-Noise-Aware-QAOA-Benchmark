"""Reproducible synthetic dataset and weak-form cost-matrix generation."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from numpy.typing import NDArray

from qaoa_model_selection.dynamics.candidate_models import (
    CandidateLibrary,
    default_candidate_library,
)
from qaoa_model_selection.dynamics.duffing import (
    DuffingConfig,
    simulate_switching_duffing,
)
from qaoa_model_selection.dynamics.weak_form import (
    ReconstructionCostResult,
    WeakFormConfig,
    compute_reconstruction_cost_matrix,
)


@dataclass(frozen=True, slots=True)
class ObservationConfig:
    """Measurement noise and reproducibility configuration for position data.

    Attributes:
        noise_std: Standard deviation ``sigma >= 0`` of additive zero-mean
            Gaussian measurement noise applied to position observations ``x(t)``.
        seed: Integer random seed passed to ``numpy.random.default_rng``.
    """

    noise_std: float = 0.01
    seed: int = 42

    def __post_init__(self) -> None:
        if not math.isfinite(self.noise_std) or self.noise_std < 0.0:
            raise ValueError(
                f"noise_std must be finite and >= 0, got {self.noise_std!r}."
            )


@dataclass(frozen=True, slots=True)
class ObservationWindow:
    """Position-only observation slice for a single time window.

    Attributes:
        index: Zero-based window index.
        t: Window timestamps of shape ``(N_w,)``.
        x_observed: Noisy position measurements of shape ``(N_w,)``.
        x_clean: Underlying noiseless position trajectory of shape ``(N_w,)``
            retained strictly for reference/evaluation, never fed to reconstruction.
    """

    index: int
    t: NDArray[np.float64]
    x_observed: NDArray[np.float64]
    x_clean: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class BenchmarkDataset:
    """Complete CP-01 dataset and weak-form reconstruction cost benchmark.

    Attributes:
        t: Global strictly increasing timestamps of shape ``(N,)``.
        x_clean: Noiseless position trajectory of shape ``(N,)``.
        x_observed: Position-only noisy observations of shape ``(N,)``.
        windows: Partitioned position-only observation windows of length ``L``.
        true_regime_labels: Ground-truth regime label per window (for evaluation only).
        library: Candidate governing model library of size ``M``.
        duffing_config: Switching Duffing simulation configuration.
        observation_config: Measurement noise and RNG seed configuration.
        weak_form_config: Weak-form basis and quadrature configuration.
        cost_result: Weak-form residuals, raw costs, and normalized costs.
    """

    t: NDArray[np.float64]
    x_clean: NDArray[np.float64]
    x_observed: NDArray[np.float64]
    windows: tuple[ObservationWindow, ...]
    true_regime_labels: tuple[str, ...]
    library: CandidateLibrary
    duffing_config: DuffingConfig
    observation_config: ObservationConfig
    weak_form_config: WeakFormConfig
    cost_result: ReconstructionCostResult


def add_gaussian_position_noise(
    x_clean: NDArray[np.float64],
    noise_std: float,
    seed: int,
) -> NDArray[np.float64]:
    """Add reproducible zero-mean Gaussian measurement noise to positions."""
    if not math.isfinite(noise_std) or noise_std < 0.0:
        raise ValueError(f"noise_std must be finite and >= 0, got {noise_std!r}.")
    clean = np.asarray(x_clean, dtype=np.float64)
    if noise_std == 0.0:
        return np.array(clean, dtype=np.float64, copy=True)

    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=0.0, scale=noise_std, size=clean.shape)
    return np.asarray(clean + noise, dtype=np.float64)


def generate_switching_duffing_benchmark(
    duffing_config: DuffingConfig | None = None,
    observation_config: ObservationConfig | None = None,
    weak_form_config: WeakFormConfig | None = None,
    library: CandidateLibrary | None = None,
) -> BenchmarkDataset:
    """Generate a switching Duffing trajectory and weak-form cost matrix.

    Simulates the piecewise Duffing oscillator, corrupts only position ``x(t)``
    with reproducible Gaussian noise, and evaluates weak-form residuals across
    every observation window and candidate model in ``library``.

    Args:
        duffing_config: Switching Duffing simulation settings. Defaults to the
            two-window ``B -> D`` benchmark trajectory.
        observation_config: Measurement noise and seed settings.
        weak_form_config: Weak-form test-function and quadrature settings.
        library: Candidate model library (defaults to A, B, C, D, E).

    Returns:
        ``BenchmarkDataset`` containing trajectory arrays, position-only windows,
        ground-truth labels, and the ``ReconstructionCostResult`` matrix ``D``.
    """
    d_cfg = duffing_config if duffing_config is not None else DuffingConfig()
    o_cfg = observation_config if observation_config is not None else ObservationConfig()
    w_cfg = weak_form_config if weak_form_config is not None else WeakFormConfig()
    lib = library if library is not None else default_candidate_library()

    trajectory = simulate_switching_duffing(d_cfg, lib)
    x_observed = add_gaussian_position_noise(
        trajectory.x,
        noise_std=o_cfg.noise_std,
        seed=o_cfg.seed,
    )

    windows: list[ObservationWindow] = []
    window_pairs: list[tuple[NDArray[np.float64], NDArray[np.float64]]] = []
    for seg in trajectory.segments:
        t_win = trajectory.t[seg.slice_start : seg.slice_stop]
        x_obs_win = x_observed[seg.slice_start : seg.slice_stop]
        x_clean_win = trajectory.x[seg.slice_start : seg.slice_stop]
        windows.append(
            ObservationWindow(
                index=seg.index,
                t=t_win,
                x_observed=x_obs_win,
                x_clean=x_clean_win,
            )
        )
        window_pairs.append((t_win, x_obs_win))

    # Reconstruct exclusively from noisy position observations and known (delta, F, omega).
    cost_result = compute_reconstruction_cost_matrix(
        windows=window_pairs,
        library=lib,
        delta=d_cfg.delta,
        forcing_amplitude=d_cfg.forcing_amplitude,
        forcing_frequency=d_cfg.forcing_frequency,
        config=w_cfg,
    )

    return BenchmarkDataset(
        t=trajectory.t,
        x_clean=trajectory.x,
        x_observed=x_observed,
        windows=tuple(windows),
        true_regime_labels=d_cfg.regime_labels,
        library=lib,
        duffing_config=d_cfg,
        observation_config=o_cfg,
        weak_form_config=w_cfg,
        cost_result=cost_result,
    )

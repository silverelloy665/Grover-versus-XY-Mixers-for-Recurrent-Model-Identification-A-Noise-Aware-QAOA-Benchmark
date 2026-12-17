"""Piecewise numerical simulator for the switching Duffing oscillator."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp

from qaoa_model_selection.dynamics.candidate_models import (
    CandidateLibrary,
    CandidateModel,
)


@dataclass(frozen=True, slots=True)
class RegimeSegment:
    """Single continuous-parameter time interval of a switching trajectory.

    Attributes:
        index: Zero-based segment index.
        start_time: Interval start time ``t_start``.
        end_time: Interval end time ``t_end``.
        model: Active governing ``CandidateModel`` on ``[start_time, end_time]``.
        slice_start: Inclusive start index in the global trajectory array.
        slice_stop: Exclusive stop index in the global trajectory array (includes ``end_time``).
    """

    index: int
    start_time: float
    end_time: float
    model: CandidateModel
    slice_start: int
    slice_stop: int


@dataclass(frozen=True, slots=True)
class SolverDiagnostics:
    """Internal ODE solver metadata (not exposed as observed measurements).

    Attributes:
        method: SciPy ``solve_ivp`` integration method used.
        rtol: Relative integration tolerance.
        atol: Absolute integration tolerance.
        segment_nfev: Number of RHS evaluations per segment.
        boundary_times: Interior switching timestamps.
        boundary_states: Solver states ``(x, v)`` transferred across each switching boundary.
    """

    method: str
    rtol: float
    atol: float
    segment_nfev: tuple[int, ...]
    boundary_times: tuple[float, ...]
    boundary_states: tuple[tuple[float, float], ...]


@dataclass(frozen=True, slots=True)
class DuffingConfig:
    """Configuration for simulating the switching Duffing oscillator.

    Models ``x'' + delta * x' + alpha_r * x + beta_r * x^3 = F * cos(omega * t)``
    with piecewise-constant regime parameters ``(alpha_r, beta_r)`` across
    explicit switching times.

    Attributes:
        t_start: Simulation start time.
        t_end: Simulation end time.
        switching_times: Strictly increasing interior switching times inside ``(t_start, t_end)``.
        regime_labels: Ordered regime labels (length ``len(switching_times) + 1``).
        x0: Initial position ``x(t_start)``.
        v0: Initial velocity ``x'(t_start)`` used internally to initialize the ODE solver.
        delta: Linear viscous damping coefficient ``delta``.
        forcing_amplitude: Harmonic forcing amplitude ``F``.
        forcing_frequency: Harmonic forcing angular frequency ``omega``.
        samples_per_segment: Number of uniformly spaced evaluation samples per segment
            (including both segment endpoints). Must be ``>= 2``.
        solver_method: SciPy ``solve_ivp`` integration scheme (default ``"DOP853"``).
        rtol: Relative ODE solver tolerance.
        atol: Absolute ODE solver tolerance.
    """

    t_start: float = 0.0
    t_end: float = 20.0
    switching_times: tuple[float, ...] = (10.0,)
    regime_labels: tuple[str, ...] = ("B", "D")
    x0: float = 0.5
    v0: float = 0.0
    delta: float = 0.2
    forcing_amplitude: float = 2.5
    forcing_frequency: float = 1.4
    samples_per_segment: int | tuple[int, ...] = 1001
    solver_method: str = "DOP853"
    rtol: float = 1e-9
    atol: float = 1e-11

    def __post_init__(self) -> None:
        if not (math.isfinite(self.t_start) and math.isfinite(self.t_end)):
            raise ValueError("t_start and t_end must be finite.")
        if self.t_end <= self.t_start:
            raise ValueError(f"Require t_end > t_start, got {self.t_start} >= {self.t_end}.")

        prev = self.t_start
        for sw in self.switching_times:
            if not math.isfinite(sw):
                raise ValueError(f"Switching time must be finite, got {sw!r}.")
            if sw <= prev or sw >= self.t_end:
                raise ValueError(
                    "switching_times must be strictly increasing inside (t_start, t_end); "
                    f"got {self.switching_times} for [{self.t_start}, {self.t_end}]."
                )
            prev = sw

        expected_segments = len(self.switching_times) + 1
        if len(self.regime_labels) != expected_segments:
            raise ValueError(
                f"Expected {expected_segments} regime_labels for {len(self.switching_times)} "
                f"switching_times, got {len(self.regime_labels)}."
            )

        for name, val in (
            ("x0", self.x0),
            ("v0", self.v0),
            ("delta", self.delta),
            ("forcing_amplitude", self.forcing_amplitude),
            ("forcing_frequency", self.forcing_frequency),
        ):
            if not math.isfinite(val):
                raise ValueError(f"{name} must be finite, got {val!r}.")

        if isinstance(self.samples_per_segment, int):
            if self.samples_per_segment < 2:
                raise ValueError("samples_per_segment must be >= 2.")
        else:
            if len(self.samples_per_segment) != expected_segments:
                raise ValueError(
                    f"Expected {expected_segments} entries in samples_per_segment, "
                    f"got {len(self.samples_per_segment)}."
                )
            if any(n < 2 for n in self.samples_per_segment):
                raise ValueError("Every entry in samples_per_segment must be >= 2.")

        if self.rtol <= 0 or self.atol <= 0:
            raise ValueError("rtol and atol must be strictly positive.")

    @property
    def boundaries(self) -> tuple[float, ...]:
        """Ordered segment boundary times ``(t_start, *switching_times, t_end)``."""
        return (self.t_start, *self.switching_times, self.t_end)

    def segment_sample_counts(self) -> tuple[int, ...]:
        """Return per-segment sample counts."""
        n_seg = len(self.regime_labels)
        if isinstance(self.samples_per_segment, int):
            return (self.samples_per_segment,) * n_seg
        return tuple(self.samples_per_segment)


@dataclass(frozen=True, slots=True)
class DuffingTrajectory:
    """Clean simulated position trajectory of a switching Duffing oscillator.

    Only position ``x(t)`` is exposed as the physical observable; internal
    velocity states used to enforce C^1 continuity across switching boundaries
    are isolated inside ``diagnostics``.

    Attributes:
        t: Strictly increasing global time grid of shape ``(N,)``.
        x: Clean position trajectory ``x(t)`` of shape ``(N,)``.
        segments: Metadata and array slices for each regime interval.
        config: Simulation configuration used to produce the trajectory.
        diagnostics: Internal ODE solver diagnostics.
    """

    t: NDArray[np.float64]
    x: NDArray[np.float64]
    segments: tuple[RegimeSegment, ...]
    config: DuffingConfig
    diagnostics: SolverDiagnostics


def _duffing_rhs(
    t: float,
    state: Sequence[float],
    delta: float,
    alpha: float,
    beta: float,
    forcing_amplitude: float,
    forcing_frequency: float,
) -> list[float]:
    """First-order state-space RHS for ``y = [x, x']``."""
    x_val, v_val = state[0], state[1]
    accel = (
        -delta * v_val
        - alpha * x_val
        - beta * (x_val**3)
        + forcing_amplitude * math.cos(forcing_frequency * t)
    )
    return [v_val, accel]


def simulate_switching_duffing(
    config: DuffingConfig,
    library: CandidateLibrary,
) -> DuffingTrajectory:
    """Simulate a switching Duffing oscillator segment-by-segment.

    Each continuous regime interval ``[t_k, t_{k+1}]`` is integrated separately
    using ``scipy.integrate.solve_ivp`` and initialized with the exact endpoint
    state ``[x(t_k), v(t_k)]`` from the preceding segment. This prevents the
    adaptive integrator from stepping across parameter discontinuities.

    Args:
        config: Switching Duffing simulation configuration.
        library: Candidate model library containing all labels referenced in
            ``config.regime_labels``.

    Returns:
        ``DuffingTrajectory`` containing strictly increasing timestamps, clean
        position values ``x(t)``, segment slices, and solver diagnostics.

    Raises:
        KeyError: If any label in ``config.regime_labels`` is missing from ``library``.
        RuntimeError: If numerical integration fails or produces non-finite values.
    """
    models = tuple(library.get(label) for label in config.regime_labels)
    boundaries = config.boundaries
    sample_counts = config.segment_sample_counts()

    t_chunks: list[NDArray[np.float64]] = []
    x_chunks: list[NDArray[np.float64]] = []
    segments: list[RegimeSegment] = []
    segment_nfev: list[int] = []
    boundary_times: list[float] = []
    boundary_states: list[tuple[float, float]] = []

    current_state = np.array([config.x0, config.v0], dtype=np.float64)
    global_cursor = 0

    for idx, model in enumerate(models):
        t0 = boundaries[idx]
        t1 = boundaries[idx + 1]
        n_samples = sample_counts[idx]
        t_eval = np.linspace(t0, t1, n_samples, dtype=np.float64)

        sol = solve_ivp(
            fun=lambda t, y, a=model.alpha, b=model.beta: _duffing_rhs(
                t,
                y,
                delta=config.delta,
                alpha=a,
                beta=b,
                forcing_amplitude=config.forcing_amplitude,
                forcing_frequency=config.forcing_frequency,
            ),
            t_span=(t0, t1),
            y0=current_state,
            t_eval=t_eval,
            method=config.solver_method,
            rtol=config.rtol,
            atol=config.atol,
        )

        if not sol.success:
            raise RuntimeError(
                f"ODE integration failed on segment {idx} [{t0}, {t1}] "
                f"(regime {model.label}): {sol.message}"
            )
        if not (np.all(np.isfinite(sol.t)) and np.all(np.isfinite(sol.y))):
            raise RuntimeError(
                f"Non-finite values encountered during integration on segment {idx} "
                f"(regime {model.label})."
            )

        segment_nfev.append(int(sol.nfev))
        x_seg = np.asarray(sol.y[0], dtype=np.float64)

        if idx == 0:
            slice_start = 0
            t_chunks.append(t_eval)
            x_chunks.append(x_seg)
            global_cursor = n_samples
        else:
            # Share the boundary sample index with the previous segment so each
            # window slice spans [t_k, t_{k+1}] inclusively while global t has no duplicates.
            slice_start = global_cursor - 1
            t_chunks.append(t_eval[1:])
            x_chunks.append(x_seg[1:])
            global_cursor += n_samples - 1

        segments.append(
            RegimeSegment(
                index=idx,
                start_time=t0,
                end_time=t1,
                model=model,
                slice_start=slice_start,
                slice_stop=global_cursor,
            )
        )

        end_state = (float(sol.y[0, -1]), float(sol.y[1, -1]))
        current_state = np.array(end_state, dtype=np.float64)
        if idx < len(models) - 1:
            boundary_times.append(t1)
            boundary_states.append(end_state)

    t_global = np.concatenate(t_chunks)
    x_global = np.concatenate(x_chunks)

    diagnostics = SolverDiagnostics(
        method=config.solver_method,
        rtol=config.rtol,
        atol=config.atol,
        segment_nfev=tuple(segment_nfev),
        boundary_times=tuple(boundary_times),
        boundary_states=tuple(boundary_states),
    )

    return DuffingTrajectory(
        t=t_global,
        x=x_global,
        segments=tuple(segments),
        config=config,
        diagnostics=diagnostics,
    )

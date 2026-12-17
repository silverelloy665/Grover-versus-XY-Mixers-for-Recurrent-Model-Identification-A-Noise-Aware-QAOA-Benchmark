"""Weak-form mathematical reconstruction for switching Duffing systems.

Avoids numerical differentiation of noisy position measurements ``x(t)`` by
projecting the Duffing ODE onto smooth compact-support test functions
``psi_k(t)`` satisfying ``psi_k = psi_k' = 0`` at the boundary of each support:

    int psi''(t) x(t) dt
    - delta * int psi'(t) x(t) dt
    + alpha * int psi(t) x(t) dt
    + beta * int psi(t) x^3(t) dt
    = F * int psi(t) cos(omega * t) dt
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import simpson

from qaoa_model_selection.dynamics.candidate_models import CandidateLibrary

QuadratureMethod = Literal["trapezoid", "simpson"]
CostAggregation = Literal["mse", "rmse"]
CostNormalization = Literal["row_max", "row_minmax", "global_max"]


@dataclass(frozen=True, slots=True)
class WeakFormConfig:
    """Configuration for weak-form test functions, quadrature, and cost scaling.

    Attributes:
        n_test_functions: Number of compact-support test functions ``K`` per window.
        polynomial_order: Exponent ``p >= 3`` of the bump ``(1 - u^2)^p``.
            Choosing ``p >= 3`` ensures ``psi``, ``psi'``, and ``psi''`` all
            vanish at the support endpoints.
        support_fraction: Fraction of window width spanned by each test function.
            Must lie in ``(0, 1]``, and ``< 1`` when ``n_test_functions > 1``.
        normalize_test_functions: If True, normalize each ``psi_k`` to unit
            ``L2`` norm on its window under the selected quadrature rule.
        quadrature: Numerical integration rule (``"trapezoid"`` or ``"simpson"``).
        aggregation: Residual aggregation across test functions (``"mse"`` or ``"rmse"``).
        normalization: Cost-matrix normalization mode (``"row_max"``, ``"row_minmax"``,
            or ``"global_max"``).
    """

    n_test_functions: int = 8
    polynomial_order: int = 4
    support_fraction: float = 0.45
    normalize_test_functions: bool = True
    quadrature: QuadratureMethod = "trapezoid"
    aggregation: CostAggregation = "mse"
    normalization: CostNormalization = "row_max"

    def __post_init__(self) -> None:
        if self.n_test_functions < 1:
            raise ValueError("n_test_functions must be >= 1.")
        if self.polynomial_order < 3:
            raise ValueError(
                "polynomial_order must be >= 3 so psi, psi', and psi'' vanish at endpoints."
            )
        if not (0.0 < self.support_fraction <= 1.0):
            raise ValueError("support_fraction must lie in (0, 1].")
        if self.n_test_functions > 1 and self.support_fraction >= 1.0:
            raise ValueError(
                "support_fraction must be < 1.0 when n_test_functions > 1 so test "
                "functions have distinct shifted supports."
            )
        if self.quadrature not in ("trapezoid", "simpson"):
            raise ValueError(f"Unsupported quadrature method: {self.quadrature!r}.")
        if self.aggregation not in ("mse", "rmse"):
            raise ValueError(f"Unsupported aggregation method: {self.aggregation!r}.")
        if self.normalization not in ("row_max", "row_minmax", "global_max"):
            raise ValueError(f"Unsupported normalization method: {self.normalization!r}.")


@dataclass(frozen=True, slots=True)
class TestFunctionBasis:
    """Evaluated compact-support test functions and derivatives on a time grid.

    Attributes:
        t: Window timestamp array of shape ``(N_w,)``.
        psi: Values ``psi_k(t)`` of shape ``(K, N_w)``.
        dpsi: First derivatives ``psi_k'(t)`` of shape ``(K, N_w)``.
        ddpsi: Second derivatives ``psi_k''(t)`` of shape ``(K, N_w)``.
        supports: Tuple of ``(c_k, d_k)`` compact-support intervals.
    """

    t: NDArray[np.float64]
    psi: NDArray[np.float64]
    dpsi: NDArray[np.float64]
    ddpsi: NDArray[np.float64]
    supports: tuple[tuple[float, float], ...]


@dataclass(frozen=True, slots=True)
class ReconstructionCostResult:
    """Outputs of weak-form model evaluation across windows and candidates.

    Raw test-function residuals, aggregated raw costs, and normalized costs are
    stored separately so raw diagnostic information is never discarded.

    Attributes:
        raw_residuals: Signed weak-form residuals of shape ``(L, M, K)``.
        raw_costs: Aggregated reconstruction costs ``D_raw`` of shape ``(L, M)``.
        normalized_costs: Normalized cost matrix ``D_norm`` of shape ``(L, M)``.
        candidate_labels: Ordered candidate model labels of length ``M``.
        window_bounds: Tuple of ``(t_start, t_end)`` bounds for each window.
        aggregation: Aggregation rule applied to obtain ``raw_costs``.
        normalization: Normalization rule applied to obtain ``normalized_costs``.
    """

    raw_residuals: NDArray[np.float64]
    raw_costs: NDArray[np.float64]
    normalized_costs: NDArray[np.float64]
    candidate_labels: tuple[str, ...]
    window_bounds: tuple[tuple[float, float], ...]
    aggregation: CostAggregation
    normalization: CostNormalization

    def best_labels(self) -> tuple[str, ...]:
        """Return the minimum-raw-cost candidate label for each window."""
        best_indices = np.argmin(self.raw_costs, axis=1)
        return tuple(self.candidate_labels[int(idx)] for idx in best_indices)


def _integrate(
    integrand: NDArray[np.float64],
    t: NDArray[np.float64],
    method: QuadratureMethod,
) -> NDArray[np.float64]:
    """Integrate along the last axis of ``integrand`` over grid ``t``."""
    if method == "trapezoid":
        return np.asarray(np.trapezoid(integrand, x=t, axis=-1), dtype=np.float64)
    return np.asarray(simpson(integrand, x=t, axis=-1), dtype=np.float64)


def build_polynomial_bump_basis(
    t_window: NDArray[np.float64],
    config: WeakFormConfig,
) -> TestFunctionBasis:
    """Construct compact-support polynomial bump test functions on a window.

    On each sub-interval ``[c_k, d_k]`` inside ``[t_window[0], t_window[-1]]``,
    the test function is ``phi_p(u) = (1 - u^2)^p`` where ``u in [-1, 1]`` is
    the affine coordinate mapping ``[c_k, d_k] -> [-1, 1]``.

    Args:
        t_window: Strictly increasing 1D timestamp array of shape ``(N_w,)``.
        config: Weak-form basis and quadrature configuration.

    Returns:
        ``TestFunctionBasis`` with ``psi``, ``dpsi``, and ``ddpsi`` arrays of
        shape ``(K, N_w)``.
    """
    t = np.asarray(t_window, dtype=np.float64)
    if t.ndim != 1 or t.size < 3:
        raise ValueError("t_window must be a 1D array with at least 3 samples.")
    if not np.all(np.diff(t) > 0):
        raise ValueError("t_window must be strictly increasing.")

    t_a = float(t[0])
    t_b = float(t[-1])
    width = t_b - t_a
    support_width = config.support_fraction * width
    k_count = config.n_test_functions
    p = config.polynomial_order

    if k_count == 1:
        starts = np.array([t_a], dtype=np.float64)
    else:
        starts = np.linspace(t_a, t_b - support_width, k_count, dtype=np.float64)

    psi = np.zeros((k_count, t.size), dtype=np.float64)
    dpsi = np.zeros((k_count, t.size), dtype=np.float64)
    ddpsi = np.zeros((k_count, t.size), dtype=np.float64)
    supports: list[tuple[float, float]] = []

    scale = 2.0 / support_width
    for k, c_k in enumerate(starts):
        d_k = float(c_k + support_width)
        supports.append((float(c_k), d_k))

        mask = (t >= c_k) & (t <= d_k)
        if not np.any(mask):
            raise RuntimeError(
                f"Test function {k} support [{c_k}, {d_k}] contains no grid samples."
            )

        u = scale * (t[mask] - 0.5 * (c_k + d_k))
        # Clamp numerical boundary jitter slightly outside [-1, 1] to exact endpoints.
        u = np.clip(u, -1.0, 1.0)
        one_minus_u2 = 1.0 - u * u

        phi = one_minus_u2**p
        dphi_du = -2.0 * p * u * (one_minus_u2 ** (p - 1))
        ddphi_du2 = (
            2.0 * p * (one_minus_u2 ** (p - 2)) * ((2.0 * p - 1.0) * (u * u) - 1.0)
        )

        psi_k = phi
        dpsi_k = scale * dphi_du
        ddpsi_k = (scale * scale) * ddphi_du2

        psi[k, mask] = psi_k
        dpsi[k, mask] = dpsi_k
        ddpsi[k, mask] = ddpsi_k

    if config.normalize_test_functions:
        norms = np.sqrt(_integrate(psi * psi, t, method=config.quadrature))
        if np.any(norms <= 0.0):
            raise RuntimeError("Encountered zero-norm test function on window grid.")
        norms_col = norms[:, np.newaxis]
        psi = psi / norms_col
        dpsi = dpsi / norms_col
        ddpsi = ddpsi / norms_col

    return TestFunctionBasis(
        t=t,
        psi=psi,
        dpsi=dpsi,
        ddpsi=ddpsi,
        supports=tuple(supports),
    )


def compute_window_weak_residuals(
    t_window: NDArray[np.float64],
    x_window: NDArray[np.float64],
    library: CandidateLibrary,
    delta: float,
    forcing_amplitude: float,
    forcing_frequency: float,
    config: WeakFormConfig | None = None,
) -> NDArray[np.float64]:
    """Compute signed weak-form residuals for one observation window.

    Uses only position observations ``x_window`` and known system constants
    ``(delta, F, omega)`` without differentiating ``x_window`` or accessing true
    regime labels.

    Args:
        t_window: Window time stamps of shape ``(N_w,)``.
        x_window: Observed position samples of shape ``(N_w,)``.
        library: Candidate model library of size ``M``.
        delta: Damping coefficient ``delta``.
        forcing_amplitude: Forcing amplitude ``F``.
        forcing_frequency: Forcing frequency ``omega``.
        config: Weak-form configuration (uses ``WeakFormConfig()`` if omitted).

    Returns:
        Array of signed weak-form residuals of shape ``(M, K)``.
    """
    cfg = config if config is not None else WeakFormConfig()
    t = np.asarray(t_window, dtype=np.float64)
    x = np.asarray(x_window, dtype=np.float64)
    if t.shape != x.shape or t.ndim != 1:
        raise ValueError(
            f"t_window and x_window must be 1D arrays of identical shape; "
            f"got {t.shape} and {x.shape}."
        )
    if not (np.all(np.isfinite(t)) and np.all(np.isfinite(x))):
        raise ValueError("t_window and x_window must contain only finite values.")
    if not (
        math.isfinite(delta)
        and math.isfinite(forcing_amplitude)
        and math.isfinite(forcing_frequency)
    ):
        raise ValueError("Physical parameters delta, F, and omega must be finite.")

    basis = build_polynomial_bump_basis(t, cfg)
    x_cubed = x**3
    forcing_wave = np.cos(forcing_frequency * t)

    # Precompute the five model-independent weak-form integrals across all K test functions.
    i_ddpsi_x = _integrate(basis.ddpsi * x[np.newaxis, :], t, method=cfg.quadrature)
    i_dpsi_x = _integrate(basis.dpsi * x[np.newaxis, :], t, method=cfg.quadrature)
    i_psi_x = _integrate(basis.psi * x[np.newaxis, :], t, method=cfg.quadrature)
    i_psi_x3 = _integrate(basis.psi * x_cubed[np.newaxis, :], t, method=cfg.quadrature)
    i_psi_cos = _integrate(
        basis.psi * forcing_wave[np.newaxis, :], t, method=cfg.quadrature
    )

    base_term = i_ddpsi_x - delta * i_dpsi_x - forcing_amplitude * i_psi_cos

    alphas = np.array([m.alpha for m in library], dtype=np.float64)[:, np.newaxis]
    betas = np.array([m.beta for m in library], dtype=np.float64)[:, np.newaxis]

    residuals = base_term[np.newaxis, :] + alphas * i_psi_x[np.newaxis, :] + betas * i_psi_x3[np.newaxis, :]
    return np.asarray(residuals, dtype=np.float64)


def _normalize_cost_matrix(
    raw_costs: NDArray[np.float64],
    mode: CostNormalization,
) -> NDArray[np.float64]:
    """Normalize a raw cost matrix ``(L, M)`` without mutating ``raw_costs``."""
    costs = np.array(raw_costs, dtype=np.float64, copy=True)

    if mode == "row_max":
        row_max = np.max(costs, axis=1, keepdims=True)
        safe_denom = np.where(row_max > 0.0, row_max, 1.0)
        return np.where(row_max > 0.0, costs / safe_denom, 0.0)

    if mode == "row_minmax":
        row_min = np.min(costs, axis=1, keepdims=True)
        row_span = np.max(costs, axis=1, keepdims=True) - row_min
        safe_span = np.where(row_span > 0.0, row_span, 1.0)
        return np.where(row_span > 0.0, (costs - row_min) / safe_span, 0.0)

    # mode == "global_max"
    global_max = float(np.max(costs))
    if global_max <= 0.0:
        return np.zeros_like(costs)
    return costs / global_max


def compute_reconstruction_cost_matrix(
    windows: Sequence[tuple[NDArray[np.float64], NDArray[np.float64]]],
    library: CandidateLibrary,
    delta: float,
    forcing_amplitude: float,
    forcing_frequency: float,
    config: WeakFormConfig | None = None,
) -> ReconstructionCostResult:
    """Evaluate weak-form reconstruction costs across all observation windows.

    Args:
        windows: Sequence of ``L`` tuples ``(t_window, x_window)``.
        library: Candidate model library of ``M`` models.
        delta: Damping coefficient ``delta``.
        forcing_amplitude: Forcing amplitude ``F``.
        forcing_frequency: Forcing frequency ``omega``.
        config: Weak-form configuration (defaults to ``WeakFormConfig()``).

    Returns:
        ``ReconstructionCostResult`` containing ``raw_residuals`` ``(L, M, K)``,
        ``raw_costs`` ``(L, M)``, and ``normalized_costs`` ``(L, M)``.
    """
    if not windows:
        raise ValueError("At least one observation window is required.")

    cfg = config if config is not None else WeakFormConfig()
    residual_blocks: list[NDArray[np.float64]] = []
    window_bounds: list[tuple[float, float]] = []

    for t_win, x_win in windows:
        res_mk = compute_window_weak_residuals(
            t_window=t_win,
            x_window=x_win,
            library=library,
            delta=delta,
            forcing_amplitude=forcing_amplitude,
            forcing_frequency=forcing_frequency,
            config=cfg,
        )
        residual_blocks.append(res_mk)
        window_bounds.append((float(t_win[0]), float(t_win[-1])))

    raw_residuals = np.stack(residual_blocks, axis=0)  # (L, M, K)
    squared_mean = np.mean(raw_residuals * raw_residuals, axis=2)  # (L, M)
    if cfg.aggregation == "mse":
        raw_costs = np.asarray(squared_mean, dtype=np.float64)
    else:
        raw_costs = np.asarray(np.sqrt(squared_mean), dtype=np.float64)

    normalized_costs = _normalize_cost_matrix(raw_costs, mode=cfg.normalization)

    return ReconstructionCostResult(
        raw_residuals=raw_residuals,
        raw_costs=raw_costs,
        normalized_costs=normalized_costs,
        candidate_labels=library.labels,
        window_bounds=tuple(window_bounds),
        aggregation=cfg.aggregation,
        normalization=cfg.normalization,
    )

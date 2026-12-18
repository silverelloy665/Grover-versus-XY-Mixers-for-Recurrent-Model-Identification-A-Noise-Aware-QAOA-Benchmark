"""Controlled, reproducible variational QAOA optimization via COBYLA."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import itertools
import math
import time

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import Bounds, minimize

from qaoa_model_selection.encodings.base import BaseDiscreteEncoding
from qaoa_model_selection.encodings.binary_grover import BinaryGroverEncoding
from qaoa_model_selection.encodings.domain_wall import DomainWallEncoding
from qaoa_model_selection.encodings.one_hot import OneHotEncoding
from qaoa_model_selection.optimisation.exact_solver import solve_exhaustive
from qaoa_model_selection.optimisation.objective import (
    evaluate_objective,
    validate_cost_matrix,
    validate_switching_penalty,
)


@dataclass(frozen=True, slots=True)
class CostNormalizationInfo:
    """Cost range normalization parameters over the feasible subspace.

    Attributes:
        c_min: Minimum feasible classical objective ``C_min``.
        c_max: Maximum feasible classical objective ``C_max``.
        cost_range: Positive span ``R_C = C_max - C_min``.
    """

    c_min: float
    c_max: float
    cost_range: float


@dataclass(frozen=True, slots=True)
class COBYLAOptimizerConfig:
    """Fixed deterministic COBYLA configuration shared across encodings.

    Attributes:
        num_restarts: Number of independent random restarts.
        max_evaluations: Maximum COBYLA objective evaluations per restart.
        rhobeg: Initial COBYLA trust-region radius.
        tol: COBYLA termination tolerance.
        seed: Fixed integer RNG seed used for matched restart initializations.
        lower_bound: Lower parameter bound for normalized angles (default ``0.0``).
        upper_bound: Upper parameter bound for normalized angles (default ``2 * pi``).
        trotter_steps: Product-formula repetition count for path mixers.
    """

    num_restarts: int = 8
    max_evaluations: int = 250
    rhobeg: float = 0.5
    tol: float = 1e-4
    seed: int = 42
    lower_bound: float = 0.0
    upper_bound: float = 2.0 * math.pi
    trotter_steps: int = 1

    def __post_init__(self) -> None:
        if self.num_restarts < 1:
            raise ValueError(f"num_restarts must be >= 1, got {self.num_restarts}.")
        if self.max_evaluations < 1:
            raise ValueError(
                f"max_evaluations must be >= 1, got {self.max_evaluations}."
            )
        if not math.isfinite(self.rhobeg) or self.rhobeg <= 0.0:
            raise ValueError(f"rhobeg must be finite and > 0, got {self.rhobeg!r}.")
        if not math.isfinite(self.tol) or self.tol <= 0.0:
            raise ValueError(f"tol must be finite and > 0, got {self.tol!r}.")
        if not (
            math.isfinite(self.lower_bound)
            and math.isfinite(self.upper_bound)
            and self.upper_bound > self.lower_bound
        ):
            raise ValueError(
                f"Invalid parameter bounds [{self.lower_bound}, {self.upper_bound}]."
            )
        if self.trotter_steps < 1:
            raise ValueError(f"trotter_steps must be >= 1, got {self.trotter_steps}.")


@dataclass(frozen=True, slots=True)
class RestartOptimizationResult:
    """Complete record for a single COBYLA optimization restart."""

    restart_index: int
    initial_normalized_gammas: tuple[float, ...]
    initial_normalized_betas: tuple[float, ...]
    final_normalized_gammas: tuple[float, ...]
    final_normalized_betas: tuple[float, ...]
    final_circuit_gammas: tuple[float, ...]
    final_circuit_betas: tuple[float, ...]
    initial_expected_cost: float
    initial_normalized_cost: float
    final_expected_cost: float
    final_normalized_cost: float
    final_optimal_probability: float
    final_feasible_probability: float
    final_optimality_gap: float
    optimizer_status: int
    optimizer_success: bool
    optimizer_message: str
    reached_eval_limit: bool
    num_evaluations: int
    runtime_seconds: float


@dataclass(frozen=True, slots=True)
class OptimizationBenchmarkSummary:
    """Aggregated statistics across all restarts for one encoding and depth."""

    encoding_name: str
    depth_p: int
    cost_normalization: CostNormalizationInfo
    mixer_local_width: float
    mixer_total_width: float
    classical_min_cost: float
    classical_runner_up_cost: float
    classical_optimality_gap: float
    classical_optimal_labels: tuple[str, ...]
    num_restarts: int
    total_evaluation_budget: int
    best_restart_index: int
    best_expected_cost: float
    best_normalized_cost: float
    median_expected_cost: float
    mean_expected_cost: float
    worst_expected_cost: float
    best_optimal_probability: float
    median_optimal_probability: float
    best_optimality_gap: float
    mean_evaluations: float
    successful_terminations: int
    eval_limit_hits: int
    restarts: tuple[RestartOptimizationResult, ...]


def compute_cost_normalization(
    cost_matrix: ArrayLike,
    switching_penalty: float,
) -> CostNormalizationInfo:
    """Compute ``C_min``, ``C_max``, and ``R_C = C_max - C_min`` over feasible states."""
    matrix = validate_cost_matrix(cost_matrix)
    gamma_s = validate_switching_penalty(switching_penalty)
    num_windows, num_models = matrix.shape

    feasible_costs = [
        evaluate_objective(matrix, combo, switching_penalty=gamma_s).total_cost
        for combo in itertools.product(range(num_models), repeat=num_windows)
    ]
    c_min = float(min(feasible_costs))
    c_max = float(max(feasible_costs))
    cost_range = c_max - c_min

    if not math.isfinite(cost_range) or cost_range <= 0.0:
        raise ValueError(
            f"Degenerate cost range R_C = {cost_range!r}; require finite R_C > 0."
        )
    return CostNormalizationInfo(c_min=c_min, c_max=c_max, cost_range=cost_range)


def normalize_expected_cost(
    expected_cost: float,
    norm_info: CostNormalizationInfo,
) -> float:
    """Map expected original objective ``<C>`` to normalized ``(<C> - C_min) / R_C``."""
    return (float(expected_cost) - norm_info.c_min) / norm_info.cost_range


def mixer_spectral_width(
    encoding: BaseDiscreteEncoding,
    num_windows: int = 2,
) -> tuple[float, float]:
    """Return ``(local_width, total_width)`` for the encoding's mixer Hamiltonian.

    - One-hot XY and domain-wall path Hamiltonians have local spectral width
      ``lambda_max - lambda_min`` of the ``M``-node path graph (``2 * sqrt(3)``
      for ``M = 5``), giving ``4 * sqrt(3)`` for ``L = 2``.
    - Binary rank-one projector ``|s_M><s_M|`` has eigenvalues ``{0, 1}``,
      giving ``local_width = 1.0`` and ``total_width = 2.0`` for ``L = 2``.
    """
    if num_windows < 1:
        raise ValueError(f"num_windows must be >= 1, got {num_windows}.")

    if isinstance(encoding, (OneHotEncoding, DomainWallEncoding)):
        from qaoa_model_selection.circuits.mixers import path_graph_hamiltonian_matrix

        evals = np.linalg.eigvalsh(path_graph_hamiltonian_matrix(encoding.num_models))
        local_width = float(evals[-1] - evals[0])
    elif isinstance(encoding, BinaryGroverEncoding):
        local_width = 1.0
    else:
        raise TypeError(f"Unsupported encoding type: {type(encoding).__name__}.")

    return local_width, float(num_windows) * local_width


def normalized_to_circuit_angles(
    normalized_gammas: Sequence[float],
    normalized_betas: Sequence[float],
    cost_range: float,
    mixer_total_width: float,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Map normalized ``[0, 2*pi]`` angles to raw circuit angles ``(gamma, beta)``."""
    if not math.isfinite(cost_range) or cost_range <= 0.0:
        raise ValueError(f"cost_range must be finite and > 0, got {cost_range!r}.")
    if not math.isfinite(mixer_total_width) or mixer_total_width <= 0.0:
        raise ValueError(
            f"mixer_total_width must be finite and > 0, got {mixer_total_width!r}."
        )
    if len(normalized_gammas) != len(normalized_betas):
        raise ValueError("normalized_gammas and normalized_betas must have equal length.")

    circuit_gammas: list[float] = []
    circuit_betas: list[float] = []
    for g_tilde, b_tilde in zip(normalized_gammas, normalized_betas):
        gf = float(g_tilde)
        bf = float(b_tilde)
        if not (math.isfinite(gf) and math.isfinite(bf)):
            raise ValueError("All normalized angles must be finite.")
        circuit_gammas.append(gf / cost_range)
        circuit_betas.append(bf / mixer_total_width)

    return tuple(circuit_gammas), tuple(circuit_betas)


def generate_matched_initial_points(
    depth_p: int,
    config: COBYLAOptimizerConfig,
) -> NDArray[np.float64]:
    """Generate deterministic initial normalized points shared across encodings.

    Derives an independent ``SeedSequence`` from ``(config.seed, depth_p)`` so
    ``p = 2`` is never warm-started from ``p = 1`` and all three encodings start
    from identical normalized parameters at a given depth.
    """
    if depth_p < 1:
        raise ValueError(f"depth_p must be >= 1, got {depth_p}.")
    seq = np.random.SeedSequence([config.seed, depth_p])
    rng = np.random.default_rng(seq)
    return rng.uniform(
        low=config.lower_bound,
        high=config.upper_bound,
        size=(config.num_restarts, 2 * depth_p),
    )


def optimize_qaoa_parameters(
    encoding: BaseDiscreteEncoding,
    cost_matrix: ArrayLike,
    switching_penalty: float,
    depth_p: int,
    config: COBYLAOptimizerConfig | None = None,
    initial_points: ArrayLike | None = None,
) -> OptimizationBenchmarkSummary:
    """Optimize normalized QAOA parameters using fixed multi-restart COBYLA.

    Minimizes normalized expected cost ``(<C> - C_min) / R_C`` over normalized
    angles ``[0, 2*pi]^{2p}`` mapped into the existing CP-06 circuit builder via
    ``gamma_circuit = gamma_tilde / R_C`` and ``beta_circuit = beta_tilde / Delta_total``.
    """
    if depth_p < 1:
        raise ValueError(
            f"Optimization requires depth_p >= 1 (p=0 has no free angles), got {depth_p}."
        )
    from qaoa_model_selection.circuits.qaoa import build_qaoa_circuit
    from qaoa_model_selection.simulation.statevector import evaluate_qaoa_statevector

    cfg = config if config is not None else COBYLAOptimizerConfig()
    matrix = validate_cost_matrix(cost_matrix)
    gamma_s = validate_switching_penalty(switching_penalty)
    num_windows, num_models = matrix.shape
    if num_models != encoding.num_models:
        raise ValueError(
            f"cost_matrix has M={num_models} columns, but encoding expects M={encoding.num_models}."
        )

    norm_info = compute_cost_normalization(matrix, gamma_s)
    local_width, total_width = mixer_spectral_width(encoding, num_windows=num_windows)

    ex_ref = solve_exhaustive(
        matrix,
        switching_penalty=gamma_s,
        candidate_labels=encoding.candidate_labels,
    )
    assert ex_ref.best_labels is not None
    assert ex_ref.runner_up_cost is not None
    assert ex_ref.optimality_gap is not None

    if initial_points is None:
        starts = generate_matched_initial_points(depth_p, cfg)
    else:
        starts = np.asarray(initial_points, dtype=np.float64)
        expected_shape = (cfg.num_restarts, 2 * depth_p)
        if starts.shape != expected_shape:
            raise ValueError(
                f"initial_points must have shape {expected_shape}, got {starts.shape}."
            )
        if not np.all(np.isfinite(starts)):
            raise ValueError("initial_points must contain only finite values.")
        if np.any(starts < cfg.lower_bound) or np.any(starts > cfg.upper_bound):
            raise ValueError(
                f"initial_points must lie within [{cfg.lower_bound}, {cfg.upper_bound}]."
            )

    bounds = Bounds(
        np.full(2 * depth_p, cfg.lower_bound, dtype=np.float64),
        np.full(2 * depth_p, cfg.upper_bound, dtype=np.float64),
    )

    restarts: list[RestartOptimizationResult] = []
    for restart_idx in range(cfg.num_restarts):
        x0 = starts[restart_idx]
        init_g_norm = tuple(float(v) for v in x0[:depth_p])
        init_b_norm = tuple(float(v) for v in x0[depth_p:])

        init_g_circ, init_b_circ = normalized_to_circuit_angles(
            init_g_norm, init_b_norm, norm_info.cost_range, total_width
        )
        init_eval = evaluate_qaoa_statevector(
            build_qaoa_circuit(
                encoding=encoding,
                cost_matrix=matrix,
                switching_penalty=gamma_s,
                gammas=init_g_circ,
                betas=init_b_circ,
                trotter_steps=cfg.trotter_steps,
            )
        )

        def _objective(vec: NDArray[np.float64]) -> float:
            g_norm = tuple(float(v) for v in vec[:depth_p])
            b_norm = tuple(float(v) for v in vec[depth_p:])
            g_circ, b_circ = normalized_to_circuit_angles(
                g_norm, b_norm, norm_info.cost_range, total_width
            )
            art = build_qaoa_circuit(
                encoding=encoding,
                cost_matrix=matrix,
                switching_penalty=gamma_s,
                gammas=g_circ,
                betas=b_circ,
                trotter_steps=cfg.trotter_steps,
            )
            sim = evaluate_qaoa_statevector(art)
            return normalize_expected_cost(sim.expected_objective, norm_info)

        t0 = time.perf_counter()
        opt_res = minimize(
            _objective,
            x0=x0,
            method="COBYLA",
            bounds=bounds,
            tol=cfg.tol,
            options={"maxiter": cfg.max_evaluations, "rhobeg": cfg.rhobeg},
        )
        elapsed = time.perf_counter() - t0

        x_final = np.clip(np.asarray(opt_res.x, dtype=np.float64), cfg.lower_bound, cfg.upper_bound)
        final_g_norm = tuple(float(v) for v in x_final[:depth_p])
        final_b_norm = tuple(float(v) for v in x_final[depth_p:])
        final_g_circ, final_b_circ = normalized_to_circuit_angles(
            final_g_norm, final_b_norm, norm_info.cost_range, total_width
        )
        final_sim = evaluate_qaoa_statevector(
            build_qaoa_circuit(
                encoding=encoding,
                cost_matrix=matrix,
                switching_penalty=gamma_s,
                gammas=final_g_circ,
                betas=final_b_circ,
                trotter_steps=cfg.trotter_steps,
            )
        )

        msg = str(opt_res.message)
        status = int(opt_res.status)
        nfev = int(opt_res.nfev)
        hit_limit = (not bool(opt_res.success)) and (
            status == 3 or "MAXFUN" in msg.upper() or nfev >= cfg.max_evaluations
        )

        restarts.append(
            RestartOptimizationResult(
                restart_index=restart_idx,
                initial_normalized_gammas=init_g_norm,
                initial_normalized_betas=init_b_norm,
                final_normalized_gammas=final_g_norm,
                final_normalized_betas=final_b_norm,
                final_circuit_gammas=final_g_circ,
                final_circuit_betas=final_b_circ,
                initial_expected_cost=init_eval.expected_objective,
                initial_normalized_cost=normalize_expected_cost(
                    init_eval.expected_objective, norm_info
                ),
                final_expected_cost=final_sim.expected_objective,
                final_normalized_cost=normalize_expected_cost(
                    final_sim.expected_objective, norm_info
                ),
                final_optimal_probability=final_sim.optimal_assignment_probability,
                final_feasible_probability=final_sim.feasible_probability,
                final_optimality_gap=final_sim.expected_objective_gap,
                optimizer_status=status,
                optimizer_success=bool(opt_res.success),
                optimizer_message=msg,
                reached_eval_limit=hit_limit,
                num_evaluations=nfev,
                runtime_seconds=elapsed,
            )
        )

    final_costs = np.array([r.final_expected_cost for r in restarts], dtype=np.float64)
    final_probs = np.array(
        [r.final_optimal_probability for r in restarts], dtype=np.float64
    )
    eval_counts = np.array([r.num_evaluations for r in restarts], dtype=np.float64)
    best_idx = int(np.argmin(final_costs))
    best_restart = restarts[best_idx]

    return OptimizationBenchmarkSummary(
        encoding_name=encoding.name,
        depth_p=depth_p,
        cost_normalization=norm_info,
        mixer_local_width=local_width,
        mixer_total_width=total_width,
        classical_min_cost=ex_ref.min_cost,
        classical_runner_up_cost=ex_ref.runner_up_cost,
        classical_optimality_gap=ex_ref.optimality_gap,
        classical_optimal_labels=ex_ref.best_labels,
        num_restarts=cfg.num_restarts,
        total_evaluation_budget=cfg.num_restarts * cfg.max_evaluations,
        best_restart_index=best_idx,
        best_expected_cost=best_restart.final_expected_cost,
        best_normalized_cost=best_restart.final_normalized_cost,
        median_expected_cost=float(np.median(final_costs)),
        mean_expected_cost=float(np.mean(final_costs)),
        worst_expected_cost=float(np.max(final_costs)),
        best_optimal_probability=best_restart.final_optimal_probability,
        median_optimal_probability=float(np.median(final_probs)),
        best_optimality_gap=best_restart.final_optimality_gap,
        mean_evaluations=float(np.mean(eval_counts)),
        successful_terminations=sum(1 for r in restarts if r.optimizer_success),
        eval_limit_hits=sum(1 for r in restarts if r.reached_eval_limit),
        restarts=tuple(restarts),
    )

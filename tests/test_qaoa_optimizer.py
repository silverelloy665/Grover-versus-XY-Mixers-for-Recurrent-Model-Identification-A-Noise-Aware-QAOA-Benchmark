"""Tests for controlled normalized COBYLA QAOA optimization."""

from __future__ import annotations

import math

import numpy as np
import pytest

from qaoa_model_selection.circuits import build_qaoa_circuit
from qaoa_model_selection.dynamics import generate_switching_duffing_benchmark
from qaoa_model_selection.encodings import (
    BinaryGroverEncoding,
    DomainWallEncoding,
    OneHotEncoding,
)
from qaoa_model_selection.optimisation import (
    COBYLAOptimizerConfig,
    compute_cost_normalization,
    generate_matched_initial_points,
    mixer_spectral_width,
    normalize_expected_cost,
    normalized_to_circuit_angles,
    optimize_qaoa_parameters,
    solve_dynamic_programming,
)
from qaoa_model_selection.simulation import evaluate_qaoa_statevector


ENCODINGS = [
    OneHotEncoding(),
    DomainWallEncoding(),
    BinaryGroverEncoding(),
]


@pytest.fixture(scope="module")
def cp01_costs() -> np.ndarray:
    """Regenerate live CP-01 raw reconstruction matrix."""
    return generate_switching_duffing_benchmark().cost_result.raw_costs


def test_cost_and_mixer_normalization_properties(cp01_costs: np.ndarray) -> None:
    """Verify cost range normalization, spectral widths, and angle conversion."""
    norm_info = compute_cost_normalization(cp01_costs, switching_penalty=0.05)
    assert norm_info.c_min == pytest.approx(0.05010764, abs=1e-6)
    assert norm_info.c_max == pytest.approx(36.488788, abs=1e-5)
    assert norm_info.cost_range == pytest.approx(norm_info.c_max - norm_info.c_min)
    assert normalize_expected_cost(norm_info.c_min, norm_info) == pytest.approx(0.0)
    assert normalize_expected_cost(norm_info.c_max, norm_info) == pytest.approx(1.0)

    # Degenerate constant matrix (R_C = 0) must be rejected.
    with pytest.raises(ValueError, match="Degenerate cost range"):
        compute_cost_normalization(np.ones((2, 5)), switching_penalty=0.0)

    # Spectral widths for L=2, M=5.
    w_oh_loc, w_oh_tot = mixer_spectral_width(OneHotEncoding(), num_windows=2)
    w_dw_loc, w_dw_tot = mixer_spectral_width(DomainWallEncoding(), num_windows=2)
    w_bg_loc, w_bg_tot = mixer_spectral_width(BinaryGroverEncoding(), num_windows=2)

    assert w_oh_loc == pytest.approx(2.0 * math.sqrt(3.0), abs=1e-12)
    assert w_oh_tot == pytest.approx(4.0 * math.sqrt(3.0), abs=1e-12)
    assert w_dw_loc == pytest.approx(2.0 * math.sqrt(3.0), abs=1e-12)
    assert w_dw_tot == pytest.approx(4.0 * math.sqrt(3.0), abs=1e-12)
    assert w_bg_loc == pytest.approx(1.0, abs=1e-12)
    assert w_bg_tot == pytest.approx(2.0, abs=1e-12)

    # Subtracting C_min from cost matrix shifts only global phase, not probabilities.
    g_tilde = (1.2, 2.3)
    b_tilde = (0.8, 1.5)
    g_circ, b_circ = normalized_to_circuit_angles(
        g_tilde, b_tilde, norm_info.cost_range, w_bg_tot
    )
    assert g_circ[0] == pytest.approx(1.2 / norm_info.cost_range)
    assert b_circ[1] == pytest.approx(1.5 / w_bg_tot)

    enc = BinaryGroverEncoding()
    shifted_matrix = cp01_costs - (norm_info.c_min / 2.0)
    sim_orig = evaluate_qaoa_statevector(
        build_qaoa_circuit(enc, cp01_costs, 0.05, g_circ, b_circ)
    )
    sim_shift = evaluate_qaoa_statevector(
        build_qaoa_circuit(enc, shifted_matrix, 0.05, g_circ, b_circ)
    )
    for k in sim_orig.feasible_distribution:
        assert sim_orig.feasible_distribution[k] == pytest.approx(
            sim_shift.feasible_distribution[k], abs=1e-12
        )


def test_matched_initial_points_and_seed_reproducibility(cp01_costs: np.ndarray) -> None:
    """Verify matched starts across encodings, independence of p=1 vs p=2, and determinism."""
    cfg = COBYLAOptimizerConfig(num_restarts=3, max_evaluations=25, seed=123)
    pts_p1 = generate_matched_initial_points(depth_p=1, config=cfg)
    pts_p2 = generate_matched_initial_points(depth_p=2, config=cfg)

    assert pts_p1.shape == (3, 2)
    assert pts_p2.shape == (3, 4)
    assert np.all(pts_p1 >= 0.0) and np.all(pts_p1 <= 2.0 * math.pi)
    assert np.all(pts_p2 >= 0.0) and np.all(pts_p2 <= 2.0 * math.pi)
    # p=2 is not warm-started from p=1.
    assert not np.allclose(pts_p1[:, 0], pts_p2[:, 0])

    sum_a = optimize_qaoa_parameters(
        BinaryGroverEncoding(), cp01_costs, 0.05, depth_p=1, config=cfg
    )
    sum_b = optimize_qaoa_parameters(
        BinaryGroverEncoding(), cp01_costs, 0.05, depth_p=1, config=cfg
    )
    for r_a, r_b in zip(sum_a.restarts, sum_b.restarts):
        assert r_a.initial_normalized_gammas == r_b.initial_normalized_gammas
        assert r_a.final_normalized_gammas == r_b.final_normalized_gammas
        assert r_a.final_expected_cost == pytest.approx(r_b.final_expected_cost, abs=1e-14)
        assert r_a.num_evaluations == r_b.num_evaluations


@pytest.mark.parametrize("encoding", ENCODINGS, ids=lambda e: e.name)
@pytest.mark.parametrize("depth_p", [1, 2])
def test_deterministic_optimizer_run_all_encodings_and_depths(
    encoding,
    depth_p: int,
    cp01_costs: np.ndarray,
) -> None:
    """Run one deterministic optimization per encoding/depth and verify invariants."""
    cfg = COBYLAOptimizerConfig(num_restarts=2, max_evaluations=40, seed=7)
    dp_ref = solve_dynamic_programming(
        cp01_costs, switching_penalty=0.05, candidate_labels=encoding.candidate_labels
    )
    summary = optimize_qaoa_parameters(
        encoding=encoding,
        cost_matrix=cp01_costs,
        switching_penalty=0.05,
        depth_p=depth_p,
        config=cfg,
    )

    assert summary.num_restarts == 2
    assert len(summary.restarts) == 2
    assert summary.classical_min_cost == pytest.approx(dp_ref.min_cost, abs=1e-15)
    assert summary.best_expected_cost >= dp_ref.min_cost - 1e-12
    assert summary.best_optimality_gap == pytest.approx(
        summary.best_expected_cost - dp_ref.min_cost, abs=1e-12
    )
    assert summary.worst_expected_cost >= summary.median_expected_cost >= summary.best_expected_cost

    for r in summary.restarts:
        assert r.final_feasible_probability == pytest.approx(1.0, abs=1e-11)
        assert all(0.0 <= g <= 2.0 * math.pi for g in r.final_normalized_gammas)
        assert all(0.0 <= b <= 2.0 * math.pi for b in r.final_normalized_betas)


def test_evaluation_limit_tracking_and_invalid_inputs(cp01_costs: np.ndarray) -> None:
    """Verify eval-limit reporting and rejection of invalid optimizer inputs."""
    enc = BinaryGroverEncoding()
    tight_cfg = COBYLAOptimizerConfig(num_restarts=2, max_evaluations=4, seed=9)
    summary = optimize_qaoa_parameters(
        enc, cp01_costs, switching_penalty=0.05, depth_p=1, config=tight_cfg
    )
    assert summary.eval_limit_hits >= 1
    assert summary.successful_terminations + summary.eval_limit_hits <= summary.num_restarts
    for r in summary.restarts:
        assert r.num_evaluations <= 4

    with pytest.raises(ValueError, match="depth_p"):
        optimize_qaoa_parameters(enc, cp01_costs, 0.05, depth_p=0)
    with pytest.raises(ValueError, match="num_restarts"):
        COBYLAOptimizerConfig(num_restarts=0)
    with pytest.raises(ValueError, match="rhobeg"):
        COBYLAOptimizerConfig(rhobeg=-0.1)
    with pytest.raises(ValueError, match="tol"):
        COBYLAOptimizerConfig(tol=np.nan)
    with pytest.raises(ValueError, match="finite"):
        optimize_qaoa_parameters(
            enc,
            cp01_costs,
            0.05,
            depth_p=1,
            config=COBYLAOptimizerConfig(num_restarts=1, max_evaluations=10),
            initial_points=np.array([[np.nan, 1.0]]),
        )
    with pytest.raises(ValueError, match="lie within"):
        optimize_qaoa_parameters(
            enc,
            cp01_costs,
            0.05,
            depth_p=1,
            config=COBYLAOptimizerConfig(num_restarts=1, max_evaluations=10),
            initial_points=np.array([[-0.5, 1.0]]),
        )

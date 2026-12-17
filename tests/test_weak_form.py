"""Tests for weak-form mathematical reconstruction and cost-matrix properties."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from qaoa_model_selection.dynamics import (
    CandidateLibrary,
    CandidateModel,
    DuffingConfig,
    ObservationConfig,
    WeakFormConfig,
    build_polynomial_bump_basis,
    compute_reconstruction_cost_matrix,
    compute_window_weak_residuals,
    default_candidate_library,
    generate_switching_duffing_benchmark,
)


def test_weak_form_integration_by_parts_identity() -> None:
    """Test 4: Validate integration-by-parts on an analytical smooth signal."""
    t = np.linspace(0.0, 10.0, 2001, dtype=np.float64)
    omega_sig = 1.3
    x = np.sin(omega_sig * t) + 0.4 * np.cos(2.0 * omega_sig * t)
    dx = omega_sig * np.cos(omega_sig * t) - 0.8 * omega_sig * np.sin(2.0 * omega_sig * t)
    ddx = -(omega_sig**2) * np.sin(omega_sig * t) - 1.6 * (omega_sig**2) * np.cos(
        2.0 * omega_sig * t
    )

    cfg = WeakFormConfig(
        n_test_functions=4,
        polynomial_order=4,
        support_fraction=0.5,
        quadrature="trapezoid",
    )
    basis = build_polynomial_bump_basis(t, cfg)

    # Boundary conditions on each compact support [c_k, d_k].
    for k in range(cfg.n_test_functions):
        assert basis.psi[k, 0] == pytest.approx(0.0, abs=1e-14)
        assert basis.psi[k, -1] == pytest.approx(0.0, abs=1e-14)
        assert basis.dpsi[k, 0] == pytest.approx(0.0, abs=1e-14)
        assert basis.dpsi[k, -1] == pytest.approx(0.0, abs=1e-14)

    lhs_first = -np.trapezoid(basis.dpsi * x[np.newaxis, :], x=t, axis=1)
    rhs_first = np.trapezoid(basis.psi * dx[np.newaxis, :], x=t, axis=1)
    np.testing.assert_allclose(lhs_first, rhs_first, atol=1e-6, rtol=1e-6)

    lhs_second = np.trapezoid(basis.ddpsi * x[np.newaxis, :], x=t, axis=1)
    rhs_second = np.trapezoid(basis.psi * ddx[np.newaxis, :], x=t, axis=1)
    np.testing.assert_allclose(lhs_second, rhs_second, atol=1e-5, rtol=1e-5)


def test_weak_form_exact_linear_ode_residual_near_zero() -> None:
    """Test 4b: Weak-form residual vanishes for an exact analytical harmonic solution."""
    # Choose x(t) = cos(omega * t), so x'' + delta * x' + alpha * x + 0 * x^3 = F * cos(omega * t)
    # holds if delta = 0 and alpha - omega^2 = F -> F = alpha - omega^2.
    omega = 1.7
    alpha_true = 3.2
    delta = 0.0
    forcing_amp = alpha_true - omega**2

    t = np.linspace(0.0, 8.0, 1601, dtype=np.float64)
    x = np.cos(omega * t)

    lib = CandidateLibrary(
        (
            CandidateModel(label="TRUE", alpha=alpha_true, beta=0.0, identifier="exact"),
            CandidateModel(label="WRONG", alpha=alpha_true + 1.0, beta=0.0, identifier="shifted"),
        )
    )
    residuals = compute_window_weak_residuals(
        t_window=t,
        x_window=x,
        library=lib,
        delta=delta,
        forcing_amplitude=forcing_amp,
        forcing_frequency=omega,
    )
    assert np.max(np.abs(residuals[0])) < 1e-6
    assert np.min(np.abs(residuals[1])) > 1e-2


def test_noisy_position_handling_without_differentiation() -> None:
    """Test 5: Handle noisy position measurements where finite differences blow up."""
    dataset = generate_switching_duffing_benchmark(
        observation_config=ObservationConfig(noise_std=0.08, seed=123),
    )

    # Confirm position-only observation contract on windows.
    window_fields = {f.name for f in dataclasses.fields(dataset.windows[0])}
    assert "x_observed" in window_fields
    assert "v" not in window_fields
    assert "velocity" not in window_fields

    # Naive finite-difference second derivative would have huge variance ~ noise_std / dt^2 = 800.
    dt = float(dataset.t[1] - dataset.t[0])
    naive_ddx = np.diff(dataset.x_observed, n=2) / (dt**2)
    assert np.std(naive_ddx) > 100.0

    # Weak-form reconstruction remains finite, stable, and recovers true regimes B -> D.
    assert np.all(np.isfinite(dataset.cost_result.raw_residuals))
    assert np.all(np.isfinite(dataset.cost_result.raw_costs))
    assert dataset.cost_result.best_labels() == ("B", "D")


def test_reconstruction_cost_matrix_dimensions_and_separation() -> None:
    """Test 6: Verify shapes, finiteness, and separation of raw vs normalized costs."""
    dataset = generate_switching_duffing_benchmark()
    result = dataset.cost_result

    assert result.raw_residuals.shape == (2, 5, dataset.weak_form_config.n_test_functions)
    assert result.raw_costs.shape == (2, 5)
    assert result.normalized_costs.shape == (2, 5)
    assert result.candidate_labels == ("A", "B", "C", "D", "E")
    assert result.window_bounds == ((0.0, 10.0), (10.0, 20.0))

    assert np.all(np.isfinite(result.raw_residuals))
    assert np.all(np.isfinite(result.raw_costs))
    assert np.all(np.isfinite(result.normalized_costs))
    assert np.all(result.raw_costs >= 0.0)
    assert np.all(result.normalized_costs >= 0.0)

    # Raw costs are not overwritten by normalization.
    assert not np.allclose(result.raw_costs, result.normalized_costs)
    np.testing.assert_allclose(
        result.raw_costs,
        np.mean(result.raw_residuals**2, axis=2),
        atol=1e-15,
    )
    np.testing.assert_allclose(np.max(result.normalized_costs, axis=1), np.ones(2))

    # Check alternative normalization modes preserve raw_costs identically.
    windows = [(w.t, w.x_observed) for w in dataset.windows]
    lib = default_candidate_library()
    minmax_res = compute_reconstruction_cost_matrix(
        windows=windows,
        library=lib,
        delta=dataset.duffing_config.delta,
        forcing_amplitude=dataset.duffing_config.forcing_amplitude,
        forcing_frequency=dataset.duffing_config.forcing_frequency,
        config=WeakFormConfig(normalization="row_minmax"),
    )
    np.testing.assert_allclose(minmax_res.raw_costs, result.raw_costs, atol=1e-15)
    np.testing.assert_allclose(np.min(minmax_res.normalized_costs, axis=1), np.zeros(2))
    np.testing.assert_allclose(np.max(minmax_res.normalized_costs, axis=1), np.ones(2))


@pytest.mark.parametrize(
    ("regime_labels", "noise_std"),
    [
        (("B", "D"), 0.0),
        (("B", "D"), 0.01),
        (("C", "A"), 0.01),
        (("E", "B"), 0.01),
    ],
)
def test_ground_truth_regime_recovery(
    regime_labels: tuple[str, str],
    noise_std: float,
) -> None:
    """Test 7: True model achieves lowest cost without hardcoding regime order."""
    duffing_cfg = DuffingConfig(regime_labels=regime_labels)
    obs_cfg = ObservationConfig(noise_std=noise_std, seed=42)
    dataset = generate_switching_duffing_benchmark(
        duffing_config=duffing_cfg,
        observation_config=obs_cfg,
    )

    assert dataset.cost_result.best_labels() == regime_labels
    for win_idx, true_label in enumerate(regime_labels):
        true_col = dataset.library.index_of(true_label)
        row = dataset.cost_result.raw_costs[win_idx]
        other_min = np.min(np.delete(row, true_col))
        assert row[true_col] < 0.05 * other_min

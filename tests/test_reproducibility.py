"""Reproducibility tests for trajectory simulation, noise, and weak-form costs."""

from __future__ import annotations

import numpy as np

from qaoa_model_selection.dynamics import (
    DuffingConfig,
    ObservationConfig,
    WeakFormConfig,
    generate_switching_duffing_benchmark,
)


def test_identical_seed_produces_identical_outputs() -> None:
    """Test 2: Identical config and RNG seed yield bit-for-bit identical outputs."""
    duffing_cfg = DuffingConfig(regime_labels=("B", "D"))
    obs_cfg = ObservationConfig(noise_std=0.01, seed=2026)
    wf_cfg = WeakFormConfig(n_test_functions=8, polynomial_order=4)

    ds_first = generate_switching_duffing_benchmark(
        duffing_config=duffing_cfg,
        observation_config=obs_cfg,
        weak_form_config=wf_cfg,
    )
    ds_second = generate_switching_duffing_benchmark(
        duffing_config=duffing_cfg,
        observation_config=obs_cfg,
        weak_form_config=wf_cfg,
    )

    np.testing.assert_array_equal(ds_first.t, ds_second.t)
    np.testing.assert_array_equal(ds_first.x_clean, ds_second.x_clean)
    np.testing.assert_array_equal(ds_first.x_observed, ds_second.x_observed)
    np.testing.assert_array_equal(
        ds_first.cost_result.raw_residuals,
        ds_second.cost_result.raw_residuals,
    )
    np.testing.assert_array_equal(
        ds_first.cost_result.raw_costs,
        ds_second.cost_result.raw_costs,
    )
    np.testing.assert_array_equal(
        ds_first.cost_result.normalized_costs,
        ds_second.cost_result.normalized_costs,
    )


def test_distinct_seeds_perturb_observations_only() -> None:
    """Different RNG seeds keep clean trajectory identical and vary noise realizations."""
    duffing_cfg = DuffingConfig(regime_labels=("B", "D"))
    ds_seed_a = generate_switching_duffing_benchmark(
        duffing_config=duffing_cfg,
        observation_config=ObservationConfig(noise_std=0.02, seed=10),
    )
    ds_seed_b = generate_switching_duffing_benchmark(
        duffing_config=duffing_cfg,
        observation_config=ObservationConfig(noise_std=0.02, seed=99),
    )

    np.testing.assert_array_equal(ds_seed_a.x_clean, ds_seed_b.x_clean)
    assert not np.array_equal(ds_seed_a.x_observed, ds_seed_b.x_observed)
    assert not np.array_equal(
        ds_seed_a.cost_result.raw_costs,
        ds_seed_b.cost_result.raw_costs,
    )

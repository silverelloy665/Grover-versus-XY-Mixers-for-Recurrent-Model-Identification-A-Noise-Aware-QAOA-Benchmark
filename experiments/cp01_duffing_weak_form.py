"""Reproducible CP-01 example: switching Duffing B -> D and weak-form cost matrix."""

from __future__ import annotations

import numpy as np

from qaoa_model_selection.dynamics import (
    DuffingConfig,
    ObservationConfig,
    WeakFormConfig,
    generate_switching_duffing_benchmark,
)


def main() -> None:
    """Run the canonical CP-01 benchmark and print trajectory and cost summaries."""
    duffing_cfg = DuffingConfig(
        t_start=0.0,
        t_end=20.0,
        switching_times=(10.0,),
        regime_labels=("B", "D"),
        x0=0.5,
        v0=0.0,
        delta=0.2,
        forcing_amplitude=2.5,
        forcing_frequency=1.4,
        samples_per_segment=1001,
    )
    obs_cfg = ObservationConfig(noise_std=0.01, seed=42)
    wf_cfg = WeakFormConfig(
        n_test_functions=8,
        polynomial_order=4,
        support_fraction=0.45,
        normalize_test_functions=True,
        quadrature="trapezoid",
        aggregation="mse",
        normalization="row_max",
    )

    dataset = generate_switching_duffing_benchmark(
        duffing_config=duffing_cfg,
        observation_config=obs_cfg,
        weak_form_config=wf_cfg,
    )
    cost = dataset.cost_result

    print("=== CP-01 Switching Duffing & Weak-Form Reconstruction ===")
    print(f"Samples: {dataset.t.size}, Time span: [{dataset.t[0]:.1f}, {dataset.t[-1]:.1f}]")
    print(f"True switching sequence: {' -> '.join(dataset.true_regime_labels)}")
    print(
        f"Clean position range: [{dataset.x_clean.min():.6f}, {dataset.x_clean.max():.6f}]"
    )
    print(
        f"Noisy position range: [{dataset.x_observed.min():.6f}, {dataset.x_observed.max():.6f}]"
    )
    print(f"Noise std: {obs_cfg.noise_std}, RNG seed: {obs_cfg.seed}")
    print(f"Candidates: {cost.candidate_labels}")
    print("Raw reconstruction cost matrix D_raw (shape 2x5, MSE over K=8 test functions):")
    print(np.array2string(cost.raw_costs, precision=6, suppress_small=False))
    print("Normalized reconstruction cost matrix D_norm (row-max scaled):")
    print(np.array2string(cost.normalized_costs, precision=6, suppress_small=False))
    print(f"Minimum-cost recovered labels: {cost.best_labels()}")


if __name__ == "__main__":
    main()

"""CP-02 classical exact reference experiment connected to CP-01 raw costs."""

from __future__ import annotations

import numpy as np

from qaoa_model_selection.dynamics import generate_switching_duffing_benchmark
from qaoa_model_selection.optimisation import (
    solve_dynamic_programming,
    solve_exhaustive,
)


def main() -> None:
    """Run CP-02 exact solvers on the actual CP-01 raw reconstruction matrix."""
    dataset = generate_switching_duffing_benchmark()
    raw_costs = dataset.cost_result.raw_costs
    norm_costs = dataset.cost_result.normalized_costs
    labels = dataset.cost_result.candidate_labels

    gamma_default = 0.05
    ex_res = solve_exhaustive(
        raw_costs, switching_penalty=gamma_default, candidate_labels=labels
    )
    dp_res = solve_dynamic_programming(
        raw_costs, switching_penalty=gamma_default, candidate_labels=labels
    )

    print("=== CP-02 Exact Classical Reference Solver ===")
    print(f"True regime sequence (validation target): {dataset.true_regime_labels}")
    print(f"Candidate labels: {labels}")
    print("Actual CP-01 raw reconstruction cost matrix D_raw (shape 2x5):")
    print(np.array2string(raw_costs, precision=6, suppress_small=False))

    print(f"\n--- Results at gamma_s = {gamma_default} ---")
    print(
        f"Exhaustive best: {ex_res.best_labels} (indices {ex_res.best_assignment}), "
        f"min_cost = {ex_res.min_cost:.8f}"
    )
    print(
        f"DP best:         {dp_res.best_labels} (indices {dp_res.best_assignment}), "
        f"min_cost = {dp_res.min_cost:.8f}"
    )
    print(
        f"Runner-up:       {ex_res.second_best_labels} (indices {ex_res.second_best_assignment}), "
        f"cost = {ex_res.runner_up_cost:.8f}, optimality_gap = {ex_res.optimality_gap:.8f}"
    )
    print(
        f"Num optimal: {ex_res.num_optimal}, total evaluated: {ex_res.total_evaluated}, "
        f"DP transitions: {dp_res.dp_transitions_evaluated}"
    )

    print("\nTop 8 sorted assignments (Exhaustive, gamma_s = 0.05):")
    for rank, entry in enumerate(ex_res.sorted_assignments[:8], start=1):
        print(
            f"  {rank:2d}. {entry.labels} | total={entry.total_cost:.8f} "
            f"(recon={entry.reconstruction_cost:.8f}, switch={entry.switching_cost:.4f})"
        )

    print("\n--- Switching-penalty sensitivity sweep (raw costs) ---")
    gammas = (0.0, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 3.0, 5.0)
    for gamma in gammas:
        ex_g = solve_exhaustive(raw_costs, switching_penalty=gamma, candidate_labels=labels)
        dp_g = solve_dynamic_programming(
            raw_costs, switching_penalty=gamma, candidate_labels=labels
        )
        assert ex_g.best_assignment == dp_g.best_assignment
        assert np.isclose(ex_g.min_cost, dp_g.min_cost, rtol=1e-12, atol=1e-15)
        runner_gap = (
            f"{ex_g.optimality_gap:.6f}" if ex_g.optimality_gap is not None else "N/A"
        )
        print(
            f"  gamma_s={gamma:<4.2f} -> best={ex_g.best_labels} "
            f"cost={ex_g.min_cost:.6f} runner_up={ex_g.second_best_labels} "
            f"gap={runner_gap}"
        )

    print("\n--- Comparison: unscaled gamma_s on row-max normalised costs ---")
    for gamma in (0.05, 0.2, 0.5):
        ex_n = solve_exhaustive(norm_costs, switching_penalty=gamma, candidate_labels=labels)
        print(
            f"  norm_costs, gamma_s={gamma:<4.2f} -> best={ex_n.best_labels} "
            f"cost={ex_n.min_cost:.6f}"
        )


if __name__ == "__main__":
    main()

"""CP-15: Run Plan A Level A Statevector optimization (90 problems) and H6 selection (1,440 evals)."""

from __future__ import annotations

from qaoa_model_selection.simulation.cp15_plan_a_level_a import run_cp15_plan_a_level_a


def main() -> None:
    res = run_cp15_plan_a_level_a(save_outputs=True)
    m = res["manifest"]
    led = res["ledger"]
    print("=== CP-15 Plan A Level A Complete ===")
    print("Execution status:", m["execution_status"])
    print(
        f"Training groups: {m['plan_a_subset']['training_groups']} "
        f"({len(m['plan_a_subset']['training_instance_ids'])} instances)"
    )
    print(
        f"COBYLA evals: {led['optimizer_objective_evaluations']['actual_cobyla_evaluations']:,} / "
        f"{led['optimizer_objective_evaluations']['max_permitted_evaluations']:,} max "
        f"(restarts={led['optimizer_objective_evaluations']['num_restarts']}, "
        f"eval_limit_hits={led['optimizer_objective_evaluations']['eval_limit_hits']})"
    )
    print(
        f"H6 scoring evals: {led['h6_candidate_scoring_evaluations']['actual_evaluations']:,} "
        f"| Measured wall time: {led['measured_runtime']['total_cp15_wall_seconds']:.2f} s"
    )
    print("Summary by (encoding, depth):")
    for row in res["best_restarts_summary"]:
        print(
            f"  {row['encoding_name']} p={row['depth_p']}: "
            f"mean_norm_cost={row['mean_best_normalized_cost']:.6f}, "
            f"mean_P*={row['mean_best_optimal_probability']:.6f}, "
            f"cov_evals={row['total_cobyla_evaluations']:,}"
        )
    print("Selected shared policies:")
    for pol in res["selected_policies"]:
        print(
            f"  {pol['encoding_name']} p={pol['depth_p']}: {pol['candidate_id']} | "
            f"J_train={pol['group_weighted_j_train']:.6f}, mean_P*={pol['group_weighted_opt_prob']:.6f}"
        )
    print("Validation:", res["validation_report"])


if __name__ == "__main__":
    main()

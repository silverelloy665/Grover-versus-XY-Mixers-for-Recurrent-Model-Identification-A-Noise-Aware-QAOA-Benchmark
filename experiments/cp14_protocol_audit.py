"""CP-14 multi-instance benchmark protocol generator and consistency audit."""

from __future__ import annotations

from qaoa_model_selection.simulation.cp14_protocol import (
    build_cp14_experimental_protocol,
    validate_cp14_protocol_consistency,
)


def main() -> None:
    proto = build_cp14_experimental_protocol(save_json=True)
    checks = validate_cp14_protocol_consistency()
    pa = proto["execution_plans"]["plan_a_conservative"]
    pb = proto["execution_plans"]["plan_b_full_benchmark"]

    print("=== CP-14 Multi-Instance QAOA Benchmark Protocol Audit ===")
    print("Execution status:", proto["execution_status"])
    print(
        f"Dataset: {proto['dataset_reference']['total_instances']} instances "
        f"(train={proto['dataset_reference']['train_instances']}/15 groups, "
        f"held_out={proto['dataset_reference']['held_out_instances']}/10 groups) | "
        f"manifest_sha256={proto['dataset_reference']['manifest_sha256']}"
    )
    print(
        f"Plan A (Conservative): {pa['instances']['total']} instances (15 train / 15 test) | "
        f"Level-A max evals={pa['level_a_ideal_statevector']['primary_max_objective_evaluations']:,} | "
        f"Level-B Aer runs={pa['level_b_frozen_aer_density_matrix']['aer_simulation_executions']:,} "
        f"({pa['level_b_frozen_aer_density_matrix']['total_aer_shots']:,} shots)"
    )
    print(
        f"Plan B (Full Benchmark): {pb['instances']['total']} instances (45 train / 30 test) | "
        f"Level-A primary max evals={pb['level_a_ideal_statevector']['primary_max_objective_evaluations']:,} "
        f"(+{pb['level_a_ideal_statevector']['secondary_max_objective_evaluations']:,} secondary test-oracle) | "
        f"Level-B Aer runs={pb['level_b_frozen_aer_density_matrix']['aer_simulation_executions']:,} "
        f"({pb['level_b_frozen_aer_density_matrix']['total_aer_shots']:,} shots)"
    )
    print("Consistency checks:", checks)


if __name__ == "__main__":
    main()

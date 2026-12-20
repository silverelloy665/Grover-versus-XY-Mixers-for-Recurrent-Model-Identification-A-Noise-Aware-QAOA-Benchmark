"""CP-14 / CP-14.2 multi-instance benchmark protocol generator and consistency audit."""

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
    lb = proto["evaluation_hierarchy"]["level_b_frozen_aer"]

    print("=== CP-14.3 Multi-Instance QAOA Benchmark Protocol Audit ===")
    print("Audit revision:", proto["audit_revision"])
    print("Execution status:", proto["execution_status"])
    print(
        f"Dataset: {proto['dataset_reference']['total_instances']} instances "
        f"(train={proto['dataset_reference']['train_instances']}/15 groups, "
        f"held_out={proto['dataset_reference']['held_out_instances']}/10 groups) | "
        f"manifest_sha256={proto['dataset_reference']['manifest_sha256']}"
    )
    print(
        f"Authoritative CP-10.3 layout: {lb['authoritative_physical_layout']['ordered_10q_prefix']} | "
        f"Historical CP-09 layout (separate): {lb['historical_superseded_cp09_layout']['ordered_10q_prefix']}"
    )
    print(
        f"Plan A hash selection ({pa['group_selection']['salt']}): "
        f"train={pa['train_groups_subset']} | test={pa['test_groups_subset']}"
    )
    pa_h6 = pa["h6_candidate_scoring_evaluations"]
    pb_h6 = pb["h6_candidate_scoring_evaluations"]
    print(
        f"Plan A budgets: {pa['instances']['total']} inst (15 train / 15 test) | "
        f"COBYLA={pa['optimizer_objective_evaluations']['primary_train_max_evaluations']:,} | "
        f"H6 scoring={pa_h6['candidate_instance_scoring_evaluations']:,} "
        f"({pa_h6['candidates_per_encoding_depth_pair']} cands x {pa_h6['training_instances']} inst x {pa_h6['encoding_depth_pairs']} pairs, "
        f"est {pa['estimated_serial_execution_time']['level_a_h6_candidate_scoring_seconds']:.2f} s / {pa['estimated_serial_execution_time']['level_a_h6_candidate_scoring_minutes']:.3f} min) | "
        f"Agg primary SV={pa_h6['aggregate_primary_statevector_objective_evaluations']:,} | "
        f"Circuits(p=0,1,2)={pa['unique_circuit_configurations']['total_circuit_configurations']:,} | "
        f"Aer runs={pa['aer_simulation_runs']['total_aer_runs']:,} ({pa['shots']['total_measurement_shots']:,} shots)"
    )
    print(
        f"Plan B budgets: {pb['instances']['total']} inst (45 train / 30 test) | "
        f"COBYLA={pb['optimizer_objective_evaluations']['primary_train_max_evaluations']:,} primary + "
        f"{pb['optimizer_objective_evaluations']['secondary_test_oracle_max_evaluations']:,} secondary = "
        f"{pb['optimizer_objective_evaluations']['total_max_optimizer_evaluations']:,} | "
        f"H6 scoring={pb_h6['candidate_instance_scoring_evaluations']:,} "
        f"({pb_h6['candidates_per_encoding_depth_pair']} cands x {pb_h6['training_instances']} inst x {pb_h6['encoding_depth_pairs']} pairs, "
        f"est {pb['estimated_serial_execution_time']['level_a_h6_candidate_scoring_seconds']:.2f} s / {pb['estimated_serial_execution_time']['level_a_h6_candidate_scoring_minutes']:.3f} min) | "
        f"Agg primary SV={pb_h6['aggregate_primary_statevector_objective_evaluations']:,} | "
        f"Circuits={pb['unique_circuit_configurations']['total_circuit_configurations']:,} | "
        f"Aer runs={pb['aer_simulation_runs']['total_aer_runs']:,} ({pb['shots']['total_measurement_shots']:,} shots)"
    )
    print("Consistency checks:", checks)


if __name__ == "__main__":
    main()

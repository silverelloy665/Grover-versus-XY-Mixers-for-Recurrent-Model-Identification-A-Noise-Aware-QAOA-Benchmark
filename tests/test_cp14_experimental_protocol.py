"""Offline unit and consistency tests for CP-14 multi-instance benchmark protocol."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from qaoa_model_selection.simulation.cp14_protocol import (
    CP14_PROTECTED_RELS,
    CP14_PROTOCOL_DOCS_REL,
    CP14_PROTOCOL_JSON_REL,
    build_cp14_experimental_protocol,
    compute_plan_resource_budget,
    validate_cp14_protocol_consistency,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_resource_budget_arithmetic_hand_verifiable() -> None:
    b = compute_plan_resource_budget(
        plan_id="small_test",
        num_train_instances=4,
        num_test_instances=2,
        num_train_groups=2,
        num_test_groups=1,
        num_encodings=3,
        opt_depths=(1, 2),
        eval_depths=(0, 1, 2),
        restarts=2,
        max_evals_per_restart=10,
        include_secondary_per_instance_test_opt=True,
        aer_seeds=3,
        aer_shots_per_seed=100,
        assumed_ms_per_statevector_eval=10.0,
        assumed_sec_per_aer_circuit_run=1.0,
        qpu_candidate_circuits_min=3,
        qpu_candidate_circuits_max=6,
        qpu_shots_per_circuit=500,
    )
    assert b["instances"]["total"] == 6
    assert b["level_a_ideal_statevector"]["primary_train_optimization_runs"] == 4 * 3 * 2
    assert b["level_a_ideal_statevector"]["primary_train_restarts"] == 48
    assert b["level_a_ideal_statevector"]["primary_max_objective_evaluations"] == 480
    assert b["level_a_ideal_statevector"]["secondary_max_objective_evaluations"] == 2 * 3 * 2 * 2 * 10
    assert b["level_a_ideal_statevector"]["frozen_policy_evaluation_circuits"] == 6 * 3 * 3
    assert b["level_b_frozen_aer_density_matrix"]["aer_simulation_executions"] == 54 * 3
    assert b["level_b_frozen_aer_density_matrix"]["total_aer_shots"] == 162 * 100
    assert b["level_c_future_qpu_proposal"]["authorized_in_cp14"] is False
    assert b["level_c_future_qpu_proposal"]["total_qpu_shots_range"] == [1500, 3000]


def test_cp14_protocol_json_markdown_manifest_and_immutability() -> None:
    before = {rel: hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest() for rel in CP14_PROTECTED_RELS}

    proto_in_mem = build_cp14_experimental_protocol(repo_root=REPO_ROOT, save_json=False)
    saved_proto = json.loads((REPO_ROOT / CP14_PROTOCOL_JSON_REL).read_text(encoding="utf-8"))

    # Saved protocol JSON agrees with fresh build (excluding wall-clock timestamp)
    for key in (
        "execution_status",
        "dataset_reference",
        "problem_formulation",
        "encodings_and_mixers",
        "research_hypotheses",
        "evaluation_hierarchy",
        "train_test_and_transfer_protocol",
        "qaoa_optimization_config",
        "evaluation_metrics",
        "statistical_analysis_plan",
        "execution_plans",
        "protected_artifact_hashes",
    ):
        assert saved_proto[key] == proto_in_mem[key]

    checks = validate_cp14_protocol_consistency(
        repo_root=REPO_ROOT,
        protocol_json_rel=CP14_PROTOCOL_JSON_REL,
        protocol_docs_rel=CP14_PROTOCOL_DOCS_REL,
    )
    assert all(checks.values())
    assert saved_proto["execution_status"]["qaoa_optimization_executed"] is False
    assert saved_proto["execution_status"]["aer_benchmark_executed"] is False
    assert saved_proto["execution_status"]["ibm_runtime_accessed"] is False
    assert saved_proto["execution_status"]["qpu_job_submitted"] is False
    assert saved_proto["execution_status"]["quantum_advantage_claimed"] is False

    # Confirm explicit grouping & primary metric mathematical definitions
    assert "true_two_window_sequence_group" in saved_proto["statistical_analysis_plan"]["independent_generalization_unit"]
    pm = saved_proto["evaluation_metrics"]["primary_metrics"]
    for req_metric in ("feasibility_probability", "optimal_solution_probability", "conditional_expected_cost", "full_space_tvd"):
        assert "formula" in pm[req_metric]

    after = {rel: hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest() for rel in CP14_PROTECTED_RELS}
    assert before == after

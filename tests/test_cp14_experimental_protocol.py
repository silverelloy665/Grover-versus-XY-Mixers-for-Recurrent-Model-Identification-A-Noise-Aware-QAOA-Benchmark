"""Offline unit and consistency tests for CP-14 / CP-14.1 multi-instance benchmark protocol."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest

from qaoa_model_selection.dynamics import generate_switching_duffing_benchmark
from qaoa_model_selection.encodings import (
    BinaryGroverEncoding,
    DomainWallEncoding,
    OneHotEncoding,
)
from qaoa_model_selection.optimisation import (
    compute_cost_normalization,
    mixer_spectral_width,
    normalized_to_circuit_angles,
)
from qaoa_model_selection.simulation.cp14_protocol import (
    CP09_RESULTS_REL,
    CP14_PROTECTED_RELS,
    CP14_PROTOCOL_DOCS_REL,
    CP14_PROTOCOL_JSON_REL,
    build_cp14_experimental_protocol,
    compute_plan_resource_budget,
    validate_cp14_protocol_consistency,
)
from qaoa_model_selection.simulation.matched_validation import EXPECTED_CP10_MANIFEST_REL

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_resource_budget_arithmetic_hand_verifiable_and_unit_separated() -> None:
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
    assert b["optimizer_objective_evaluations"]["primary_train_optimization_problems"] == 4 * 3 * 2
    assert b["optimizer_objective_evaluations"]["primary_train_restarts"] == 48
    assert b["optimizer_objective_evaluations"]["primary_train_max_evaluations"] == 480
    assert b["optimizer_objective_evaluations"]["secondary_test_oracle_max_evaluations"] == 2 * 3 * 2 * 2 * 10
    assert b["optimizer_objective_evaluations"]["combined_optimizer_max_evaluations"] == 480 + 240
    assert b["unique_circuit_configurations"]["includes_p0_p1_p2"] is True
    assert b["unique_circuit_configurations"]["frozen_policy_eval_circuits_total"] == 6 * 3 * 3
    assert b["unique_circuit_configurations"]["secondary_oracle_eval_circuits_test"] == 2 * 3 * 2
    assert b["aer_simulation_runs"]["unique_transpiled_circuits"] == 54
    assert b["aer_simulation_runs"]["total_aer_runs"] == 54 * 3
    assert b["shots"]["total_aer_shots"] == 162 * 100
    assert b["estimated_serial_execution_time"]["is_measured_runtime"] is False
    assert b["potential_qpu_circuit_submissions"]["authorized_in_cp14"] is False
    assert b["potential_qpu_circuit_submissions"]["total_qpu_shots_range"] == [1500, 3000]


def test_canonical_cp10_3_layout_and_cp09_separation() -> None:
    saved_proto = json.loads((REPO_ROOT / CP14_PROTOCOL_JSON_REL).read_text(encoding="utf-8"))
    cp10_manifest = json.loads((REPO_ROOT / EXPECTED_CP10_MANIFEST_REL).read_text(encoding="utf-8"))
    cp09_results = json.loads((REPO_ROOT / CP09_RESULTS_REL).read_text(encoding="utf-8"))

    lb = saved_proto["evaluation_hierarchy"]["level_b_frozen_aer"]
    assert "physical_layout" not in lb  # Ambiguous CP-14 field eliminated

    auth = lb["authoritative_physical_layout"]
    hist = lb["historical_superseded_cp09_layout"]
    assert auth["ordered_10q_prefix"] == cp10_manifest["physical_layout"]["ordered_10q_prefix"]
    assert auth["ordered_10q_prefix"] == [140, 141, 142, 143, 144, 145, 136, 123, 124, 122]
    assert auth["encoding_initial_layouts"] == cp10_manifest["physical_layout"]["encoding_initial_layouts"]
    assert hist["ordered_10q_prefix"] == cp09_results["physical_subgraph"]["ordered_10q_prefix"]
    assert hist["ordered_10q_prefix"] == [0, 1, 2, 3, 4, 16, 5, 23, 6, 22]


def test_cp07_parameter_normalization_matches_cp14_protocol_all_encodings() -> None:
    saved_proto = json.loads((REPO_ROOT / CP14_PROTOCOL_JSON_REL).read_text(encoding="utf-8"))
    raw_costs = generate_switching_duffing_benchmark().cost_result.raw_costs
    norm_info = compute_cost_normalization(raw_costs, switching_penalty=0.05)

    proto_widths = {
        e["encoding_name"]: e["spectral_width_total_delta"]
        for e in saved_proto["encodings_and_mixers"]
    }
    for enc in (OneHotEncoding(), DomainWallEncoding(), BinaryGroverEncoding()):
        _, total_width = mixer_spectral_width(enc, num_windows=2)
        assert total_width == pytest.approx(proto_widths[enc.name], abs=1e-12)
        g_tilde = (1.5, 2.5)
        b_tilde = (0.75, 1.25)
        g_circ, b_circ = normalized_to_circuit_angles(
            g_tilde, b_tilde, norm_info.cost_range, total_width
        )
        assert g_circ == pytest.approx(tuple(v / norm_info.cost_range for v in g_tilde), abs=1e-12)
        assert b_circ == pytest.approx(tuple(v / total_width for v in b_tilde), abs=1e-12)

    assert saved_proto["qaoa_optimization_config"]["implementation_reference"]["verified_match_cp07"] is True


def test_plan_a_and_plan_b_explicit_arithmetic_and_h2_h6_operationalized() -> None:
    saved_proto = json.loads((REPO_ROOT / CP14_PROTOCOL_JSON_REL).read_text(encoding="utf-8"))
    pa = saved_proto["execution_plans"]["plan_a_conservative"]
    pb = saved_proto["execution_plans"]["plan_b_full_benchmark"]

    # Plan A exact arithmetic: 15 train + 15 test = 30 instances
    assert pa["instances"]["total"] == 30
    assert pa["instances"]["train"] == 15 and pa["instances"]["test"] == 15
    assert pa["optimizer_objective_evaluations"]["primary_train_max_evaluations"] == 15 * 3 * 2 * 4 * 200 == 72000
    assert pa["optimizer_objective_evaluations"]["secondary_test_oracle_max_evaluations"] == 0
    assert pa["unique_circuit_configurations"]["frozen_policy_eval_circuits_total"] == 30 * 3 * 3 == 270
    assert pa["aer_simulation_runs"]["total_aer_runs"] == 270 * 5 == 1350
    assert pa["shots"]["total_aer_shots"] == 1350 * 2048 == 2764800

    # Plan B exact arithmetic: 45 train + 30 test = 75 instances
    assert pb["instances"]["total"] == 75
    assert pb["instances"]["train"] == 45 and pb["instances"]["test"] == 30
    assert pb["optimizer_objective_evaluations"]["primary_train_max_evaluations"] == 45 * 3 * 2 * 8 * 250 == 540000
    assert pb["optimizer_objective_evaluations"]["secondary_test_oracle_max_evaluations"] == 30 * 3 * 2 * 8 * 250 == 360000
    assert pb["optimizer_objective_evaluations"]["combined_optimizer_max_evaluations"] == 900000
    assert pb["unique_circuit_configurations"]["frozen_policy_eval_circuits_total"] == 75 * 3 * 3 == 675
    assert pb["aer_simulation_runs"]["total_aer_runs"] == 675 * 10 == 6750
    assert pb["shots"]["total_aer_shots"] == 6750 * 2048 == 13824000

    hyps = {h["id"]: h for h in saved_proto["research_hypotheses"]}
    assert "Kendall" in hyps["H2"]["operational_definition"]["summary_statistic"]
    assert hyps["H2"]["operational_definition"]["num_held_out_groups"] == 10
    assert "1 / 15" in hyps["H6"]["operational_definition"]["group_weighting_and_policy_criterion"]
    assert "p=0 uniform baseline" in hyps["H6"]["operational_definition"]["p0_comparison_and_evaluation"]


def test_cp14_protocol_json_markdown_manifest_and_immutability() -> None:
    before = {rel: hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest() for rel in CP14_PROTECTED_RELS}

    proto_in_mem = build_cp14_experimental_protocol(repo_root=REPO_ROOT, save_json=False)
    saved_proto = json.loads((REPO_ROOT / CP14_PROTOCOL_JSON_REL).read_text(encoding="utf-8"))

    for key in (
        "schema_version",
        "audit_revision",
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

    assert "true_two_window_sequence_group" in saved_proto["statistical_analysis_plan"]["independent_generalization_unit"]
    pm = saved_proto["evaluation_metrics"]["primary_metrics"]
    for req_metric in ("feasibility_probability", "optimal_solution_probability", "conditional_expected_cost", "full_space_tvd"):
        assert "formula" in pm[req_metric]

    after = {rel: hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest() for rel in CP14_PROTECTED_RELS}
    assert before == after

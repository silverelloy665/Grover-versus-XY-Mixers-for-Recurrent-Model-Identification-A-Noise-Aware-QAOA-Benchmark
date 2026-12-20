"""Offline verification tests for CP-15 Plan A Level A Statevector optimization and H6 selection."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from qaoa_model_selection.dynamics.multi_instance import CP13_ARRAYS_REL, CP13_MANIFEST_REL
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
    normalized_to_circuit_angles,
)
from qaoa_model_selection.simulation.cp14_protocol import (
    CP14_PROTECTED_RELS,
    evaluate_h6_candidate_on_instance,
)
from qaoa_model_selection.simulation.cp15_plan_a_level_a import (
    CP15_ENCODINGS,
    CP15_MAX_EVALUATIONS_PER_RESTART,
    CP15_NUM_RESTARTS,
    CP15_OPT_DEPTHS,
    CP15_RESULTS_DIR_REL,
    load_and_verify_plan_a_training_data,
    validate_cp15_outputs,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CP15_DIR = REPO_ROOT / CP15_RESULTS_DIR_REL


def _load_saved_cp15_bundle() -> dict[str, dict]:
    names = (
        "cp15_execution_manifest.json",
        "cp15_primary_restarts.json",
        "cp15_best_restarts.json",
        "cp15_h6_candidates.json",
        "cp15_h6_candidate_scoring.json",
        "cp15_selected_shared_policies.json",
        "cp15_resource_ledger.json",
        "cp15_validation_report.json",
        "cp15_artifact_checksums.json",
    )
    return {
        n.replace(".json", ""): json.loads((CP15_DIR / n).read_text(encoding="utf-8"))
        for n in names
    }


def test_cp15_artifacts_exist_and_checksums_match() -> None:
    bundle = _load_saved_cp15_bundle()
    checksums = bundle["cp15_artifact_checksums"]["sha256"]
    assert len(checksums) == 8
    for rel_path, expected_sha in checksums.items():
        actual_sha = hashlib.sha256((REPO_ROOT / rel_path).read_bytes()).hexdigest()
        assert actual_sha == expected_sha


def test_cp15_90_problems_360_restarts_eval_caps_and_deterministic_seeds() -> None:
    plan_a = load_and_verify_plan_a_training_data(REPO_ROOT)
    bundle = _load_saved_cp15_bundle()

    restarts = bundle["cp15_primary_restarts"]["restarts"]
    best_restarts = bundle["cp15_best_restarts"]["best_restarts"]
    manifest = bundle["cp15_execution_manifest"]

    assert len(restarts) == 360
    assert len(best_restarts) == 90

    allowed_train_ids = set(plan_a["train_instance_ids"])
    excluded_test_ids = set(plan_a["held_out_instance_ids_excluded"])
    assert manifest["plan_a_subset"]["training_groups"] == ["D->B", "E->D", "A->A", "D->E", "E->A"]
    assert len(allowed_train_ids) == 15
    assert len(excluded_test_ids) == 15
    assert not (allowed_train_ids & excluded_test_ids)

    # Check matched seeds & identical initial normalized parameters across all 3 encodings per (instance, depth)
    grouped_starts_by_inst_depth: dict[tuple[str, int, int], list[list[float]]] = {}
    for r in restarts:
        inst_id = r["instance_id"]
        assert inst_id in allowed_train_ids
        assert inst_id not in excluded_test_ids
        assert 1 <= r["actual_objective_evaluations"] <= CP15_MAX_EVALUATIONS_PER_RESTART == 200
        assert r["actual_objective_evaluations"] == r["scipy_nfev"]
        assert r["max_evaluations"] == 200

        expected_seed = 42 + int(r["instance_index"]) * 100
        assert r["problem_optimizer_seed"] == expected_seed
        cfg = COBYLAOptimizerConfig(
            num_restarts=CP15_NUM_RESTARTS,
            max_evaluations=CP15_MAX_EVALUATIONS_PER_RESTART,
            seed=expected_seed,
        )
        expected_starts = generate_matched_initial_points(int(r["depth_p"]), cfg)
        assert r["initial_normalized_params"] == pytest.approx(
            list(expected_starts[int(r["restart_index"])]), abs=1e-12
        )
        grouped_starts_by_inst_depth.setdefault(
            (inst_id, int(r["depth_p"]), int(r["restart_index"])), []
        ).append(r["initial_normalized_params"])

    for _, vecs in grouped_starts_by_inst_depth.items():
        assert len(vecs) == 3
        assert vecs[0] == pytest.approx(vecs[1], abs=1e-12)
        assert vecs[1] == pytest.approx(vecs[2], abs=1e-12)


def test_cp15_cp07_normalization_h6_scoring_centroids_and_isolation() -> None:
    plan_a = load_and_verify_plan_a_training_data(REPO_ROOT)
    bundle = _load_saved_cp15_bundle()

    restarts = bundle["cp15_primary_restarts"]["restarts"]
    best_restarts = bundle["cp15_best_restarts"]["best_restarts"]
    cands_payload = bundle["cp15_h6_candidates"]
    scoring_records = bundle["cp15_h6_candidate_scoring"]["records"]
    selected_policies = bundle["cp15_selected_shared_policies"]["selected_policies"]
    ledger = bundle["cp15_resource_ledger"]
    manifest = bundle["cp15_execution_manifest"]

    # Independent end-to-end validation of CP-15 outputs
    indep_val = validate_cp15_outputs(
        plan_a_data=plan_a,
        restarts=restarts,
        best_restarts=best_restarts,
        candidates_payload=cands_payload,
        scoring_records=scoring_records,
        selected_policies=selected_policies,
        ledger=ledger,
    )
    assert indep_val["all_checks_passed"] is True
    assert indep_val["problems_verified"] == 90
    assert indep_val["restarts_verified"] == 360
    assert indep_val["h6_candidate_scoring_verified"] == 1440
    assert indep_val["zero_held_out_contamination"] is True

    # Verify CP-07 circuit parameter scaling on every best_restart and spot-check live H6 Statevector scoring
    enc_map = {
        "one_hot": OneHotEncoding(),
        "domain_wall": DomainWallEncoding(),
        "binary_grover": BinaryGroverEncoding(),
    }
    inst_by_id = {x["instance_id"]: x for x in plan_a["training_instances"]}
    for b in best_restarts:
        inst = inst_by_id[b["instance_id"]]
        enc = enc_map[b["encoding_name"]]
        norm_info = compute_cost_normalization(inst["raw_cost_matrix"], inst["switching_penalty"])
        _, tot_w = mixer_spectral_width(enc, num_windows=2)
        g_circ, b_circ = normalized_to_circuit_angles(
            b["final_normalized_gammas"],
            b["final_normalized_betas"],
            norm_info.cost_range,
            tot_w,
        )
        assert b["final_circuit_gammas"] == pytest.approx(list(g_circ), abs=1e-12)
        assert b["final_circuit_betas"] == pytest.approx(list(b_circ), abs=1e-12)

    # Spot-check 1 candidate scoring row per (encoding, depth) directly via Statevector
    first_train = plan_a["training_instances"][0]
    row_lookup = {
        (r["encoding_name"], int(r["depth_p"]), r["candidate_id"], r["training_instance_id"]): r
        for r in scoring_records
    }
    for pol in selected_policies:
        row = row_lookup[
            (pol["encoding_name"], int(pol["depth_p"]), pol["candidate_id"], first_train["instance_id"])
        ]
        nc, op = evaluate_h6_candidate_on_instance(
            pol["selected_normalized_params"],
            encoding=enc_map[pol["encoding_name"]],
            cost_matrix=first_train["raw_cost_matrix"],
            switching_penalty=first_train["switching_penalty"],
            depth_p=int(pol["depth_p"]),
        )
        assert nc == pytest.approx(row["instance_normalized_cost"], abs=1e-12)
        assert op == pytest.approx(row["optimal_probability"], abs=1e-12)

    # Manifest, ledger, and non-execution boundaries
    assert manifest["observed_counts_summary"]["actual_cobyla_evaluations"] == ledger["optimizer_objective_evaluations"]["actual_cobyla_evaluations"]
    assert ledger["optimizer_objective_evaluations"]["actual_cobyla_evaluations"] <= 72000
    assert ledger["h6_candidate_scoring_evaluations"]["actual_evaluations"] == 1440
    assert ledger["deferred_or_not_run_stages"]["aer_simulation_runs_executed"] == 0
    assert ledger["deferred_or_not_run_stages"]["aer_shots_executed"] == 0
    assert ledger["deferred_or_not_run_stages"]["secondary_oracle_evaluations_executed"] == 0
    assert ledger["deferred_or_not_run_stages"]["qpu_jobs_submitted"] == 0
    assert manifest["execution_status"]["statevector_optimization_executed"] is True
    assert manifest["execution_status"]["h6_candidate_scoring_executed"] is True
    assert manifest["execution_status"]["aer_benchmark_executed"] is False
    assert manifest["execution_status"]["ibm_runtime_accessed"] is False
    assert manifest["execution_status"]["qpu_execution_performed"] is False
    assert manifest["execution_status"]["held_out_instances_used"] is False
    assert manifest["heuristic_runtime_estimate"]["is_measured_runtime"] is False
    assert manifest["measured_runtime"]["is_measured_runtime"] is True


def test_cp15_preserves_cp13_and_historical_hashes() -> None:
    expected = json.loads((REPO_ROOT / "results/cp14_experimental_protocol.json").read_text(encoding="utf-8"))[
        "protected_artifact_hashes"
    ]
    for rel in CP14_PROTECTED_RELS:
        actual = hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest()
        assert actual == expected[rel]
    assert hashlib.sha256((REPO_ROOT / CP13_ARRAYS_REL).read_bytes()).hexdigest() == (
        "1008854d4c1c9eabbfe308763fdb18d1f3fdf6b37d11ff130ed7002a6e3c9748"
    )
    assert hashlib.sha256((REPO_ROOT / CP13_MANIFEST_REL).read_bytes()).hexdigest() == (
        "f0ea6152e01fac855c7e271d9143cd0f8b865ee02a173ad7abfb28ec64c84670"
    )

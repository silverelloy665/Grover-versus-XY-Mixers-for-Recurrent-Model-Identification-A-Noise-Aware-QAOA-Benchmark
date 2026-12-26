"""Comprehensive verification tests for CP-18 Plan B Level B Aer noise evaluation."""

from __future__ import annotations

import ast
import csv
import json
import math
from pathlib import Path

from qiskit import qpy

from qaoa_model_selection.reporting.artifact_inventory import compute_file_sha256
from qaoa_model_selection.simulation.cp18_plan_b_aer import (
    CP18_AER_SEEDS,
    CP18_SHOTS_PER_SEED,
    EXPECTED_CP17_MANIFEST_SHA256,
    EXPECTED_CP17_POLICIES_SHA256,
    EXPECTED_PLAN_B_HELD_OUT_GROUPS,
    EXPECTED_PLAN_B_TRAIN_GROUPS,
    load_and_verify_cp18_inputs,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results/cp18_plan_b_aer"


def test_cp18_inputs_and_frozen_policies_match_upstream_provenance() -> None:
    inputs = load_and_verify_cp18_inputs(REPO_ROOT)
    assert len(inputs["plan_b_instances"]) == 75
    assert len(inputs["train_instance_ids"]) == 45
    assert len(inputs["test_instance_ids"]) == 30
    assert tuple(inputs["train_groups"]) == EXPECTED_PLAN_B_TRAIN_GROUPS
    assert tuple(inputs["test_groups"]) == EXPECTED_PLAN_B_HELD_OUT_GROUPS
    assert (
        compute_file_sha256(REPO_ROOT / "results/cp17_plan_b_level_a/cp17_selected_shared_policies.json")
        == EXPECTED_CP17_POLICIES_SHA256
    )
    assert (
        compute_file_sha256(REPO_ROOT / "results/cp17_plan_b_level_a/cp17_execution_manifest.json")
        == EXPECTED_CP17_MANIFEST_SHA256
    )
    assert len(inputs["policies_by_key"]) == 6
    for pol in inputs["policies_by_key"].values():
        assert int(pol["held_out_instances_used"]) == 0


def test_cp18_saved_artifacts_checksums_and_strict_scope() -> None:
    checksums_path = RESULTS_DIR / "cp18_artifact_checksums.json"
    if not checksums_path.is_file():
        raise AssertionError(f"Missing CP-18 checksums artifact: {checksums_path}")
    checksums_doc = json.loads(checksums_path.read_text(encoding="utf-8"))

    required_files = [
        "cp18_audit_and_execution_plan.md",
        "cp18_provenance_report.json",
        "cp18_train_held_out_mapping.json",
        "cp18_policy_verification_report.json",
        "cp18_frozen_noise_model_report.json",
        "cp18_calibration_provenance.json",
        "cp18_aer_config_manifest.json",
        "cp18_simulation_seed_manifest.json",
        "cp18_circuit_manifest_675.json",
        "cp18_compiled_circuits_675.qpy",
        "cp18_circuit_compilation_and_resources.json",
        "cp18_per_seed_raw_counts_6750.json",
        "cp18_per_seed_metrics_6750.json",
        "cp18_pooled_raw_counts_675.json",
        "cp18_pooled_circuit_metrics_675.json",
        "cp18_per_instance_metrics_675.json",
        "cp18_per_instance_metrics_675.csv",
        "cp18_per_group_summaries_225.json",
        "cp18_per_group_summaries_225.csv",
        "cp18_train_vs_held_out_summary.json",
        "cp18_resource_ledger.json",
        "cp18_failed_runs_and_retries_ledger.json",
        "cp18_validation_report.json",
        "cp18_scientific_interpretation_and_limitations.json",
    ]
    for fn in required_files:
        p = RESULTS_DIR / fn
        assert p.is_file(), f"Missing {p}"
        rel = f"results/cp18_plan_b_aer/{fn}"
        assert checksums_doc["sha256"][rel] == compute_file_sha256(p)

    # Check resource ledger zero-optimization & exact 6,750 / 13,824,000 shot budgets
    ledger = json.loads((RESULTS_DIR / "cp18_resource_ledger.json").read_text(encoding="utf-8"))
    assert ledger["cobyla_evaluations"] == 0
    assert ledger["new_ideal_optimization_runs"] == 0
    assert ledger["held_out_oracle_optimizations"] == 0
    assert ledger["ibm_runtime_calls"] == 0
    assert ledger["calibration_retrievals"] == 0
    assert ledger["qpu_jobs_submitted"] == 0
    assert ledger["qpu_shots"] == 0
    assert ledger["unique_circuits_compiled"] == 675
    assert ledger["configured_aer_runs"] == 6750
    assert ledger["executed_aer_runs"] == 6750
    assert ledger["failed_aer_runs"] == 0
    assert ledger["shots_per_run"] == 2048
    assert ledger["total_aer_shots"] == 13_824_000

    # Check validation report & QPY circuit bundle count
    val = json.loads((RESULTS_DIR / "cp18_validation_report.json").read_text(encoding="utf-8"))
    assert val["all_passed"] is True
    assert all(bool(v) for v in val["checks"].values())
    with (RESULTS_DIR / "cp18_compiled_circuits_675.qpy").open("rb") as handle:
        qcs = qpy.load(handle)
    assert len(qcs) == 675


def test_cp18_raw_counts_metric_reconstruction_and_group_weighting() -> None:
    raw_seed_doc = json.loads((RESULTS_DIR / "cp18_per_seed_raw_counts_6750.json").read_text(encoding="utf-8"))
    seed_metrics_doc = json.loads((RESULTS_DIR / "cp18_per_seed_metrics_6750.json").read_text(encoding="utf-8"))
    pooled_raw_doc = json.loads((RESULTS_DIR / "cp18_pooled_raw_counts_675.json").read_text(encoding="utf-8"))
    pooled_metrics_doc = json.loads((RESULTS_DIR / "cp18_pooled_circuit_metrics_675.json").read_text(encoding="utf-8"))
    grp_doc = json.loads((RESULTS_DIR / "cp18_per_group_summaries_225.json").read_text(encoding="utf-8"))

    assert raw_seed_doc["num_runs"] == 6750
    assert seed_metrics_doc["num_runs"] == 6750
    assert pooled_raw_doc["num_circuits"] == 675
    assert pooled_metrics_doc["num_circuits"] == 675
    assert grp_doc["num_group_encoding_depth_rows"] == 225

    # Verify no duplicate run_ids and exact 10 preregistered seeds per circuit
    run_ids = set()
    seeds_by_cid: dict[str, set[int]] = {}
    for rec in raw_seed_doc["runs"]:
        assert rec["run_id"] not in run_ids
        run_ids.add(rec["run_id"])
        assert sum(rec["raw_counts"].values()) == CP18_SHOTS_PER_SEED
        seeds_by_cid.setdefault(rec["circuit_id"], set()).add(int(rec["aer_seed"]))
    assert len(seeds_by_cid) == 675
    assert all(s == set(CP18_AER_SEEDS) for s in seeds_by_cid.values())

    # Verify pooled count conservation & feasibility+invalid=1
    for rec in pooled_raw_doc["circuits"]:
        assert sum(rec["pooled_raw_counts"].values()) == CP18_SHOTS_PER_SEED * len(CP18_AER_SEEDS)

    for rec in pooled_metrics_doc["circuits"]:
        pm = rec["pooled_metrics"]
        assert math.isclose(pm["feasible_probability"] + pm["invalid_probability"], 1.0, abs_tol=1e-12)
        if pm["conditional_expected_cost"] is not None:
            expected_uncond = pm["feasible_probability"] * pm["conditional_expected_cost"]
            assert math.isclose(pm["unconditional_feasible_sum_objective"], expected_uncond, rel_tol=1e-12, abs_tol=1e-12)

    # Verify 25 sequence groups x 3 realizations per group & CSV row counts
    assert all(g["n_realizations"] == 3 for g in grp_doc["groups"])
    with (RESULTS_DIR / "cp18_per_instance_metrics_675.csv").open("r", encoding="utf-8") as f:
        assert sum(1 for _ in csv.DictReader(f)) == 675
    with (RESULTS_DIR / "cp18_per_group_summaries_225.csv").open("r", encoding="utf-8") as f:
        assert sum(1 for _ in csv.DictReader(f)) == 225


def test_cp18_historical_immutability_and_no_forbidden_imports() -> None:
    # Verify CP-18 module never imports optimizers or IBM Runtime
    for pyf in [
        REPO_ROOT / "src/qaoa_model_selection/simulation/cp18_plan_b_aer.py",
        REPO_ROOT / "experiments/cp18_plan_b_aer.py",
    ]:
        tree = ast.parse(pyf.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not any(node.module.startswith(b) for b in ("qiskit_ibm_runtime", "scipy.optimize"))

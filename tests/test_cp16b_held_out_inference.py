"""Tests for CP-16B: Plan A held-out zero-shot evaluation and statistical inference."""

from __future__ import annotations

import ast
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import ttest_rel

from qaoa_model_selection.simulation.cp14_protocol import (
    CP14_PROTECTED_RELS,
    CP14_PROTOCOL_JSON_REL,
    H2_BOOTSTRAP_RESAMPLES,
    H2_BOOTSTRAP_SEED,
    compute_h2_depth_family_analysis,
    compute_h2_paired_group_analysis,
    compute_kendalls_w_feasibility,
)
from qaoa_model_selection.simulation.cp16a_plan_a_level_b import (
    CP15_MANIFEST_REL,
    CP15_POLICIES_REL,
    CP16A_RESULTS_DIR_REL,
    EXPECTED_CP10_3_NOISE_MODEL_SHA256,
    EXPECTED_CP15_MANIFEST_SHA256,
    EXPECTED_CP15_POLICIES_SHA256,
)
from qaoa_model_selection.simulation.cp16b_held_out_inference import (
    CP16B_RESULTS_DIR_REL,
    _paired_t_summary,
    load_and_verify_cp16b_inputs,
    reconstruct_metrics_from_raw_counts,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = (
    REPO_ROOT / "src" / "qaoa_model_selection" / "simulation" / "cp16b_held_out_inference.py"
)


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_cp16b_provenance_hashes_and_strict_split_isolation() -> None:
    inputs = load_and_verify_cp16b_inputs(REPO_ROOT)
    assert inputs["cp15_verified_hashes"][CP15_POLICIES_REL] == EXPECTED_CP15_POLICIES_SHA256
    assert inputs["cp15_verified_hashes"][CP15_MANIFEST_REL] == EXPECTED_CP15_MANIFEST_SHA256

    cp16a_checksums = json.loads(
        (REPO_ROOT / CP16A_RESULTS_DIR_REL / "cp16a_artifact_checksums.json").read_text(
            encoding="utf-8"
        )
    )
    assert inputs["cp16a_verified_hashes"] == cp16a_checksums["sha256"]

    expected_held_out = {"A->E", "B->B", "A->D", "D->D", "B->C"}
    expected_train = {"D->B", "E->D", "A->A", "D->E", "E->A"}
    assert set(inputs["held_out_groups"]) == expected_held_out
    assert set(inputs["train_groups"]) == expected_train
    assert not (set(inputs["held_out_groups"]) & set(inputs["train_groups"]))

    assert len(inputs["held_out_instance_ids"]) == 15
    assert len(inputs["train_instance_ids"]) == 15
    assert not (set(inputs["held_out_instance_ids"]) & set(inputs["train_instance_ids"]))

    for pol in inputs["policies_by_key"].values():
        assert pol["held_out_instances_used"] == 0


def test_cp16b_raw_count_metric_reconstruction_hand_verifiable() -> None:
    # 2 windows, 5 models (binary encoding 3 bits/window): 000=A, 001=B, 111=invalid
    raw_matrix = np.array(
        [
            [1.0, 4.0, 10.0, 10.0, 10.0],
            [2.0, 5.0, 10.0, 10.0, 10.0],
        ],
        dtype=np.float64,
    )
    gamma_s = 0.5
    # C(A,A)=1+2=3.0, C(B,A)=4+2+0.5=6.5
    raw_counts = {"000000": 3, "000001": 1, "111000": 1}  # A|A (x3), B|A (x1), invalid (x1)
    # Note: Qiskit bitstring rightmost 3 bits are window 0; "000001" -> w0="001"(B), w1="000"(A)
    res = reconstruct_metrics_from_raw_counts(
        raw_counts,
        encoding_name="binary_grover",
        raw_cost_matrix=raw_matrix,
        switching_penalty=gamma_s,
        optimal_labels=("A", "A"),
        runner_up_labels=("B", "A"),
        classical_min_cost=3.0,
        cost_range=17.5,
    )
    assert res["total_shots"] == 5
    assert res["feasible_shots"] == 4
    assert res["invalid_shots"] == 1
    assert math.isclose(res["feasible_probability"], 0.8, abs_tol=1e-12)
    assert math.isclose(res["invalid_probability"], 0.2, abs_tol=1e-12)
    assert math.isclose(res["feasible_probability"] + res["invalid_probability"], 1.0, abs_tol=1e-12)
    assert math.isclose(res["optimal_probability"], 0.6, abs_tol=1e-12)
    assert math.isclose(res["runner_up_probability"], 0.2, abs_tol=1e-12)
    expected_cond_cost = (3.0 * 3.0 + 1.0 * 6.5) / 4.0  # 15.5 / 4 = 3.875
    assert math.isclose(res["conditional_expected_cost"], expected_cond_cost, abs_tol=1e-12)
    assert math.isclose(
        res["feasible_contribution_to_objective"],
        0.8 * expected_cond_cost,
        abs_tol=1e-12,
    )
    assert math.isclose(
        res["normalized_conditional_objective"],
        (expected_cond_cost - 3.0) / 17.5,
        abs_tol=1e-12,
    )


def test_cp16b_statistical_primitives_hand_verifiable() -> None:
    # Deterministic 5-group paired t, group-cluster bootstrap, Holm-6, and Kendall's W with ties
    a_vals = np.array([0.80, 0.82, 0.84, 0.86, 0.88], dtype=np.float64)
    b_vals = np.array([0.70, 0.71, 0.75, 0.74, 0.80], dtype=np.float64)
    diffs = a_vals - b_vals  # [0.10, 0.11, 0.09, 0.12, 0.08] -> mean=0.10, std=sqrt(0.001/4)=0.01581139
    tsum = _paired_t_summary(diffs)
    ref_t, ref_p = ttest_rel(a_vals, b_vals)
    assert tsum["df"] == 4
    assert math.isclose(tsum["mean_diff"], 0.10, abs_tol=1e-12)
    assert math.isclose(tsum["t_statistic"], float(ref_t), rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(tsum["unadjusted_p_value"], float(ref_p), rel_tol=1e-12, abs_tol=1e-12)

    # Synthetic 5-group realization dictionary for depth 1 and 2
    groups = ["G1", "G2", "G3", "G4", "G5"]
    d1 = {
        "one_hot": {g: [0.50 + 0.01 * i, 0.50 + 0.01 * i, 0.50 + 0.01 * i] for i, g in enumerate(groups)},
        "domain_wall": {g: [0.70 + 0.01 * i, 0.70 + 0.01 * i, 0.70 + 0.01 * i] for i, g in enumerate(groups)},
        "binary_grover": {g: [0.90, 0.90, 0.90] for g in groups},
    }
    d2 = {
        "one_hot": {g: [0.50, 0.50, 0.50] for g in groups},
        "domain_wall": {g: [0.50, 0.50, 0.50] for g in groups},
        "binary_grover": {g: [0.80, 0.80, 0.80] for g in groups},
    }
    h2_res = compute_h2_depth_family_analysis(
        d1,
        d2,
        bootstrap_resamples=H2_BOOTSTRAP_RESAMPLES,
        bootstrap_seed=H2_BOOTSTRAP_SEED,
    )
    assert h2_res["family_size"] == 6
    assert h2_res["depth_p1"]["df"] == 4
    assert h2_res["depth_p2"]["df"] == 4
    # Exact tie in d2 one_hot vs domain_wall -> diff=0, holm_p=1.0
    tie_pair = h2_res["depth_p2"]["pairs"]["one_hot_minus_domain_wall"]
    assert math.isclose(tie_pair["mean_paired_group_diff"], 0.0, abs_tol=1e-12)
    assert tie_pair["ties"] == 5
    assert math.isclose(tie_pair["holm_adjusted_p_6_family"], 1.0, abs_tol=1e-12)

    # Kendall's W on d2 with identical tie in every rater:
    # binary_grover = rank 1, one_hot & domain_wall tie -> midrank 2.5
    kw_tie = compute_kendalls_w_feasibility(
        d2,
        bootstrap_resamples=H2_BOOTSTRAP_RESAMPLES,
        bootstrap_seed=H2_BOOTSTRAP_SEED,
    )
    assert kw_tie["mean_ranks_by_encoding"]["binary_grover"] == 1.0
    assert kw_tie["mean_ranks_by_encoding"]["one_hot"] == 2.5
    assert kw_tie["mean_ranks_by_encoding"]["domain_wall"] == 2.5
    assert kw_tie["tie_correction_sum"] > 0.0
    assert math.isclose(kw_tie["kendalls_w"], 1.0, abs_tol=1e-12)

    # Deterministic repeatability of group-cluster bootstrap
    h2_a = compute_h2_paired_group_analysis(d1, bootstrap_resamples=2000, bootstrap_seed=2026142)
    h2_b = compute_h2_paired_group_analysis(d1, bootstrap_resamples=2000, bootstrap_seed=2026142)
    assert h2_a == h2_b


def test_cp16b_module_contains_no_optimizer_aer_or_runtime_calls() -> None:
    src = MODULE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)
    imported_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_names.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_names.add(node.module)
    forbidden_modules = ("scipy.optimize", "qiskit_aer", "qiskit_ibm_runtime")
    for mod in imported_names:
        for bad in forbidden_modules:
            assert bad not in mod, f"Forbidden import {bad!r} found in CP-16B module: {mod}"
    assert "SamplerV2" not in src
    assert "AerSimulator" not in src


def test_cp16b_saved_artifacts_complete_consistent_and_protected_intact() -> None:
    out_dir = REPO_ROOT / CP16B_RESULTS_DIR_REL
    checksums_path = out_dir / "cp16b_artifact_checksums.json"
    assert checksums_path.is_file()

    checksums_doc = json.loads(checksums_path.read_text(encoding="utf-8"))
    for rel, expected_sha in checksums_doc["sha256"].items():
        fpath = REPO_ROOT / rel
        assert fpath.is_file(), f"Missing CP-16B output: {rel}"
        assert _file_sha256(fpath) == expected_sha
        if fpath.suffix == ".json":
            json.loads(fpath.read_text(encoding="utf-8"))

    manifest = json.loads((out_dir / "cp16b_execution_manifest.json").read_text(encoding="utf-8"))
    mapping = json.loads((out_dir / "cp16b_held_out_mapping.json").read_text(encoding="utf-8"))
    per_inst = json.loads((out_dir / "cp16b_per_instance_metrics.json").read_text(encoding="utf-8"))
    per_grp = json.loads((out_dir / "cp16b_per_group_metrics.json").read_text(encoding="utf-8"))
    h2 = json.loads((out_dir / "cp16b_h2_primary_comparisons.json").read_text(encoding="utf-8"))
    holm = json.loads((out_dir / "cp16b_h2_holm_correction.json").read_text(encoding="utf-8"))
    kw = json.loads((out_dir / "cp16b_kendalls_w.json").read_text(encoding="utf-8"))
    lims = json.loads(
        (out_dir / "cp16b_limitations_and_interpretation.json").read_text(encoding="utf-8")
    )
    ledger = json.loads((out_dir / "cp16b_resource_ledger.json").read_text(encoding="utf-8"))
    val = json.loads((out_dir / "cp16b_validation_report.json").read_text(encoding="utf-8"))

    flags = manifest["execution_flags"]
    assert flags["parameter_optimization_executed"] is False
    assert flags["aer_simulation_executed"] is False
    assert flags["held_out_policy_tuning_executed"] is False
    assert flags["plan_b_executed"] is False
    assert flags["ibm_runtime_accessed"] is False
    assert flags["qpu_job_submitted"] is False
    assert flags["quantum_advantage_claimed"] is False

    assert ledger["new_optimizer_objective_evaluations"] == 0
    assert ledger["new_aer_simulation_runs"] == 0
    assert ledger["new_qpu_jobs_submitted"] == 0
    assert ledger["consumed_cp16a_held_out_circuits"] == 135
    assert val["all_passed"] is True
    assert all(val["checks"].values())
    assert val["max_raw_count_reconstruction_abs_diff"] <= 1e-12

    assert set(mapping["held_out_groups"]) == {"A->E", "B->B", "A->D", "D->D", "B->C"}
    assert mapping["num_held_out_instances"] == 15
    assert len(per_inst["circuits"]) == 135
    assert all(c["split"] == "test" for c in per_inst["circuits"])
    assert len(per_grp["groups"]) == 45

    # Verify frozen CP-15 policy parameters identical across all held-out instances
    pol_by_pair = {
        (p["encoding_name"], p["depth_p"]): p for p in mapping["cp15_policies_unchanged"]
    }
    for c in per_inst["circuits"]:
        if c["depth_p"] == 0:
            assert c["policy_candidate_id"] == "p0_parameter_free"
        else:
            pol = pol_by_pair[(c["encoding_name"], c["depth_p"])]
            assert c["policy_candidate_id"] == pol["candidate_id"]
            assert c["normalized_gammas"] == pol["selected_normalized_gammas"]
            assert c["normalized_betas"] == pol["selected_normalized_betas"]

    assert h2["df"] == 4
    assert len(h2["comparisons"]) == 6
    assert holm["family_size"] == 6
    assert [r["holm_sort_rank"] for r in holm["sorted_comparisons"]] == [1, 2, 3, 4, 5, 6]
    assert kw["p1"]["n_raters_groups"] == 5
    assert kw["p2"]["n_raters_groups"] == 5
    assert lims["cp13_classical_recovery_limitation"]["absent_from_plan_a_held_out"] is True

    # Confirm protected CP-09..CP-14, CP-15, and CP-16A hashes unchanged
    assert (
        manifest["input_sources"]["cp16a_noise_model_sha256"]
        == EXPECTED_CP10_3_NOISE_MODEL_SHA256
    )
    assert _file_sha256(REPO_ROOT / CP15_POLICIES_REL) == EXPECTED_CP15_POLICIES_SHA256
    proto = json.loads((REPO_ROOT / CP14_PROTOCOL_JSON_REL).read_text(encoding="utf-8"))
    for rel in CP14_PROTECTED_RELS:
        assert _file_sha256(REPO_ROOT / rel) == proto["protected_artifact_hashes"][rel]

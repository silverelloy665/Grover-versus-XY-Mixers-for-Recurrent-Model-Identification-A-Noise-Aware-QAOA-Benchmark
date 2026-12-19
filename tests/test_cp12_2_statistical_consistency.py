"""Offline unit and consistency tests for CP-12.2 statistical audit."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest

from qaoa_model_selection.simulation.cp12_2_audit import (
    PROTECTED_CP12_2_ARTIFACTS,
    audit_cp12_1_markdown_tables,
    benjamini_hochberg_fdr_independent,
    compute_conditional_objective_estimators,
    compute_mean_repetition_proportion,
    compute_non_additivity_residuals_from_values,
    compute_paired_repetition_diff_stats,
    compute_pooled_proportion,
    detect_estimand_and_interval_mismatches,
    run_cp12_2_statistical_consistency_audit,
)
from qaoa_model_selection.simulation.matched_validation import (
    compute_conditional_feasible_tvd,
    compute_full_bitstring_tvd,
)
from qaoa_model_selection.simulation.noise_ablation import CP12_1_RESULTS_REL_PATH

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_pooled_vs_mean_repetition_proportions_hand_verifiable() -> None:
    # Unequal n_s separates pooled p_hat from mean-repetition p_bar cleanly:
    # (1 + 9) / (10 + 10) = 0.5 vs (1/2 + 9/18) etc.: use k=[1, 9], n=[2, 18] -> pooled=10/20=0.5, mean=(0.5+0.5)/2=0.5;
    # use k=[1, 8], n=[2, 18]: pooled=9/20=0.45, mean=(0.5 + 8/18)/2 = 0.472222...
    k_seq = [1, 8]
    n_seq = [2, 18]
    p_pooled = compute_pooled_proportion(k_seq, n_seq)
    p_mean = compute_mean_repetition_proportion(k_seq, n_seq)
    assert math.isclose(p_pooled, 0.45, abs_tol=1e-12)
    assert math.isclose(p_mean, 0.5 * (0.5 + 8.0 / 18.0), abs_tol=1e-12)
    assert not math.isclose(p_pooled, p_mean, abs_tol=1e-3)


def test_paired_repetition_diff_student_t_ci_and_conditional_objective_weighting() -> None:
    # Hand-verifiable 4 paired reps: diffs = [0.02, 0.04, 0.02, 0.04] -> mean=0.03, sd=sqrt(4*0.0001/3)=0.011547005
    v_probs = [0.82, 0.84, 0.81, 0.85]
    b_probs = [0.80, 0.80, 0.79, 0.81]
    res = compute_paired_repetition_diff_stats(v_probs, b_probs)
    assert math.isclose(res["mean_paired_diff"], 0.03, abs_tol=1e-12)
    expected_sd = math.sqrt(4.0 * 0.0001 / 3.0)
    assert math.isclose(res["std_paired_diff"], expected_sd, abs_tol=1e-12)
    assert res["df"] == 3
    hw = res["t_critical_975"] * (expected_sd / 2.0)
    assert math.isclose(res["ci95_paired_t"][0], 0.03 - hw, abs_tol=1e-12)
    assert math.isclose(res["ci95_paired_t"][1], 0.03 + hw, abs_tol=1e-12)

    # Conditional objective weighting: feasible_counts=[10, 30], means=[10.0, 6.0] -> weighted=7.0, unweighted=8.0
    obj = compute_conditional_objective_estimators([10, 30], [10.0, 6.0])
    assert math.isclose(obj["pooled_feasible_weighted"], 7.0, abs_tol=1e-12)
    assert math.isclose(obj["mean_repetition_unweighted"], 8.0, abs_tol=1e-12)
    assert math.isclose(obj["pooled_minus_mean_rep"], -1.0, abs_tol=1e-12)


def test_full_and_conditional_tvd_and_bh_adjustment_hand_verifiable() -> None:
    ideal_full = {"00": 0.5, "01": 0.5}
    noisy_full = {"00": 0.4, "01": 0.4, "11": 0.2}
    # Full TVD: 0.5 * (|0.5-0.4| + |0.5-0.4| + |0-0.2|) = 0.2
    assert math.isclose(compute_full_bitstring_tvd(ideal_full, noisy_full), 0.2, abs_tol=1e-12)
    # Conditional on feasible {"00", "01"}: noisy conditional is {"00": 0.5, "01": 0.5} -> cond TVD = 0.0
    assert math.isclose(
        compute_conditional_feasible_tvd(ideal_full, {"00": 0.5, "01": 0.5}),
        0.0,
        abs_tol=1e-12,
    )

    # Hand-verifiable BH adjustment for m=4: p=[0.01, 0.04, 0.03, 0.20]
    # Sorted: (0.01, r=1)->0.04, (0.03, r=2)->0.06, (0.04, r=3)->0.053333..., (0.20, r=4)->0.20
    # Step-up min: r=2 capped by r=3 -> 0.053333...
    q = benjamini_hochberg_fdr_independent([0.01, 0.04, 0.03, 0.20])
    assert math.isclose(q[0], 0.04, abs_tol=1e-12)
    assert math.isclose(q[1], 0.16 / 3.0, abs_tol=1e-12)
    assert math.isclose(q[2], 0.16 / 3.0, abs_tol=1e-12)
    assert math.isclose(q[3], 0.20, abs_tol=1e-12)


def test_non_additivity_and_estimand_mismatch_detectors() -> None:
    na = compute_non_additivity_residuals_from_values(
        ideal_value=1.0,
        baseline_value=0.5,
        four_single_ablation_values=[0.55, 0.70, 0.55, 0.58],
        three_single_component_values=[0.62, 0.89, 0.85],
    )
    # sum_4 = 0.05+0.20+0.05+0.08 = 0.38 -> R4 = 0.50 - 0.38 = 0.12
    # sum_3 = -0.38 -0.11 -0.15 = -0.64 -> R3 = -0.50 - (-0.64) = 0.14
    assert math.isclose(na["r4_ablation_residual"], 0.12, abs_tol=1e-12)
    assert math.isclose(na["r3_single_component_residual"], 0.14, abs_tol=1e-12)

    mismatch = detect_estimand_and_interval_mismatches(
        displayed_baseline=0.6798,
        displayed_variant=0.7339,
        reported_delta=0.0363,
        pooled_baseline=0.6976,
        pooled_variant=0.7339,
        mean_rep_baseline=0.6976,
        mean_rep_variant=0.7339,
        paired_diff_mean=0.0363,
        ci95_low=0.0400,
        ci95_high=0.0600,
    )
    assert not mismatch["is_consistent"]
    assert len(mismatch["issues"]) >= 2

    # Specific CP-12.1 Markdown table discrepancy detection
    cp12_1_md = (REPO_ROOT / "docs/cp12_1_thermal_isolation_audit.md").read_text(encoding="utf-8")
    findings = audit_cp12_1_markdown_tables(cp12_1_md)
    assert len(findings) == 18  # 9 circuits in no_thermal_relaxation + 9 circuits in gate_only
    oh0 = next(r for r in findings if r["variant_section"] == "no_thermal_relaxation" and r["circuit_id"] == "one_hot_p0")
    assert math.isclose(oh0["naive_col3_minus_col2"], 0.0541, abs_tol=1e-4)
    assert math.isclose(oh0["reported_delta_vs_baseline"], 0.0363, abs_tol=1e-4)


def test_full_cp12_2_offline_audit_consistency_and_artifact_immutability() -> None:
    before = {rel: hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest() for rel in PROTECTED_CP12_2_ARTIFACTS}
    payload = run_cp12_2_statistical_consistency_audit(repo_root=REPO_ROOT, output_json_rel=None)
    after = {rel: hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest() for rel in PROTECTED_CP12_2_ARTIFACTS}
    assert before == after

    assert len(payload["probability_reconciliation_72"]) == 72
    assert all(r["json_estimand_consistent_feasible"] for r in payload["probability_reconciliation_72"])
    assert len(payload["confidence_interval_audit"]["stored_interval_point_mismatches"]) == 0
    assert payload["bh_fdr_audit"]["stored_feasible_72"]["max_abs_diff_vs_stored_q_bh"] == pytest.approx(0.0, abs=1e-15)
    assert payload["bh_fdr_audit"]["stored_optimal_72"]["max_abs_diff_vs_stored_q_bh"] == pytest.approx(0.0, abs=1e-15)
    assert all(v["baseline_strictly_lowest_among_all_9_variants"] for v in payload["qpu_tvd_audit_p2"].values())
    na_oh = payload["non_additivity_audit"]["one_hot_p2"]["feasible_probability"]
    assert math.isclose(na_oh["r4_ablation_residual"], 0.1484, abs_tol=1e-4)
    assert math.isclose(na_oh["r3_single_component_residual"], 0.1300, abs_tol=1e-4)

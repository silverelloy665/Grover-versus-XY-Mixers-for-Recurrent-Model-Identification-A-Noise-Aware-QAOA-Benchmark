"""Offline inference-consistency and probability-interval tests for CP-11.2."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from qaoa_model_selection.simulation.matched_validation import (
    EXPECTED_CP10_HW_RESULTS_REL,
    EXPECTED_CP10_MANIFEST_REL,
    EXPECTED_CP10_QPY_REL,
    EXPECTED_CP10_RECEIPT_REL,
    EXPECTED_CP10_SNAPSHOT_REL,
)
from qaoa_model_selection.simulation.reporting_audit import (
    CP11_1_RESULTS_REL_PATH,
    check_text_for_inference_inconsistency,
    compute_two_proportion_inference,
    run_cp11_2_reporting_audit,
)
from qaoa_model_selection.simulation.statistical_audit import (
    CP09_DOCS_REL_PATH,
    CP09_RESULTS_REL_PATH,
    CP11_RESULTS_REL_PATH,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_binary_grover_p0_and_one_hot_p1_aligned_inference() -> None:
    # binary_grover_p0: P(Feas) QPU = 2004/2048, Aer = 19890/20480
    inf_bg = compute_two_proportion_inference(2004, 2048, 19890, 20480, aer_rep_sem=0.001527)
    assert math.isclose(inf_bg["difference_qpu_minus_aer"], 2004 / 2048 - 19890 / 20480, abs_tol=1e-12)
    assert inf_bg["ci95_includes_zero"] is True
    assert inf_bg["pooled_score_test"]["p_value"] > 0.05
    assert inf_bg["fisher_exact_test"]["p_value"] > 0.05
    assert inf_bg["legacy_unpooled_wald_trace"]["p_value"] < 0.05
    assert inf_bg["legacy_unpooled_wald_trace"]["contradicts_newcombe_ci95"] is True
    assert inf_bg["interval_and_primary_tests_consistent"] is True

    # one_hot_p1: P(B,D) QPU = 25/2048, Aer = 361/20480
    inf_oh = compute_two_proportion_inference(25, 2048, 361, 20480, aer_rep_sem=0.000956)
    assert math.isclose(inf_oh["difference_qpu_minus_aer"], 25 / 2048 - 361 / 20480, abs_tol=1e-12)
    assert inf_oh["ci95_includes_zero"] is True
    assert inf_oh["pooled_score_test"]["p_value"] > 0.05
    assert inf_oh["fisher_exact_test"]["p_value"] > 0.05
    assert inf_oh["legacy_unpooled_wald_trace"]["p_value"] < 0.05
    assert inf_oh["legacy_unpooled_wald_trace"]["contradicts_newcombe_ci95"] is True
    assert inf_oh["interval_and_primary_tests_consistent"] is True


def test_complete_probability_intervals_all_nine_circuits() -> None:
    payload = run_cp11_2_reporting_audit(repo_root=REPO_ROOT, output_json_rel=None)
    assert payload["inference_consistency_summary"]["all_36_proportion_comparisons_primary_consistent"] is True
    assert len(payload["circuits"]) == 9

    for circuit_rec in payload["circuits"]:
        probs = circuit_rec["probabilities"]
        assert set(probs.keys()) == {
            "feasible_probability",
            "invalid_probability",
            "optimal_probability",
            "runner_up_probability",
        }
        for pkey, entry in probs.items():
            qpu = entry["qpu"]
            aer = entry["aer_simulation_10x2048"]
            inf = entry["qpu_minus_aer_inference"]

            assert qpu["wilson_95"][0] <= qpu["estimate"] <= qpu["wilson_95"][1], pkey
            assert aer["pooled_wilson_95"][0] <= aer["pooled_estimate"] <= aer["pooled_wilson_95"][1], pkey
            assert aer["ten_rep_student_t_95"][0] <= aer["ten_rep_mean"] <= aer["ten_rep_student_t_95"][1], pkey
            assert inf["newcombe_wilson_ci95"][0] <= inf["difference_qpu_minus_aer"] <= inf["newcombe_wilson_ci95"][1]
            assert inf["interval_and_primary_tests_consistent"] is True
            assert "not independent physical hardware" in aer["note"].lower()


def test_method_a_and_method_b_interval_consistency_across_all_circuits() -> None:
    payload = run_cp11_2_reporting_audit(repo_root=REPO_ROOT, output_json_rel=None)
    for circuit_rec in payload["circuits"]:
        ma = circuit_rec["tvd_method_a_summary"]
        for k in ("ideal_vs_aer", "ideal_vs_qpu", "aer_vs_qpu", "conditional_aer_vs_qpu"):
            assert ma[k]["point_estimate_inside_centered_ci95"] is True
            assert ma[k]["point_estimate_inside_normal_ci95"] is True

        mb = circuit_rec["tvd_method_b_summary"]
        for k in (
            "tvd_full_ideal_vs_aer_per_rep",
            "tvd_full_aer_vs_qpu_per_rep",
            "tvd_conditional_feasible_aer_vs_qpu_per_rep",
        ):
            assert mb[k]["ci95_t_low"] <= mb[k]["mean"] <= mb[k]["ci95_t_high"]


def test_report_markdown_contains_no_contradictory_inference_claims() -> None:
    # Verify detector catches naive contradictory snippet:
    bad_snippet = "| binary_grover_p0 | +0.0073 `[-0.0002, +0.0133]`, 0.039* |"
    assert len(check_text_for_inference_inconsistency(bad_snippet)) == 1

    # Verify actual documentation passes cleanly:
    doc_path = REPO_ROOT / "docs/cp11_matched_calibration_validation.md"
    doc_text = doc_path.read_text(encoding="utf-8")
    assert check_text_for_inference_inconsistency(doc_text) == []
    assert "0.039*" not in doc_text


def test_cp09_cp10_cp11_cp11_1_hashes_preserved() -> None:
    protected = (
        EXPECTED_CP10_SNAPSHOT_REL,
        EXPECTED_CP10_MANIFEST_REL,
        EXPECTED_CP10_QPY_REL,
        EXPECTED_CP10_HW_RESULTS_REL,
        EXPECTED_CP10_RECEIPT_REL,
        CP09_RESULTS_REL_PATH,
        CP09_DOCS_REL_PATH,
        CP11_RESULTS_REL_PATH,
        CP11_1_RESULTS_REL_PATH,
    )
    before = {rel: hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest() for rel in protected}
    payload = run_cp11_2_reporting_audit(repo_root=REPO_ROOT, output_json_rel=None)
    assert payload["immutable_artifact_hashes"] == before
    after = {rel: hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest() for rel in protected}
    assert before == after

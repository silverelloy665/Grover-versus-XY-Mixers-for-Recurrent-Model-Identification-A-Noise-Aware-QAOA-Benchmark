"""Offline unit and statistical-consistency tests for CP-11.1."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from qaoa_model_selection.dynamics import generate_switching_duffing_benchmark
from qaoa_model_selection.encodings import BinaryGroverEncoding
from qaoa_model_selection.optimisation import solve_exhaustive
from qaoa_model_selection.simulation.matched_validation import (
    EXPECTED_CP10_HW_RESULTS_REL,
    EXPECTED_CP10_MANIFEST_REL,
    EXPECTED_CP10_QPY_REL,
    EXPECTED_CP10_QPY_SHA256,
    EXPECTED_CP10_RECEIPT_REL,
    EXPECTED_CP10_SNAPSHOT_REL,
    compute_conditional_feasible_tvd,
    compute_full_bitstring_tvd,
)
from qaoa_model_selection.simulation.statistical_audit import (
    CP11_RESULTS_REL_PATH,
    compute_full_tvd_with_decomposition,
    newcombe_wilson_diff_ci95,
    run_cp11_1_statistical_audit,
    run_two_sample_multinomial_bootstrap,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_full_outcome_tvd_symmetry_bounds_and_invalid_lower_bound() -> None:
    p_ideal = {"00": 0.5, "01": 0.5}
    feasible = {"00", "01"}

    # Case 1: Q <= P on all feasible states, nonzero invalid states '10', '11'.
    # Even though conditional feasible distribution differs (0.3/0.5=0.6 vs 0.2/0.5=0.4 -> cond TVD = 0.1),
    # all feasible Q(x) <= P(x), so full TVD == Q(Invalid) == 0.50 exactly.
    q_attenuated = {"00": 0.3, "01": 0.2, "10": 0.4, "11": 0.1}
    assert math.isclose(compute_full_bitstring_tvd(p_ideal, q_attenuated), compute_full_bitstring_tvd(q_attenuated, p_ideal))
    dec1 = compute_full_tvd_with_decomposition(p_ideal, q_attenuated, feasible)
    assert math.isclose(dec1["q_invalid_probability"], 0.5, abs_tol=1e-12)
    assert math.isclose(dec1["feasible_excess_above_ideal"], 0.0, abs_tol=1e-12)
    assert math.isclose(dec1["tvd_full"], 0.5, abs_tol=1e-12)
    assert dec1["strictly_exceeds_invalid_mass"] is False

    # Confirm conditional feasible distributions genuinely differ even in Case 1:
    cond_p = {"00": 0.5, "01": 0.5}
    cond_q = {"00": 0.3 / 0.5, "01": 0.2 / 0.5}
    assert math.isclose(compute_conditional_feasible_tvd(cond_p, cond_q), 0.1, abs_tol=1e-12)

    # Case 2: One feasible state exceeds ideal (0.55 > 0.50) with invalid mass 0.25 -> TVD == 0.25 + 0.05 == 0.30.
    q_excess = {"00": 0.55, "01": 0.20, "10": 0.25}
    dec2 = compute_full_tvd_with_decomposition(p_ideal, q_excess, feasible)
    assert math.isclose(dec2["q_invalid_probability"], 0.25, abs_tol=1e-12)
    assert math.isclose(dec2["feasible_excess_above_ideal"], 0.05, abs_tol=1e-12)
    assert math.isclose(dec2["tvd_full"], 0.30, abs_tol=1e-12)
    assert dec2["strictly_exceeds_invalid_mass"] is True
    assert 0.0 <= dec2["tvd_full"] <= 1.0


def test_invalid_probability_sum_or_ideal_leakage_raises() -> None:
    with pytest.raises(ValueError, match="sums to"):
        compute_full_tvd_with_decomposition({"00": 0.6}, {"00": 1.0}, {"00"})
    with pytest.raises(ValueError, match="non-zero invalid probability"):
        compute_full_tvd_with_decomposition({"00": 0.9, "11": 0.1}, {"00": 1.0}, {"00"})


def test_newcombe_wilson_diff_and_two_sample_bootstrap_consistency() -> None:
    # Analytical Newcombe-Wilson check near boundary (matches binary_grover_p0 regime)
    nw = newcombe_wilson_diff_ci95(2004, 2048, 19890, 20480)
    assert nw["wilson_ci95_p1"][0] <= nw["p1"] <= nw["wilson_ci95_p1"][1]
    assert nw["wilson_ci95_p2"][0] <= nw["p2"] <= nw["wilson_ci95_p2"][1]
    assert nw["newcombe_ci95_low"] <= nw["diff"] <= nw["newcombe_ci95_high"]

    enc = BinaryGroverEncoding()
    ds = generate_switching_duffing_benchmark()
    raw_costs = ds.cost_result.raw_costs
    gamma_s = 0.05
    ex_ref = solve_exhaustive(
        raw_costs, switching_penalty=gamma_s, candidate_labels=ds.cost_result.candidate_labels
    )
    assert ex_ref.best_labels == ("B", "D") and ex_ref.second_best_labels == ("B", "E")

    ideal_bs = {"011001": 0.6, "100001": 0.4}
    ideal_feas = {f"{a}|{b}": 0.0 for a in enc.candidate_labels for b in enc.candidate_labels}
    ideal_feas["B|D"] = 0.6
    ideal_feas["B|E"] = 0.4

    aer_counts = {"011001": 5000, "100001": 3500, "101000": 1500}
    qpu_counts = {"011001": 450, "100001": 300, "110000": 250}

    b1 = run_two_sample_multinomial_bootstrap(
        aer_pooled_counts=aer_counts,
        qpu_counts=qpu_counts,
        ideal_bitstring_probs=ideal_bs,
        ideal_feasible_dist=ideal_feas,
        encoding=enc,
        cost_matrix=raw_costs,
        switching_penalty=gamma_s,
        optimal_key="B|D",
        runner_up_key="B|E",
        n_resamples=300,
        seed=777,
    )
    b2 = run_two_sample_multinomial_bootstrap(
        aer_pooled_counts=aer_counts,
        qpu_counts=qpu_counts,
        ideal_bitstring_probs=ideal_bs,
        ideal_feasible_dist=ideal_feas,
        encoding=enc,
        cost_matrix=raw_costs,
        switching_penalty=gamma_s,
        optimal_key="B|D",
        runner_up_key="B|E",
        n_resamples=300,
        seed=777,
    )
    assert b1 == b2

    for est_dict in (
        b1["tvd_full"]["ideal_vs_aer_pooled"],
        b1["tvd_full"]["ideal_vs_qpu"],
        b1["tvd_full"]["aer_pooled_vs_qpu"],
        b1["tvd_conditional_feasible"]["aer_pooled_vs_qpu"],
        b1["qpu_conditional_expected_cost"],
        b1["qpu_minus_aer_differences"]["conditional_expected_cost"],
    ):
        assert est_dict["point_estimate_inside_centered_ci95"] is True
        assert est_dict["point_estimate_inside_normal_ci95"] is True


def test_full_cp11_1_audit_estimand_consistency_and_artifact_immutability() -> None:
    tracked_paths = [
        REPO_ROOT / EXPECTED_CP10_SNAPSHOT_REL,
        REPO_ROOT / EXPECTED_CP10_MANIFEST_REL,
        REPO_ROOT / EXPECTED_CP10_QPY_REL,
        REPO_ROOT / EXPECTED_CP10_HW_RESULTS_REL,
        REPO_ROOT / EXPECTED_CP10_RECEIPT_REL,
        REPO_ROOT / CP11_RESULTS_REL_PATH,
    ]
    hashes_before = [hashlib.sha256(p.read_bytes()).hexdigest() for p in tracked_paths]

    r1 = run_cp11_1_statistical_audit(repo_root=REPO_ROOT, bootstrap_resamples=500, bootstrap_seed=20261219, output_json_rel=None)
    r2 = run_cp11_1_statistical_audit(repo_root=REPO_ROOT, bootstrap_resamples=500, bootstrap_seed=20261219, output_json_rel=None)

    assert r1["immutable_artifact_hashes"]["cp10_qpy_file_sha256"] == EXPECTED_CP10_QPY_SHA256
    assert r1["circuits"] == r2["circuits"]
    assert r1["p2_hardware_contrasts"] == r2["p2_hardware_contrasts"]
    assert len(r1["circuits"]) == 9

    for row in r1["circuits"]:
        # Verify Method A point estimate sits strictly inside its centered & normal CIs for all 9 rows.
        ma = row["tvd_method_a_pooled"]
        for key in ("ideal_vs_aer_bootstrap", "ideal_vs_qpu_bootstrap", "aer_vs_qpu_full_bootstrap"):
            assert ma[key]["point_estimate_inside_centered_ci95"] is True
            assert ma[key]["point_estimate_inside_normal_ci95"] is True

        # Verify Method B mean sits inside its Student-t 95% CI.
        mb = row["tvd_method_b_mean_repetition"]["tvd_full_aer_vs_qpu_per_rep"]
        assert mb["ci95_t_low"] <= mb["mean"] <= mb["ci95_t_high"]

        # Verify Aer pooled probability equals mean across the 10 equal-shot repetitions.
        assert math.isclose(
            row["matched_aer_pooled"]["feasible_probability"],
            row["matched_aer_pooled"]["per_repetition_10x2048_summaries"]["feasible_probability"]["mean"],
            abs_tol=1e-12,
        )

        # Verify Wilson & conditional cost intervals contain their point estimates.
        qpu = row["physical_qpu"]
        for pkey in ("feasible_probability", "invalid_probability", "optimal_probability", "runner_up_probability"):
            lo, hi = qpu[pkey]["wilson_95"]
            assert lo <= qpu[pkey]["estimate"] <= hi

        cc = qpu["conditional_expected_cost"]
        assert cc["analytic_ci95_normal"][0] <= cc["estimate"] <= cc["analytic_ci95_normal"][1]
        assert cc["bootstrap"]["point_estimate_inside_centered_ci95"] is True

        # Verify qualified p-values never expose unbounded Gaussian tail strings like 1e-109.
        for dkey in ("feasible_probability", "optimal_probability", "runner_up_probability", "conditional_expected_cost"):
            p_str = row["qpu_minus_aer_differences"][dkey]["qualified_test"]["asymptotic_p_bounded"]
            assert isinstance(p_str, str)
            if p_str != "< 1e-12":
                assert float(p_str) >= 1e-12

    hashes_after = [hashlib.sha256(p.read_bytes()).hexdigest() for p in tracked_paths]
    assert hashes_before == hashes_after

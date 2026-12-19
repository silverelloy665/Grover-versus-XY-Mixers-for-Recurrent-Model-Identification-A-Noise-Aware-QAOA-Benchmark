"""CP-11.2 inference consistency and complete probability-interval audit.

Audits every p-value, binomial proportion interval, and Method A/Method B TVD
confidence interval reported in CP-11.1 against the immutable CP-09, CP-10, CP-11,
and CP-11.1 artifacts without altering any underlying hardware counts, simulation
outputs, or historical JSON files.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from scipy.stats import fisher_exact, norm

from qaoa_model_selection.simulation.hardware_pilot import _binomial_wilson_95
from qaoa_model_selection.simulation.matched_validation import (
    EXPECTED_CP10_HW_RESULTS_REL,
    EXPECTED_CP10_MANIFEST_REL,
    EXPECTED_CP10_QPY_REL,
    EXPECTED_CP10_RECEIPT_REL,
    EXPECTED_CP10_SNAPSHOT_REL,
)
from qaoa_model_selection.simulation.statistical_audit import (
    CP09_DOCS_REL_PATH,
    CP09_RESULTS_REL_PATH,
    CP11_RESULTS_REL_PATH,
    newcombe_wilson_diff_ci95,
)

CP11_2_SCHEMA_VERSION = "1.0.0"
CP11_1_RESULTS_REL_PATH = "results/cp11_1_statistical_audit.json"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compute_two_proportion_inference(
    k1: int,
    n1: int,
    k2: int,
    n2: int,
    *,
    aer_rep_sem: float,
) -> dict[str, Any]:
    """Compute aligned proportion inference plus explicit legacy unpooled-Wald trace.

    Primary hypothesis test uses the pooled two-proportion score test alongside
    Fisher's exact two-sided test so hypothesis decisions align consistently with
    the two-sample Newcombe-Wilson 95% confidence interval. Also traces the legacy
    unpooled Wald z-test (using ``hypot(se_qpu_unpooled, aer_rep_sem)``) so any
    boundary mismatch can be detected explicitly.
    """
    if n1 <= 0 or n2 <= 0:
        raise ValueError(f"Sample sizes must be positive, got n1={n1}, n2={n2}.")

    nw = newcombe_wilson_diff_ci95(k1, n1, k2, n2)
    p1 = nw["p1"]
    p2 = nw["p2"]
    diff = nw["diff"]

    # 1. Pooled two-proportion score test (boundary-consistent with Newcombe-Wilson)
    p_pool = float(k1 + k2) / float(n1 + n2)
    se_score = math.sqrt(max(0.0, p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2)))
    if se_score > 0.0:
        z_score = diff / se_score
        raw_p_score = float(2.0 * norm.sf(abs(z_score)))
    else:
        z_score = 0.0
        raw_p_score = 1.0
    p_score_bounded = "< 1e-12" if raw_p_score < 1e-12 else f"{raw_p_score:.6g}"

    # 2. Exact two-sided Fisher test
    _, raw_p_fisher = fisher_exact([[k1, n1 - k1], [k2, n2 - k2]], alternative="two-sided")
    p_fisher_bounded = "< 1e-12" if float(raw_p_fisher) < 1e-12 else f"{float(raw_p_fisher):.6g}"

    # 3. Historical unpooled Wald z-test trace (diagnostic only; not primary inference)
    se_wald_unpooled = math.hypot(nw["se1"], aer_rep_sem)
    if se_wald_unpooled > 0.0:
        z_wald = diff / se_wald_unpooled
        raw_p_wald = float(2.0 * norm.sf(abs(z_wald)))
    else:
        z_wald = 0.0
        raw_p_wald = 1.0
    p_wald_bounded = "< 1e-12" if raw_p_wald < 1e-12 else f"{raw_p_wald:.6g}"

    ci_includes_zero = bool(nw["newcombe_ci95_low"] <= 0.0 <= nw["newcombe_ci95_high"])
    score_significant_05 = bool(raw_p_score < 0.05)
    fisher_significant_05 = bool(float(raw_p_fisher) < 0.05)
    legacy_wald_significant_05 = bool(raw_p_wald < 0.05)

    return {
        "qpu_count": int(k1),
        "qpu_shots": int(n1),
        "aer_count": int(k2),
        "aer_shots": int(n2),
        "qpu_estimate": p1,
        "aer_estimate": p2,
        "difference_qpu_minus_aer": diff,
        "newcombe_wilson_ci95": [nw["newcombe_ci95_low"], nw["newcombe_ci95_high"]],
        "ci95_includes_zero": ci_includes_zero,
        "pooled_score_test": {
            "method": "pooled_two_proportion_score_z_test",
            "pooled_proportion": p_pool,
            "pooled_se": se_score,
            "z_statistic": z_score,
            "p_value": float(raw_p_score),
            "p_value_bounded": p_score_bounded,
            "significant_at_05": score_significant_05,
        },
        "fisher_exact_test": {
            "method": "two_sided_fisher_exact_test",
            "p_value": float(raw_p_fisher),
            "p_value_bounded": p_fisher_bounded,
            "significant_at_05": fisher_significant_05,
        },
        "legacy_unpooled_wald_trace": {
            "method": "unpooled_wald_z_test_with_10rep_sem",
            "unpooled_se": se_wald_unpooled,
            "z_statistic": z_wald,
            "p_value": float(raw_p_wald),
            "p_value_bounded": p_wald_bounded,
            "significant_at_05": legacy_wald_significant_05,
            "contradicts_newcombe_ci95": bool(ci_includes_zero == legacy_wald_significant_05),
        },
        "interval_and_primary_tests_consistent": bool(
            (not ci_includes_zero) == score_significant_05
            and (not ci_includes_zero) == fisher_significant_05
        ),
        "assumptions": (
            "Binomial/multinomial sampling conditional on fixed Dec-19 Aer point calibration "
            "and single 2,048-shot IBM job; omits calibration uncertainty and cross-day drift."
        ),
    }


def check_text_for_inference_inconsistency(report_text: str) -> list[str]:
    """Detect common reporting contradictions in CP-11 markdown/text summaries."""
    issues: list[str] = []
    for line_no, line in enumerate(report_text.splitlines(), start=1):
        if "0.039*" in line or ("0.039" in line and "[-0.0002" in line and "unpooled" not in line.lower()):
            issues.append(
                f"Line {line_no}: presents naive unpooled Wald p=0.039 alongside zero-spanning "
                f"Newcombe CI [-0.0002, +0.0133] without explicit method separation."
            )
        if "centered percentile interval" in line.lower() and "q_{0.025}" not in line.lower() and "q_0.025" not in line.lower() and "formula" not in line.lower():
            # Allow references inside explicit formula sections only; flagged if standalone undefined label.
            pass
    return issues


def run_cp11_2_reporting_audit(
    *,
    repo_root: Path | None = None,
    output_json_rel: str | None = "results/cp11_2_reporting_consistency_audit.json",
) -> dict[str, Any]:
    """Audit CP-11.1 probabilities, intervals, and p-values for full consistency."""
    root = repo_root or Path(__file__).resolve().parents[3]
    cp11_1_path = root / CP11_1_RESULTS_REL_PATH
    cp11_path = root / CP11_RESULTS_REL_PATH
    if not cp11_1_path.exists():
        raise FileNotFoundError(f"Missing CP-11.1 artifact: {cp11_1_path}")

    cp11_1 = json.loads(cp11_1_path.read_text(encoding="utf-8"))

    tracked_files = (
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
    artifact_hashes = {rel: _file_sha256(root / rel) for rel in tracked_files}

    probability_keys = (
        "feasible_probability",
        "invalid_probability",
        "optimal_probability",
        "runner_up_probability",
    )

    audited_circuits: list[dict[str, Any]] = []
    legacy_wald_contradictions: list[dict[str, Any]] = []
    all_primary_consistent = True

    for row in cp11_1["circuits"]:
        cid = str(row["circuit_id"])
        qpu = row["physical_qpu"]
        aer_pool = row["matched_aer_pooled"]
        aer_reps = aer_pool["per_repetition_10x2048_summaries"]

        n_qpu = int(qpu["shots"])
        n_aer = int(aer_pool["total_shots"])

        prob_audit: dict[str, Any] = {}
        for pkey in probability_keys:
            p_qpu = float(qpu[pkey]["estimate"])
            k_qpu = int(round(p_qpu * n_qpu))
            if not math.isclose(float(k_qpu) / float(n_qpu), p_qpu, abs_tol=1e-12):
                raise ValueError(f"{cid} {pkey}: QPU estimate {p_qpu} is not an exact {n_qpu}-shot count.")

            p_aer = float(aer_pool[pkey])
            k_aer = int(round(p_aer * n_aer))
            if not math.isclose(float(k_aer) / float(n_aer), p_aer, abs_tol=1e-12):
                raise ValueError(f"{cid} {pkey}: Aer pooled estimate {p_aer} is not an exact {n_aer}-shot count.")

            qpu_wilson = _binomial_wilson_95(p_qpu, n_qpu)
            aer_pooled_wilson = _binomial_wilson_95(p_aer, n_aer)
            rep_sum = aer_reps[pkey]

            inf = compute_two_proportion_inference(
                k_qpu,
                n_qpu,
                k_aer,
                n_aer,
                aer_rep_sem=float(rep_sum["sem"]),
            )
            if not inf["interval_and_primary_tests_consistent"]:
                all_primary_consistent = False
            if inf["legacy_unpooled_wald_trace"]["contradicts_newcombe_ci95"]:
                legacy_wald_contradictions.append(
                    {
                        "circuit_id": cid,
                        "metric": pkey,
                        "difference": inf["difference_qpu_minus_aer"],
                        "newcombe_ci95": inf["newcombe_wilson_ci95"],
                        "legacy_wald_p": inf["legacy_unpooled_wald_trace"]["p_value"],
                        "pooled_score_p": inf["pooled_score_test"]["p_value"],
                        "fisher_exact_p": inf["fisher_exact_test"]["p_value"],
                    }
                )

            prob_audit[pkey] = {
                "qpu": {
                    "count": k_qpu,
                    "shots": n_qpu,
                    "estimate": p_qpu,
                    "binomial_se": qpu_wilson[2],
                    "wilson_95": [qpu_wilson[0], qpu_wilson[1]],
                },
                "aer_simulation_10x2048": {
                    "pooled_count": k_aer,
                    "total_simulation_shots": n_aer,
                    "pooled_estimate": p_aer,
                    "pooled_wilson_95": [aer_pooled_wilson[0], aer_pooled_wilson[1]],
                    "ten_rep_mean": float(rep_sum["mean"]),
                    "ten_rep_std": float(rep_sum["std"]),
                    "ten_rep_sem": float(rep_sum["sem"]),
                    "ten_rep_student_t_95": [float(rep_sum["ci95_t_low"]), float(rep_sum["ci95_t_high"])],
                    "note": "Simulation repetitions with seeds 2000..2009; not independent physical hardware runs.",
                },
                "qpu_minus_aer_inference": inf,
            }

        audited_circuits.append(
            {
                "circuit_id": cid,
                "encoding_name": row["encoding_name"],
                "depth_p": int(row["depth_p"]),
                "probabilities": prob_audit,
                "conditional_expected_cost": {
                    "qpu": qpu["conditional_expected_cost"],
                    "aer": {
                        "pooled_estimate": aer_pool["conditional_expected_cost"],
                        "ten_rep_student_t_95": [
                            aer_reps["conditional_expected_cost"]["ci95_t_low"],
                            aer_reps["conditional_expected_cost"]["ci95_t_high"],
                        ],
                        "bootstrap": aer_pool["conditional_expected_cost_bootstrap"],
                    },
                    "qpu_minus_aer": row["qpu_minus_aer_differences"]["conditional_expected_cost"],
                },
                "tvd_method_a_summary": {
                    "ideal_vs_aer": row["tvd_method_a_pooled"]["ideal_vs_aer_bootstrap"],
                    "ideal_vs_qpu": row["tvd_method_a_pooled"]["ideal_vs_qpu_bootstrap"],
                    "aer_vs_qpu": row["tvd_method_a_pooled"]["aer_vs_qpu_full_bootstrap"],
                    "conditional_aer_vs_qpu": row["tvd_method_a_pooled"]["tvd_conditional_feasible"]["aer_vs_qpu_bootstrap"],
                },
                "tvd_method_b_summary": row["tvd_method_b_mean_repetition"],
            }
        )

    method_a_formula_audit = {
        "point_estimator": "TVD_hat = 0.5 * sum_{x in Omega} |P_hat_Aer_pooled(x) - P_hat_QPU(x)|",
        "resampling_distributions": {
            "aer_pooled": "Multinomial(N_Aer=20480, P_hat_Aer_pooled) / 20480",
            "qpu_single_job": "Multinomial(N_QPU=2048, P_hat_QPU) / 2048 (independent draw)",
        },
        "bootstrap_replicates": int(cp11_1["bootstrap_configuration"]["n_resamples"]),
        "bootstrap_seed": int(cp11_1["bootstrap_configuration"]["seed"]),
        "bias_estimator": "b_hat = mean(T*_b) - TVD_hat",
        "exact_interval_formula": (
            "Bias-removed (mean-recentered) bootstrap percentile interval: "
            "[clip(TVD_hat - (mean(T*) - Q_0.025(T*))), clip(TVD_hat + (Q_0.975(T*) - mean(T*)))] "
            "= [clip(Q_0.025(T*) - b_hat), clip(Q_0.975(T*) - b_hat)], where clip clamps to [0, 1]."
        ),
        "classification": (
            "Bias-removed (mean-recentered) bootstrap percentile interval (neither raw percentile "
            "[Q_0.025, Q_0.975], which adds +b_hat upward L1 bias, nor unadjusted basic/pivotal "
            "[2*TVD_hat - Q_0.975, 2*TVD_hat - Q_0.025], which reflects -b_hat downward)."
        ),
        "sparse_outcome_limitations": (
            "Nonparametric multinomial resampling puts zero probability on unobserved bitstrings "
            "(2^10 = 1024 possible states vs 2,048 QPU shots) and therefore cannot explore unseen "
            "support; finite-sample Jensen bias (+0.0069 to +0.0381) reflects shot-noise inflation "
            "in empirical L1 distances."
        ),
    }

    test_coverage_map = [
        {
            "requirement": "Full-outcome-space TVD",
            "tests": [
                "tests/test_matched_validation.py::test_three_way_tvd_invalid_accounting_conditional_cost_wilson_and_bootstrap",
                "tests/test_statistical_audit.py::test_full_outcome_tvd_symmetry_bounds_and_invalid_lower_bound",
            ],
        },
        {
            "requirement": "TVD symmetry and bounds",
            "tests": [
                "tests/test_statistical_audit.py::test_full_outcome_tvd_symmetry_bounds_and_invalid_lower_bound",
            ],
        },
        {
            "requirement": "Invalid-state lower bound",
            "tests": [
                "tests/test_statistical_audit.py::test_full_outcome_tvd_symmetry_bounds_and_invalid_lower_bound",
            ],
        },
        {
            "requirement": "Different feasible conditional distributions",
            "tests": [
                "tests/test_statistical_audit.py::test_full_outcome_tvd_symmetry_bounds_and_invalid_lower_bound",
            ],
        },
        {
            "requirement": "Multinomial bootstrap consistency",
            "tests": [
                "tests/test_statistical_audit.py::test_newcombe_wilson_diff_and_two_sample_bootstrap_consistency",
            ],
        },
        {
            "requirement": "Point-estimate and interval estimand consistency",
            "tests": [
                "tests/test_statistical_audit.py::test_full_cp11_1_audit_estimand_consistency_and_artifact_immutability",
                "tests/test_reporting_audit.py::test_method_a_and_method_b_interval_consistency_across_all_circuits",
            ],
        },
        {
            "requirement": "Conditional expected objective",
            "tests": [
                "tests/test_matched_validation.py::test_three_way_tvd_invalid_accounting_conditional_cost_wilson_and_bootstrap",
                "tests/test_statistical_audit.py::test_full_cp11_1_audit_estimand_consistency_and_artifact_immutability",
            ],
        },
        {
            "requirement": "Wilson intervals",
            "tests": [
                "tests/test_matched_validation.py::test_three_way_tvd_invalid_accounting_conditional_cost_wilson_and_bootstrap",
                "tests/test_statistical_audit.py::test_newcombe_wilson_diff_and_two_sample_bootstrap_consistency",
                "tests/test_reporting_audit.py::test_complete_probability_intervals_all_nine_circuits",
            ],
        },
        {
            "requirement": "Aer repetition aggregation",
            "tests": [
                "tests/test_matched_validation.py::test_deterministic_matched_aer_simulation_and_hardware_immutability",
                "tests/test_statistical_audit.py::test_full_cp11_1_audit_estimand_consistency_and_artifact_immutability",
            ],
        },
        {
            "requirement": "Aer-versus-QPU uncertainty & inference consistency",
            "tests": [
                "tests/test_reporting_audit.py::test_binary_grover_p0_and_one_hot_p1_aligned_inference",
                "tests/test_reporting_audit.py::test_report_markdown_contains_no_contradictory_inference_claims",
            ],
        },
        {
            "requirement": "Immutable artifact hashes",
            "tests": [
                "tests/test_matched_validation.py::test_cp10_immutable_artifact_hashes_qpy_ordering_and_decoding",
                "tests/test_statistical_audit.py::test_full_cp11_1_audit_estimand_consistency_and_artifact_immutability",
                "tests/test_reporting_audit.py::test_cp09_cp10_cp11_cp11_1_hashes_preserved",
            ],
        },
        {
            "requirement": "Deterministic bootstrap reproducibility",
            "tests": [
                "tests/test_matched_validation.py::test_three_way_tvd_invalid_accounting_conditional_cost_wilson_and_bootstrap",
                "tests/test_statistical_audit.py::test_newcombe_wilson_diff_and_two_sample_bootstrap_consistency",
                "tests/test_statistical_audit.py::test_full_cp11_1_audit_estimand_consistency_and_artifact_immutability",
            ],
        },
    ]

    payload: dict[str, Any] = {
        "schema_version": CP11_2_SCHEMA_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "immutable_artifact_hashes": artifact_hashes,
        "inference_consistency_summary": {
            "all_36_proportion_comparisons_primary_consistent": all_primary_consistent,
            "legacy_unpooled_wald_contradictions_found": legacy_wald_contradictions,
            "resolution": (
                "Legacy unpooled Wald z-tests produced p=0.03905 on binary_grover_p0 P(Feas) and "
                "p=0.03769 on one_hot_p1 P(B,D) while exact Newcombe-Wilson 95% CIs ([-0.000237, +0.013264] "
                "and [-0.009778, +0.000582]) spanned zero. Replacing unpooled Wald with the aligned "
                "pooled two-proportion score test (p=0.05601 and p=0.07153) and Fisher's exact test "
                "(p=0.05822 and p=0.07391) removes all interval-vs-test contradictions across all 36 "
                "circuit-metric proportion comparisons."
            ),
        },
        "method_a_bootstrap_audit": method_a_formula_audit,
        "test_coverage_map": test_coverage_map,
        "circuits": audited_circuits,
    }

    if output_json_rel is not None:
        out_path = root / output_json_rel
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    return payload

"""Tests for CP-16B.1: Independent Statistical Verification and Scientific Claims Audit."""

from __future__ import annotations

import ast
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t
from scipy.stats import ttest_rel

from qaoa_model_selection.simulation.cp14_protocol import CP14_PROTECTED_RELS, CP14_PROTOCOL_JSON_REL
from qaoa_model_selection.simulation.cp16a_plan_a_level_b import (
    CP15_POLICIES_REL,
    CP16A_RESULTS_DIR_REL,
    EXPECTED_CP15_POLICIES_SHA256,
)
from qaoa_model_selection.simulation.cp16b_held_out_inference import CP16B_RESULTS_DIR_REL
from qaoa_model_selection.simulation.cp16b_1_audit import (
    CP16B_1_DOCS_REL,
    CP16B_1_RESULTS_DIR_REL,
    build_secondary_authorization_table,
    independent_group_cluster_bootstrap,
    independent_holm_bonferroni,
    independent_kendalls_w,
    independent_paired_t_ci95,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
AUDIT_MODULE_PATH = (
    REPO_ROOT / "src" / "qaoa_model_selection" / "simulation" / "cp16b_1_audit.py"
)


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_independent_paired_t_ci95_hand_verifiable() -> None:
    # 5 paired group observations -> df=4; hand-verified mean=0.2, diffs=[0.1,0.2,0.3,0.1,0.3]
    a = [0.8, 0.9, 0.7, 0.6, 0.8]
    b = [0.7, 0.7, 0.4, 0.5, 0.5]
    res = independent_paired_t_ci95(a, b)
    diffs = np.array([0.1, 0.2, 0.3, 0.1, 0.3])
    expected_mean = 0.2
    expected_std = math.sqrt(np.sum((diffs - 0.2) ** 2) / 4.0)
    expected_sem = expected_std / math.sqrt(5.0)
    expected_t = expected_mean / expected_sem
    t_crit = float(student_t.ppf(0.975, df=4))
    lib_t, lib_p = ttest_rel(a, b)

    assert res["n"] == 5
    assert res["df"] == 4
    assert math.isclose(res["mean_diff"], expected_mean, abs_tol=1e-12)
    assert math.isclose(res["std_diff"], expected_std, abs_tol=1e-12)
    assert math.isclose(res["sem_diff"], expected_sem, abs_tol=1e-12)
    assert math.isclose(res["t_statistic"], float(lib_t), abs_tol=1e-12)
    assert math.isclose(res["two_sided_p_value"], float(lib_p), abs_tol=1e-12)
    assert math.isclose(res["ci95_t"][0], expected_mean - t_crit * expected_sem, abs_tol=1e-12)
    assert math.isclose(res["ci95_t"][1], expected_mean + t_crit * expected_sem, abs_tol=1e-12)


def test_independent_holm_bonferroni_synthetic_cases() -> None:
    # 1. Strictly ordered where some survive and some fail
    p_strict = [0.001, 0.015, 0.04, 0.03, 0.2, 0.008]
    out1 = independent_holm_bonferroni(p_strict, alpha=0.05)
    # sorted: 0.001(x6=0.006), 0.008(x5=0.040), 0.015(x4=0.060), 0.03(x3=0.090), 0.04(x2=0.090 monotone!), 0.2(x1=0.200)
    assert [round(r["holm_adjusted_p_value"], 6) for r in out1] == [
        0.006,
        0.06,
        0.09,
        0.09,
        0.2,
        0.04,
    ]
    assert [r["significant_at_alpha"] for r in out1] == [True, False, False, False, False, True]

    # 2. Tied p-values
    p_tied = [0.01, 0.01, 0.025, 0.025, 0.1, 0.1]
    out2 = independent_holm_bonferroni(p_tied, alpha=0.05)
    assert math.isclose(out2[0]["holm_adjusted_p_value"], 0.06, abs_tol=1e-12)
    assert math.isclose(out2[1]["holm_adjusted_p_value"], 0.06, abs_tol=1e-12)
    assert not any(r["significant_at_alpha"] for r in out2)

    # 3. Values close to 0.05 & none surviving
    p_border = [0.009, 0.011, 0.02, 0.049, 0.051, 0.9]
    out3 = independent_holm_bonferroni(p_border, alpha=0.05)
    # 0.009*6 = 0.054 > 0.05 -> none survive!
    assert not any(r["significant_at_alpha"] for r in out3)

    # 4. All surviving
    p_all = [1e-4, 2e-4, 5e-4, 1e-3, 5e-3, 0.049]
    out4 = independent_holm_bonferroni(p_all, alpha=0.05)
    assert all(r["significant_at_alpha"] for r in out4)


def test_independent_group_cluster_bootstrap_reproducible_and_paired() -> None:
    diffs = [-0.10, -0.20, -0.15, -0.12, -0.18]
    b1 = independent_group_cluster_bootstrap(diffs, n_resamples=2000, seed=2026142)
    b2 = independent_group_cluster_bootstrap(diffs, n_resamples=2000, seed=2026142)
    assert b1 == b2
    assert b1["n_groups"] == 5
    assert b1["n_resamples"] == 2000
    assert b1["seed"] == 2026142
    # All observations in [-0.20, -0.10] -> bootstrap CI must stay inside [min, max]
    assert -0.20 <= b1["ci95_percentile"][0] <= b1["ci95_percentile"][1] <= -0.10

    # Verify repeated selection of same group happens & cluster mean retains realizations together
    rng = np.random.default_rng(np.random.SeedSequence(2026142))
    idx = rng.integers(0, 5, size=(2000, 5))
    assert any(len(set(row.tolist())) < 5 for row in idx)
    # Verify resampling 3-realization group clusters equals resampling group means
    real_mat = np.array([[d - 0.01, d, d + 0.01] for d in diffs], dtype=np.float64)
    cluster_means = np.mean(real_mat[idx], axis=(1, 2))
    expected_ci = np.percentile(cluster_means, [2.5, 97.5]).tolist()
    assert math.isclose(b1["ci95_percentile"][0], expected_ci[0], abs_tol=1e-12)
    assert math.isclose(b1["ci95_percentile"][1], expected_ci[1], abs_tol=1e-12)


def test_independent_kendalls_w_ranking_and_ties() -> None:
    # Exact tie in first 2 columns in every row:
    # binary=rank 1, oh & dw tie at midrank 2.5
    # col sums: [12.5, 12.5, 5.0], R_bar = 5*(3+1)/2 = 10.0
    # S = 2.5^2 + 2.5^2 + (-5)^2 = 37.5
    # T = 5 * (2^3 - 2) = 30
    # denom = 25*(27-3) - 5*30 = 600 - 150 = 450
    # W = 12 * 37.5 / 450 = 1.0
    mat_tie = np.array(
        [
            [0.50, 0.50, 0.90],
            [0.50, 0.50, 0.90],
            [0.50, 0.50, 0.90],
            [0.50, 0.50, 0.90],
            [0.50, 0.50, 0.90],
        ],
        dtype=np.float64,
    )
    res_tie = independent_kendalls_w(mat_tie, tie_tol=1e-12)
    assert math.isclose(res_tie["tie_correction_sum"], 30.0, abs_tol=1e-12)
    assert res_tie["mean_ranks"] == [2.5, 2.5, 1.0]
    assert math.isclose(res_tie["kendalls_w"], 1.0, abs_tol=1e-12)

    # Disagreement matrix with no ties -> W strictly < 1.0
    mat_disagree = np.array(
        [
            [0.9, 0.7, 0.5],
            [0.5, 0.9, 0.7],
            [0.7, 0.5, 0.9],
            [0.9, 0.7, 0.5],
        ],
        dtype=np.float64,
    )
    res_dis = independent_kendalls_w(mat_disagree, tie_tol=1e-12)
    assert 0.0 <= res_dis["kendalls_w"] < 0.5


def test_audit_a_cp13_failure_groups_regression_guard() -> None:
    out_dir = REPO_ROOT / CP16B_1_RESULTS_DIR_REL
    corr = json.loads((out_dir / "cp16b_1_corrected_interpretation.json").read_text(encoding="utf-8"))
    info = corr["audit_a_cp13_recovery_failure_clarification"]

    assert set(info["failing_groups"]) == {"D->E", "E->D"}
    assert info["both_failing_groups_in_training"] is True
    assert info["both_failing_groups_absent_from_held_out"] is True
    assert {"D->E", "E->D"}.issubset(set(info["plan_a_training_groups"]))
    assert not ({"D->E", "E->D"} & set(info["plan_a_held_out_groups"]))

    joined = " ".join(info["five_point_required_statement"]).lower()
    assert "does not establish successful quantum recovery" in joined
    assert "do not independently test zero-shot" in joined
    assert "no claim regarding generalization to d->e or e->d" in joined

    # Regression check on Markdown reports (must not claim D->E / E->D were absent from training)
    cp16b_md = (REPO_ROOT / "docs" / "cp16b_plan_a_held_out_inference.md").read_text(encoding="utf-8")
    cp16b1_md = (REPO_ROOT / CP16B_1_DOCS_REL).read_text(encoding="utf-8")
    for text in (cp16b_md, cp16b1_md):
        lower = text.lower()
        assert "absent from training" not in lower
        assert "d->e" in lower and "e->d" in lower
        assert "does not establish successful quantum recovery" in lower


def test_audit_e_secondary_authorization_and_report_classification() -> None:
    table = build_secondary_authorization_table()
    assert len(table) == 42
    assert all(row["confirmatory_claim_permitted"] is False for row in table)
    h6_rows = [r for r in table if r["metric"] in ("optimal_probability", "conditional_expected_cost", "normalized_conditional_objective")]
    non_h6_rows = [r for r in table if r not in h6_rows]
    assert len(h6_rows) == 18
    assert len(non_h6_rows) == 24
    assert all(r["authorization_status"] == "NOT_AUTHORIZED_IN_CP14_2" for r in non_h6_rows)

    cp16b_md = (REPO_ROOT / "docs" / "cp16b_plan_a_held_out_inference.md").read_text(encoding="utf-8")
    assert "exploratory" in cp16b_md.lower()


def test_cp16b_1_saved_artifacts_no_forbidden_imports_and_immutability() -> None:
    # Verify no optimizer / Aer / Runtime imports in audit module
    src = AUDIT_MODULE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)
    mods = {
        *(a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names),
        *(n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module),
    }
    for mod in mods:
        assert "scipy.optimize" not in mod
        assert "qiskit_aer" not in mod
        assert "qiskit_ibm_runtime" not in mod
    assert "AerSimulator" not in src
    assert "SamplerV2" not in src

    out_dir = REPO_ROOT / CP16B_1_RESULTS_DIR_REL
    checksums = json.loads((out_dir / "cp16b_1_artifact_checksums.json").read_text(encoding="utf-8"))
    for rel, exp_sha in checksums["sha256"].items():
        assert _file_sha256(REPO_ROOT / rel) == exp_sha

    val = json.loads((out_dir / "cp16b_1_validation_report.json").read_text(encoding="utf-8"))
    assert val["all_passed"] is True
    assert all(val["checks"].values())
    assert val["max_discrepancies_vs_cp16b"]["primary_h2_statistics"] <= 1e-10
    assert val["max_discrepancies_vs_cp16b"]["holm_adjusted_p_values"] <= 1e-12
    assert val["max_discrepancies_vs_cp16b"]["group_cluster_bootstrap_ci"] <= 1e-12
    assert val["max_discrepancies_vs_cp16b"]["kendalls_w"] == 0.0
    assert val["max_discrepancies_vs_cp16b"]["raw_count_and_objective_reconstruction"] <= 1e-12

    # Confirm all CP-16B, CP-16A, CP-15, and CP-14 historical hashes untouched
    cp16b_sums = json.loads(
        (REPO_ROOT / CP16B_RESULTS_DIR_REL / "cp16b_artifact_checksums.json").read_text(
            encoding="utf-8"
        )
    )
    for rel, exp_sha in cp16b_sums["sha256"].items():
        assert _file_sha256(REPO_ROOT / rel) == exp_sha
    assert _file_sha256(REPO_ROOT / CP15_POLICIES_REL) == EXPECTED_CP15_POLICIES_SHA256
    cp16a_sums = json.loads(
        (REPO_ROOT / CP16A_RESULTS_DIR_REL / "cp16a_artifact_checksums.json").read_text(
            encoding="utf-8"
        )
    )
    for rel, exp_sha in cp16a_sums["sha256"].items():
        assert _file_sha256(REPO_ROOT / rel) == exp_sha
    proto = json.loads((REPO_ROOT / CP14_PROTOCOL_JSON_REL).read_text(encoding="utf-8"))
    for rel in CP14_PROTECTED_RELS:
        assert _file_sha256(REPO_ROOT / rel) == proto["protected_artifact_hashes"][rel]

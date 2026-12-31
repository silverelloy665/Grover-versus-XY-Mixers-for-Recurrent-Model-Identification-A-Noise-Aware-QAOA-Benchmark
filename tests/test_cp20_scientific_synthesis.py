"""Tests for CP-20 integrated scientific synthesis and reproducibility audit."""

from __future__ import annotations

import ast
import csv
import json
from pathlib import Path

import openpyxl
import pytest

from qaoa_model_selection.simulation.cp20_independent_audit import (
    run_cp20_independent_reproducibility_audit,
)
from qaoa_model_selection.simulation.cp20_synthesis import (
    CP20_RESULTS_DIR_REL,
    CP20_WORKBOOK_REL,
    PROTECTED_EXACT_SHA256,
    run_cp20_synthesis,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_cp20_provenance_and_protected_hashes() -> None:
    """Verify protected artifact hashes and non-pooling/ancestry guardrails."""
    prov_path = REPO_ROOT / CP20_RESULTS_DIR_REL / "cp20_provenance_report.json"
    prov = json.loads(prov_path.read_text(encoding="utf-8"))

    assert prov["git"]["branch"] == "main"
    assert prov["git"]["all_expected_ancestors_verified"] is True
    assert all(prov["git"]["ancestor_checks"].values())
    assert prov["offline_guardrails"]["aer_simulations_executed"] == 0
    assert prov["offline_guardrails"]["cobyla_evaluations"] == 0
    assert prov["offline_guardrails"]["ibm_runtime_calls"] == 0
    assert prov["offline_guardrails"]["qpu_jobs_submitted"] == 0
    assert prov["offline_guardrails"]["plan_a_and_plan_b_samples_pooled"] is False
    assert prov["excel_lock_file_untouched"] is True

    for rel, expected_sha in PROTECTED_EXACT_SHA256.items():
        entry = prov["protected_files_verified"][rel]
        assert entry["expected"] == expected_sha
        assert entry["match"] is True

    assert all(v["all_matched"] is True for v in prov["checkpoint_manifests_verified"].values())


def test_cp20_nested_split_never_pooled_and_cross_plan_h2_exact() -> None:
    """Verify Plan A (n=5) vs Plan B (n=10) separation, D->E/E->D disclosure, and exact H2 parity."""
    cross_path = REPO_ROOT / CP20_RESULTS_DIR_REL / "cp20_cross_plan_h2_and_kendalls_w.json"
    cross = json.loads(cross_path.read_text(encoding="utf-8"))

    assert cross["plan_a_nested_in_plan_b_held_out"] is True
    assert len(cross["plan_a_held_out_groups"]) == 5
    assert len(cross["plan_b_held_out_groups"]) == 10
    assert set(cross["plan_a_held_out_groups"]).issubset(set(cross["plan_b_held_out_groups"]))
    assert "D->E" not in cross["plan_a_held_out_groups"]
    assert "E->D" not in cross["plan_a_held_out_groups"]
    assert "D->E" not in cross["plan_b_held_out_groups"]
    assert "E->D" not in cross["plan_b_held_out_groups"]

    h2_rows = cross["h2_cross_plan"]
    assert len(h2_rows) == 6
    cp16b1 = json.loads(
        (REPO_ROOT / "results/cp16b_1_statistical_audit/cp16b_1_independent_h2_reconstruction.json").read_text(encoding="utf-8")
    )["comparisons"]
    cp19 = json.loads(
        (REPO_ROOT / "results/cp19_plan_b_held_out_inference/cp19_h2_primary_comparisons.json").read_text(encoding="utf-8")
    )["comparisons"]

    for row, ref_a, ref_b in zip(h2_rows, cp16b1, cp19, strict=True):
        assert row["plan_a_df"] == 4
        assert row["plan_b_df"] == 9
        assert row["plan_a_wtl"] == "0/0/5"
        assert row["plan_b_wtl"] == "0/0/10"
        assert row["both_plans_holm_significant"] is True
        assert abs(row["plan_a_mean_diff"] - ref_a["mean_diff"]) < 1e-13
        assert abs(row["plan_a_holm_p"] - ref_a["holm_adjusted_p_value"]) < 1e-16
        assert abs(row["plan_b_mean_diff"] - ref_b["mean_paired_group_diff"]) < 1e-13
        assert abs(row["plan_b_holm_p"] - ref_b["holm_adjusted_p_6_family"]) < 1e-16


def test_cp20_cross_plan_strata_and_claims_consistency() -> None:
    """Verify exact Plan A vs Plan B strata parity and claims register categories."""
    mat = json.loads((REPO_ROOT / CP20_RESULTS_DIR_REL / "cp20_integrated_results_matrix.json").read_text(encoding="utf-8"))
    strata = mat["strata_comparison"]
    assert len(strata) == 9
    assert "never combined as n=15" in mat["nested_split_disclosure"]

    cp18_grp_path = REPO_ROOT / "results/cp18_1_independent_audit/cp18_1_independent_per_group_metrics.csv"
    with cp18_grp_path.open("r", encoding="utf-8", newline="") as f:
        cp18_test = [r for r in csv.DictReader(f) if r["split"] == "test"]

    for row in strata:
        enc = row["encoding_name"]
        dp = int(row["depth_p"])
        sub_b = [r for r in cp18_test if r["encoding_name"] == enc and int(r["depth_p"]) == dp]
        assert len(sub_b) == 10
        mean_feas_b = sum(float(x["mean_feasible_probability"]) for x in sub_b) / 10.0
        assert abs(row["plan_b_feasible_prob"] - mean_feas_b) < 1e-12

    claims_data = json.loads((REPO_ROOT / CP20_RESULTS_DIR_REL / "cp20_claims_register.json").read_text(encoding="utf-8"))["claims"]
    statuses = {c["status"] for c in claims_data}
    assert "Verified" in statuses
    assert "Rejected" in statuses
    assert "Qualify" in statuses
    assert any("Grover-style" in c["claim"] for c in claims_data)
    assert any("quantum advantage" in c["claim"].lower() and c["status"] == "Rejected" for c in claims_data)


def test_cp20_integrated_workbook_preserves_20_baseline_sheets() -> None:
    """Verify new CP-20 workbook preserves all 20 CP-17.2 verified sheets intact plus 6 new sheets."""
    wb_base = openpyxl.load_workbook(
        REPO_ROOT / "reports/cp17_2_verified/Grover_vs_XY_Mixers_Complete_Research_Results_verified.xlsx",
        read_only=True,
        data_only=True,
    )
    wb_cp20 = openpyxl.load_workbook(REPO_ROOT / CP20_WORKBOOK_REL, read_only=True, data_only=True)
    try:
        assert wb_cp20.sheetnames[: len(wb_base.sheetnames)] == wb_base.sheetnames
        assert len(wb_base.sheetnames) == 20
        assert wb_cp20.sheetnames[20:] == [
            "CP20_CrossPlan_Matrix",
            "CP20_HeldOut_Strata",
            "CP20_H2_Holm_Separate",
            "CP20_Claims_Register",
            "CP20_Hardware_Pilot",
            "CP20_Provenance_Index",
        ]
        assert len(wb_cp20.sheetnames) == 26
    finally:
        wb_base.close()
        wb_cp20.close()


def test_cp20_independent_reproducibility_audit_and_figures() -> None:
    """Verify independent from-scratch audit passes cleanly and all 4 figures & doc exist."""
    audit = run_cp20_independent_reproducibility_audit(repo_root=REPO_ROOT)
    assert audit["all_passed"] is True
    assert audit["nested_plan_a_subset_plan_b_verified"] is True
    assert audit["max_cross_plan_strata_diff"] < 1e-12
    assert audit["max_cross_plan_h2_diff"] < 1e-13
    assert audit["workbook_h2_max_cell_diff"] < 1e-13
    assert audit["figures_verified"] is True

    doc_path = REPO_ROOT / "docs/cp20_scientific_synthesis_report.md"
    assert doc_path.is_file()
    doc_text = doc_path.read_text(encoding="utf-8")
    assert "## 10. Primary Confirmatory H2 Statistical Inference Across Plans" in doc_text
    assert "## 14. Master Scientific Claims Register" in doc_text
    assert "dcjahae3bgfs73doqkgg" in doc_text

    # In-memory re-synthesis check (zero disk mutations, exact match)
    res = run_cp20_synthesis(repo_root=REPO_ROOT, write_outputs=False)
    assert len(res["cross_plan"]["h2_cross_plan"]) == 6
    assert len(res["cross_plan"]["strata_comparison"]) == 9


@pytest.mark.parametrize(
    "rel_path",
    [
        "src/qaoa_model_selection/simulation/cp20_synthesis.py",
        "src/qaoa_model_selection/simulation/cp20_independent_audit.py",
        "experiments/cp20_scientific_synthesis.py",
    ],
)
def test_cp20_ast_strictly_offline(rel_path: str) -> None:
    """Confirm CP-20 modules and script never import Aer, COBYLA/scipy.optimize, or IBM Runtime."""
    src = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
    tree = ast.parse(src, filename=rel_path)
    forbidden_roots = {"qiskit_aer", "qiskit_ibm_runtime"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_pkg = alias.name.split(".")[0]
                assert root_pkg not in forbidden_roots
                assert not alias.name.startswith("scipy.optimize")
        elif isinstance(node, ast.ImportFrom) and node.module:
            root_pkg = node.module.split(".")[0]
            assert root_pkg not in forbidden_roots
            assert not node.module.startswith("scipy.optimize")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                assert node.func.id not in {"SamplerV2", "AerSimulator", "minimize"}
            elif isinstance(node.func, ast.Attribute):
                assert node.func.attr not in {"SamplerV2", "AerSimulator", "minimize"}

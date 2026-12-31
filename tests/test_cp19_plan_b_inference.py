"""Tests for CP-19 Plan B held-out statistical inference and independent audit."""

from __future__ import annotations

import ast
import csv
import json
import math
from pathlib import Path

from qaoa_model_selection.simulation.cp14_protocol import (
    H2_BOOTSTRAP_RESAMPLES,
    H2_BOOTSTRAP_SEED,
)
from qaoa_model_selection.simulation.cp19_independent_check import (
    run_cp19_independent_reproducibility_check,
)
from qaoa_model_selection.simulation.cp19_plan_b_inference import (
    CP19_RESULTS_DIR_REL,
    EXPECTED_CP18_1_COMMIT,
    EXPECTED_CP18_COMMIT,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CP19_DIR = REPO_ROOT / CP19_RESULTS_DIR_REL


def _load_json(name: str) -> dict:
    return json.loads((CP19_DIR / name).read_text(encoding="utf-8"))


def test_cp19_held_out_groups_instances_and_guardrails() -> None:
    """Verify exact 10 held-out Plan B groups, 30 instances, 270 circuits, and offline guardrails."""
    prov = _load_json("cp19_provenance_and_protocol.json")["provenance"]
    val = _load_json("cp19_validation_report.json")
    inst_doc = _load_json("cp19_held_out_instance_metrics.json")
    grp_doc = _load_json("cp19_held_out_group_metrics.json")

    assert val["all_passed"] is True
    assert prov["git"]["cp18_is_ancestor"] is True
    assert prov["git"]["cp18_1_is_ancestor"] is True
    assert prov["git"]["expected_cp18_commit"] == EXPECTED_CP18_COMMIT
    assert prov["git"]["expected_cp18_1_commit"] == EXPECTED_CP18_1_COMMIT
    assert prov["execution_guardrails"]["offline_only"] is True
    assert prov["execution_guardrails"]["aer_simulations_executed"] == 0
    assert prov["execution_guardrails"]["cobyla_evaluations"] == 0
    assert prov["execution_guardrails"]["qpu_jobs_submitted"] == 0

    dv = prov["dataset_validation"]
    expected_test_groups = [
        "A->D", "A->E", "B->A", "B->B", "B->C",
        "C->B", "C->D", "C->E", "D->D", "E->B",
    ]
    assert dv["held_out_groups"] == expected_test_groups
    assert dv["num_held_out_groups"] == 10
    assert dv["num_held_out_instances"] == 30
    assert dv["num_held_out_circuits"] == 270
    assert dv["num_held_out_aer_runs"] == 2700
    assert dv["num_held_out_shots"] == 5529600
    assert dv["train_groups_excluded_from_inference"] is True
    assert "D->E" not in dv["held_out_groups"] and "E->D" not in dv["held_out_groups"]
    assert dv["max_raw_count_reconstruction_diff"] < 1e-11
    assert dv["max_group_aggregation_diff_vs_cp18_csv"] < 1e-11

    assert inst_doc["num_circuits"] == 270
    assert all(r["split"] == "test" for r in inst_doc["circuits"])
    assert grp_doc["num_rows"] == 90
    assert grp_doc["n_groups"] == 10
    assert all(r["n_realizations"] == 3 for r in grp_doc["groups"])


def test_cp19_h2_holm_bootstrap_and_kendalls_w_protocol_compliance() -> None:
    """Verify 6-test Holm H2 family at df=9, B=2000 SeedSequence(2026142) bootstrap, and Kendall's W."""
    h2 = _load_json("cp19_h2_primary_comparisons.json")
    kw = _load_json("cp19_kendalls_w.json")
    exp = _load_json("cp19_exploratory_and_descriptive.json")

    assert h2["hypothesis"] == "H2"
    assert h2["inferential_unit"] == "true_two_window_sequence_group"
    assert h2["n_groups"] == 10
    assert h2["df"] == 9
    assert h2["bootstrap_resamples"] == H2_BOOTSTRAP_RESAMPLES == 2000
    assert h2["bootstrap_seed"] == H2_BOOTSTRAP_SEED == 2026142
    assert h2["multiplicity_family_size"] == 6
    assert h2["familywise_alpha"] == 0.05
    assert len(h2["comparisons"]) == 6
    assert len(h2["holm_step_down_table"]) == 6

    expected_ids = [
        "p1_one_hot_minus_domain_wall",
        "p1_one_hot_minus_binary_grover",
        "p1_domain_wall_minus_binary_grover",
        "p2_one_hot_minus_domain_wall",
        "p2_one_hot_minus_binary_grover",
        "p2_domain_wall_minus_binary_grover",
    ]
    assert [r["comparison_id"] for r in h2["comparisons"]] == expected_ids
    for r in h2["comparisons"]:
        assert r["n_groups"] == 10
        assert r["df"] == 9
        assert r["holm_adjusted_p_6_family"] >= r["unadjusted_p_value"]
        assert r["holm_adjusted_p_6_family"] <= 1.0
        assert r["strict_wins"] + r["ties"] + r["strict_losses"] == 10
        lo_t, hi_t = r["ci95_paired_student_t"]
        lo_b, hi_b = r["ci95_group_cluster_bootstrap"]
        assert lo_t < r["mean_paired_group_diff"] < hi_t
        assert lo_b < r["mean_paired_group_diff"] < hi_b

    # Check CSV matches JSON exactly
    with (CP19_DIR / "cp19_h2_primary_comparisons.csv").open("r", encoding="utf-8", newline="") as f:
        csv_rows = list(csv.DictReader(f))
    assert len(csv_rows) == 6
    for jr, cr in zip(h2["comparisons"], csv_rows, strict=True):
        assert jr["comparison_id"] == cr["comparison_id"]
        assert math.isclose(float(jr["holm_adjusted_p_6_family"]), float(cr["holm_adjusted_p_6_family"]), rel_tol=1e-12, abs_tol=1e-15)

    # Kendall's W role & values
    assert kw["status"] == "secondary_descriptive_only_not_primary_h2_measure"
    for kkey in ("depth_p1", "depth_p2"):
        kd = kw[kkey]
        assert kd["n_raters_groups"] == 10
        assert kd["bootstrap_resamples"] == 2000
        assert kd["bootstrap_seed"] == 2026142
        assert math.isclose(kd["kendalls_w"], 1.0, abs_tol=1e-12)

    # Exploratory must NOT contain any p-value keys
    assert exp["status"] == "exploratory_and_descriptive_only_not_confirmatory"
    for er in exp["exploratory_depth_contrasts_no_p_values"]:
        assert er["status"] == "exploratory_descriptive_only_zero_confirmatory_p_value"
        assert "p_value" not in er and "holm_adjusted_p" not in er


def test_cp19_independent_reproducibility_and_antipseudoreplication() -> None:
    """Run independent from-scratch audit live against CP-18 raw counts and saved CP-19 files."""
    indep = run_cp19_independent_reproducibility_check(repo_root=REPO_ROOT)
    assert indep["all_passed"] is True
    assert indep["held_out_groups_verified"] == 10
    assert indep["held_out_instances_verified"] == 30
    assert indep["max_group_feasibility_diff"] < 1e-12
    assert indep["max_h2_metric_diff"] < 1e-11
    assert indep["max_h2_csv_diff"] < 1e-11
    assert indep["max_kendalls_w_diff"] < 1e-12
    # Confirm invalid df=29 pseudoreplication inflates t compared to valid df=9
    ap = indep["antipseudoreplication_note"]
    assert ap["registered_valid_df"] == 9
    assert ap["invalid_instance_level_df_if_pooled"] == 29
    assert abs(ap["invalid_instance_level_t_example_oh_vs_dw_p2"]) > abs(ap["registered_valid_t_oh_vs_dw_p2"])


def test_cp19_offline_import_purity_and_figures_present() -> None:
    """Ensure CP-19 never imports Aer/Runtime/COBYLA and all 3 figures + checksums exist."""
    chk = _load_json("cp19_artifact_checksums.json")["sha256"]
    for fig_name in (
        "cp19_held_out_feasibility_by_group.png",
        "cp19_h2_paired_differences_forest.png",
        "cp19_feasibility_vs_quality_decoupling.png",
    ):
        rel = f"{CP19_RESULTS_DIR_REL}/figures/{fig_name}"
        assert rel in chk
        fpath = REPO_ROOT / rel
        assert fpath.is_file() and fpath.stat().st_size > 10_000

    forbidden = {"qiskit_aer", "scipy.optimize", "qiskit_ibm_runtime"}
    for fp in (
        REPO_ROOT / "src/qaoa_model_selection/simulation/cp19_plan_b_inference.py",
        REPO_ROOT / "src/qaoa_model_selection/simulation/cp19_independent_check.py",
        REPO_ROOT / "experiments/cp19_plan_b_held_out_inference.py",
        Path(__file__),
    ):
        tree = ast.parse(fp.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for al in node.names:
                    assert not any(al.name == b or al.name.startswith(f"{b}.") for b in forbidden)
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not any(node.module == b or node.module.startswith(f"{b}.") for b in forbidden)

"""CP-18.1 independent raw-count, noise-model, and integrity audit tests."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path

import numpy as np

from qaoa_model_selection.simulation.cp18_1_audit import (
    AUTHORITATIVE_LAYOUT_10Q,
    CP18_1_RESULTS_DIR_REL,
    ENCODING_SPECS,
    EXPECTED_COMMITS,
    EXPECTED_DIGESTS,
    EXPECTED_NOISE_MODEL_SHA256,
    build_independent_cost_context,
    decode_independent_bitstring,
    reconstruct_metrics_from_counts,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
AUDIT_DIR = REPO_ROOT / CP18_1_RESULTS_DIR_REL


def _load_json(name: str) -> dict:
    return json.loads((AUDIT_DIR / name).read_text(encoding="utf-8"))


def test_cp18_1_run_completeness_and_smoke_accounting() -> None:
    """Verify preregistered 675/6,750 completeness and forensic smoke-test accounting."""
    exp = _load_json("cp18_1_expected_run_manifest.json")
    comp = _load_json("cp18_1_run_completeness_audit.json")
    smoke = _load_json("cp18_1_smoke_test_accounting.json")
    res = _load_json("cp18_1_resource_ledger_reconciliation.json")

    assert exp["expected_primary_circuit_configurations"] == 675
    assert exp["expected_primary_aer_runs"] == 6750
    assert exp["registered_seeds"] == list(range(2000, 2010))
    assert exp["shots_per_run"] == 2048
    assert exp["expected_primary_shots"] == 13824000
    assert exp["excluded_secondary_oracle_configs"] == 180

    assert comp["all_passed"] is True
    assert comp["expected_primary_runs"] == 6750
    assert comp["actual_raw_run_records"] == 6750
    assert comp["missing_run_ids_count"] == 0
    assert comp["duplicate_run_ids_count"] == 0
    assert comp["duplicate_config_seed_pairs_count"] == 0
    assert comp["malformed_records_count"] == 0
    assert comp["shot_sum_failures_count"] == 0
    assert comp["stored_pooled_circuits_count"] == 675
    assert comp["pooled_shot_sum_failures_count"] == 0
    assert comp["pooled_dict_mismatches_count"] == 0
    assert comp["max_pooled_normalized_prob_diff"] == 0.0

    ex_smoke = smoke["executed_smoke_test"]
    assert ex_smoke["instance_id"] == "cp13_A_A_r0"
    assert ex_smoke["num_circuit_configurations"] == 9
    assert ex_smoke["aer_runs_executed"] == 18
    assert ex_smoke["shots_executed"] == 2304
    assert ex_smoke["simulation_seeds"] == [2000, 2001]
    assert ex_smoke["included_in_primary_6750_dataset"] is False
    assert ex_smoke["re_executed_in_main_campaign"] is True
    assert ex_smoke["overlap_with_main_campaign_config_seed_pairs"] == 18

    table = {r["execution_category"]: r for r in smoke["accounting_table"]}
    assert table["Smoke test"]["aer_runs"] == 18 and table["Smoke test"]["shots"] == 2304
    assert table["Primary campaign"]["aer_runs"] == 6750 and table["Primary campaign"]["shots"] == 13824000
    assert table["Authorized retries"]["aer_runs"] == 0 and table["Authorized retries"]["shots"] == 0
    assert table["Total actual consumption"]["aer_runs"] == 6768
    assert table["Total actual consumption"]["shots"] == 13826304

    gap = res["wall_time_reconciliation"]["exact_gap_seconds"]
    assert math.isclose(gap, 16.19910660000096, abs_tol=1e-4)


def test_cp18_1_independent_metric_engine_synthetic_fixtures() -> None:
    """Verify bitstring endianness, cost lookup, and every metric on a deterministic synthetic fixture."""
    raw = np.array([[0.0, 2.0, 4.0, 6.0, 8.0], [1.0, 3.0, 5.0, 7.0, 9.0]], dtype=np.float64)
    cctx = build_independent_cost_context(raw, gamma_s=0.05)
    assert cctx["optimal_pair"] == ("A", "A")
    assert cctx["runner_up_pair"] == ("A", "B")
    assert math.isclose(cctx["c_min"], 1.0, abs_tol=1e-12)
    assert math.isclose(cctx["r_c"], 16.0, abs_tol=1e-12)

    # Verify Qiskit LSB=window0 bit ordering across all 3 encodings:
    # ("B", "C") => win1="C", win0="B"
    assert decode_independent_bitstring("0010001000", "one_hot") == ("B", "C")
    assert decode_independent_bitstring("11001000", "domain_wall") == ("B", "C")
    assert decode_independent_bitstring("010001", "binary_grover") == ("B", "C")
    assert decode_independent_bitstring("111000", "binary_grover") is None  # win1=111 invalid

    ideal_dist = {pair: 1.0 / 25.0 for pair in cctx["costs"]}
    # 10 shots on binary_grover: 5 of ("A","A") ["000000"], 3 of ("A","B") ["001000"], 2 invalid ["111000"]
    counts = {"000000": 5, "001000": 3, "111000": 2}
    m = reconstruct_metrics_from_counts(
        counts,
        encoding_name="binary_grover",
        cost_ctx=cctx,
        ideal_feasible_dist=ideal_dist,
    )
    assert m["total_shots"] == 10
    assert m["feasible_shots"] == 8
    assert m["invalid_shots"] == 2
    assert math.isclose(m["feasible_probability"], 0.8, abs_tol=1e-12)
    assert math.isclose(m["invalid_probability"], 0.2, abs_tol=1e-12)
    assert math.isclose(m["optimal_probability"], 0.5, abs_tol=1e-12)
    assert math.isclose(m["runner_up_probability"], 0.3, abs_tol=1e-12)
    assert math.isclose(m["optimal_conditional_probability"], 5.0 / 8.0, abs_tol=1e-12)
    # C(A,A)=1.0, C(A,B)=3.05 => E[C|F] = (5*1.0 + 3*3.05)/8 = 14.15/8 = 1.76875
    assert math.isclose(m["conditional_expected_cost"], 14.15 / 8.0, abs_tol=1e-12)
    assert math.isclose(m["unconditional_feasible_sum_objective"], 0.8 * (14.15 / 8.0), abs_tol=1e-12)
    assert math.isclose(m["normalized_conditional_optimality_gap"], ((14.15 / 8.0) - 1.0) / 16.0, abs_tol=1e-12)
    expected_tvd_full = 0.5 * (abs(0.5 - 0.04) + abs(0.3 - 0.04) + 23 * 0.04 + 0.2)
    assert math.isclose(m["tvd_full_vs_ideal_statevector"], expected_tvd_full, abs_tol=1e-12)


def test_cp18_1_metric_reconciliation_aggregation_and_policies() -> None:
    """Verify full metric reconciliation, 225-group/18-strata aggregation, policies, and QPY integrity."""
    rec = _load_json("cp18_1_metric_reconciliation.json")
    pol = _load_json("cp18_1_policy_integrity_audit.json")
    qpy_aud = _load_json("cp18_1_qpy_circuit_integrity_audit.json")
    noise_aud = _load_json("cp18_1_noise_model_provenance_audit.json")
    claims = _load_json("cp18_1_scientific_claim_audit.json")
    hist = _load_json("cp18_1_historical_integrity_report.json")
    git_aud = _load_json("cp18_1_git_ancestry_audit.json")
    val = _load_json("cp18_1_validation_report.json")

    assert rec["all_passed"] is True
    assert rec["train_vs_held_out_18_strata"]["num_strata"] == 18
    assert rec["train_vs_held_out_18_strata"]["equal_group_weighting_verified"] is True
    assert rec["per_group_csv_225"]["mean_optimal_probability"]["records_audited"] == 225

    assert pol["all_six_policies_exact_match"] is True
    assert pol["policy_angle_mismatches_count"] == 0
    assert qpy_aud["all_passed"] is True
    assert qpy_aud["total_circuits_in_qpy"] == 675
    assert tuple(qpy_aud["authoritative_layout_10q"]) == AUTHORITATIVE_LAYOUT_10Q
    assert qpy_aud["max_qpy_ideal_leakage_probability"] < 1e-10

    assert noise_aud["all_passed"] is True
    assert noise_aud["aer_instantiated_or_run_in_audit"] is False
    assert noise_aud["recorded_noise_model_sha256"] == EXPECTED_NOISE_MODEL_SHA256

    assert claims["held_out_9_rows_verified_from_raw_counts"] is True
    assert hist["all_historical_untouched"] is True
    assert git_aud["ancestry_chain_complete"] is True
    assert git_aud["history_rewritten_or_amended"] is False
    assert git_aud["cp18_commit"] == EXPECTED_COMMITS["CP-18"]
    assert val["all_checks_passed"] is True
    assert val["final_classification"] == "Verified with resource-accounting corrections"


def test_cp18_1_strict_offline_import_purity_and_digests() -> None:
    """Verify AST import purity (no Aer, optimization, or confirmatory inference) and digests."""
    prov = _load_json("cp18_1_provenance_hash_report.json")
    assert prov["all_expected_digests_matched"] is True
    for rel, expected_sha in EXPECTED_DIGESTS.items():
        assert prov["observed_digests"][rel] == expected_sha

    forbidden_modules = {
        "qiskit_aer",
        "scipy.optimize",
        "scipy.stats",
        "qiskit_ibm_runtime",
        "cp18_plan_b_aer",
        "cp16a_plan_a_level_b",
        "cp16b_held_out_inference",
        "noisy_benchmark",
    }
    files_to_scan = (
        REPO_ROOT / "src/qaoa_model_selection/simulation/cp18_1_audit.py",
        REPO_ROOT / "experiments/cp18_1_independent_audit.py",
        Path(__file__),
    )
    for fp in files_to_scan:
        tree = ast.parse(fp.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in forbidden_modules:
                        assert not (alias.name == bad or alias.name.endswith(f".{bad}") or alias.name.startswith(f"{bad}."))
            elif isinstance(node, ast.ImportFrom) and node.module:
                for bad in forbidden_modules:
                    assert not (node.module == bad or node.module.endswith(f".{bad}") or node.module.startswith(f"{bad}."))

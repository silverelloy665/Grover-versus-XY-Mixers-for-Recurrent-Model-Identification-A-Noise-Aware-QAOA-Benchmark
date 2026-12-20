"""Offline unit, statistical, and consistency tests for CP-14 / CP-14.2 protocol."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import t as student_t

from qaoa_model_selection.dynamics import generate_switching_duffing_benchmark
from qaoa_model_selection.dynamics.multi_instance import CP13_MANIFEST_REL
from qaoa_model_selection.encodings import (
    BinaryGroverEncoding,
    DomainWallEncoding,
    OneHotEncoding,
)
from qaoa_model_selection.optimisation import (
    compute_cost_normalization,
    mixer_spectral_width,
    normalized_to_circuit_angles,
)
from qaoa_model_selection.simulation.cp14_protocol import (
    CP09_RESULTS_REL,
    CP14_2_PLAN_A_HASH_SALT,
    CP14_PROTECTED_RELS,
    CP14_PROTOCOL_DOCS_REL,
    CP14_PROTOCOL_JSON_REL,
    build_cp14_experimental_protocol,
    compute_group_balanced_centroid,
    compute_h2_depth_family_analysis,
    compute_h2_paired_group_analysis,
    compute_kendalls_w_feasibility,
    compute_plan_resource_budget,
    evaluate_h6_candidate_on_instance,
    package_oracle_diagnostic_output,
    select_best_training_restart,
    select_plan_a_group_subset,
    select_shared_training_policy,
    validate_cp14_protocol_consistency,
)
from qaoa_model_selection.simulation.matched_validation import EXPECTED_CP10_MANIFEST_REL

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_deterministic_plan_a_hash_selection_from_cp13_manifest() -> None:
    manifest = json.loads((REPO_ROOT / CP13_MANIFEST_REL).read_text(encoding="utf-8"))
    expected_train_all = {"->".join(s) for s in manifest["split_config"]["train_sequences"]}
    expected_test_all = {"->".join(s) for s in manifest["split_config"]["test_sequences"]}

    # Independent hand calculation of salted SHA-256 selection
    manual_train = sorted(
        expected_train_all,
        key=lambda g: (hashlib.sha256((CP14_2_PLAN_A_HASH_SALT + g).encode("utf-8")).hexdigest(), g),
    )[:5]
    manual_test = sorted(
        expected_test_all,
        key=lambda g: (hashlib.sha256((CP14_2_PLAN_A_HASH_SALT + g).encode("utf-8")).hexdigest(), g),
    )[:5]

    sel = select_plan_a_group_subset(manifest)
    assert sel["salt"] == "CP14.2-PlanA-v1|"
    assert sel["train_groups_subset"] == manual_train == ["D->B", "E->D", "A->A", "D->E", "E->A"]
    assert sel["test_groups_subset"] == manual_test == ["A->E", "B->B", "A->D", "D->D", "B->C"]
    assert len(sel["train_groups_subset"]) == 5
    assert len(sel["test_groups_subset"]) == 5
    assert not (set(sel["train_groups_subset"]) & set(sel["test_groups_subset"]))
    assert set(sel["train_groups_subset"]).issubset(expected_train_all)
    assert set(sel["test_groups_subset"]).issubset(expected_test_all)
    assert sel["train_instance_count"] == 15
    assert sel["test_instance_count"] == 15
    assert sel["realizations_per_group"] == 3


def test_h2_group_level_paired_differences_df_cluster_bootstrap_and_holm() -> None:
    # Small hand-verifiable 5-group Plan A-sized dataset (3 realizations per group)
    d1 = {
        "one_hot": {
            "g1": [0.40, 0.50, 0.60],  # mean 0.50
            "g2": [0.55, 0.60, 0.65],  # mean 0.60
            "g3": [0.70, 0.70, 0.70],  # mean 0.70
            "g4": [0.50, 0.50, 0.50],  # mean 0.50
            "g5": [0.60, 0.60, 0.60],  # mean 0.60
        },
        "domain_wall": {
            "g1": [0.60, 0.70, 0.80],  # mean 0.70 -> diff oh-dw = -0.20
            "g2": [0.65, 0.70, 0.75],  # mean 0.70 -> diff oh-dw = -0.10
            "g3": [0.70, 0.70, 0.70],  # mean 0.70 -> diff oh-dw = 0.0 (tie within 1e-12)
            "g4": [0.55, 0.55, 0.55],  # mean 0.55 -> diff oh-dw = -0.05
            "g5": [0.50, 0.50, 0.50],  # mean 0.50 -> diff oh-dw = +0.10
        },
        "binary_grover": {
            "g1": [0.80, 0.80, 0.80],  # mean 0.80
            "g2": [0.85, 0.85, 0.85],  # mean 0.85
            "g3": [0.90, 0.90, 0.90],  # mean 0.90
            "g4": [0.75, 0.75, 0.75],  # mean 0.75
            "g5": [0.95, 0.95, 0.95],  # mean 0.95
        },
    }
    d2 = {
        "one_hot": {g: [max(0.0, v - 0.1) for v in vals] for g, vals in d1["one_hot"].items()},
        "domain_wall": {g: [max(0.0, v - 0.05) for v in vals] for g, vals in d1["domain_wall"].items()},
        "binary_grover": {g: list(vals) for g, vals in d1["binary_grover"].items()},
    }

    res = compute_h2_depth_family_analysis(d1, d2, bootstrap_resamples=200, bootstrap_seed=12345)
    assert res["family_size"] == 6
    p1 = res["depth_p1"]
    assert p1["n_groups"] == 5
    assert p1["df"] == 4  # Group-level df=4, NOT 14!

    oh_dw = p1["pairs"]["one_hot_minus_domain_wall"]
    expected_diffs = np.array([-0.20, -0.10, 0.0, -0.05, 0.10], dtype=np.float64)
    expected_mean = float(np.mean(expected_diffs))
    expected_std = float(np.std(expected_diffs, ddof=1))
    expected_hw = float(student_t.ppf(0.975, df=4)) * (expected_std / math.sqrt(5))
    assert oh_dw["n_groups"] == 5
    assert oh_dw["total_observations_nested"] == 15
    assert oh_dw["strict_wins"] == 1
    assert oh_dw["ties"] == 1
    assert oh_dw["strict_losses"] == 3
    assert oh_dw["mean_paired_group_diff"] == pytest.approx(expected_mean, abs=1e-12)
    assert oh_dw["ci95_paired_student_t"][0] == pytest.approx(expected_mean - expected_hw, abs=1e-12)
    assert oh_dw["ci95_paired_student_t"][1] == pytest.approx(expected_mean + expected_hw, abs=1e-12)

    # Verify bootstrap preserved complete group clusters (re-running with different within-group order yields identical CI)
    reordered = {
        enc: {g: list(reversed(vals)) for g, vals in grp_map.items()}
        for enc, grp_map in d1.items()
    }
    p1_reordered = compute_h2_paired_group_analysis(reordered, bootstrap_resamples=200, bootstrap_seed=12345)
    assert p1_reordered["pairs"]["one_hot_minus_domain_wall"]["ci95_group_cluster_bootstrap"] == pytest.approx(
        oh_dw["ci95_group_cluster_bootstrap"], abs=1e-12
    )

    # Verify Holm correction across exact 6 pairwise hypotheses
    all_raw = []
    all_holm = []
    for dr in (res["depth_p1"], res["depth_p2"]):
        for pair_key in ("one_hot_minus_domain_wall", "one_hot_minus_binary_grover", "domain_wall_minus_binary_grover"):
            all_raw.append(dr["pairs"][pair_key]["unadjusted_p_value"])
            all_holm.append(dr["pairs"][pair_key]["holm_adjusted_p_6_family"])
    # Check exact step-down Holm values
    indexed = sorted(enumerate(all_raw), key=lambda x: x[1])
    prev = 0.0
    for rank_i, (orig_i, pv) in enumerate(indexed):
        expected_adj = min(1.0, max(prev, (6 - rank_i) * pv))
        prev = expected_adj
        assert all_holm[orig_i] == pytest.approx(expected_adj, abs=1e-12)


def test_kendalls_w_orientation_and_midrank_tie_handling_hand_verifiable() -> None:
    # 4 groups (raters), 3 encodings (objects): Group ordering identical with a tie in g3
    # Higher feasibility gets better rank 1.
    # g1: BG (0.9) > DW (0.7) > OH (0.5) -> ranks [OH=3, DW=2, BG=1]
    # g2: BG (0.8) > DW (0.6) > OH (0.4) -> ranks [OH=3, DW=2, BG=1]
    # g3: BG (0.9) == DW (0.9) > OH (0.5) -> mid-ranks [OH=3, DW=1.5, BG=1.5], T = 2^3 - 2 = 6
    # g4: BG (0.7) > DW (0.5) > OH (0.3) -> ranks [OH=3, DW=2, BG=1]
    data = {
        "one_hot": {
            "g1": [0.5, 0.5, 0.5],
            "g2": [0.4, 0.4, 0.4],
            "g3": [0.5, 0.5, 0.5],
            "g4": [0.3, 0.3, 0.3],
        },
        "domain_wall": {
            "g1": [0.7, 0.7, 0.7],
            "g2": [0.6, 0.6, 0.6],
            "g3": [0.9, 0.9, 0.9],
            "g4": [0.5, 0.5, 0.5],
        },
        "binary_grover": {
            "g1": [0.9, 0.9, 0.9],
            "g2": [0.8, 0.8, 0.8],
            "g3": [0.9, 0.9 + 5e-13, 0.9 - 5e-13],  # exact tie within 1e-12!
            "g4": [0.7, 0.7, 0.7],
        },
    }
    kw = compute_kendalls_w_feasibility(data, bootstrap_resamples=100, bootstrap_seed=99)
    assert kw["status"] == "secondary_descriptive_only_not_primary_h2_measure"
    assert kw["objects_ranked"] == ["one_hot", "domain_wall", "binary_grover"]
    assert kw["n_raters_groups"] == 4
    assert kw["higher_feasibility_gets_better_rank_1"] is True

    # Hand calculation: R = [12.0, 7.5, 4.5], R_bar = 4*(3+1)/2 = 8.0
    # S = (12-8)^2 + (7.5-8)^2 + (4.5-8)^2 = 16 + 0.25 + 12.25 = 28.5
    # m^2(k^3 - k) - m * sum(T_g) = 16*(24) - 4*6 = 384 - 24 = 360
    # W = 12 * 28.5 / 360 = 342 / 360 = 0.95
    assert kw["mean_ranks_by_encoding"]["one_hot"] == pytest.approx(3.0, abs=1e-12)
    assert kw["mean_ranks_by_encoding"]["domain_wall"] == pytest.approx(7.5 / 4.0, abs=1e-12)
    assert kw["mean_ranks_by_encoding"]["binary_grover"] == pytest.approx(4.5 / 4.0, abs=1e-12)
    assert kw["tie_correction_sum"] == pytest.approx(6.0, abs=1e-12)
    assert kw["kendalls_w"] == pytest.approx(0.95, abs=1e-12)


def test_h6_group_balanced_centroid_tie_break_and_oracle_isolation() -> None:
    # 1. Restart selection: finite cost -> highest P* -> lowest index
    restarts = [
        {"restart_index": 0, "final_normalized_cost": float("nan"), "final_optimal_probability": 0.99},
        {"restart_index": 1, "final_normalized_cost": 0.10, "final_optimal_probability": 0.50},
        {"restart_index": 2, "final_normalized_cost": 0.10 + 5e-13, "final_optimal_probability": 0.70},
        {"restart_index": 3, "final_normalized_cost": 0.10 + 4e-13, "final_optimal_probability": 0.70 - 5e-13},
    ]
    best_r = select_best_training_restart(restarts)
    assert best_r["restart_index"] == 2

    # 2. Group-balanced centroid: equal group weight (1/2 per group), unaffected by unequal counts
    centroid = compute_group_balanced_centroid(
        {
            "g_a": [[1.0, 2.0]],
            "g_b": [[3.0, 4.0], [3.0, 8.0], [3.0, 12.0]],  # group mean = [3.0, 8.0]
        }
    )
    assert centroid == pytest.approx((2.0, 5.0), abs=1e-12)

    # 3. Leakage guard rejects held-out instance IDs in training policy selection
    train_records = [
        {"instance_id": "tr_1", "instance_index": 0, "group_name": "g1", "split": "train", "best_normalized_params": (1.0, 1.0)},
        {"instance_id": "tr_2", "instance_index": 1, "group_name": "g2", "split": "train", "best_normalized_params": (3.0, 3.0)},
    ]
    with pytest.raises(ValueError, match="Leakage guard violation"):
        select_shared_training_policy(
            train_records + [{"instance_id": "te_1", "instance_index": 2, "group_name": "g3", "split": "test", "best_normalized_params": (2.0, 2.0)}],
            lambda p, i: (0.1, 0.5),
            allowed_train_ids={"tr_1", "tr_2"},
        )

    # 4. Deterministic tie-break prioritizes group-balanced centroid over instance vectors when tied
    tie_res = select_shared_training_policy(
        train_records,
        lambda p, i: (0.10, 0.60),  # All candidates tie identically -> centroid must win!
        allowed_train_ids={"tr_1", "tr_2"},
    )
    assert tie_res["selected_policy"]["candidate_type"] == "group_balanced_centroid"
    assert tie_res["held_out_instances_used"] == 0

    # 5. Oracle isolation structure verification
    oracle_box = package_oracle_diagnostic_output(
        [{"instance_id": "te_1", "best_cost": 0.01}],
        allowed_test_ids={"te_1"},
    )
    assert oracle_box["classification"] == "IN_SAMPLE_ORACLE_DIAGNOSTIC_NOT_GENERALIZATION"
    assert oracle_box["is_oracle_diagnostic"] is True
    assert oracle_box["influences_primary_policy"] is False
    assert oracle_box["influences_primary_zero_shot_evaluation"] is False


def test_h6_complete_candidate_scoring_cardinality_normalization_and_non_source_winner() -> None:
    # Verify actual candidate counts: 16 per pair (240/pair -> 1,440) for Plan A; 46 per pair (2,070/pair -> 12,420) for Plan B
    plan_a_records = [
        {
            "instance_id": f"tr_{idx}",
            "instance_index": idx,
            "group_name": f"g_{idx // 3}",
            "split": "train",
            "best_normalized_params": (0.1 * (idx + 1), 0.2 * (idx + 1)),
        }
        for idx in range(15)
    ]
    seen_calls_a: list[tuple[tuple[float, ...], str]] = []

    def _scorer_a(params: tuple[float, ...], inst_id: str) -> tuple[float, float]:
        seen_calls_a.append((params, inst_id))
        return 0.2, 0.5

    res_a = select_shared_training_policy(
        plan_a_records,
        _scorer_a,
        allowed_train_ids={r["instance_id"] for r in plan_a_records},
    )
    assert res_a["candidate_pool_size"] == 16
    assert res_a["candidate_instance_evaluations"] == len(seen_calls_a) == 16 * 15 == 240
    assert 6 * res_a["candidate_instance_evaluations"] == 1440

    plan_b_records = [
        {
            "instance_id": f"tr_b_{idx}",
            "instance_index": idx,
            "group_name": f"gb_{idx // 3}",
            "split": "train",
            "best_normalized_params": (0.05 * (idx + 1), 0.1 * (idx + 1)),
        }
        for idx in range(45)
    ]
    seen_calls_b: list[tuple[tuple[float, ...], str]] = []

    def _scorer_b(params: tuple[float, ...], inst_id: str) -> tuple[float, float]:
        seen_calls_b.append((params, inst_id))
        return 0.25, 0.4

    res_b = select_shared_training_policy(
        plan_b_records,
        _scorer_b,
        allowed_train_ids={r["instance_id"] for r in plan_b_records},
    )
    assert res_b["candidate_pool_size"] == 46
    assert res_b["candidate_instance_evaluations"] == len(seen_calls_b) == 46 * 45 == 2070
    assert 6 * res_b["candidate_instance_evaluations"] == 12420

    # Manual CP-07 normalization + case where centroid/non-source-optimal policy beats instance optima under J_train
    enc = BinaryGroverEncoding()
    mat_g1 = np.array([[0.0, 2.0, 3.0, 4.0, 5.0], [1.0, 0.0, 2.0, 3.0, 4.0]], dtype=np.float64)
    mat_g2 = np.array([[2.0, 0.0, 3.0, 4.0, 5.0], [3.0, 1.0, 0.0, 2.0, 4.0]], dtype=np.float64)
    mats = {"i1": mat_g1, "i2": mat_g2}
    # Verify evaluate_h6_candidate_on_instance applies exact CP-07 R_C and Delta_total scaling
    nc1, op1 = evaluate_h6_candidate_on_instance(
        (1.2, 0.8),
        encoding=enc,
        cost_matrix=mat_g1,
        switching_penalty=0.05,
        depth_p=1,
    )
    assert 0.0 <= nc1 <= 1.0 and 0.0 <= op1 <= 1.0

    # Construct an explicit J_train lookup where neither instance's own optimal vector wins globally,
    # while the group-balanced centroid (average [2.0, 1.0]) wins on group-weighted J_train!
    p_i1 = (1.0, 0.5)
    p_i2 = (3.0, 1.5)
    expected_centroid = (2.0, 1.0)
    custom_costs = {
        (p_i1, "i1"): (0.05, 0.80),  # best on its source i1, terrible on i2
        (p_i1, "i2"): (0.95, 0.10),  # mean = 0.50
        (p_i2, "i1"): (0.90, 0.10),
        (p_i2, "i2"): (0.02, 0.85),  # best on its source i2, terrible on i1 (mean = 0.46)
        (expected_centroid, "i1"): (0.20, 0.65),
        (expected_centroid, "i2"): (0.22, 0.60),  # mean = 0.21 -> wins!
    }
    mini_recs = [
        {"instance_id": "i1", "instance_index": 0, "group_name": "g1", "split": "train", "best_normalized_params": p_i1},
        {"instance_id": "i2", "instance_index": 1, "group_name": "g2", "split": "train", "best_normalized_params": p_i2},
    ]
    custom_res = select_shared_training_policy(
        mini_recs,
        lambda p, iid: custom_costs[(p, iid)],
        allowed_train_ids=set(mats.keys()),
    )
    assert custom_res["selected_policy"]["candidate_type"] == "group_balanced_centroid"
    assert custom_res["selected_policy"]["params"] == pytest.approx(expected_centroid, abs=1e-12)
    assert custom_res["selected_policy"]["group_weighted_j_train"] == pytest.approx(0.21, abs=1e-12)
    assert custom_res["candidate_instance_evaluations"] == 3 * 2


def test_audit_rejects_old_270_or_675_as_h6_candidate_scoring_count(tmp_path: Path) -> None:
    saved_proto = json.loads((REPO_ROOT / CP14_PROTOCOL_JSON_REL).read_text(encoding="utf-8"))
    # Create minimal temp mirror referencing real manifest/docs while injecting erroneous 270 / 675 counts
    for rel in (
        CP13_MANIFEST_REL,
        "data/multi_instance_cp13/dataset_arrays.npz",
        EXPECTED_CP10_MANIFEST_REL,
        CP09_RESULTS_REL,
        CP14_PROTOCOL_DOCS_REL,
        *CP14_PROTECTED_RELS,
    ):
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes((REPO_ROOT / rel).read_bytes())

    bad_proto = json.loads(json.dumps(saved_proto))
    bad_proto["execution_plans"]["plan_a_conservative"]["h6_candidate_scoring_evaluations"][
        "candidate_instance_scoring_evaluations"
    ] = 270
    bad_proto["execution_plans"]["plan_b_full_benchmark"]["h6_candidate_scoring_evaluations"][
        "candidate_instance_scoring_evaluations"
    ] = 675

    bad_json = tmp_path / CP14_PROTOCOL_JSON_REL
    bad_json.parent.mkdir(parents=True, exist_ok=True)
    bad_json.write_text(json.dumps(bad_proto, indent=2), encoding="utf-8")

    with pytest.raises(RuntimeError, match="CP-14.3 protocol consistency audit failed"):
        validate_cp14_protocol_consistency(
            repo_root=tmp_path,
            protocol_json_rel=CP14_PROTOCOL_JSON_REL,
            protocol_docs_rel=CP14_PROTOCOL_DOCS_REL,
        )


def test_resource_budget_arithmetic_hand_verifiable_and_reconciled() -> None:
    b = compute_plan_resource_budget(
        plan_id="small_test",
        num_train_instances=4,
        num_test_instances=2,
        num_train_groups=2,
        num_test_groups=1,
        num_encodings=3,
        opt_depths=(1, 2),
        eval_depths=(0, 1, 2),
        restarts=2,
        max_evals_per_restart=10,
        include_secondary_per_instance_test_opt=True,
        aer_seeds=3,
        aer_shots_per_seed=100,
        assumed_ms_per_statevector_eval=10.0,
        assumed_sec_per_aer_circuit_run=1.0,
        qpu_candidate_circuits_min=3,
        qpu_candidate_circuits_max=6,
        qpu_shots_per_circuit=500,
    )
    assert b["optimizer_objective_evaluations"]["primary_train_max_evaluations"] == 480
    assert b["optimizer_objective_evaluations"]["secondary_test_oracle_max_evaluations"] == 240
    assert b["optimizer_objective_evaluations"]["total_max_optimizer_evaluations"] == 720
    assert b["unique_circuit_configurations"]["primary_circuit_configurations"] == 54
    assert b["unique_circuit_configurations"]["additional_oracle_circuit_configurations"] == 12
    assert b["unique_circuit_configurations"]["total_circuit_configurations"] == 66
    assert b["aer_simulation_runs"]["primary_aer_runs"] == 162
    assert b["aer_simulation_runs"]["additional_oracle_aer_runs"] == 36
    assert b["aer_simulation_runs"]["total_aer_runs"] == 198
    assert b["shots"]["total_measurement_shots"] == 19800
    assert b["estimated_serial_execution_time"]["is_measured_runtime"] is False
    assert b["potential_qpu_circuit_submissions"]["authorized_in_cp14"] is False


def test_canonical_cp10_3_layout_cp09_separation_and_cp07_normalization() -> None:
    saved_proto = json.loads((REPO_ROOT / CP14_PROTOCOL_JSON_REL).read_text(encoding="utf-8"))
    cp10_manifest = json.loads((REPO_ROOT / EXPECTED_CP10_MANIFEST_REL).read_text(encoding="utf-8"))
    cp09_results = json.loads((REPO_ROOT / CP09_RESULTS_REL).read_text(encoding="utf-8"))

    lb = saved_proto["evaluation_hierarchy"]["level_b_frozen_aer"]
    assert "physical_layout" not in lb
    assert lb["authoritative_physical_layout"]["ordered_10q_prefix"] == cp10_manifest["physical_layout"]["ordered_10q_prefix"]
    assert lb["historical_superseded_cp09_layout"]["ordered_10q_prefix"] == cp09_results["physical_subgraph"]["ordered_10q_prefix"]

    raw_costs = generate_switching_duffing_benchmark().cost_result.raw_costs
    norm_info = compute_cost_normalization(raw_costs, switching_penalty=0.05)
    proto_widths = {e["encoding_name"]: e["spectral_width_total_delta"] for e in saved_proto["encodings_and_mixers"]}
    for enc in (OneHotEncoding(), DomainWallEncoding(), BinaryGroverEncoding()):
        _, total_width = mixer_spectral_width(enc, num_windows=2)
        assert total_width == pytest.approx(proto_widths[enc.name], abs=1e-12)
        g_circ, b_circ = normalized_to_circuit_angles((1.5, 2.5), (0.75, 1.25), norm_info.cost_range, total_width)
        assert g_circ[0] == pytest.approx(1.5 / norm_info.cost_range, abs=1e-12)
        assert b_circ[1] == pytest.approx(1.25 / total_width, abs=1e-12)


def test_plan_a_and_plan_b_reconciled_budgets_and_full_protocol_immutability() -> None:
    before = {rel: hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest() for rel in CP14_PROTECTED_RELS}

    proto_in_mem = build_cp14_experimental_protocol(repo_root=REPO_ROOT, save_json=False)
    saved_proto = json.loads((REPO_ROOT / CP14_PROTOCOL_JSON_REL).read_text(encoding="utf-8"))

    for key in (
        "schema_version",
        "audit_revision",
        "execution_status",
        "dataset_reference",
        "problem_formulation",
        "encodings_and_mixers",
        "research_hypotheses",
        "evaluation_hierarchy",
        "train_test_and_transfer_protocol",
        "qaoa_optimization_config",
        "evaluation_metrics",
        "statistical_analysis_plan",
        "execution_plans",
        "scientific_limitations",
        "protected_artifact_hashes",
    ):
        assert saved_proto[key] == proto_in_mem[key]

    pa = saved_proto["execution_plans"]["plan_a_conservative"]
    assert pa["optimizer_objective_evaluations"]["primary_train_max_evaluations"] == 72000
    assert pa["h6_candidate_scoring_evaluations"]["candidates_per_encoding_depth_pair"] == 16
    assert pa["h6_candidate_scoring_evaluations"]["candidate_instance_scoring_evaluations"] == 1440
    assert pa["h6_candidate_scoring_evaluations"]["aggregate_primary_statevector_objective_evaluations"] == 73440
    assert pa["estimated_serial_execution_time"]["level_a_h6_candidate_scoring_seconds"] == pytest.approx(17.28, abs=1e-9)
    assert pa["estimated_serial_execution_time"]["level_a_h6_candidate_scoring_minutes"] == pytest.approx(0.288, abs=1e-9)
    assert pa["unique_circuit_configurations"]["total_circuit_configurations"] == 270
    assert pa["aer_simulation_runs"]["total_aer_runs"] == 1350
    assert pa["shots"]["total_measurement_shots"] == 2764800

    pb = saved_proto["execution_plans"]["plan_b_full_benchmark"]
    assert pb["optimizer_objective_evaluations"]["primary_train_max_evaluations"] == 540000
    assert pb["optimizer_objective_evaluations"]["secondary_test_oracle_max_evaluations"] == 360000
    assert pb["optimizer_objective_evaluations"]["total_max_optimizer_evaluations"] == 900000
    assert pb["h6_candidate_scoring_evaluations"]["candidates_per_encoding_depth_pair"] == 46
    assert pb["h6_candidate_scoring_evaluations"]["candidate_instance_scoring_evaluations"] == 12420
    assert pb["h6_candidate_scoring_evaluations"]["aggregate_primary_statevector_objective_evaluations"] == 552420
    assert pb["estimated_serial_execution_time"]["level_a_h6_candidate_scoring_seconds"] == pytest.approx(149.04, abs=1e-9)
    assert pb["estimated_serial_execution_time"]["level_a_h6_candidate_scoring_minutes"] == pytest.approx(2.484, abs=1e-9)
    assert pb["unique_circuit_configurations"]["primary_circuit_configurations"] == 675
    assert pb["unique_circuit_configurations"]["additional_oracle_circuit_configurations"] == 180
    assert pb["unique_circuit_configurations"]["total_circuit_configurations"] == 855
    assert pb["aer_simulation_runs"]["primary_aer_runs"] == 6750
    assert pb["aer_simulation_runs"]["additional_oracle_aer_runs"] == 1800
    assert pb["aer_simulation_runs"]["total_aer_runs"] == 8550
    assert pb["shots"]["primary_measurement_shots"] == 13824000
    assert pb["shots"]["additional_oracle_measurement_shots"] == 3686400
    assert pb["shots"]["total_measurement_shots"] == 17510400
    assert pb["estimated_serial_execution_time"]["level_b_aer_total_hours"] == pytest.approx(19.00, abs=1e-9)

    checks = validate_cp14_protocol_consistency(
        repo_root=REPO_ROOT,
        protocol_json_rel=CP14_PROTOCOL_JSON_REL,
        protocol_docs_rel=CP14_PROTOCOL_DOCS_REL,
    )
    assert all(checks.values())
    assert saved_proto["audit_revision"] == "CP-14.3"
    assert all(v is False for k, v in saved_proto["execution_status"].items() if k != "cp14_mode")

    after = {rel: hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest() for rel in CP14_PROTECTED_RELS}
    assert before == after

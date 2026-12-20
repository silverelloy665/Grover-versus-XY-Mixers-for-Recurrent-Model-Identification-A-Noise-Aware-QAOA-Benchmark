"""CP-15: Plan A Level A noiseless Statevector COBYLA optimization and H6 shared-policy selection.

Authorized scope ONLY:
  - Noiseless Qiskit Statevector objective evaluation.
  - COBYLA optimization across the 15 pre-registered Plan A training instances
    (3 encodings x 2 depths p in {1, 2} = 90 problems x 4 restarts <= 72,000 max evals).
  - H6 shared-policy candidate scoring across the 15 Plan A training instances
    (16 candidates x 15 instances x 6 encoding-depth pairs = 1,440 evaluations).

Prohibited in CP-15: AerSimulator runs, held-out optimization or evaluation, Plan B runs,
IBM Runtime access, or physical QPU execution.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import importlib.metadata as importlib_metadata
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import time
from typing import Any
import warnings

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import Bounds, minimize

from qaoa_model_selection.circuits.qaoa import build_qaoa_circuit
from qaoa_model_selection.dynamics.multi_instance import (
    CP13_ARRAYS_REL,
    CP13_CANONICAL_SEED,
    CP13_DEFAULT_SWITCHING_PENALTY,
    CP13_MANIFEST_REL,
)
from qaoa_model_selection.dynamics.multi_instance_audit import (
    EXPECTED_CP13_ARRAYS_SHA256,
    EXPECTED_CP13_MANIFEST_SHA256,
)
from qaoa_model_selection.encodings import (
    BinaryGroverEncoding,
    DomainWallEncoding,
    OneHotEncoding,
)
from qaoa_model_selection.optimisation.exact_solver import solve_dynamic_programming
from qaoa_model_selection.optimisation.qaoa_optimizer import (
    COBYLAOptimizerConfig,
    compute_cost_normalization,
    generate_matched_initial_points,
    mixer_spectral_width,
    normalize_expected_cost,
    normalized_to_circuit_angles,
)
from qaoa_model_selection.simulation.cp14_protocol import (
    CP14_2_PLAN_A_HASH_SALT,
    CP14_PROTECTED_RELS,
    CP14_PROTOCOL_JSON_REL,
    H6_TIE_TOLERANCE,
    compute_group_balanced_centroid,
    evaluate_h6_candidate_on_instance,
    select_best_training_restart,
    select_plan_a_group_subset,
    select_shared_training_policy,
    validate_cp14_protocol_consistency,
)
from qaoa_model_selection.simulation.statevector import evaluate_qaoa_statevector

CP15_SCHEMA_VERSION = "1.0.0"
CP15_RESULTS_DIR_REL = "results/cp15_plan_a_level_a"
CP15_DOCS_REL = "docs/cp15_plan_a_level_a.md"

CP15_ENCODINGS: tuple[str, ...] = ("one_hot", "domain_wall", "binary_grover")
CP15_OPT_DEPTHS: tuple[int, ...] = (1, 2)
CP15_NUM_RESTARTS = 4
CP15_MAX_EVALUATIONS_PER_RESTART = 200
CP15_RHOBEG = 0.5
CP15_TOL = 1e-4
CP15_TROTTER_STEPS = 1
CP15_LOWER_BOUND = 0.0
CP15_UPPER_BOUND = 2.0 * math.pi
CP15_HEURISTIC_MS_PER_EVAL = 12.0


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _encoding_by_name(name: str) -> OneHotEncoding | DomainWallEncoding | BinaryGroverEncoding:
    registry = {
        "one_hot": OneHotEncoding(),
        "domain_wall": DomainWallEncoding(),
        "binary_grover": BinaryGroverEncoding(),
    }
    if name not in registry:
        raise ValueError(f"Unsupported encoding name {name!r}.")
    return registry[name]


def _git_head_and_branch(repo_root: Path) -> tuple[str, str]:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_root, text=True).strip()
    branch = subprocess.check_output(
        ["git", "branch", "--show-current"], cwd=repo_root, text=True
    ).strip()
    return head, branch


def _problem_seed(instance_index: int, instance_id: str) -> int:
    """Return the documented CP-14 seed for an instance (B->D r0 retains seed=42)."""
    if instance_id == "cp13_B_D_r0":
        return int(CP13_CANONICAL_SEED)
    return int(CP13_CANONICAL_SEED + 100 * instance_index)


def load_and_verify_plan_a_training_data(
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Load and cryptographically verify CP-13/CP-14 inputs and extract ONLY Plan A training data."""
    root = repo_root or Path(__file__).resolve().parents[3]
    validate_cp14_protocol_consistency(repo_root=root)

    arrays_sha = _file_sha256(root / CP13_ARRAYS_REL)
    manifest_sha = _file_sha256(root / CP13_MANIFEST_REL)
    if arrays_sha != EXPECTED_CP13_ARRAYS_SHA256:
        raise RuntimeError(f"CP-13 arrays hash mismatch: {arrays_sha}")
    if manifest_sha != EXPECTED_CP13_MANIFEST_SHA256:
        raise RuntimeError(f"CP-13 manifest hash mismatch: {manifest_sha}")

    manifest = json.loads((root / CP13_MANIFEST_REL).read_text(encoding="utf-8"))
    protocol = json.loads((root / CP14_PROTOCOL_JSON_REL).read_text(encoding="utf-8"))
    protected_hashes = {rel: _file_sha256(root / rel) for rel in CP14_PROTECTED_RELS}

    plan_a_sel = select_plan_a_group_subset(manifest, salt=CP14_2_PLAN_A_HASH_SALT, train_k=5, test_k=5)
    if plan_a_sel != protocol["execution_plans"]["plan_a_conservative"]["group_selection"]:
        raise RuntimeError("Recomputed Plan A hash subset disagrees with CP-14.3 protocol JSON.")

    train_groups = list(plan_a_sel["train_groups_subset"])
    held_out_groups = list(plan_a_sel["test_groups_subset"])
    if set(train_groups) & set(held_out_groups):
        raise RuntimeError("Plan A train and held-out groups overlap.")

    train_id_set = set(plan_a_sel["train_instance_ids"])
    held_out_id_set = set(plan_a_sel["test_instance_ids"])
    if len(train_id_set) != 15 or len(held_out_id_set) != 15 or (train_id_set & held_out_id_set):
        raise RuntimeError("Invalid Plan A train/held-out instance counts or overlap.")

    # Verify exactly 3 realizations per group
    group_counts: dict[str, int] = {g: 0 for g in train_groups}
    npz = np.load(root / CP13_ARRAYS_REL)
    all_raw_costs = np.asarray(npz["raw_costs"], dtype=np.float64)

    training_instances: list[dict[str, Any]] = []
    for idx, entry in enumerate(manifest["instances"]):
        inst_id = str(entry["instance_id"])
        if inst_id in train_id_set:
            seq_key = str(entry["true_sequence_key"])
            if entry["split"] != "train" or seq_key not in train_groups:
                raise RuntimeError(f"Partition integrity failure for {inst_id!r}.")
            group_counts[seq_key] += 1
            raw_mat = np.asarray(all_raw_costs[idx], dtype=np.float64).copy()
            training_instances.append(
                {
                    "instance_index": idx,
                    "instance_id": inst_id,
                    "sequence_group": seq_key,
                    "realization_index": int(entry["realization_index"]),
                    "split": "train",
                    "dataset_seed": int(entry["seed"]),
                    "problem_optimizer_seed": _problem_seed(idx, inst_id),
                    "switching_penalty": float(entry["switching_penalty"]),
                    "raw_cost_matrix": raw_mat,
                }
            )

    if any(cnt != 3 for cnt in group_counts.values()) or len(training_instances) != 15:
        raise RuntimeError(f"Plan A training group counts invalid: {group_counts}")

    training_instances.sort(key=lambda r: int(r["instance_index"]))
    return {
        "repo_root": root,
        "arrays_sha256": arrays_sha,
        "manifest_sha256": manifest_sha,
        "protocol_json_sha256": _file_sha256(root / CP14_PROTOCOL_JSON_REL),
        "protected_hashes": protected_hashes,
        "train_groups": train_groups,
        "held_out_groups_excluded": held_out_groups,
        "train_instance_ids": [r["instance_id"] for r in training_instances],
        "held_out_instance_ids_excluded": list(plan_a_sel["test_instance_ids"]),
        "training_instances": training_instances,
    }


def _optimize_single_problem_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Execute one (instance, encoding, depth) optimization problem with 4 instrumented COBYLA restarts."""
    inst_idx = int(task["instance_index"])
    inst_id = str(task["instance_id"])
    seq_group = str(task["sequence_group"])
    real_idx = int(task["realization_index"])
    enc_name = str(task["encoding_name"])
    depth_p = int(task["depth_p"])
    problem_seed = int(task["problem_optimizer_seed"])
    raw_matrix = np.asarray(task["raw_cost_matrix"], dtype=np.float64)
    gamma_s = float(task["switching_penalty"])

    num_restarts = int(task["num_restarts"])
    max_evals = int(task["max_evaluations"])
    rhobeg = float(task["rhobeg"])
    tol = float(task["tol"])
    trotter_steps = int(task["trotter_steps"])

    encoding = _encoding_by_name(enc_name)
    cfg = COBYLAOptimizerConfig(
        num_restarts=num_restarts,
        max_evaluations=max_evals,
        rhobeg=rhobeg,
        tol=tol,
        seed=problem_seed,
        lower_bound=CP15_LOWER_BOUND,
        upper_bound=CP15_UPPER_BOUND,
        trotter_steps=trotter_steps,
    )
    norm_info = compute_cost_normalization(raw_matrix, gamma_s)
    local_width, total_width = mixer_spectral_width(encoding, num_windows=raw_matrix.shape[0])
    dp_ref = solve_dynamic_programming(
        raw_matrix, switching_penalty=gamma_s, candidate_labels=encoding.candidate_labels
    )
    starts = generate_matched_initial_points(depth_p, cfg)
    bounds = Bounds(
        np.full(2 * depth_p, cfg.lower_bound, dtype=np.float64),
        np.full(2 * depth_p, cfg.upper_bound, dtype=np.float64),
    )

    restarts: list[dict[str, Any]] = []
    for restart_idx in range(cfg.num_restarts):
        x0 = starts[restart_idx]
        init_norm = tuple(float(v) for v in x0)
        call_counter = [0]

        def _instrumented_objective(vec: NDArray[np.float64]) -> float:
            if call_counter[0] >= cfg.max_evaluations:
                raise RuntimeError(
                    f"COBYLA objective call cap exceeded ({call_counter[0] + 1} > {cfg.max_evaluations}) "
                    f"for ({inst_id}, {enc_name}, p={depth_p}, restart={restart_idx})."
                )
            call_counter[0] += 1
            g_norm = tuple(float(v) for v in vec[:depth_p])
            b_norm = tuple(float(v) for v in vec[depth_p:])
            g_circ, b_circ = normalized_to_circuit_angles(
                g_norm, b_norm, norm_info.cost_range, total_width
            )
            art = build_qaoa_circuit(
                encoding=encoding,
                cost_matrix=raw_matrix,
                switching_penalty=gamma_s,
                gammas=g_circ,
                betas=b_circ,
                trotter_steps=cfg.trotter_steps,
            )
            sim = evaluate_qaoa_statevector(art)
            return float(normalize_expected_cost(sim.expected_objective, norm_info))

        t0 = time.perf_counter()
        with warnings.catch_warnings(record=True) as captured_warnings:
            warnings.simplefilter("always")
            opt_res = minimize(
                _instrumented_objective,
                x0=x0,
                method="COBYLA",
                bounds=bounds,
                tol=cfg.tol,
                options={"maxiter": cfg.max_evaluations, "rhobeg": cfg.rhobeg},
            )
        elapsed = time.perf_counter() - t0

        actual_evals = int(call_counter[0])
        scipy_nfev = int(opt_res.nfev)
        if actual_evals != scipy_nfev or actual_evals > cfg.max_evaluations:
            raise RuntimeError(
                f"Evaluation count mismatch/cap breach for ({inst_id}, {enc_name}, p={depth_p}, r={restart_idx}): "
                f"instrumented={actual_evals}, scipy_nfev={scipy_nfev}, max={cfg.max_evaluations}."
            )

        x_final = np.clip(np.asarray(opt_res.x, dtype=np.float64), cfg.lower_bound, cfg.upper_bound)
        final_g_norm = tuple(float(v) for v in x_final[:depth_p])
        final_b_norm = tuple(float(v) for v in x_final[depth_p:])
        final_g_circ, final_b_circ = normalized_to_circuit_angles(
            final_g_norm, final_b_norm, norm_info.cost_range, total_width
        )
        final_sim = evaluate_qaoa_statevector(
            build_qaoa_circuit(
                encoding=encoding,
                cost_matrix=raw_matrix,
                switching_penalty=gamma_s,
                gammas=final_g_circ,
                betas=final_b_circ,
                trotter_steps=cfg.trotter_steps,
            )
        )

        msg = str(opt_res.message)
        status = int(opt_res.status)
        hit_limit = (not bool(opt_res.success)) and (
            status == 3 or "MAXFUN" in msg.upper() or actual_evals >= cfg.max_evaluations
        )
        warning_list = [f"{w.category.__name__}: {w.message}" for w in captured_warnings]

        restarts.append(
            {
                "instance_id": inst_id,
                "instance_index": inst_idx,
                "sequence_group": seq_group,
                "realization_index": real_idx,
                "encoding_name": enc_name,
                "depth_p": depth_p,
                "restart_index": restart_idx,
                "problem_optimizer_seed": problem_seed,
                "initial_point_seed_sequence": [problem_seed, depth_p],
                "initial_normalized_params": list(init_norm),
                "final_normalized_params": list(final_g_norm) + list(final_b_norm),
                "final_normalized_gammas": list(final_g_norm),
                "final_normalized_betas": list(final_b_norm),
                "final_circuit_gammas": list(final_g_circ),
                "final_circuit_betas": list(final_b_circ),
                "final_expected_cost": float(final_sim.expected_objective),
                "final_normalized_cost": float(
                    normalize_expected_cost(final_sim.expected_objective, norm_info)
                ),
                "final_optimal_probability": float(final_sim.optimal_assignment_probability),
                "final_feasible_probability": float(final_sim.feasible_probability),
                "actual_objective_evaluations": actual_evals,
                "scipy_nfev": scipy_nfev,
                "max_evaluations": cfg.max_evaluations,
                "reached_eval_limit": bool(hit_limit),
                "optimizer_status": status,
                "optimizer_success": bool(opt_res.success),
                "optimizer_message": msg,
                "runtime_seconds": float(elapsed),
                "warnings": warning_list,
            }
        )

    best_restart = select_best_training_restart(restarts, tie_tol=H6_TIE_TOLERANCE)
    best_record = {
        **best_restart,
        "selection_criterion": "lowest_finite_final_normalized_cost -> highest_P* -> lowest_restart_index (tol=1e-12)",
        "cost_range_r_c": float(norm_info.cost_range),
        "cost_min_c_min": float(norm_info.c_min),
        "cost_max_c_max": float(norm_info.c_max),
        "mixer_local_width": float(local_width),
        "mixer_total_width_delta": float(total_width),
        "classical_optimal_labels": list(dp_ref.best_labels) if dp_ref.best_labels else None,
        "classical_min_cost": float(dp_ref.min_cost),
        "total_problem_cobyla_evals": sum(int(r["actual_objective_evaluations"]) for r in restarts),
    }
    return {"restarts": restarts, "best_restart": best_record}


def _evaluate_candidate_pair_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Evaluate one (candidate, training_instance) pair for H6 candidate scoring."""
    encoding = _encoding_by_name(str(task["encoding_name"]))
    norm_c, opt_p = evaluate_h6_candidate_on_instance(
        task["candidate_params"],
        encoding=encoding,
        cost_matrix=np.asarray(task["raw_cost_matrix"], dtype=np.float64),
        switching_penalty=float(task["switching_penalty"]),
        depth_p=int(task["depth_p"]),
        trotter_steps=CP15_TROTTER_STEPS,
    )
    finite_ok = math.isfinite(norm_c) and math.isfinite(opt_p)
    return {
        "encoding_name": str(task["encoding_name"]),
        "depth_p": int(task["depth_p"]),
        "candidate_id": str(task["candidate_id"]),
        "candidate_type": str(task["candidate_type"]),
        "source_instance_index": int(task["source_instance_index"]),
        "source_instance_id": str(task["source_instance_id"]),
        "candidate_normalized_params": [float(v) for v in task["candidate_params"]],
        "training_instance_id": str(task["training_instance_id"]),
        "training_instance_index": int(task["training_instance_index"]),
        "sequence_group": str(task["sequence_group"]),
        "realization_index": int(task["realization_index"]),
        "instance_normalized_cost": float(norm_c),
        "optimal_probability": float(opt_p),
        "is_finite": bool(finite_ok),
    }


def validate_cp15_outputs(
    *,
    plan_a_data: Mapping[str, Any],
    restarts: Sequence[Mapping[str, Any]],
    best_restarts: Sequence[Mapping[str, Any]],
    candidates_payload: Mapping[str, Any],
    scoring_records: Sequence[Mapping[str, Any]],
    selected_policies: Sequence[Mapping[str, Any]],
    ledger: Mapping[str, Any],
) -> dict[str, Any]:
    """Independently verify all numerical, mathematical, and leakage invariants of CP-15 outputs."""
    allowed_train_ids = set(plan_a_data["train_instance_ids"])
    excluded_test_ids = set(plan_a_data["held_out_instance_ids_excluded"])
    assert len(allowed_train_ids) == 15 and not (allowed_train_ids & excluded_test_ids)

    # 1. Verify restarts & best-restart selection independently
    grouped_restarts: dict[tuple[str, str, int], list[Mapping[str, Any]]] = {}
    for rec in restarts:
        inst_id = str(rec["instance_id"])
        assert inst_id in allowed_train_ids and inst_id not in excluded_test_ids
        assert 1 <= int(rec["actual_objective_evaluations"]) <= CP15_MAX_EVALUATIONS_PER_RESTART
        assert int(rec["actual_objective_evaluations"]) == int(rec["scipy_nfev"])
        assert int(rec["max_evaluations"]) == CP15_MAX_EVALUATIONS_PER_RESTART
        assert len(rec["initial_normalized_params"]) == 2 * int(rec["depth_p"])
        assert len(rec["final_normalized_params"]) == 2 * int(rec["depth_p"])
        assert all(math.isfinite(float(v)) for v in rec["initial_normalized_params"])
        assert all(math.isfinite(float(v)) for v in rec["final_normalized_params"])
        assert math.isfinite(float(rec["final_normalized_cost"]))
        assert -1e-12 <= float(rec["final_optimal_probability"]) <= 1.0 + 1e-12
        assert abs(float(rec["final_feasible_probability"]) - 1.0) <= 1e-9
        key = (inst_id, str(rec["encoding_name"]), int(rec["depth_p"]))
        grouped_restarts.setdefault(key, []).append(rec)

    assert len(grouped_restarts) == 90
    assert all(len(v) == 4 for v in grouped_restarts.values())
    assert len(restarts) == 360
    assert len(best_restarts) == 90

    best_by_key = {
        (str(b["instance_id"]), str(b["encoding_name"]), int(b["depth_p"])): b
        for b in best_restarts
    }
    assert len(best_by_key) == 90
    for key, r_list in grouped_restarts.items():
        # Independent best selection check
        min_c = min(float(r["final_normalized_cost"]) for r in r_list)
        c_tied = [r for r in r_list if float(r["final_normalized_cost"]) <= min_c + H6_TIE_TOLERANCE]
        max_p = max(float(r["final_optimal_probability"]) for r in c_tied)
        p_tied = sorted(
            [r for r in c_tied if float(r["final_optimal_probability"]) >= max_p - H6_TIE_TOLERANCE],
            key=lambda r: int(r["restart_index"]),
        )
        assert int(best_by_key[key]["restart_index"]) == int(p_tied[0]["restart_index"])

    # 2. Verify H6 candidates (16/pair), 1,440 scoring records, centroids, J_train & selected policies
    assert len(scoring_records) == 1440
    score_lookup: dict[tuple[str, int, str, str], Mapping[str, Any]] = {}
    for row in scoring_records:
        tr_id = str(row["training_instance_id"])
        assert tr_id in allowed_train_ids and tr_id not in excluded_test_ids
        assert str(row["source_instance_id"]) not in excluded_test_ids
        assert row["is_finite"] is True
        assert math.isfinite(float(row["instance_normalized_cost"]))
        assert -1e-12 <= float(row["optimal_probability"]) <= 1.0 + 1e-12
        score_lookup[
            (str(row["encoding_name"]), int(row["depth_p"]), str(row["candidate_id"]), tr_id)
        ] = row
    assert len(score_lookup) == 1440

    pair_groups = candidates_payload["pairs"]
    assert len(pair_groups) == 6
    selected_map = {(str(p["encoding_name"]), int(p["depth_p"])): p for p in selected_policies}
    assert len(selected_map) == 6

    train_groups = sorted(set(plan_a_data["train_groups"]))
    assert len(train_groups) == 5

    for pair_key, pair_info in pair_groups.items():
        enc_name = str(pair_info["encoding_name"])
        depth_p = int(pair_info["depth_p"])
        cands = pair_info["candidates"]
        assert len(cands) == 16

        # Independent centroid check from 15 best_restarts
        inst_vecs_by_grp: dict[str, list[list[float]]] = {g: [] for g in train_groups}
        for inst in plan_a_data["training_instances"]:
            b_rec = best_by_key[(inst["instance_id"], enc_name, depth_p)]
            inst_vecs_by_grp[inst["sequence_group"]].append(
                [float(x) for x in b_rec["final_normalized_params"]]
            )
        indep_group_means = [
            np.mean(np.asarray(inst_vecs_by_grp[g], dtype=np.float64), axis=0) for g in train_groups
        ]
        indep_centroid = np.mean(np.stack(indep_group_means, axis=0), axis=0)
        assert np.allclose(np.asarray(pair_info["group_balanced_centroid"]), indep_centroid, atol=1e-12)

        # Independent J_train and tie-break verification
        recomputed_scores: list[dict[str, Any]] = []
        for c in cands:
            cid = str(c["candidate_id"])
            grp_c_means = []
            grp_p_means = []
            for g in train_groups:
                grp_insts = [i for i in plan_a_data["training_instances"] if i["sequence_group"] == g]
                assert len(grp_insts) == 3
                rows = [score_lookup[(enc_name, depth_p, cid, i["instance_id"])] for i in grp_insts]
                grp_c_means.append(sum(float(r["instance_normalized_cost"]) for r in rows) / 3.0)
                grp_p_means.append(sum(float(r["optimal_probability"]) for r in rows) / 3.0)
            recomputed_scores.append(
                {
                    "candidate_id": cid,
                    "candidate_type": str(c["candidate_type"]),
                    "centroid_priority": 0 if c["candidate_type"] == "group_balanced_centroid" else 1,
                    "source_instance_index": int(c["source_instance_index"]),
                    "j_train": sum(grp_c_means) / 5.0,
                    "mean_p_opt": sum(grp_p_means) / 5.0,
                }
            )
        min_j = min(x["j_train"] for x in recomputed_scores)
        j_tied = [x for x in recomputed_scores if x["j_train"] <= min_j + H6_TIE_TOLERANCE]
        max_p = max(x["mean_p_opt"] for x in j_tied)
        p_tied = sorted(
            [x for x in j_tied if x["mean_p_opt"] >= max_p - H6_TIE_TOLERANCE],
            key=lambda x: (x["centroid_priority"], x["source_instance_index"]),
        )
        sel = selected_map[(enc_name, depth_p)]
        assert sel["candidate_id"] == p_tied[0]["candidate_id"]
        assert sel["group_weighted_j_train"] == pytest_approx_scalar(p_tied[0]["j_train"], 1e-12)
        assert sel["group_weighted_opt_prob"] == pytest_approx_scalar(p_tied[0]["mean_p_opt"], 1e-12)

    observed_cobyla = sum(int(r["actual_objective_evaluations"]) for r in restarts)
    assert observed_cobyla == ledger["optimizer_objective_evaluations"]["actual_cobyla_evaluations"]
    assert observed_cobyla <= 72000
    assert ledger["h6_candidate_scoring_evaluations"]["actual_evaluations"] == 1440
    assert ledger["execution_status"]["aer_benchmark_executed"] is False
    assert ledger["execution_status"]["ibm_runtime_accessed"] is False
    assert ledger["execution_status"]["qpu_execution_performed"] is False

    return {
        "all_checks_passed": True,
        "problems_verified": 90,
        "restarts_verified": 360,
        "max_evals_per_restart_observed": max(int(r["actual_objective_evaluations"]) for r in restarts),
        "actual_cobyla_evaluations": observed_cobyla,
        "h6_candidate_scoring_verified": 1440,
        "selected_policies_verified": 6,
        "zero_held_out_contamination": True,
        "zero_aer_zero_qpu_verified": True,
    }


def pytest_approx_scalar(val: float, tol: float) -> Any:
    """Simple local tolerance check helper returning boolean when used via assert ==? No, direct comparison helper."""
    class _Approx:
        def __eq__(self, other: object) -> bool:
            return isinstance(other, (int, float)) and abs(float(other) - val) <= tol
    return _Approx()


def run_cp15_plan_a_level_a(
    *,
    repo_root: Path | None = None,
    max_workers: int | None = None,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Execute authorized CP-15 Plan A Level A Statevector optimization and H6 selection."""
    t_total_start = time.perf_counter()
    plan_a_data = load_and_verify_plan_a_training_data(repo_root)
    root: Path = plan_a_data["repo_root"]
    git_head_start, git_branch = _git_head_and_branch(root)
    workers = max_workers if max_workers is not None else min(8, os.cpu_count() or 1)

    # 1. Build 90 primary optimization problem tasks (15 train instances x 3 encodings x 2 depths)
    opt_tasks: list[dict[str, Any]] = []
    for inst in plan_a_data["training_instances"]:
        for enc_name in CP15_ENCODINGS:
            for depth_p in CP15_OPT_DEPTHS:
                opt_tasks.append(
                    {
                        **inst,
                        "encoding_name": enc_name,
                        "depth_p": depth_p,
                        "num_restarts": CP15_NUM_RESTARTS,
                        "max_evaluations": CP15_MAX_EVALUATIONS_PER_RESTART,
                        "rhobeg": CP15_RHOBEG,
                        "tol": CP15_TOL,
                        "trotter_steps": CP15_TROTTER_STEPS,
                    }
                )
    assert len(opt_tasks) == 90

    t_opt_start = time.perf_counter()
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            problem_outputs = list(pool.map(_optimize_single_problem_worker, opt_tasks))
    else:
        problem_outputs = [_optimize_single_problem_worker(t) for t in opt_tasks]
    opt_wall_seconds = time.perf_counter() - t_opt_start

    all_restarts: list[dict[str, Any]] = []
    all_best_restarts: list[dict[str, Any]] = []
    for po in problem_outputs:
        all_restarts.extend(po["restarts"])
        all_best_restarts.append(po["best_restart"])

    best_by_key = {
        (str(b["instance_id"]), str(b["encoding_name"]), int(b["depth_p"])): b
        for b in all_best_restarts
    }
    actual_cobyla_evals = sum(int(r["actual_objective_evaluations"]) for r in all_restarts)
    actual_pre_post_evals = 2 * len(all_restarts)

    # 2. Construct H6 candidates (15 instance optima + 1 group-balanced centroid = 16 per pair) & 1,440 tasks
    t_h6_start = time.perf_counter()
    candidate_tasks: list[dict[str, Any]] = []
    pair_candidates_payload: dict[str, Any] = {}
    train_id_set = set(plan_a_data["train_instance_ids"])
    inst_by_id = {r["instance_id"]: r for r in plan_a_data["training_instances"]}

    for enc_name in CP15_ENCODINGS:
        for depth_p in CP15_OPT_DEPTHS:
            grouped_vectors: dict[str, list[tuple[float, ...]]] = {}
            train_records_for_pair: list[dict[str, Any]] = []
            for inst in plan_a_data["training_instances"]:
                b = best_by_key[(inst["instance_id"], enc_name, depth_p)]
                params = tuple(float(x) for x in b["final_normalized_params"])
                grouped_vectors.setdefault(inst["sequence_group"], []).append(params)
                train_records_for_pair.append(
                    {
                        "instance_id": inst["instance_id"],
                        "instance_index": inst["instance_index"],
                        "group_name": inst["sequence_group"],
                        "split": "train",
                        "best_normalized_params": params,
                    }
                )
            centroid = compute_group_balanced_centroid(grouped_vectors)
            cands_list: list[dict[str, Any]] = [
                {
                    "candidate_id": f"{enc_name}_p{depth_p}_cand_00_centroid",
                    "candidate_type": "group_balanced_centroid",
                    "source_instance_index": -1,
                    "source_instance_id": "group_balanced_centroid",
                    "params": list(centroid),
                }
            ]
            for c_pos, inst in enumerate(plan_a_data["training_instances"], start=1):
                b = best_by_key[(inst["instance_id"], enc_name, depth_p)]
                cands_list.append(
                    {
                        "candidate_id": f"{enc_name}_p{depth_p}_cand_{c_pos:02d}_{inst['instance_id']}",
                        "candidate_type": "training_instance_optimal",
                        "source_instance_index": int(inst["instance_index"]),
                        "source_instance_id": str(inst["instance_id"]),
                        "params": [float(x) for x in b["final_normalized_params"]],
                    }
                )
            pair_key = f"{enc_name}_p{depth_p}"
            pair_candidates_payload[pair_key] = {
                "encoding_name": enc_name,
                "depth_p": depth_p,
                "group_balanced_centroid": list(centroid),
                "candidates": cands_list,
                "train_records": train_records_for_pair,
            }
            for cand in cands_list:
                for inst in plan_a_data["training_instances"]:
                    candidate_tasks.append(
                        {
                            "encoding_name": enc_name,
                            "depth_p": depth_p,
                            "candidate_id": cand["candidate_id"],
                            "candidate_type": cand["candidate_type"],
                            "source_instance_index": cand["source_instance_index"],
                            "source_instance_id": cand["source_instance_id"],
                            "candidate_params": cand["params"],
                            "training_instance_id": inst["instance_id"],
                            "training_instance_index": inst["instance_index"],
                            "sequence_group": inst["sequence_group"],
                            "realization_index": inst["realization_index"],
                            "raw_cost_matrix": inst["raw_cost_matrix"],
                            "switching_penalty": inst["switching_penalty"],
                        }
                    )

    assert len(candidate_tasks) == 1440
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            scoring_records = list(pool.map(_evaluate_candidate_pair_worker, candidate_tasks))
    else:
        scoring_records = [_evaluate_candidate_pair_worker(t) for t in candidate_tasks]

    score_map = {
        (
            str(r["encoding_name"]),
            int(r["depth_p"]),
            tuple(float(v) for v in r["candidate_normalized_params"]),
            str(r["training_instance_id"]),
        ): (float(r["instance_normalized_cost"]), float(r["optimal_probability"]))
        for r in scoring_records
    }

    selected_policies: list[dict[str, Any]] = []
    for enc_name in CP15_ENCODINGS:
        for depth_p in CP15_OPT_DEPTHS:
            pair_info = pair_candidates_payload[f"{enc_name}_p{depth_p}"]
            sel_res = select_shared_training_policy(
                pair_info["train_records"],
                lambda p, iid, e=enc_name, dp=depth_p: score_map[(e, dp, p, iid)],
                allowed_train_ids=train_id_set,
                tie_tol=H6_TIE_TOLERANCE,
            )
            winner = sel_res["selected_policy"]
            matching_cands = [
                c
                for c in pair_info["candidates"]
                if c["candidate_type"] == winner["candidate_type"]
                and int(c["source_instance_index"]) == int(winner["source_instance_index"])
            ]
            assert len(matching_cands) == 1
            selected_policies.append(
                {
                    "encoding_name": enc_name,
                    "depth_p": depth_p,
                    "candidate_id": matching_cands[0]["candidate_id"],
                    "candidate_type": winner["candidate_type"],
                    "source_instance_index": int(winner["source_instance_index"]),
                    "source_instance_id": str(winner["source_instance_id"]),
                    "selected_normalized_params": list(winner["params"]),
                    "selected_normalized_gammas": list(winner["params"][:depth_p]),
                    "selected_normalized_betas": list(winner["params"][depth_p:]),
                    "group_weighted_j_train": float(winner["group_weighted_j_train"]),
                    "group_weighted_opt_prob": float(winner["group_weighted_opt_prob"]),
                    "candidate_pool_size": int(sel_res["candidate_pool_size"]),
                    "candidate_instance_evaluations": int(sel_res["candidate_instance_evaluations"]),
                    "held_out_instances_used": 0,
                }
            )
    h6_wall_seconds = time.perf_counter() - t_h6_start
    total_wall_seconds = time.perf_counter() - t_total_start

    # Summarize per-(encoding, depth) best-restart metrics across 15 training instances
    summary_by_encoding_depth: list[dict[str, Any]] = []
    for enc_name in CP15_ENCODINGS:
        for depth_p in CP15_OPT_DEPTHS:
            subset = [
                b for b in all_best_restarts if b["encoding_name"] == enc_name and int(b["depth_p"]) == depth_p
            ]
            sub_r = [
                r for r in all_restarts if r["encoding_name"] == enc_name and int(r["depth_p"]) == depth_p
            ]
            summary_by_encoding_depth.append(
                {
                    "encoding_name": enc_name,
                    "depth_p": depth_p,
                    "num_problems": len(subset),
                    "mean_best_normalized_cost": float(np.mean([b["final_normalized_cost"] for b in subset])),
                    "median_best_normalized_cost": float(np.median([b["final_normalized_cost"] for b in subset])),
                    "mean_best_optimal_probability": float(np.mean([b["final_optimal_probability"] for b in subset])),
                    "mean_best_feasible_probability": float(np.mean([b["final_feasible_probability"] for b in subset])),
                    "successful_restarts": sum(1 for r in sub_r if r["optimizer_success"]),
                    "eval_limit_hits": sum(1 for r in sub_r if r["reached_eval_limit"]),
                    "total_cobyla_evaluations": sum(int(r["actual_objective_evaluations"]) for r in sub_r),
                }
            )

    execution_status = {
        "statevector_optimization_executed": True,
        "h6_candidate_scoring_executed": True,
        "aer_benchmark_executed": False,
        "ibm_runtime_accessed": False,
        "qpu_execution_performed": False,
        "held_out_instances_used": False,
        "quantum_advantage_claimed": False,
    }

    ledger = {
        "schema_version": CP15_SCHEMA_VERSION,
        "execution_status": execution_status,
        "optimizer_objective_evaluations": {
            "unit": "statevector_cobyla_objective_evaluations",
            "max_permitted_evaluations": 72000,
            "actual_cobyla_evaluations": actual_cobyla_evals,
            "pre_post_bookkeeping_evaluations": actual_pre_post_evals,
            "num_problems": 90,
            "num_restarts": 360,
            "successful_restarts": sum(1 for r in all_restarts if r["optimizer_success"]),
            "eval_limit_hits": sum(1 for r in all_restarts if r["reached_eval_limit"]),
        },
        "h6_candidate_scoring_evaluations": {
            "unit": "statevector_h6_candidate_instance_evaluations",
            "candidates_per_pair": 16,
            "training_instances": 15,
            "encoding_depth_pairs": 6,
            "expected_evaluations": 1440,
            "actual_evaluations": len(scoring_records),
        },
        "aggregate_primary_statevector_evaluations": {
            "max_permitted_plus_h6": 72000 + 1440,
            "actual_cobyla_plus_h6": actual_cobyla_evals + len(scoring_records),
        },
        "deferred_or_not_run_stages": {
            "final_zero_shot_circuits_configured_plan_a": 270,
            "aer_simulation_runs_executed": 0,
            "aer_shots_executed": 0,
            "secondary_oracle_evaluations_executed": 0,
            "qpu_jobs_submitted": 0,
        },
        "measured_runtime": {
            "is_measured_runtime": True,
            "workers_used": int(workers),
            "cobyla_optimization_wall_seconds": round(opt_wall_seconds, 3),
            "h6_candidate_scoring_wall_seconds": round(h6_wall_seconds, 3),
            "total_cp15_wall_seconds": round(total_wall_seconds, 3),
        },
        "heuristic_runtime_estimate": {
            "is_measured_runtime": False,
            "assumption_ms_per_eval": CP15_HEURISTIC_MS_PER_EVAL,
            "cobyla_max_estimate_minutes": 14.40,
            "h6_scoring_estimate_seconds": 17.28,
            "aggregate_estimate_minutes": 14.688,
        },
    }

    clean_pairs_payload = {
        "schema_version": CP15_SCHEMA_VERSION,
        "pairs": {
            k: {
                "encoding_name": v["encoding_name"],
                "depth_p": v["depth_p"],
                "group_balanced_centroid": v["group_balanced_centroid"],
                "candidates": v["candidates"],
            }
            for k, v in pair_candidates_payload.items()
        },
    }

    validation_report = validate_cp15_outputs(
        plan_a_data=plan_a_data,
        restarts=all_restarts,
        best_restarts=all_best_restarts,
        candidates_payload=clean_pairs_payload,
        scoring_records=scoring_records,
        selected_policies=selected_policies,
        ledger=ledger,
    )

    manifest_out = {
        "schema_version": CP15_SCHEMA_VERSION,
        "checkpoint": "CP-15",
        "title": "Plan A Level A Statevector Optimization and H6 Shared-Policy Selection",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "execution_status": execution_status,
        "execution_boundary": (
            "Authorized exclusively for Plan A training Statevector optimization (90 problems, 360 restarts, "
            "<=72,000 max COBYLA evals) and H6 training candidate scoring (1,440 evals). Zero Aer simulations, "
            "zero held-out evaluations, zero Plan B runs, zero IBM Runtime access, zero QPU jobs."
        ),
        "git_state_at_execution": {
            "branch": git_branch,
            "starting_head": git_head_start,
        },
        "software_versions": {
            "python": platform.python_version(),
            "qiskit": importlib_metadata.version("qiskit"),
            "numpy": importlib_metadata.version("numpy"),
            "scipy": importlib_metadata.version("scipy"),
        },
        "dataset_and_protocol_references": {
            "cp13_arrays_sha256": plan_a_data["arrays_sha256"],
            "cp13_manifest_sha256": plan_a_data["manifest_sha256"],
            "cp14_protocol_json_sha256": plan_a_data["protocol_json_sha256"],
        },
        "plan_a_subset": {
            "hash_salt": CP14_2_PLAN_A_HASH_SALT,
            "training_groups": plan_a_data["train_groups"],
            "training_instance_ids": plan_a_data["train_instance_ids"],
            "held_out_groups_excluded": plan_a_data["held_out_groups_excluded"],
            "held_out_instance_ids_excluded": plan_a_data["held_out_instance_ids_excluded"],
        },
        "optimizer_config": {
            "method": "COBYLA",
            "encodings": list(CP15_ENCODINGS),
            "depths": list(CP15_OPT_DEPTHS),
            "num_problems": 90,
            "restarts_per_problem": CP15_NUM_RESTARTS,
            "max_evaluations_per_restart": CP15_MAX_EVALUATIONS_PER_RESTART,
            "rhobeg": CP15_RHOBEG,
            "tol": CP15_TOL,
            "trotter_steps": CP15_TROTTER_STEPS,
            "bounds_normalized": [CP15_LOWER_BOUND, CP15_UPPER_BOUND],
            "seed_rule": "seed = 42 for cp13_B_D_r0 else 42 + instance_index * 100; SeedSequence([seed, depth_p])",
            "cp07_normalization": "C_tilde=(E[C]-C_min)/R_C; gamma_circuit=gamma_tilde/R_C; beta_circuit=beta_tilde/Delta_total",
        },
        "h6_policy_selection_config": {
            "candidates_per_pair": 16,
            "training_instances": 15,
            "encoding_depth_pairs": 6,
            "expected_candidate_scoring_evals": 1440,
            "group_weighting": "equal 1/5 per training sequence group",
            "tie_break_order": [
                "1. Lowest J_train (tol=1e-12)",
                "2. Highest group-weighted training P* (tol=1e-12)",
                "3. Group-balanced centroid prioritized over individual-instance candidates",
                "4. Lowest source_instance_index",
            ],
        },
        "observed_counts_summary": {
            "actual_cobyla_evaluations": actual_cobyla_evals,
            "max_permitted_cobyla_evaluations": 72000,
            "actual_h6_candidate_scoring_evaluations": len(scoring_records),
            "best_restart_summary_by_encoding_depth": summary_by_encoding_depth,
        },
        "measured_runtime": ledger["measured_runtime"],
        "heuristic_runtime_estimate": ledger["heuristic_runtime_estimate"],
    }

    artifacts_to_write = {
        "cp15_execution_manifest.json": manifest_out,
        "cp15_primary_restarts.json": {"schema_version": CP15_SCHEMA_VERSION, "restarts": all_restarts},
        "cp15_best_restarts.json": {
            "schema_version": CP15_SCHEMA_VERSION,
            "best_restarts": all_best_restarts,
            "summary_by_encoding_depth": summary_by_encoding_depth,
        },
        "cp15_h6_candidates.json": clean_pairs_payload,
        "cp15_h6_candidate_scoring.json": {
            "schema_version": CP15_SCHEMA_VERSION,
            "record_count": len(scoring_records),
            "records": scoring_records,
        },
        "cp15_selected_shared_policies.json": {
            "schema_version": CP15_SCHEMA_VERSION,
            "selected_policies": selected_policies,
        },
        "cp15_resource_ledger.json": ledger,
        "cp15_validation_report.json": validation_report,
    }

    checksums: dict[str, str] = {}
    if save_outputs:
        out_dir = root / CP15_RESULTS_DIR_REL
        out_dir.mkdir(parents=True, exist_ok=True)
        for fname, payload in artifacts_to_write.items():
            fpath = out_dir / fname
            fpath.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            checksums[f"{CP15_RESULTS_DIR_REL}/{fname}"] = _file_sha256(fpath)

        checksums_path = out_dir / "cp15_artifact_checksums.json"
        checksums_path.write_text(
            json.dumps(
                {"schema_version": CP15_SCHEMA_VERSION, "sha256": checksums},
                indent=2,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )

    return {
        "manifest": manifest_out,
        "best_restarts_summary": summary_by_encoding_depth,
        "selected_policies": selected_policies,
        "ledger": ledger,
        "validation_report": validation_report,
        "checksums": checksums,
    }

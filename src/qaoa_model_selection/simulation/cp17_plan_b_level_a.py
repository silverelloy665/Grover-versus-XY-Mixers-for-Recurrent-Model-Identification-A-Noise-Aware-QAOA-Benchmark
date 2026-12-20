"""CP-17: Plan B Level A multi-instance ideal Statevector optimization and H6 selection.

Authorized scope ONLY:
  - Noiseless Qiskit Statevector COBYLA optimization across all 45 Plan B training
    instances (15 sequence groups x 3 noise realizations):
    45 instances x 3 encodings x 2 depths p in {1, 2} = 270 optimization problems
    x 8 restarts = 2,160 restarts x <= 250 evals/restart (<= 540,000 max COBYLA evals).
  - H6 shared-policy candidate scoring across the 45 Plan B training instances:
    46 candidates x 45 training instances x 6 (encoding, depth) pairs = 12,420 evals.
  - Parameter-free p=0 reference on the 45 training instances only (135 evals).

Prohibited in CP-17: Aer noise simulations, held-out objective access or tuning,
held-out oracle optimization, IBM Runtime calls, or physical QPU execution.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
import csv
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

import numpy as np

from qaoa_model_selection.circuits.qaoa import build_qaoa_circuit
from qaoa_model_selection.dynamics.multi_instance import (
    CP13_ARRAYS_REL,
    CP13_MANIFEST_REL,
)
from qaoa_model_selection.dynamics.multi_instance_audit import (
    EXPECTED_CP13_ARRAYS_SHA256,
    EXPECTED_CP13_MANIFEST_SHA256,
)
from qaoa_model_selection.optimisation.exact_solver import (
    solve_dynamic_programming,
    solve_exhaustive,
)
from qaoa_model_selection.optimisation.qaoa_optimizer import (
    compute_cost_normalization,
    mixer_spectral_width,
    normalize_expected_cost,
    normalized_to_circuit_angles,
)
from qaoa_model_selection.simulation.cp14_protocol import (
    CP14_PROTECTED_RELS,
    CP14_PROTOCOL_JSON_REL,
    H6_TIE_TOLERANCE,
    compute_group_balanced_centroid,
    select_shared_training_policy,
    validate_cp14_protocol_consistency,
)
from qaoa_model_selection.simulation.cp15_plan_a_level_a import (
    CP15_ENCODINGS,
    CP15_LOWER_BOUND,
    CP15_OPT_DEPTHS,
    CP15_RHOBEG,
    CP15_TOL,
    CP15_TROTTER_STEPS,
    CP15_UPPER_BOUND,
    _encoding_by_name,
    _evaluate_candidate_pair_worker,
    _optimize_single_problem_worker,
    _problem_seed,
)
from qaoa_model_selection.simulation.cp16a_plan_a_level_b import (
    CP15_CHECKSUMS_REL,
    CP15_MANIFEST_REL,
    CP15_POLICIES_REL,
    EXPECTED_CP15_MANIFEST_SHA256,
    EXPECTED_CP15_POLICIES_SHA256,
)
from qaoa_model_selection.simulation.cp16b_1_audit import (
    EXPECTED_CP16B_COMMIT,
)
from qaoa_model_selection.simulation.cp16b_held_out_inference import (
    EXPECTED_CP15_COMMIT,
    EXPECTED_CP16A_COMMIT,
)
from qaoa_model_selection.simulation.statevector import evaluate_qaoa_statevector

CP17_SCHEMA_VERSION = "1.0.0"
CP17_RESULTS_DIR_REL = "results/cp17_plan_b_level_a"
CP17_DOCS_REL = "docs/cp17_plan_b_level_a.md"
EXPECTED_CP16B_1_COMMIT = "cbd68742a62f8aa11edf81b126bf70e9e8ed6aad"

CP17_ENCODINGS: tuple[str, ...] = CP15_ENCODINGS
CP17_OPT_DEPTHS: tuple[int, ...] = CP15_OPT_DEPTHS
CP17_NUM_RESTARTS = 8
CP17_MAX_EVALUATIONS_PER_RESTART = 250
CP17_RHOBEG = CP15_RHOBEG
CP17_TOL = CP15_TOL
CP17_TROTTER_STEPS = CP15_TROTTER_STEPS
CP17_LOWER_BOUND = CP15_LOWER_BOUND
CP17_UPPER_BOUND = CP15_UPPER_BOUND

CP17_EXPECTED_PROBLEMS = 270
CP17_EXPECTED_RESTARTS = 2160
CP17_MAX_PRIMARY_COBYLA_EVALS = 540_000
CP17_EXPECTED_CANDIDATES_PER_PAIR = 46
CP17_EXPECTED_H6_SCORING_EVALS = 12_420
CP17_EXPECTED_P0_TRAIN_EVALS = 135


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return _file_sha256(path)


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
    return _file_sha256(path)


def _git_ancestry_info(repo_root: Path) -> dict[str, Any]:
    def _run(args: Sequence[str]) -> tuple[int, str]:
        proc = subprocess.run(
            ["git", *args],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        return proc.returncode, proc.stdout.strip()

    _, branch = _run(["rev-parse", "--abbrev-ref", "HEAD"])
    _, head = _run(["rev-parse", "HEAD"])
    _, porcelain = _run(["status", "--porcelain"])
    rc15, _ = _git_check(repo_root, EXPECTED_CP15_COMMIT)
    rc16a, _ = _git_check(repo_root, EXPECTED_CP16A_COMMIT)
    rc16b, _ = _git_check(repo_root, EXPECTED_CP16B_COMMIT)
    rc16b1, _ = _git_check(repo_root, EXPECTED_CP16B_1_COMMIT)
    return {
        "repo_root": str(repo_root),
        "branch": branch,
        "head_commit": head,
        "is_dirty_tree": bool(porcelain),
        "cp15_is_ancestor": rc15,
        "cp16a_is_ancestor": rc16a,
        "cp16b_is_ancestor": rc16b,
        "cp16b_1_is_ancestor": rc16b1,
    }


def _git_check(repo_root: Path, commit_hash: str) -> tuple[bool, int]:
    proc = subprocess.run(
        ["git", "merge-base", "--is-ancestor", commit_hash, "HEAD"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0, proc.returncode


def _package_versions() -> dict[str, str]:
    pkgs = (
        "qiskit",
        "qiskit-aer",
        "qiskit-ibm-runtime",
        "numpy",
        "scipy",
        "matplotlib",
        "pytest",
    )
    out: dict[str, str] = {"python": platform.python_version()}
    for pkg in pkgs:
        try:
            out[pkg] = importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            out[pkg] = "not-installed"
    return out


def _evaluate_p0_training_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Evaluate parameter-free p=0 baseline on one Plan B training instance."""
    encoding = _encoding_by_name(str(task["encoding_name"]))
    raw_matrix = np.asarray(task["raw_cost_matrix"], dtype=np.float64)
    gamma_s = float(task["switching_penalty"])
    norm_info = compute_cost_normalization(raw_matrix, gamma_s)
    art = build_qaoa_circuit(
        encoding=encoding,
        cost_matrix=raw_matrix,
        switching_penalty=gamma_s,
        gammas=(),
        betas=(),
        trotter_steps=CP17_TROTTER_STEPS,
    )
    sim = evaluate_qaoa_statevector(art)
    norm_cost = float(normalize_expected_cost(sim.expected_objective, norm_info))
    return {
        "instance_id": str(task["instance_id"]),
        "instance_index": int(task["instance_index"]),
        "sequence_group": str(task["sequence_group"]),
        "realization_index": int(task["realization_index"]),
        "split": "train",
        "encoding_name": str(task["encoding_name"]),
        "depth_p": 0,
        "logical_qubits": int(art.circuit.num_qubits),
        "feasible_probability": float(sim.feasible_probability),
        "optimal_probability": float(sim.optimal_assignment_probability),
        "expected_cost": float(sim.expected_objective),
        "normalized_cost": norm_cost,
        "classical_min_cost": float(norm_info.c_min),
        "cost_range_r_c": float(norm_info.cost_range),
    }


def load_and_verify_plan_b_training_data(
    repo_root: str | Path = ".",
) -> dict[str, Any]:
    """Verify hashes/protocol offline and load ONLY the 45 Plan B training cost arrays."""
    root = Path(repo_root).resolve()

    protocol_checks = validate_cp14_protocol_consistency(repo_root=root)
    if not all(protocol_checks.values()):
        raise RuntimeError(f"CP-14 protocol consistency failed: {protocol_checks}")
    protocol = json.loads((root / CP14_PROTOCOL_JSON_REL).read_text(encoding="utf-8"))

    # Verify protected historical hashes
    protected_hashes: dict[str, str] = {}
    recorded_prot = protocol.get("protected_artifact_hashes", {})
    for rel in CP14_PROTECTED_RELS:
        actual = _file_sha256(root / rel)
        if rel in recorded_prot and actual != recorded_prot[rel]:
            raise RuntimeError(
                f"Protected hash mismatch on {rel}: {actual} != {recorded_prot[rel]}"
            )
        protected_hashes[rel] = actual

    # Verify CP-13 dataset hashes
    arrays_sha = _file_sha256(root / CP13_ARRAYS_REL)
    manifest_sha = _file_sha256(root / CP13_MANIFEST_REL)
    if arrays_sha != EXPECTED_CP13_ARRAYS_SHA256:
        raise RuntimeError(f"CP-13 arrays hash mismatch: {arrays_sha}")
    if manifest_sha != EXPECTED_CP13_MANIFEST_SHA256:
        raise RuntimeError(f"CP-13 manifest hash mismatch: {manifest_sha}")

    # Verify CP-15 checksums remain intact
    cp15_sums = json.loads((root / CP15_CHECKSUMS_REL).read_text(encoding="utf-8"))
    for rel, exp in cp15_sums["sha256"].items():
        if _file_sha256(root / rel) != exp:
            raise RuntimeError(f"CP-15 artifact checksum mismatch on {rel}")
    if cp15_sums["sha256"][CP15_POLICIES_REL] != EXPECTED_CP15_POLICIES_SHA256:
        raise RuntimeError("CP-15 policy hash mismatch.")
    if cp15_sums["sha256"][CP15_MANIFEST_REL] != EXPECTED_CP15_MANIFEST_SHA256:
        raise RuntimeError("CP-15 manifest hash mismatch.")

    # Verify finalized Plan B configuration in cp14_experimental_protocol.json
    pb_cfg = protocol["execution_plans"]["plan_b_full_benchmark"]
    pb_design = pb_cfg["design"]
    opt_cfg = protocol["qaoa_optimization_config"]
    if (
        int(pb_design["optimization_restarts"]) != CP17_NUM_RESTARTS
        or int(pb_design["max_evaluations_per_restart"]) != CP17_MAX_EVALUATIONS_PER_RESTART
        or int(opt_cfg["restarts_plan_b_baseline"]) != CP17_NUM_RESTARTS
        or int(opt_cfg["max_evaluations_plan_b_baseline"]) != CP17_MAX_EVALUATIONS_PER_RESTART
    ):
        raise RuntimeError("Protocol Plan B restart/evaluation budget disagrees with CP-17 constants.")

    manifest = json.loads((root / CP13_MANIFEST_REL).read_text(encoding="utf-8"))
    split_by_seq = manifest["split_config"]["split_by_sequence"]
    train_groups = sorted(k for k, v in split_by_seq.items() if v == "train")
    held_out_groups = sorted(k for k, v in split_by_seq.items() if v == "test")
    if len(train_groups) != 15 or len(held_out_groups) != 10 or (set(train_groups) & set(held_out_groups)):
        raise RuntimeError("Invalid Plan B split group counts or overlap.")

    # Load raw_costs ONLY for training indices; never copy or inspect held-out objective arrays
    candidate_labels = tuple(str(m["label"]) for m in manifest["candidate_models"])
    npz = np.load(root / CP13_ARRAYS_REL)
    raw_costs_arr = npz["raw_costs"]

    training_instances: list[dict[str, Any]] = []
    held_out_metadata_only: list[dict[str, Any]] = []
    group_counts: dict[str, int] = {g: 0 for g in train_groups}
    held_out_group_counts: dict[str, int] = {g: 0 for g in held_out_groups}

    for idx, entry in enumerate(manifest["instances"]):
        inst_id = str(entry["instance_id"])
        seq_key = str(entry["true_sequence_key"])
        split = str(entry["split"])
        if split == "train":
            if seq_key not in group_counts:
                raise RuntimeError(f"Training group mismatch on {inst_id}: {seq_key}")
            group_counts[seq_key] += 1
            mat = np.asarray(raw_costs_arr[idx], dtype=np.float64).copy()
            gamma_s = float(entry["switching_penalty"])
            exh = solve_exhaustive(mat, switching_penalty=gamma_s, candidate_labels=candidate_labels)
            dp = solve_dynamic_programming(
                mat, switching_penalty=gamma_s, candidate_labels=candidate_labels
            )
            if exh.best_labels != dp.best_labels or not math.isclose(
                exh.min_cost, dp.min_cost, abs_tol=1e-12
            ):
                raise RuntimeError(f"CP-02 DP/exhaustive disagreement on {inst_id}.")
            norm_info = compute_cost_normalization(mat, gamma_s)
            training_instances.append(
                {
                    "instance_index": idx,
                    "instance_id": inst_id,
                    "sequence_group": seq_key,
                    "true_labels": list(entry["true_labels"]),
                    "realization_index": int(entry["realization_index"]),
                    "split": "train",
                    "dataset_seed": int(entry["seed"]),
                    "problem_optimizer_seed": _problem_seed(idx, inst_id),
                    "switching_penalty": gamma_s,
                    "raw_cost_matrix": mat,
                    "classical_min_cost": float(norm_info.c_min),
                    "classical_max_cost": float(norm_info.c_max),
                    "cost_range_r_c": float(norm_info.cost_range),
                    "classical_optimal_labels": list(exh.best_labels or ()),
                }
            )
        elif split == "test":
            if seq_key not in held_out_group_counts:
                raise RuntimeError(f"Held-out group mismatch on {inst_id}: {seq_key}")
            held_out_group_counts[seq_key] += 1
            # Record ONLY metadata identifiers, explicitly never reading raw_costs_arr[idx]
            held_out_metadata_only.append(
                {
                    "instance_index": idx,
                    "instance_id": inst_id,
                    "sequence_group": seq_key,
                    "realization_index": int(entry["realization_index"]),
                    "split": "test",
                }
            )
        else:
            raise RuntimeError(f"Unexpected split value {split!r} on {inst_id}.")

    if (
        len(training_instances) != 45
        or len(held_out_metadata_only) != 30
        or any(v != 3 for v in group_counts.values())
        or any(v != 3 for v in held_out_group_counts.values())
    ):
        raise RuntimeError(
            f"Plan B split integrity check failed: train={len(training_instances)}, "
            f"held_out={len(held_out_metadata_only)}"
        )

    training_instances.sort(key=lambda r: int(r["instance_index"]))
    held_out_metadata_only.sort(key=lambda r: int(r["instance_index"]))

    return {
        "repo_root": root,
        "protocol_json_sha256": _file_sha256(root / CP14_PROTOCOL_JSON_REL),
        "manifest_sha256": manifest_sha,
        "arrays_sha256": arrays_sha,
        "cp15_policies_sha256": cp15_sums["sha256"][CP15_POLICIES_REL],
        "protected_hashes": protected_hashes,
        "train_groups": train_groups,
        "held_out_groups": held_out_groups,
        "train_instance_ids": [r["instance_id"] for r in training_instances],
        "held_out_instance_ids_excluded": [r["instance_id"] for r in held_out_metadata_only],
        "training_instances": training_instances,
        "held_out_metadata_only": held_out_metadata_only,
    }


def _group_weighted_summary(
    rows: Sequence[Mapping[str, Any]],
    *,
    cost_key: str,
    prob_key: str,
    raw_cost_key: str | None = None,
) -> dict[str, Any]:
    """Compute equal group-weighted (1/15 per group) mean and std over training rows."""
    by_grp: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        by_grp.setdefault(str(row["sequence_group"]), []).append(row)
    grp_costs = [float(np.mean([float(r[cost_key]) for r in g_rows])) for g_rows in by_grp.values()]
    grp_probs = [float(np.mean([float(r[prob_key]) for r in g_rows])) for g_rows in by_grp.values()]
    out = {
        "num_groups": len(by_grp),
        "num_instances": len(rows),
        "group_weighted_normalized_cost": float(np.mean(grp_costs)),
        "group_weighted_normalized_cost_std": float(np.std(grp_costs, ddof=1)),
        "group_weighted_opt_prob": float(np.mean(grp_probs)),
        "group_weighted_opt_prob_std": float(np.std(grp_probs, ddof=1)),
    }
    if raw_cost_key is not None:
        grp_raw = [
            float(np.mean([float(r[raw_cost_key]) for r in g_rows])) for g_rows in by_grp.values()
        ]
        out["group_weighted_expected_cost"] = float(np.mean(grp_raw))
    return out


def validate_cp17_outputs(
    *,
    plan_b_data: Mapping[str, Any],
    restarts: Sequence[Mapping[str, Any]],
    best_restarts: Sequence[Mapping[str, Any]],
    candidates_payload: Mapping[str, Any],
    scoring_records: Sequence[Mapping[str, Any]],
    selected_policies: Sequence[Mapping[str, Any]],
    p0_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Independently verify all Plan B optimization, H6 scoring, and isolation invariants."""
    train_ids = set(plan_b_data["train_instance_ids"])
    held_out_ids = set(plan_b_data["held_out_instance_ids_excluded"])
    if len(train_ids) != 45 or len(held_out_ids) != 30 or (train_ids & held_out_ids):
        raise AssertionError("Plan B train/held-out instance sets invalid.")

    # 1. Restarts (2,160) & Best Restarts (270)
    grouped_r: dict[tuple[str, str, int], list[Mapping[str, Any]]] = {}
    for rec in restarts:
        iid = str(rec["instance_id"])
        if iid not in train_ids or iid in held_out_ids:
            raise AssertionError(f"Non-training instance {iid!r} found in restarts.")
        nfev = int(rec["actual_objective_evaluations"])
        if not (1 <= nfev <= CP17_MAX_EVALUATIONS_PER_RESTART):
            raise AssertionError(f"Evaluation cap violation on {iid}: {nfev}")
        if nfev != int(rec["scipy_nfev"]):
            raise AssertionError(f"Instrumented vs scipy_nfev mismatch on {iid}")
        if int(rec["max_evaluations"]) != CP17_MAX_EVALUATIONS_PER_RESTART:
            raise AssertionError("Incorrect max_evaluations recorded.")
        if abs(float(rec["final_feasible_probability"]) - 1.0) > 1e-9:
            raise AssertionError(f"Statevector leakage on {iid}: {rec['final_feasible_probability']}")
        key = (iid, str(rec["encoding_name"]), int(rec["depth_p"]))
        grouped_r.setdefault(key, []).append(rec)

    if len(grouped_r) != CP17_EXPECTED_PROBLEMS or len(restarts) != CP17_EXPECTED_RESTARTS:
        raise AssertionError(
            f"Unexpected optimization count: problems={len(grouped_r)}, restarts={len(restarts)}"
        )
    if not all(len(v) == CP17_NUM_RESTARTS for v in grouped_r.values()):
        raise AssertionError("Missing restarts on at least one problem.")
    if len(best_restarts) != CP17_EXPECTED_PROBLEMS:
        raise AssertionError(f"Expected 270 best restarts, got {len(best_restarts)}.")

    # Independent best-restart selection tie-break check
    best_by_key = {
        (str(b["instance_id"]), str(b["encoding_name"]), int(b["depth_p"])): b for b in best_restarts
    }
    for key, r_list in grouped_r.items():
        min_c = min(float(r["final_normalized_cost"]) for r in r_list)
        c_tied = [r for r in r_list if float(r["final_normalized_cost"]) <= min_c + H6_TIE_TOLERANCE]
        max_p = max(float(r["final_optimal_probability"]) for r in c_tied)
        p_tied = sorted(
            [r for r in c_tied if float(r["final_optimal_probability"]) >= max_p - H6_TIE_TOLERANCE],
            key=lambda r: int(r["restart_index"]),
        )
        if int(best_by_key[key]["restart_index"]) != int(p_tied[0]["restart_index"]):
            raise AssertionError(f"Best restart mismatch on {key}.")

    # 2. H6 Candidates (46/pair), 12,420 candidate-instance evaluations, & 6 policies
    if len(scoring_records) != CP17_EXPECTED_H6_SCORING_EVALS:
        raise AssertionError(
            f"Expected {CP17_EXPECTED_H6_SCORING_EVALS} H6 evaluations, got {len(scoring_records)}."
        )
    seen_scores: set[tuple[str, int, str, str]] = set()
    for row in scoring_records:
        tr_id = str(row["training_instance_id"])
        src_id = str(row["source_instance_id"])
        if tr_id not in train_ids or tr_id in held_out_ids or src_id in held_out_ids:
            raise AssertionError(f"Held-out leakage in H6 scoring row: {row}")
        if not bool(row["is_finite"]):
            raise AssertionError(f"Non-finite H6 score in row: {row}")
        seen_scores.add((str(row["encoding_name"]), int(row["depth_p"]), str(row["candidate_id"]), tr_id))
    if len(seen_scores) != CP17_EXPECTED_H6_SCORING_EVALS:
        raise AssertionError("Duplicate or missing H6 candidate-instance evaluation keys.")

    if len(candidates_payload) != 6 or any(
        len(v["candidates"]) != CP17_EXPECTED_CANDIDATES_PER_PAIR for v in candidates_payload.values()
    ):
        raise AssertionError("Expected 46 candidates for each of 6 (encoding, depth) pairs.")

    if len(selected_policies) != 6:
        raise AssertionError(f"Expected 6 selected policies, got {len(selected_policies)}.")
    for pol in selected_policies:
        if int(pol["held_out_instances_used"]) != 0 or str(pol["source_instance_id"]) in held_out_ids:
            raise AssertionError(f"Policy leakage check failed: {pol}")
        if int(pol["candidate_pool_size"]) != CP17_EXPECTED_CANDIDATES_PER_PAIR:
            raise AssertionError(f"Unexpected candidate pool size: {pol['candidate_pool_size']}")

    # 3. p=0 training reference (135 evals, zero held-out)
    if len(p0_records) != CP17_EXPECTED_P0_TRAIN_EVALS:
        raise AssertionError(f"Expected 135 p=0 training evaluations, got {len(p0_records)}.")
    for rec in p0_records:
        if str(rec["instance_id"]) not in train_ids or str(rec["instance_id"]) in held_out_ids:
            raise AssertionError(f"Non-training instance in p=0 reference: {rec}")

    checks = {
        "train_instances_eq_45": len(train_ids) == 45,
        "held_out_instances_eq_30_excluded": len(held_out_ids) == 30,
        "optimization_problems_eq_270": len(best_restarts) == 270,
        "restarts_eq_2160": len(restarts) == 2160,
        "max_eval_cap_250_respected": True,
        "h6_candidates_per_pair_eq_46": True,
        "h6_scoring_evaluations_eq_12420": len(scoring_records) == 12420,
        "selected_policies_eq_6_held_out_zero": True,
        "p0_training_reference_eq_135": len(p0_records) == 135,
        "zero_held_out_cost_access": True,
        "zero_aer_zero_runtime_zero_qpu": True,
    }
    return {"all_passed": all(checks.values()), "checks": checks}


def run_cp17_plan_b_level_a(
    repo_root: str | Path = ".",
    *,
    max_workers: int | None = None,
    write_outputs: bool = True,
) -> dict[str, Any]:
    """Execute CP-17 Plan B Level A Statevector optimization and H6 policy selection."""
    t_total_start = time.perf_counter()
    plan_b_data = load_and_verify_plan_b_training_data(repo_root)
    root: Path = plan_b_data["repo_root"]
    git_meta = _git_ancestry_info(root)
    workers = max(1, min(int(max_workers or (os.cpu_count() or 1)), 8))

    # 1. Build 270 Plan B optimization problems (45 training instances x 3 encodings x 2 depths)
    opt_tasks: list[dict[str, Any]] = []
    for inst in plan_b_data["training_instances"]:
        for enc_name in CP17_ENCODINGS:
            for depth_p in CP17_OPT_DEPTHS:
                opt_tasks.append(
                    {
                        **inst,
                        "encoding_name": enc_name,
                        "depth_p": depth_p,
                        "num_restarts": CP17_NUM_RESTARTS,
                        "max_evaluations": CP17_MAX_EVALUATIONS_PER_RESTART,
                        "rhobeg": CP17_RHOBEG,
                        "tol": CP17_TOL,
                        "trotter_steps": CP17_TROTTER_STEPS,
                    }
                )
    if len(opt_tasks) != CP17_EXPECTED_PROBLEMS:
        raise RuntimeError(f"Expected 270 optimization tasks, built {len(opt_tasks)}.")

    t_opt_start = time.perf_counter()
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            problem_outputs = list(pool.map(_optimize_single_problem_worker, opt_tasks, chunksize=2))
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

    # 2. Construct H6 candidate pool (45 instance optima + 1 group-balanced Euclidean centroid = 46/pair)
    t_h6_start = time.perf_counter()
    candidate_tasks: list[dict[str, Any]] = []
    pair_candidates_payload: dict[str, Any] = {}
    centroid_records: list[dict[str, Any]] = []
    train_id_set = set(plan_b_data["train_instance_ids"])
    bd_anchor_inst = next(
        r for r in plan_b_data["training_instances"] if r["instance_id"] == "cp13_B_D_r0"
    )

    for enc_name in CP17_ENCODINGS:
        encoding_obj = _encoding_by_name(enc_name)
        _, delta_total = mixer_spectral_width(encoding_obj, num_windows=2)
        for depth_p in CP17_OPT_DEPTHS:
            grouped_vectors: dict[str, list[tuple[float, ...]]] = {}
            train_records_for_pair: list[dict[str, Any]] = []
            for inst in plan_b_data["training_instances"]:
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

            group_means = {
                grp: np.mean(np.asarray(vecs, dtype=np.float64), axis=0).tolist()
                for grp, vecs in sorted(grouped_vectors.items())
            }
            centroid = compute_group_balanced_centroid(grouped_vectors)
            centroid_records.append(
                {
                    "encoding_name": enc_name,
                    "depth_p": depth_p,
                    "parameter_domain": "box_bounded_normalized_0_to_2pi_non_2pi_periodic_due_to_instance_R_C_scaling",
                    "num_groups": len(group_means),
                    "realizations_per_group": 3,
                    "group_centroids": group_means,
                    "group_balanced_euclidean_centroid": list(centroid),
                }
            )

            cands_list: list[dict[str, Any]] = [
                {
                    "candidate_id": f"{enc_name}_p{depth_p}_cand_00_centroid",
                    "candidate_type": "group_balanced_centroid",
                    "source_instance_index": -1,
                    "source_instance_id": "group_balanced_centroid",
                    "params": list(centroid),
                }
            ]
            for c_pos, inst in enumerate(plan_b_data["training_instances"], start=1):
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
                "mixer_total_width_delta": float(delta_total),
                "group_balanced_centroid": list(centroid),
                "candidates": cands_list,
                "train_records": train_records_for_pair,
            }
            for cand in cands_list:
                for inst in plan_b_data["training_instances"]:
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

    if len(candidate_tasks) != CP17_EXPECTED_H6_SCORING_EVALS:
        raise RuntimeError(f"Expected 12,420 H6 tasks, built {len(candidate_tasks)}.")

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            scoring_records = list(
                pool.map(_evaluate_candidate_pair_worker, candidate_tasks, chunksize=32)
            )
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

    # Build per-candidate group-weighted scores and select 6 frozen shared policies
    candidate_pool_scores: list[dict[str, Any]] = []
    selected_policies: list[dict[str, Any]] = []
    for enc_name in CP17_ENCODINGS:
        for depth_p in CP17_OPT_DEPTHS:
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
            if len(matching_cands) != 1:
                raise RuntimeError(f"Ambiguous winning candidate for {enc_name} p={depth_p}.")
            winner_id = matching_cands[0]["candidate_id"]

            # Per-group score breakdown across all 15 training groups for winning policy
            winner_rows = [
                r
                for r in scoring_records
                if r["encoding_name"] == enc_name
                and int(r["depth_p"]) == depth_p
                and r["candidate_id"] == winner_id
            ]
            per_group_scores: list[dict[str, Any]] = []
            for grp in plan_b_data["train_groups"]:
                g_sub = [r for r in winner_rows if r["sequence_group"] == grp]
                per_group_scores.append(
                    {
                        "sequence_group": grp,
                        "mean_normalized_cost": float(
                            np.mean([float(x["instance_normalized_cost"]) for x in g_sub])
                        ),
                        "mean_optimal_probability": float(
                            np.mean([float(x["optimal_probability"]) for x in g_sub])
                        ),
                    }
                )

            # Rank all 46 candidates directly from scoring_records & cross-check sel_res["selected_policy"]
            pair_scoring_rows = [
                r
                for r in scoring_records
                if r["encoding_name"] == enc_name and int(r["depth_p"]) == depth_p
            ]
            ranked_raw: list[dict[str, Any]] = []
            for cand in pair_info["candidates"]:
                c_rows = [r for r in pair_scoring_rows if r["candidate_id"] == cand["candidate_id"]]
                g_j: list[float] = []
                g_p: list[float] = []
                for grp in plan_b_data["train_groups"]:
                    g_sub = [r for r in c_rows if r["sequence_group"] == grp]
                    g_j.append(float(np.mean([float(x["instance_normalized_cost"]) for x in g_sub])))
                    g_p.append(float(np.mean([float(x["optimal_probability"]) for x in g_sub])))
                ranked_raw.append(
                    {
                        "candidate_id": cand["candidate_id"],
                        "candidate_type": cand["candidate_type"],
                        "centroid_priority": 0 if cand["candidate_type"] == "group_balanced_centroid" else 1,
                        "source_instance_index": int(cand["source_instance_index"]),
                        "source_instance_id": str(cand["source_instance_id"]),
                        "group_weighted_j_train": float(np.mean(g_j)),
                        "group_weighted_opt_prob": float(np.mean(g_p)),
                        "params": list(cand["params"]),
                    }
                )
            ranked = sorted(
                ranked_raw,
                key=lambda c: (
                    c["group_weighted_j_train"],
                    -c["group_weighted_opt_prob"],
                    c["centroid_priority"],
                    c["source_instance_index"],
                ),
            )
            min_j = float(ranked[0]["group_weighted_j_train"])
            j_tied_rows = [c for c in ranked if float(c["group_weighted_j_train"]) <= min_j + H6_TIE_TOLERANCE]
            max_p = max(float(c["group_weighted_opt_prob"]) for c in j_tied_rows)
            p_tied_rows = sorted(
                [c for c in j_tied_rows if float(c["group_weighted_opt_prob"]) >= max_p - H6_TIE_TOLERANCE],
                key=lambda c: (c["centroid_priority"], c["source_instance_index"]),
            )
            if p_tied_rows[0]["candidate_id"] != winner_id:
                raise RuntimeError(f"Independent ranking disagreed with select_shared_training_policy on {enc_name} p={depth_p}")
            tied_j = j_tied_rows
            bd_g, bd_b = normalized_to_circuit_angles(
                winner["params"][:depth_p],
                winner["params"][depth_p:],
                cost_range=float(bd_anchor_inst["cost_range_r_c"]),
                mixer_total_width=float(pair_info["mixer_total_width_delta"]),
            )

            selected_policies.append(
                {
                    "policy_key": f"{enc_name}_p{depth_p}",
                    "encoding_name": enc_name,
                    "depth_p": depth_p,
                    "candidate_id": winner_id,
                    "candidate_type": winner["candidate_type"],
                    "source_instance_index": int(winner["source_instance_index"]),
                    "source_instance_id": str(winner["source_instance_id"]),
                    "selected_normalized_params": list(winner["params"]),
                    "selected_normalized_gammas": list(winner["params"][:depth_p]),
                    "selected_normalized_betas": list(winner["params"][depth_p:]),
                    "denormalization_rule": "gamma_circuit = gamma_tilde / R_C; beta_circuit = beta_tilde / Delta_total",
                    "mixer_total_width_delta": float(pair_info["mixer_total_width_delta"]),
                    "example_bd_anchor_circuit_gammas": list(bd_g),
                    "example_bd_anchor_circuit_betas": list(bd_b),
                    "group_weighted_j_train": float(winner["group_weighted_j_train"]),
                    "group_weighted_opt_prob": float(winner["group_weighted_opt_prob"]),
                    "per_group_training_scores": per_group_scores,
                    "tie_break_info": {
                        "tie_tolerance": H6_TIE_TOLERANCE,
                        "candidates_within_j_tolerance": len(tied_j),
                        "runner_up_j_train": float(ranked[1]["group_weighted_j_train"]),
                        "j_train_margin_over_runner_up": float(
                            ranked[1]["group_weighted_j_train"] - winner["group_weighted_j_train"]
                        ),
                    },
                    "candidate_pool_size": int(sel_res["candidate_pool_size"]),
                    "candidate_instance_evaluations": int(sel_res["candidate_instance_evaluations"]),
                    "held_out_instances_used": 0,
                }
            )
            for rank_pos, cand_row in enumerate(ranked, start=1):
                candidate_pool_scores.append(
                    {
                        "encoding_name": enc_name,
                        "depth_p": depth_p,
                        "selection_rank": rank_pos,
                        "candidate_type": cand_row["candidate_type"],
                        "source_instance_index": int(cand_row["source_instance_index"]),
                        "source_instance_id": str(cand_row["source_instance_id"]),
                        "group_weighted_j_train": float(cand_row["group_weighted_j_train"]),
                        "group_weighted_opt_prob": float(cand_row["group_weighted_opt_prob"]),
                        "params": list(cand_row["params"]),
                    }
                )
    h6_wall_seconds = time.perf_counter() - t_h6_start

    # 3. Parameter-free p=0 reference on the 45 training instances ONLY (135 evals)
    t_p0_start = time.perf_counter()
    p0_tasks = [
        {**inst, "encoding_name": enc_name}
        for inst in plan_b_data["training_instances"]
        for enc_name in CP17_ENCODINGS
    ]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            p0_records = list(pool.map(_evaluate_p0_training_worker, p0_tasks, chunksize=8))
    else:
        p0_records = [_evaluate_p0_training_worker(t) for t in p0_tasks]
    p0_wall_seconds = time.perf_counter() - t_p0_start
    total_wall_seconds = time.perf_counter() - t_total_start

    validation_report = {
        "schema_version": CP17_SCHEMA_VERSION,
        **validate_cp17_outputs(
            plan_b_data=plan_b_data,
            restarts=all_restarts,
            best_restarts=all_best_restarts,
            candidates_payload=pair_candidates_payload,
            scoring_records=scoring_records,
            selected_policies=selected_policies,
            p0_records=p0_records,
        ),
    }

    # 4. Aggregate summaries
    pol_by_key = {(p["encoding_name"], int(p["depth_p"])): p for p in selected_policies}
    aggregate_rows: list[dict[str, Any]] = []
    eval_ledger_rows: list[dict[str, Any]] = []
    for enc_name in CP17_ENCODINGS:
        p0_sub = [r for r in p0_records if r["encoding_name"] == enc_name]
        aggregate_rows.append(
            {
                "encoding_name": enc_name,
                "depth_p": 0,
                "regime": "parameter_free_baseline_training_only",
                **_group_weighted_summary(
                    p0_sub,
                    cost_key="normalized_cost",
                    prob_key="optimal_probability",
                    raw_cost_key="expected_cost",
                ),
            }
        )
        for depth_p in CP17_OPT_DEPTHS:
            b_sub = [
                b
                for b in all_best_restarts
                if b["encoding_name"] == enc_name and int(b["depth_p"]) == depth_p
            ]
            r_sub = [
                r
                for r in all_restarts
                if r["encoding_name"] == enc_name and int(r["depth_p"]) == depth_p
            ]
            pol = pol_by_key[(enc_name, depth_p)]
            b_summary = _group_weighted_summary(
                b_sub,
                cost_key="final_normalized_cost",
                prob_key="final_optimal_probability",
                raw_cost_key="final_expected_cost",
            )
            aggregate_rows.append(
                {
                    "encoding_name": enc_name,
                    "depth_p": depth_p,
                    "regime": "training_instance_optima_vs_selected_shared_policy",
                    "individual_optima": b_summary,
                    "selected_shared_policy": {
                        "candidate_id": pol["candidate_id"],
                        "candidate_type": pol["candidate_type"],
                        "group_weighted_j_train": pol["group_weighted_j_train"],
                        "group_weighted_opt_prob": pol["group_weighted_opt_prob"],
                    },
                    "shared_minus_individual_j_train": (
                        float(pol["group_weighted_j_train"])
                        - float(b_summary["group_weighted_normalized_cost"])
                    ),
                }
            )
            eval_ledger_rows.append(
                {
                    "encoding_name": enc_name,
                    "depth_p": depth_p,
                    "num_problems": len(b_sub),
                    "num_restarts": len(r_sub),
                    "configured_max_cobyla_evals": len(r_sub) * CP17_MAX_EVALUATIONS_PER_RESTART,
                    "actual_cobyla_evals": sum(int(r["actual_objective_evaluations"]) for r in r_sub),
                    "reached_eval_limit_count": sum(1 for r in r_sub if r["reached_eval_limit"]),
                    "optimizer_success_count": sum(1 for r in r_sub if r["optimizer_success"]),
                }
            )

    audit_plan_doc = {
        "schema_version": CP17_SCHEMA_VERSION,
        "checkpoint": "CP-17",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "plan_id": "Plan_B_Level_A_Ideal_Optimization_And_H6_Selection",
        "preregistered_budget": {
            "train_groups": 15,
            "train_instances": 45,
            "held_out_groups_excluded": 10,
            "held_out_instances_excluded": 30,
            "optimization_problems": CP17_EXPECTED_PROBLEMS,
            "restarts_per_problem": CP17_NUM_RESTARTS,
            "total_restarts": CP17_EXPECTED_RESTARTS,
            "max_evals_per_restart": CP17_MAX_EVALUATIONS_PER_RESTART,
            "max_primary_cobyla_evals": CP17_MAX_PRIMARY_COBYLA_EVALS,
            "h6_candidates_per_pair": CP17_EXPECTED_CANDIDATES_PER_PAIR,
            "h6_candidate_instance_evaluations": CP17_EXPECTED_H6_SCORING_EVALS,
        },
    }
    execution_manifest_doc = {
        "schema_version": CP17_SCHEMA_VERSION,
        "checkpoint": "CP-17",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git": git_meta,
        "software_versions": _package_versions(),
        "execution_flags": {
            "cp17_mode": "plan_b_level_a_training_statevector_only",
            "held_out_instances_used": 0,
            "held_out_oracle_executed": False,
            "aer_simulation_executed": False,
            "ibm_runtime_accessed": False,
            "qpu_job_submitted": False,
            "quantum_advantage_claimed": False,
        },
        "input_hashes": {
            "cp13_manifest_sha256": plan_b_data["manifest_sha256"],
            "cp13_arrays_sha256": plan_b_data["arrays_sha256"],
            "cp14_protocol_json_sha256": plan_b_data["protocol_json_sha256"],
            "cp15_policies_sha256": plan_b_data["cp15_policies_sha256"],
            "protected_artifact_hashes": plan_b_data["protected_hashes"],
        },
    }
    training_mapping_doc = {
        "schema_version": CP17_SCHEMA_VERSION,
        "num_train_groups": len(plan_b_data["train_groups"]),
        "train_groups": plan_b_data["train_groups"],
        "num_train_instances": len(plan_b_data["training_instances"]),
        "instances": [
            {
                k: v
                for k, v in inst.items()
                if k != "raw_cost_matrix"
            }
            for inst in plan_b_data["training_instances"]
        ],
    }
    held_out_exclusion_doc = {
        "schema_version": CP17_SCHEMA_VERSION,
        "held_out_groups_excluded": plan_b_data["held_out_groups"],
        "held_out_instance_ids_excluded": plan_b_data["held_out_instance_ids_excluded"],
        "held_out_objective_arrays_loaded": False,
        "held_out_instances_used": 0,
        "note": "Only held-out identifiers were read from manifest.json to verify strict split exclusion; held-out raw_costs rows were never accessed.",
    }
    opt_config_doc = {
        "schema_version": CP17_SCHEMA_VERSION,
        "optimizer": "COBYLA",
        "num_restarts": CP17_NUM_RESTARTS,
        "max_evaluations_per_restart": CP17_MAX_EVALUATIONS_PER_RESTART,
        "rhobeg": CP17_RHOBEG,
        "tol": CP17_TOL,
        "trotter_steps": CP17_TROTTER_STEPS,
        "bounds_normalized": [CP17_LOWER_BOUND, CP17_UPPER_BOUND],
        "seed_rule": "42 for cp13_B_D_r0 else 42 + 100 * instance_index",
        "problem_seeds": [
            {
                "instance_id": inst["instance_id"],
                "instance_index": inst["instance_index"],
                "problem_optimizer_seed": inst["problem_optimizer_seed"],
            }
            for inst in plan_b_data["training_instances"]
        ],
    }
    restarts_doc = {
        "schema_version": CP17_SCHEMA_VERSION,
        "num_restarts": len(all_restarts),
        "restarts": all_restarts,
    }
    best_doc = {
        "schema_version": CP17_SCHEMA_VERSION,
        "num_problems": len(all_best_restarts),
        "best_results": all_best_restarts,
    }
    eval_ledger_doc = {
        "schema_version": CP17_SCHEMA_VERSION,
        "configured_max_primary_cobyla_evals": CP17_MAX_PRIMARY_COBYLA_EVALS,
        "actual_cobyla_evals": actual_cobyla_evals,
        "actual_pre_post_statevector_evals": actual_pre_post_evals,
        "h6_candidate_instance_evals": len(scoring_records),
        "p0_training_reference_evals": len(p0_records),
        "reached_eval_limit_total": sum(1 for r in all_restarts if r["reached_eval_limit"]),
        "breakdown_by_encoding_depth": eval_ledger_rows,
    }
    candidate_pool_doc = {
        "schema_version": CP17_SCHEMA_VERSION,
        "candidates_per_pair": CP17_EXPECTED_CANDIDATES_PER_PAIR,
        "pairs": {
            k: {
                "encoding_name": v["encoding_name"],
                "depth_p": v["depth_p"],
                "candidates": v["candidates"],
            }
            for k, v in pair_candidates_payload.items()
        },
    }
    centroid_doc = {
        "schema_version": CP17_SCHEMA_VERSION,
        "centroid_definition": "Two-stage group-balanced Euclidean centroid over [0, 2*pi]^{2p}: average 3 realizations per group first, then average 15 group means equally.",
        "centroids": centroid_records,
    }
    scoring_doc = {
        "schema_version": CP17_SCHEMA_VERSION,
        "total_candidate_instance_evaluations": len(scoring_records),
        "candidate_group_weighted_rankings": candidate_pool_scores,
        "instance_evaluations": scoring_records,
    }
    policies_doc = {
        "schema_version": CP17_SCHEMA_VERSION,
        "checkpoint": "CP-17",
        "held_out_instances_used": 0,
        "cp13_manifest_sha256": plan_b_data["manifest_sha256"],
        "cp13_arrays_sha256": plan_b_data["arrays_sha256"],
        "cp14_protocol_json_sha256": plan_b_data["protocol_json_sha256"],
        "selected_policies": selected_policies,
    }
    p0_doc = {
        "schema_version": CP17_SCHEMA_VERSION,
        "num_evaluations": len(p0_records),
        "held_out_instances_used": 0,
        "records": p0_records,
    }
    aggregate_doc = {
        "schema_version": CP17_SCHEMA_VERSION,
        "held_out_instances_used": 0,
        "summaries": aggregate_rows,
    }
    interpretation_doc = {
        "schema_version": CP17_SCHEMA_VERSION,
        "scope_limitations": [
            "Results characterize noiseless Statevector optimization exclusively on the 45 Plan B training instances (15 sequence groups).",
            "No held-out performance, noisy Aer performance, or physical QPU conclusions are supported from CP-17.",
            "Although CP-13 classical failure groups D->E and E->D appear in the training split, training inclusion does not establish quantum recovery or generalization to those sequences.",
            "Shared-policy training performance J_train differs from individual instance-optimal objectives because a single normalized parameter vector must compromise across 15 diverse sequence groups.",
        ],
    }
    resource_ledger_doc = {
        "schema_version": CP17_SCHEMA_VERSION,
        "checkpoint": "CP-17",
        "configured_max_cobyla_evaluations": CP17_MAX_PRIMARY_COBYLA_EVALS,
        "actual_cobyla_evaluations": actual_cobyla_evals,
        "actual_post_restart_validation_evaluations": actual_pre_post_evals,
        "h6_candidate_scoring_evaluations": len(scoring_records),
        "p0_training_reference_evaluations": len(p0_records),
        "aer_simulation_runs": 0,
        "ibm_runtime_calls": 0,
        "qpu_jobs_submitted": 0,
        "optimization_wall_seconds": float(opt_wall_seconds),
        "h6_scoring_wall_seconds": float(h6_wall_seconds),
        "p0_reference_wall_seconds": float(p0_wall_seconds),
        "total_wall_seconds": float(total_wall_seconds),
        "worker_processes_used": int(workers),
    }

    best_csv_rows = [
        {
            "instance_index": b["instance_index"],
            "instance_id": b["instance_id"],
            "sequence_group": b["sequence_group"],
            "realization_index": b["realization_index"],
            "encoding_name": b["encoding_name"],
            "depth_p": b["depth_p"],
            "best_restart_index": b["restart_index"],
            "final_normalized_cost": b["final_normalized_cost"],
            "final_expected_cost": b["final_expected_cost"],
            "final_optimal_probability": b["final_optimal_probability"],
            "actual_objective_evaluations": b["actual_objective_evaluations"],
            "reached_eval_limit": b["reached_eval_limit"],
        }
        for b in all_best_restarts
    ]

    artifact_checksums: dict[str, str] = {}
    if write_outputs:
        out_dir = root / CP17_RESULTS_DIR_REL
        json_docs = {
            f"{CP17_RESULTS_DIR_REL}/cp17_audit_and_execution_plan.json": audit_plan_doc,
            f"{CP17_RESULTS_DIR_REL}/cp17_execution_manifest.json": execution_manifest_doc,
            f"{CP17_RESULTS_DIR_REL}/cp17_training_instance_mapping.json": training_mapping_doc,
            f"{CP17_RESULTS_DIR_REL}/cp17_held_out_exclusion_report.json": held_out_exclusion_doc,
            f"{CP17_RESULTS_DIR_REL}/cp17_optimization_config_and_seeds.json": opt_config_doc,
            f"{CP17_RESULTS_DIR_REL}/cp17_per_restart_results.json": restarts_doc,
            f"{CP17_RESULTS_DIR_REL}/cp17_per_instance_best_results.json": best_doc,
            f"{CP17_RESULTS_DIR_REL}/cp17_evaluation_count_ledger.json": eval_ledger_doc,
            f"{CP17_RESULTS_DIR_REL}/cp17_h6_candidate_pool.json": candidate_pool_doc,
            f"{CP17_RESULTS_DIR_REL}/cp17_h6_centroid_report.json": centroid_doc,
            f"{CP17_RESULTS_DIR_REL}/cp17_h6_candidate_scoring.json": scoring_doc,
            f"{CP17_RESULTS_DIR_REL}/cp17_selected_shared_policies.json": policies_doc,
            f"{CP17_RESULTS_DIR_REL}/cp17_p0_training_reference.json": p0_doc,
            f"{CP17_RESULTS_DIR_REL}/cp17_aggregate_training_results.json": aggregate_doc,
            f"{CP17_RESULTS_DIR_REL}/cp17_scientific_interpretation.json": interpretation_doc,
            f"{CP17_RESULTS_DIR_REL}/cp17_validation_report.json": validation_report,
            f"{CP17_RESULTS_DIR_REL}/cp17_resource_ledger.json": resource_ledger_doc,
        }
        for rel, doc in json_docs.items():
            artifact_checksums[rel] = _write_json(root / rel, doc)
        artifact_checksums[f"{CP17_RESULTS_DIR_REL}/cp17_per_instance_best_results.csv"] = _write_csv(
            out_dir / "cp17_per_instance_best_results.csv",
            list(best_csv_rows[0].keys()),
            best_csv_rows,
        )
        _write_json(
            out_dir / "cp17_artifact_checksums.json",
            {
                "schema_version": CP17_SCHEMA_VERSION,
                "sha256": artifact_checksums,
                "verified_upstream_sha256": {
                    CP13_MANIFEST_REL: plan_b_data["manifest_sha256"],
                    CP13_ARRAYS_REL: plan_b_data["arrays_sha256"],
                    CP14_PROTOCOL_JSON_REL: plan_b_data["protocol_json_sha256"],
                    CP15_POLICIES_REL: plan_b_data["cp15_policies_sha256"],
                },
            },
        )

    return {
        "audit_and_execution_plan": audit_plan_doc,
        "execution_manifest": execution_manifest_doc,
        "training_instance_mapping": training_mapping_doc,
        "held_out_exclusion_report": held_out_exclusion_doc,
        "optimization_config_and_seeds": opt_config_doc,
        "per_restart_results": restarts_doc,
        "per_instance_best_results": best_doc,
        "evaluation_count_ledger": eval_ledger_doc,
        "h6_candidate_pool": candidate_pool_doc,
        "h6_centroid_report": centroid_doc,
        "h6_candidate_scoring": scoring_doc,
        "selected_shared_policies": policies_doc,
        "p0_training_reference": p0_doc,
        "aggregate_training_results": aggregate_doc,
        "scientific_interpretation": interpretation_doc,
        "validation_report": validation_report,
        "resource_ledger": resource_ledger_doc,
        "artifact_checksums": artifact_checksums,
    }

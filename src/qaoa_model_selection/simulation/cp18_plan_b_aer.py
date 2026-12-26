"""CP-18: Plan B Level B frozen-policy multi-instance Aer noise evaluation.

Evaluates all 675 pre-registered Plan B primary circuits:
  75 CP-13 instances (45 train across 15 sequence groups + 30 held-out across
  10 sequence groups) x 3 encodings (one_hot, domain_wall, binary_grover)
  x 3 depths (p=0 parameter-free baseline; p=1,2 exact frozen CP-17 policies).

Runs each compiled circuit across the 10 pre-registered Aer seeds (2000..2009)
at 2,048 shots/seed (6,750 runs = 13,824,000 total shots) on
AerSimulator(method="density_matrix", enable_truncation=True) reconstructed
offline from the frozen CP-10.3 ibm_fez calibration snapshot.

Prohibited in CP-18: COBYLA/parameter optimization, Plan B held-out oracle runs
(180 excluded), policy tuning/replacement after Aer results, confirmatory
statistical testing (p-values/CIs/Kendall's W -> deferred to CP-19), IBM
Runtime access, or physical QPU execution.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime, timezone
import io
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
from qiskit import QuantumCircuit, qpy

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
from qaoa_model_selection.optimisation.qaoa_optimizer import compute_cost_normalization
from qaoa_model_selection.simulation.cp14_protocol import (
    CP14_PROTECTED_RELS,
    CP14_PROTOCOL_JSON_REL,
    validate_cp14_protocol_consistency,
)
from qaoa_model_selection.simulation.cp16a_plan_a_level_b import (
    CP16A_AUTHORITATIVE_LAYOUT,
    CP16A_ENCODINGS,
    CP16A_EVAL_DEPTHS,
    CP16A_OPTIMIZATION_LEVEL,
    CP16A_SEED_TRANSPILER,
    CP16A_SHOTS_PER_SEED,
    CP16A_SNAPSHOT_REL,
    CP16A_TROTTER_STEPS,
    CP16A_UNCONDITIONAL_OBJECTIVE_CONVENTION,
    EXPECTED_CP10_3_NOISE_MODEL_SHA256,
    EXPECTED_CP10_3_SNAPSHOT_CANONICAL_SHA256,
    EXPECTED_CP10_3_SNAPSHOT_FILE_SHA256,
    _build_and_compile_circuit_entry,
    _descriptive_stats,
    _evaluate_cp16a_counts_metrics,
    _file_sha256,
    _git_info,
    _init_aer_worker,
    _json_safe_float,
    _package_versions,
    _pool_counts,
    _run_circuit_seeds_worker,
    _summarize_group_records,
    _write_json,
)
from qaoa_model_selection.simulation.noise_model import (
    compute_snapshot_sha256,
    reconstruct_frozen_backend_and_noise_model,
)

CP18_SCHEMA_VERSION = "1.0.0"
CP18_RESULTS_DIR_REL = "results/cp18_plan_b_aer"
CP18_DOCS_REL = "docs/cp18_plan_b_aer.md"

CP17_CHECKSUMS_REL = "results/cp17_plan_b_level_a/cp17_artifact_checksums.json"
CP17_POLICIES_REL = "results/cp17_plan_b_level_a/cp17_selected_shared_policies.json"
CP17_MANIFEST_REL = "results/cp17_plan_b_level_a/cp17_execution_manifest.json"
EXPECTED_CP17_POLICIES_SHA256 = (
    "9b2b7ae370db317760215af846fbfdcc62f59348086043b622a33eb652015605"
)
EXPECTED_CP17_MANIFEST_SHA256 = (
    "26a4632ddca83e6a3e27bf72ff8f812a4acf2bb3cc57c124babc642bbb8d5253"
)

CP18_AER_SEEDS: tuple[int, ...] = (2000, 2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008, 2009)
CP18_SHOTS_PER_SEED = CP16A_SHOTS_PER_SEED

EXPECTED_PLAN_B_TRAIN_GROUPS: tuple[str, ...] = (
    "A->A", "A->B", "A->C", "B->D", "B->E",
    "C->A", "C->C", "D->A", "D->B", "D->C",
    "D->E", "E->A", "E->C", "E->D", "E->E",
)
EXPECTED_PLAN_B_HELD_OUT_GROUPS: tuple[str, ...] = (
    "A->D", "A->E", "B->A", "B->B", "B->C",
    "C->B", "C->D", "C->E", "D->D", "E->B",
)


def load_and_verify_cp18_inputs(repo_root: str | Path) -> dict[str, Any]:
    """Verify CP-13/CP-14/CP-17/CP-10.3 prerequisites offline and load all 75 instances + 6 frozen policies."""
    root = Path(repo_root).resolve()

    # 1. Verify CP-14.2/14.3 finalized protocol & protected historical hashes.
    protocol = json.loads((root / CP14_PROTOCOL_JSON_REL).read_text(encoding="utf-8"))
    consistency = validate_cp14_protocol_consistency(repo_root=root)
    if not all(consistency.values()):
        raise RuntimeError(f"CP-14 protocol consistency failed: {consistency}")

    protected_hashes: dict[str, str] = {}
    recorded_protected = protocol.get("protected_artifact_hashes", {})
    for rel in CP14_PROTECTED_RELS:
        path = root / rel
        if not path.is_file():
            raise FileNotFoundError(f"Protected artifact missing: {path}")
        actual = _file_sha256(path)
        if rel in recorded_protected and actual != recorded_protected[rel]:
            raise RuntimeError(
                f"Protected hash mismatch for {rel}: expected {recorded_protected[rel]}, got {actual}"
            )
        protected_hashes[rel] = actual

    # 2. Verify CP-13 dataset files & hashes.
    manifest_path = root / CP13_MANIFEST_REL
    arrays_path = root / CP13_ARRAYS_REL
    manifest_sha = _file_sha256(manifest_path)
    arrays_sha = _file_sha256(arrays_path)
    if manifest_sha != EXPECTED_CP13_MANIFEST_SHA256:
        raise RuntimeError(f"CP-13 manifest SHA-256 mismatch: {manifest_sha} != {EXPECTED_CP13_MANIFEST_SHA256}")
    if arrays_sha != EXPECTED_CP13_ARRAYS_SHA256:
        raise RuntimeError(f"CP-13 arrays SHA-256 mismatch: {arrays_sha} != {EXPECTED_CP13_ARRAYS_SHA256}")

    # 3. Verify CP-17 checksums, frozen policies, and execution manifest.
    cp17_checksums_doc = json.loads((root / CP17_CHECKSUMS_REL).read_text(encoding="utf-8"))
    cp17_verified_checksums: dict[str, str] = {}
    for rel, expected_sha in cp17_checksums_doc["sha256"].items():
        fpath = root / rel
        if not fpath.is_file():
            raise FileNotFoundError(f"CP-17 artifact missing: {fpath}")
        actual_sha = _file_sha256(fpath)
        if actual_sha != expected_sha:
            raise RuntimeError(f"CP-17 checksum mismatch for {rel}: expected {expected_sha}, got {actual_sha}")
        cp17_verified_checksums[rel] = actual_sha

    if cp17_verified_checksums[CP17_POLICIES_REL] != EXPECTED_CP17_POLICIES_SHA256:
        raise RuntimeError(
            f"CP-17 selected policies SHA-256 mismatch: "
            f"{cp17_verified_checksums[CP17_POLICIES_REL]} != {EXPECTED_CP17_POLICIES_SHA256}"
        )
    if cp17_verified_checksums[CP17_MANIFEST_REL] != EXPECTED_CP17_MANIFEST_SHA256:
        raise RuntimeError(
            f"CP-17 manifest SHA-256 mismatch: "
            f"{cp17_verified_checksums[CP17_MANIFEST_REL]} != {EXPECTED_CP17_MANIFEST_SHA256}"
        )

    policies_doc = json.loads((root / CP17_POLICIES_REL).read_text(encoding="utf-8"))
    if int(policies_doc.get("held_out_instances_used", -1)) != 0:
        raise RuntimeError("CP-17 top-level held_out_instances_used != 0.")
    policies_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    for pol in policies_doc["selected_policies"]:
        if int(pol["held_out_instances_used"]) != 0:
            raise RuntimeError(f"CP-17 policy held_out_instances_used != 0 in {pol['policy_key']}")
        key = (str(pol["encoding_name"]), int(pol["depth_p"]))
        policies_by_key[key] = dict(pol)

    expected_policy_keys = {(enc, p) for enc in CP16A_ENCODINGS for p in (1, 2)}
    if set(policies_by_key.keys()) != expected_policy_keys:
        raise RuntimeError(f"Expected 6 CP-17 policy keys {sorted(expected_policy_keys)}, got {sorted(policies_by_key)}")

    # 4. Verify frozen CP-10.3 snapshot & reconstruct noise model offline.
    snap_path = root / CP16A_SNAPSHOT_REL
    snap_file_sha = _file_sha256(snap_path)
    if snap_file_sha != EXPECTED_CP10_3_SNAPSHOT_FILE_SHA256:
        raise RuntimeError(f"CP-10.3 snapshot file SHA-256 mismatch: {snap_file_sha}")
    frozen_backend, noise_bundle, snapshot, noise_model_sha = reconstruct_frozen_backend_and_noise_model(
        snap_path, simulation_method="density_matrix"
    )
    snap_canonical_sha = compute_snapshot_sha256(snapshot)
    if snap_canonical_sha != EXPECTED_CP10_3_SNAPSHOT_CANONICAL_SHA256:
        raise RuntimeError(f"CP-10.3 snapshot canonical SHA-256 mismatch: {snap_canonical_sha}")
    if noise_model_sha != EXPECTED_CP10_3_NOISE_MODEL_SHA256:
        raise RuntimeError(f"CP-10.3 noise-model SHA-256 mismatch: {noise_model_sha}")

    # Verify protocol pre-registered Plan B Level B design parameters.
    proto_layout = tuple(
        int(q)
        for q in protocol["evaluation_hierarchy"]["level_b_frozen_aer"]["authoritative_physical_layout"]["ordered_10q_prefix"]
    )
    if proto_layout != CP16A_AUTHORITATIVE_LAYOUT:
        raise RuntimeError(f"Protocol layout {proto_layout} != {CP16A_AUTHORITATIVE_LAYOUT}")
    plan_b_design = protocol["execution_plans"]["plan_b_full_benchmark"]["design"]
    if int(plan_b_design["aer_repetitions_per_circuit"]) != len(CP18_AER_SEEDS):
        raise RuntimeError("Protocol Plan B aer_repetitions_per_circuit != 10.")
    if int(plan_b_design["aer_shots_per_repetition"]) != CP18_SHOTS_PER_SEED:
        raise RuntimeError("Protocol Plan B aer_shots_per_repetition != 2048.")

    # 5. Load all 75 CP-13 instances (45 train / 30 held-out) with exact classical references.
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    npz = np.load(arrays_path)
    all_raw_costs = np.asarray(npz["raw_costs"], dtype=np.float64)
    candidate_labels = tuple(str(m["label"]) for m in manifest["candidate_models"])

    train_groups_actual = tuple(sorted("->".join(pair) for pair in manifest["split_config"]["train_sequences"]))
    test_groups_actual = tuple(sorted("->".join(pair) for pair in manifest["split_config"]["test_sequences"]))
    if train_groups_actual != EXPECTED_PLAN_B_TRAIN_GROUPS or test_groups_actual != EXPECTED_PLAN_B_HELD_OUT_GROUPS:
        raise RuntimeError(
            f"CP-13 group partition mismatch: train={train_groups_actual}, test={test_groups_actual}"
        )

    plan_b_instances: list[dict[str, Any]] = []
    group_counts: dict[str, int] = {g: 0 for g in [*EXPECTED_PLAN_B_TRAIN_GROUPS, *EXPECTED_PLAN_B_HELD_OUT_GROUPS]}

    for idx, entry in enumerate(manifest["instances"]):
        inst_id = str(entry["instance_id"])
        seq_key = str(entry["true_sequence_key"])
        split = str(entry["split"])
        if split not in ("train", "test"):
            raise RuntimeError(f"Unexpected split {split!r} for {inst_id}")
        allowed = EXPECTED_PLAN_B_TRAIN_GROUPS if split == "train" else EXPECTED_PLAN_B_HELD_OUT_GROUPS
        if seq_key not in allowed:
            raise RuntimeError(f"Group {seq_key} inconsistent with split {split} for {inst_id}")
        group_counts[seq_key] += 1

        raw_matrix = np.asarray(all_raw_costs[idx], dtype=np.float64).copy()
        gamma_s = float(entry["switching_penalty"])
        exh = solve_exhaustive(raw_matrix, switching_penalty=gamma_s, candidate_labels=candidate_labels)
        dp = solve_dynamic_programming(raw_matrix, switching_penalty=gamma_s, candidate_labels=candidate_labels)
        if exh.best_labels != dp.best_labels or not math.isclose(exh.min_cost, dp.min_cost, rel_tol=1e-12, abs_tol=1e-12):
            raise RuntimeError(f"Exact DP/exhaustive mismatch on {inst_id}")
        if list(dp.best_labels or ()) != list(entry["dp_optimal_labels"]):
            raise RuntimeError(f"Manifest DP labels mismatch on {inst_id}")

        norm_info = compute_cost_normalization(raw_matrix, gamma_s)
        optimal_labels = tuple(str(lbl) for lbl in (exh.best_labels or ()))
        runner_up_labels = tuple(str(lbl) for lbl in (exh.second_best_labels or ()))
        plan_b_instances.append(
            {
                "instance_index": idx,
                "instance_id": inst_id,
                "sequence_group": seq_key,
                "true_labels": list(entry["true_labels"]),
                "realization_index": int(entry["realization_index"]),
                "split": split,
                "dataset_seed": int(entry["seed"]),
                "switching_penalty": gamma_s,
                "raw_cost_matrix": raw_matrix,
                "classical_optimal_labels": optimal_labels,
                "classical_runner_up_labels": runner_up_labels,
                "classical_min_cost": float(exh.min_cost),
                "classical_runner_up_cost": float(exh.runner_up_cost or exh.min_cost),
                "classical_max_cost": float(norm_info.c_max),
                "cost_range_r_c": float(norm_info.cost_range),
                "num_optimal_assignments": int(exh.num_optimal),
            }
        )

    if len(plan_b_instances) != 75 or any(c != 3 for c in group_counts.values()):
        raise RuntimeError(f"Plan B instance/group count mismatch: {group_counts}")
    plan_b_instances.sort(key=lambda r: int(r["instance_index"]))

    return {
        "repo_root": root,
        "protocol_json_sha256": _file_sha256(root / CP14_PROTOCOL_JSON_REL),
        "manifest_sha256": manifest_sha,
        "arrays_sha256": arrays_sha,
        "protected_hashes": protected_hashes,
        "cp17_checksums": cp17_verified_checksums,
        "policies_by_key": policies_by_key,
        "frozen_backend": frozen_backend,
        "noise_bundle": noise_bundle,
        "snapshot": snapshot,
        "snapshot_file_sha256": snap_file_sha,
        "snapshot_canonical_sha256": snap_canonical_sha,
        "noise_model_sha256": noise_model_sha,
        "train_groups": list(EXPECTED_PLAN_B_TRAIN_GROUPS),
        "test_groups": list(EXPECTED_PLAN_B_HELD_OUT_GROUPS),
        "train_instance_ids": [r["instance_id"] for r in plan_b_instances if r["split"] == "train"],
        "test_instance_ids": [r["instance_id"] for r in plan_b_instances if r["split"] == "test"],
        "plan_b_instances": plan_b_instances,
    }


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k) for k in fieldnames})
    return _file_sha256(path)


def run_cp18_plan_b_aer(
    repo_root: str | Path = ".",
    *,
    aer_seeds: Sequence[int] = CP18_AER_SEEDS,
    shots_per_seed: int = CP18_SHOTS_PER_SEED,
    max_workers: int | None = None,
    write_outputs: bool = True,
    max_instances: int | None = None,
) -> dict[str, Any]:
    """Execute the CP-18 Plan B Level B frozen-noise Aer benchmark across all 75 instances."""
    wall_t0 = time.perf_counter()
    inputs = load_and_verify_cp18_inputs(repo_root)
    root: Path = inputs["repo_root"]
    snap_path = root / CP16A_SNAPSHOT_REL

    seeds = tuple(int(s) for s in aer_seeds)
    if len(seeds) == 0 or len(set(seeds)) != len(seeds):
        raise ValueError(f"Invalid aer_seeds: {aer_seeds}")
    if int(shots_per_seed) <= 0:
        raise ValueError(f"shots_per_seed must be positive, got {shots_per_seed}")
    if write_outputs and (
        seeds != CP18_AER_SEEDS or int(shots_per_seed) != CP18_SHOTS_PER_SEED or max_instances is not None
    ):
        raise ValueError(
            "write_outputs=True requires full preregistered CP-18 schedule: "
            f"aer_seeds={CP18_AER_SEEDS}, shots_per_seed={CP18_SHOTS_PER_SEED}, max_instances=None."
        )

    instances = inputs["plan_b_instances"]
    if max_instances is not None:
        instances = instances[: int(max_instances)]
    policies_by_key = inputs["policies_by_key"]
    frozen_backend = inputs["frozen_backend"]
    snapshot = inputs["snapshot"]

    # Stage 1: Build, statevector-validate, transpile & equivalence-verify all 675 circuits.
    comp_t0 = time.perf_counter()
    circuit_entries: list[dict[str, Any]] = []
    runtime_ctx_by_id: dict[str, dict[str, Any]] = {}
    compiled_circuits_for_qpy: list[QuantumCircuit] = []
    worker_tasks: list[dict[str, Any]] = []

    for inst in instances:
        for enc_name in CP16A_ENCODINGS:
            for depth_p in CP16A_EVAL_DEPTHS:
                policy = None if depth_p == 0 else policies_by_key[(enc_name, depth_p)]
                meta, rctx, qpy_bytes = _build_and_compile_circuit_entry(
                    inst=inst,
                    encoding_name=enc_name,
                    depth_p=depth_p,
                    policy=policy,
                    frozen_backend=frozen_backend,
                    snapshot=snapshot,
                )
                cid = str(meta["circuit_id"])
                loaded_qc = qpy.load(io.BytesIO(qpy_bytes))[0]
                loaded_qc.name = cid
                compiled_circuits_for_qpy.append(loaded_qc)
                circuit_entries.append(meta)
                runtime_ctx_by_id[cid] = rctx
                worker_tasks.append(
                    {
                        "circuit_id": cid,
                        "compiled_circuit_sha256": meta["compiled_circuit_sha256"],
                        "compiled_qpy_bytes": qpy_bytes,
                        "seeds": seeds,
                        "shots_per_seed": int(shots_per_seed),
                    }
                )
    comp_elapsed_s = time.perf_counter() - comp_t0

    if max_instances is None and len(circuit_entries) != 675:
        raise RuntimeError(f"Expected 675 Plan B circuits, built {len(circuit_entries)}.")

    # Save compiled circuit QPY bundle before executing Aer if writing outputs.
    out_dir = root / CP18_RESULTS_DIR_REL
    qpy_rel = f"{CP18_RESULTS_DIR_REL}/cp18_compiled_circuits_675.qpy"
    qpy_sha = ""
    if write_outputs:
        out_dir.mkdir(parents=True, exist_ok=True)
        qpy_path = root / qpy_rel
        with qpy_path.open("wb") as handle:
            qpy.dump(compiled_circuits_for_qpy, handle)
        qpy_sha = _file_sha256(qpy_path)

    # Stage 2: Execute all 675 x len(seeds) = 6,750 Aer density-matrix simulations.
    worker_count = max(1, min(os.cpu_count() or 1, 8)) if max_workers is None else max(1, int(max_workers))
    sim_t0 = time.perf_counter()
    raw_results_by_cid: dict[str, list[dict[str, Any]]] = {}
    failed_runs: list[dict[str, Any]] = []
    authorized_retries: list[dict[str, Any]] = []

    print(
        f"[CP-18] Starting {len(worker_tasks)} circuits x {len(seeds)} seeds "
        f"= {len(worker_tasks) * len(seeds)} Aer runs across {worker_count} workers...",
        flush=True,
    )
    if worker_count == 1:
        _init_aer_worker(str(snap_path))
        for idx, task in enumerate(worker_tasks, start=1):
            res = _run_circuit_seeds_worker(task)
            raw_results_by_cid[res["circuit_id"]] = res["per_seed_counts"]
            if idx % 25 == 0 or idx == len(worker_tasks):
                print(
                    f"[CP-18] Progress {idx}/{len(worker_tasks)} circuits "
                    f"({time.perf_counter() - sim_t0:.1f}s elapsed)",
                    flush=True,
                )
    else:
        with ProcessPoolExecutor(
            max_workers=worker_count,
            initializer=_init_aer_worker,
            initargs=(str(snap_path),),
        ) as pool:
            for idx, res in enumerate(pool.map(_run_circuit_seeds_worker, worker_tasks), start=1):
                raw_results_by_cid[res["circuit_id"]] = res["per_seed_counts"]
                if idx % 25 == 0 or idx == len(worker_tasks):
                    print(
                        f"[CP-18] Progress {idx}/{len(worker_tasks)} circuits "
                        f"({time.perf_counter() - sim_t0:.1f}s elapsed)",
                        flush=True,
                    )
    sim_elapsed_s = time.perf_counter() - sim_t0

    # Stage 3: Metric reconstruction & multi-level aggregation.
    recon_t0 = time.perf_counter()
    per_seed_raw_counts_records: list[dict[str, Any]] = []
    per_seed_metrics_records: list[dict[str, Any]] = []
    pooled_raw_counts_records: list[dict[str, Any]] = []
    pooled_circuit_metrics_records: list[dict[str, Any]] = []
    per_instance_flat_rows: list[dict[str, Any]] = []

    for meta in circuit_entries:
        cid = str(meta["circuit_id"])
        rctx = runtime_ctx_by_id[cid]
        seed_runs = sorted(raw_results_by_cid[cid], key=lambda x: int(x["aer_seed"]))
        seed_metrics_list: list[dict[str, Any]] = []

        for srun in seed_runs:
            run_id = f"{cid}__seed_{int(srun['aer_seed'])}"
            counts = dict(srun["raw_counts"])
            metrics = _evaluate_cp16a_counts_metrics(
                counts=counts,
                encoding=rctx["encoding"],
                raw_matrix=rctx["raw_matrix"],
                gamma_s=rctx["gamma_s"],
                ideal_feasible_dist=rctx["ideal_feasible_dist"],
                optimal_labels=rctx["optimal_labels"],
                runner_up_labels=rctx["runner_up_labels"],
                classical_min_cost=rctx["classical_min_cost"],
                cost_range=rctx["cost_range"],
            )
            per_seed_raw_counts_records.append(
                {
                    "run_id": run_id,
                    "circuit_id": cid,
                    "instance_id": meta["instance_id"],
                    "sequence_group": meta["sequence_group"],
                    "realization_index": meta["realization_index"],
                    "split": meta["split"],
                    "encoding_name": meta["encoding_name"],
                    "depth_p": meta["depth_p"],
                    "policy_candidate_id": meta["policy_candidate_id"],
                    "normalized_gammas": meta["normalized_gammas"],
                    "normalized_betas": meta["normalized_betas"],
                    "circuit_gammas": meta["circuit_gammas"],
                    "circuit_betas": meta["circuit_betas"],
                    "aer_seed": int(srun["aer_seed"]),
                    "shots": int(srun["shots"]),
                    "compiled_circuit_sha256": meta["compiled_circuit_sha256"],
                    "noise_model_sha256": inputs["noise_model_sha256"],
                    "physical_layout": meta["physical_layout"],
                    "raw_counts": counts,
                }
            )
            per_seed_metrics_records.append(
                {
                    "run_id": run_id,
                    "circuit_id": cid,
                    "instance_index": meta["instance_index"],
                    "instance_id": meta["instance_id"],
                    "sequence_group": meta["sequence_group"],
                    "true_labels": meta["true_labels"],
                    "realization_index": meta["realization_index"],
                    "split": meta["split"],
                    "encoding_name": meta["encoding_name"],
                    "depth_p": meta["depth_p"],
                    "policy_candidate_id": meta["policy_candidate_id"],
                    "aer_seed": int(srun["aer_seed"]),
                    "shots": int(srun["shots"]),
                    "elapsed_seconds": float(srun["elapsed_seconds"]),
                    "metrics": metrics,
                }
            )
            seed_metrics_list.append(metrics)

        pooled_counts = _pool_counts([srun["raw_counts"] for srun in seed_runs])
        pooled_metrics = _evaluate_cp16a_counts_metrics(
            counts=pooled_counts,
            encoding=rctx["encoding"],
            raw_matrix=rctx["raw_matrix"],
            gamma_s=rctx["gamma_s"],
            ideal_feasible_dist=rctx["ideal_feasible_dist"],
            optimal_labels=rctx["optimal_labels"],
            runner_up_labels=rctx["runner_up_labels"],
            classical_min_cost=rctx["classical_min_cost"],
            cost_range=rctx["cost_range"],
        )

        across_seed_summary = {
            k: _descriptive_stats([m[k] for m in seed_metrics_list])
            for k in (
                "feasible_probability",
                "invalid_probability",
                "optimal_probability",
                "runner_up_probability",
                "conditional_expected_cost",
                "normalized_conditional_optimality_gap",
                "unconditional_feasible_sum_objective",
                "tvd_full_vs_ideal_statevector",
            )
        }

        pooled_raw_counts_records.append(
            {
                "circuit_id": cid,
                "instance_id": meta["instance_id"],
                "sequence_group": meta["sequence_group"],
                "split": meta["split"],
                "encoding_name": meta["encoding_name"],
                "depth_p": meta["depth_p"],
                "policy_candidate_id": meta["policy_candidate_id"],
                "aer_seeds": list(seeds),
                "pooled_total_shots": int(pooled_metrics["total_shots"]),
                "compiled_circuit_sha256": meta["compiled_circuit_sha256"],
                "noise_model_sha256": inputs["noise_model_sha256"],
                "physical_layout": meta["physical_layout"],
                "pooled_raw_counts": pooled_counts,
            }
        )
        pooled_rec = {
            **meta,
            "aer_seeds": list(seeds),
            "shots_per_seed": int(shots_per_seed),
            "pooled_total_shots": int(pooled_metrics["total_shots"]),
            "pooled_metrics": pooled_metrics,
            "across_seed_summary": across_seed_summary,
        }
        pooled_circuit_metrics_records.append(pooled_rec)

        per_instance_flat_rows.append(
            {
                "circuit_id": cid,
                "instance_index": meta["instance_index"],
                "instance_id": meta["instance_id"],
                "sequence_group": meta["sequence_group"],
                "realization_index": meta["realization_index"],
                "split": meta["split"],
                "encoding_name": meta["encoding_name"],
                "depth_p": meta["depth_p"],
                "policy_candidate_id": meta["policy_candidate_id"],
                "transpiled_depth": meta["transpiled_depth"],
                "cz_count": meta["cz_count"],
                "swap_count": meta["swap_count"],
                "ideal_optimal_probability": meta["ideal_optimal_probability"],
                "ideal_expected_cost": meta["ideal_expected_cost"],
                "pooled_feasible_probability": pooled_metrics["feasible_probability"],
                "pooled_invalid_probability": pooled_metrics["invalid_probability"],
                "pooled_optimal_probability": pooled_metrics["optimal_probability"],
                "pooled_runner_up_probability": pooled_metrics["runner_up_probability"],
                "pooled_conditional_expected_cost": pooled_metrics["conditional_expected_cost"],
                "pooled_conditional_optimality_gap": pooled_metrics["conditional_optimality_gap"],
                "pooled_normalized_conditional_optimality_gap": pooled_metrics["normalized_conditional_optimality_gap"],
                "pooled_unconditional_feasible_sum_objective": pooled_metrics["unconditional_feasible_sum_objective"],
                "pooled_tvd_full_vs_ideal_statevector": pooled_metrics["tvd_full_vs_ideal_statevector"],
            }
        )

    # Per-sequence-group summaries: 25 groups x 3 encodings x 3 depths = 225 records
    all_groups = [*inputs["train_groups"], *inputs["test_groups"]]
    per_group_records: list[dict[str, Any]] = []
    for sg in all_groups:
        split = "train" if sg in inputs["train_groups"] else "test"
        for enc_name in CP16A_ENCODINGS:
            for depth_p in CP16A_EVAL_DEPTHS:
                sub = [
                    r
                    for r in pooled_circuit_metrics_records
                    if r["sequence_group"] == sg
                    and r["encoding_name"] == enc_name
                    and int(r["depth_p"]) == int(depth_p)
                ]
                if not sub:
                    continue
                def _grp_avg(fn: Any) -> float | None:
                    vals = [float(v) for v in (fn(x) for x in sub) if v is not None]
                    return float(np.mean(vals)) if len(vals) == len(sub) else None

                per_group_records.append(
                    {
                        "sequence_group": sg,
                        "split": split,
                        "encoding_name": enc_name,
                        "depth_p": int(depth_p),
                        "n_realizations": len(sub),
                        "instance_ids": [r["instance_id"] for r in sub],
                        "policy_candidate_id": sub[0]["policy_candidate_id"],
                        "mean_ideal_optimal_probability": _grp_avg(lambda x: x["ideal_optimal_probability"]),
                        "mean_ideal_expected_cost": _grp_avg(lambda x: x["ideal_expected_cost"]),
                        "mean_feasible_probability": _grp_avg(lambda x: x["pooled_metrics"]["feasible_probability"]),
                        "mean_invalid_probability": _grp_avg(lambda x: x["pooled_metrics"]["invalid_probability"]),
                        "mean_optimal_probability": _grp_avg(lambda x: x["pooled_metrics"]["optimal_probability"]),
                        "mean_runner_up_probability": _grp_avg(lambda x: x["pooled_metrics"]["runner_up_probability"]),
                        "mean_conditional_expected_cost": _grp_avg(lambda x: x["pooled_metrics"]["conditional_expected_cost"]),
                        "mean_conditional_optimality_gap": _grp_avg(lambda x: x["pooled_metrics"]["conditional_optimality_gap"]),
                        "mean_normalized_conditional_optimality_gap": _grp_avg(lambda x: x["pooled_metrics"]["normalized_conditional_optimality_gap"]),
                        "mean_unconditional_feasible_sum_objective": _grp_avg(lambda x: x["pooled_metrics"]["unconditional_feasible_sum_objective"]),
                        "mean_tvd_full_vs_ideal_statevector": _grp_avg(lambda x: x["pooled_metrics"]["tvd_full_vs_ideal_statevector"]),
                    }
                )

    # Train vs Held-Out descriptive summary (NO inferential tests / p-values in CP-18)
    stratified_summaries: list[dict[str, Any]] = []
    for split in ("train", "test"):
        for enc_name in CP16A_ENCODINGS:
            for depth_p in CP16A_EVAL_DEPTHS:
                sub = [
                    rec
                    for rec in pooled_circuit_metrics_records
                    if rec["split"] == split
                    and rec["encoding_name"] == enc_name
                    and int(rec["depth_p"]) == int(depth_p)
                ]
                if sub:
                    s_obj = _summarize_group_records(sub)
                    # Also expose group-mean normalized conditional gap cleanly
                    grp_norm = _descriptive_stats(
                        [
                            g["mean_normalized_conditional_optimality_gap"]
                            for g in per_group_records
                            if g["split"] == split
                            and g["encoding_name"] == enc_name
                            and g["depth_p"] == int(depth_p)
                        ]
                    )
                    s_obj["sequence_group_means"]["normalized_conditional_optimality_gap"] = grp_norm
                    stratified_summaries.append(s_obj)

    recon_elapsed_s = time.perf_counter() - recon_t0
    total_wall_s = time.perf_counter() - wall_t0

    total_runs = len(per_seed_metrics_records)
    total_shots = int(sum(int(r["shots"]) for r in per_seed_metrics_records))

    # Exhaustive validation report
    expected_circuits = len(instances) * 3 * 3
    expected_runs = expected_circuits * len(seeds)
    validation_checks = {
        "unique_circuits_match_expected": len(circuit_entries) == expected_circuits,
        "total_aer_runs_match_expected": total_runs == expected_runs,
        "total_shots_match_expected": total_shots == expected_runs * int(shots_per_seed),
        "zero_failed_runs": len(failed_runs) == 0,
        "all_per_seed_shot_sums_exact": all(
            sum(r["raw_counts"].values()) == int(shots_per_seed)
            for r in per_seed_raw_counts_records
        ),
        "all_pooled_shot_sums_exact": all(
            sum(r["pooled_raw_counts"].values()) == int(shots_per_seed) * len(seeds)
            for r in pooled_raw_counts_records
        ),
        "no_duplicate_run_ids": len({r["run_id"] for r in per_seed_raw_counts_records}) == total_runs,
        "all_noiseless_equivalence_passed": all(bool(c["noiseless_equivalence_passed"]) for c in circuit_entries),
        "all_calibration_missing_zero": all(int(c["calibration_missing_count"]) == 0 for c in circuit_entries),
        "all_ideal_feasible_prob_one": all(
            math.isclose(float(c["ideal_feasible_probability"]), 1.0, abs_tol=1e-10)
            for c in circuit_entries
        ),
        "all_per_seed_feasible_plus_invalid_eq_one": all(
            math.isclose(
                float(r["metrics"]["feasible_probability"]) + float(r["metrics"]["invalid_probability"]),
                1.0, abs_tol=1e-12,
            )
            for r in per_seed_metrics_records
        ),
        "all_pooled_feasible_plus_invalid_eq_one": all(
            math.isclose(
                float(c["pooled_metrics"]["feasible_probability"]) + float(c["pooled_metrics"]["invalid_probability"]),
                1.0, abs_tol=1e-12,
            )
            for c in pooled_circuit_metrics_records
        ),
        "cp17_policies_held_out_zero": all(int(p["held_out_instances_used"]) == 0 for p in policies_by_key.values()),
        "frozen_noise_model_sha256_verified": inputs["noise_model_sha256"] == EXPECTED_CP10_3_NOISE_MODEL_SHA256,
        "secondary_oracle_configs_excluded": True,
    }
    if not all(validation_checks.values()):
        raise RuntimeError(f"CP-18 validation check failed: {validation_checks}")

    # Build the 22 JSON/CSV deliverables
    now_utc = datetime.now(timezone.utc).isoformat()
    docs_map: dict[str, Any] = {
        "cp18_provenance_report.json": {
            "schema_version": CP18_SCHEMA_VERSION,
            "checkpoint": "CP-18",
            "created_utc": now_utc,
            "git": _git_info(root),
            "software_versions": _package_versions(),
            "execution_flags": {
                "parameter_optimization_executed": False,
                "cobyla_evaluations": 0,
                "held_out_oracle_optimizations": 0,
                "confirmatory_inference_executed": False,
                "ibm_runtime_accessed": False,
                "fresh_calibration_retrieved": False,
                "qpu_jobs_submitted": 0,
            },
            "verified_hashes": {
                "cp14_protocol_json_sha256": inputs["protocol_json_sha256"],
                "cp13_manifest_sha256": inputs["manifest_sha256"],
                "cp13_arrays_sha256": inputs["arrays_sha256"],
                "cp17_policies_sha256": inputs["cp17_checksums"][CP17_POLICIES_REL],
                "cp17_manifest_sha256": inputs["cp17_checksums"][CP17_MANIFEST_REL],
                "cp10_snapshot_file_sha256": inputs["snapshot_file_sha256"],
                "cp10_snapshot_canonical_sha256": inputs["snapshot_canonical_sha256"],
                "cp10_noise_model_sha256": inputs["noise_model_sha256"],
            },
            "protected_historical_hashes": inputs["protected_hashes"],
        },
        "cp18_train_held_out_mapping.json": {
            "schema_version": CP18_SCHEMA_VERSION,
            "total_instances": len(instances),
            "train_groups": inputs["train_groups"],
            "held_out_groups": inputs["test_groups"],
            "train_instances_count": len([i for i in instances if i["split"] == "train"]),
            "held_out_instances_count": len([i for i in instances if i["split"] == "test"]),
            "train_instance_ids": [i["instance_id"] for i in instances if i["split"] == "train"],
            "held_out_instance_ids": [i["instance_id"] for i in instances if i["split"] == "test"],
            "classical_failure_groups_in_training_only": ["D->E", "E->D"],
        },
        "cp18_policy_verification_report.json": {
            "schema_version": CP18_SCHEMA_VERSION,
            "cp17_policies_file": CP17_POLICIES_REL,
            "cp17_policies_sha256": inputs["cp17_checksums"][CP17_POLICIES_REL],
            "all_six_policies_verified": True,
            "held_out_instances_used": 0,
            "policies_modified_after_cp17": False,
            "p0_baseline": "parameter_free_uniform_feasible_superposition",
            "frozen_policies": [dict(policies_by_key[(enc, p)]) for enc in CP16A_ENCODINGS for p in (1, 2)],
        },
        "cp18_frozen_noise_model_report.json": {
            "schema_version": CP18_SCHEMA_VERSION,
            "snapshot_file": CP16A_SNAPSHOT_REL,
            "noise_model_sha256": inputs["noise_model_sha256"],
            "reconstruction_method": "AerSimulator.from_backend(backend, method='density_matrix')",
            "inspection": dict(inputs["noise_bundle"].inspection),
        },
        "cp18_calibration_provenance.json": {
            "schema_version": CP18_SCHEMA_VERSION,
            "snapshot_relpath": CP16A_SNAPSHOT_REL,
            "snapshot_file_sha256": inputs["snapshot_file_sha256"],
            "snapshot_canonical_sha256": inputs["snapshot_canonical_sha256"],
            "backend_name": inputs["snapshot"]["backend_name"],
            "backend_version": inputs["snapshot"]["backend_version"],
            "calibration_last_update_utc": inputs["snapshot"]["calibration_last_update_utc"],
            "authoritative_physical_layout_10q": list(CP16A_AUTHORITATIVE_LAYOUT),
            "legacy_cp09_layout_excluded": [0, 1, 2, 3, 4, 16, 5, 23, 6, 22],
        },
        "cp18_aer_config_manifest.json": {
            "schema_version": CP18_SCHEMA_VERSION,
            "simulation_method": "density_matrix",
            "enable_truncation": True,
            "optimization_level": CP16A_OPTIMIZATION_LEVEL,
            "seed_transpiler": CP16A_SEED_TRANSPILER,
            "trotter_steps": CP16A_TROTTER_STEPS,
            "shots_per_seed": int(shots_per_seed),
            "num_seeds": len(seeds),
            "unconditional_objective_convention": CP16A_UNCONDITIONAL_OBJECTIVE_CONVENTION,
            "binary_mixer_description": "Binary encoding with rank-one Grover-style projector mixer (NOT Grover search)",
        },
        "cp18_simulation_seed_manifest.json": {
            "schema_version": CP18_SCHEMA_VERSION,
            "preregistered_plan_b_seeds": list(seeds),
            "shots_per_seed": int(shots_per_seed),
            "total_shots_per_circuit": int(shots_per_seed) * len(seeds),
            "source_protocol": CP14_PROTOCOL_JSON_REL,
        },
        "cp18_circuit_manifest_675.json": {
            "schema_version": CP18_SCHEMA_VERSION,
            "num_circuits": len(circuit_entries),
            "circuits": circuit_entries,
        },
        "cp18_circuit_compilation_and_resources.json": {
            "schema_version": CP18_SCHEMA_VERSION,
            "num_circuits": len(circuit_entries),
            "qpy_archive_relpath": qpy_rel,
            "qpy_archive_sha256": qpy_sha,
            "max_noiseless_equivalence_abs_diff": max(
                float(c["noiseless_equivalence_max_abs_diff"]) for c in circuit_entries
            ),
            "max_calibration_missing_count": max(int(c["calibration_missing_count"]) for c in circuit_entries),
            "by_encoding_depth": [
                {
                    "encoding_name": enc,
                    "depth_p": dp,
                    "num_circuits": len([c for c in circuit_entries if c["encoding_name"] == enc and c["depth_p"] == dp]),
                    "mean_logical_depth": float(np.mean([c["logical_depth"] for c in circuit_entries if c["encoding_name"] == enc and c["depth_p"] == dp])),
                    "mean_transpiled_depth": float(np.mean([c["transpiled_depth"] for c in circuit_entries if c["encoding_name"] == enc and c["depth_p"] == dp])),
                    "mean_cz_count": float(np.mean([c["cz_count"] for c in circuit_entries if c["encoding_name"] == enc and c["depth_p"] == dp])),
                    "mean_swap_count": float(np.mean([c["swap_count"] for c in circuit_entries if c["encoding_name"] == enc and c["depth_p"] == dp])),
                }
                for enc in CP16A_ENCODINGS
                for dp in CP16A_EVAL_DEPTHS
            ],
        },
        "cp18_per_seed_raw_counts_6750.json": {
            "schema_version": CP18_SCHEMA_VERSION,
            "num_runs": len(per_seed_raw_counts_records),
            "runs": per_seed_raw_counts_records,
        },
        "cp18_per_seed_metrics_6750.json": {
            "schema_version": CP18_SCHEMA_VERSION,
            "num_runs": len(per_seed_metrics_records),
            "unconditional_objective_convention": CP16A_UNCONDITIONAL_OBJECTIVE_CONVENTION,
            "runs": per_seed_metrics_records,
        },
        "cp18_pooled_raw_counts_675.json": {
            "schema_version": CP18_SCHEMA_VERSION,
            "num_circuits": len(pooled_raw_counts_records),
            "circuits": pooled_raw_counts_records,
        },
        "cp18_pooled_circuit_metrics_675.json": {
            "schema_version": CP18_SCHEMA_VERSION,
            "num_circuits": len(pooled_circuit_metrics_records),
            "unconditional_objective_convention": CP16A_UNCONDITIONAL_OBJECTIVE_CONVENTION,
            "circuits": pooled_circuit_metrics_records,
        },
        "cp18_per_instance_metrics_675.json": {
            "schema_version": CP18_SCHEMA_VERSION,
            "num_circuits": len(per_instance_flat_rows),
            "circuits": per_instance_flat_rows,
        },
        "cp18_per_group_summaries_225.json": {
            "schema_version": CP18_SCHEMA_VERSION,
            "num_group_encoding_depth_rows": len(per_group_records),
            "groups": per_group_records,
        },
        "cp18_train_vs_held_out_summary.json": {
            "schema_version": CP18_SCHEMA_VERSION,
            "checkpoint": "CP-18",
            "scope_note": (
                "Descriptive Plan B Level B training (15 groups, 45 instances) vs held-out "
                "(10 groups, 30 instances) Aer summaries ONLY. Statistical hypothesis tests, "
                "p-values, and confidence intervals belong strictly to CP-19."
            ),
            "unconditional_objective_convention": CP16A_UNCONDITIONAL_OBJECTIVE_CONVENTION,
            "strata_by_split_encoding_depth": stratified_summaries,
        },
        "cp18_resource_ledger.json": {
            "schema_version": CP18_SCHEMA_VERSION,
            "checkpoint": "CP-18",
            "plan_id": "Plan_B_Level_B_Aer_Noise_Evaluation",
            "cobyla_evaluations": 0,
            "new_ideal_optimization_runs": 0,
            "held_out_oracle_optimizations": 0,
            "statevector_validation_evaluations": len(circuit_entries),
            "unique_circuits_compiled": len(circuit_entries),
            "configured_aer_runs": expected_runs,
            "executed_aer_runs": total_runs,
            "failed_aer_runs": len(failed_runs),
            "authorized_retries": len(authorized_retries),
            "shots_per_run": int(shots_per_seed),
            "total_aer_shots": total_shots,
            "ibm_runtime_calls": 0,
            "calibration_retrievals": 0,
            "qpu_jobs_submitted": 0,
            "qpu_shots": 0,
            "compilation_and_validation_wall_seconds": float(comp_elapsed_s),
            "aer_simulation_wall_seconds": float(sim_elapsed_s),
            "metric_reconstruction_wall_seconds": float(recon_elapsed_s),
            "total_wall_seconds": float(total_wall_s),
            "worker_processes_used": int(worker_count),
        },
        "cp18_failed_runs_and_retries_ledger.json": {
            "schema_version": CP18_SCHEMA_VERSION,
            "configured_runs": expected_runs,
            "successfully_executed_runs": total_runs,
            "failed_runs_count": len(failed_runs),
            "authorized_retries_count": len(authorized_retries),
            "failed_runs": failed_runs,
            "authorized_retries": authorized_retries,
            "retry_policy": "No blind retries; failures halted/recorded cleanly.",
        },
        "cp18_validation_report.json": {
            "schema_version": CP18_SCHEMA_VERSION,
            "all_passed": True,
            "checks": validation_checks,
            "max_noiseless_equivalence_abs_diff": max(
                float(c["noiseless_equivalence_max_abs_diff"]) for c in circuit_entries
            ),
            "min_pooled_feasible_shots": min(
                int(c["pooled_metrics"]["feasible_shots"]) for c in pooled_circuit_metrics_records
            ),
            "min_per_seed_feasible_shots": min(
                int(r["metrics"]["feasible_shots"]) for r in per_seed_metrics_records
            ),
        },
        "cp18_scientific_interpretation_and_limitations.json": {
            "schema_version": CP18_SCHEMA_VERSION,
            "scope_boundaries": [
                "Zero parameter optimization occurred in CP-18; all six policies remain frozen identically as selected in CP-17.",
                "Held-out instances (30 instances across 10 sequence groups) are strictly zero-shot evaluated.",
                "Binary encoding uses a rank-one Grover-style projector mixer, NOT Grover amplitude amplification search.",
                "180 secondary Plan B held-out oracle configurations are strictly excluded.",
                "No confirmatory statistical significance testing, p-values, Kendall's W, universal superiority, actual QPU claims, or quantum advantage claims are made in CP-18 (deferred to CP-19+).",
                "CP-13 failure groups D->E and E->D lie in Plan B training and do not establish quantum recovery; higher feasibility alone does not establish objective optimality.",
            ],
        },
    }

    artifact_checksums: dict[str, str] = {}
    if write_outputs:
        artifact_checksums[f"{CP18_RESULTS_DIR_REL}/cp18_audit_and_execution_plan.md"] = _file_sha256(
            out_dir / "cp18_audit_and_execution_plan.md"
        )
        artifact_checksums[qpy_rel] = qpy_sha
        for fname, payload in docs_map.items():
            rel = f"{CP18_RESULTS_DIR_REL}/{fname}"
            artifact_checksums[rel] = _write_json(root / rel, payload)
        # Write CSV exports
        inst_csv_fields = list(per_instance_flat_rows[0].keys())
        artifact_checksums[f"{CP18_RESULTS_DIR_REL}/cp18_per_instance_metrics_675.csv"] = _write_csv(
            out_dir / "cp18_per_instance_metrics_675.csv", per_instance_flat_rows, inst_csv_fields
        )
        grp_csv_fields = [k for k in per_group_records[0].keys() if k != "instance_ids"]
        artifact_checksums[f"{CP18_RESULTS_DIR_REL}/cp18_per_group_summaries_225.csv"] = _write_csv(
            out_dir / "cp18_per_group_summaries_225.csv", per_group_records, grp_csv_fields
        )
        _write_json(
            out_dir / "cp18_artifact_checksums.json",
            {
                "schema_version": CP18_SCHEMA_VERSION,
                "sha256": artifact_checksums,
                "verified_upstream_sha256": {
                    CP13_MANIFEST_REL: inputs["manifest_sha256"],
                    CP13_ARRAYS_REL: inputs["arrays_sha256"],
                    CP17_POLICIES_REL: inputs["cp17_checksums"][CP17_POLICIES_REL],
                    CP16A_SNAPSHOT_REL: inputs["snapshot_file_sha256"],
                    "frozen_cp10_3_noise_model": inputs["noise_model_sha256"],
                },
            },
        )

    return {
        "provenance_report": docs_map["cp18_provenance_report.json"],
        "train_vs_held_out_summary": docs_map["cp18_train_vs_held_out_summary.json"],
        "resource_ledger": docs_map["cp18_resource_ledger.json"],
        "validation_report": docs_map["cp18_validation_report.json"],
        "per_instance_metrics": docs_map["cp18_per_instance_metrics_675.json"],
        "per_group_summaries": docs_map["cp18_per_group_summaries_225.json"],
        "per_seed_metrics": docs_map["cp18_per_seed_metrics_6750.json"],
        "artifact_checksums": artifact_checksums,
    }

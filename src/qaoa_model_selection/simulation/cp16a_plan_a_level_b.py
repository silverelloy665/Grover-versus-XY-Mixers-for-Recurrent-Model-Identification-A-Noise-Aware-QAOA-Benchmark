"""CP-16A: Plan A Level B Aer noise evaluation under frozen IBM calibration.

Authorized scope ONLY:
  - Evaluates the 270 pre-registered Plan A primary circuits:
    30 instances (15 train + 15 held-out across 10 sequence groups)
    x 3 encodings (one_hot, domain_wall, binary_grover)
    x 3 depths (p=0 parameter-free baseline; p=1,2 frozen CP-15 shared policies).
  - Runs each transpiled circuit across 5 pre-registered Aer seeds (2000..2004)
    at 2,048 shots/seed on AerSimulator(method="density_matrix", enable_truncation=True)
    reconstructed offline from the frozen CP-10.3 ibm_fez calibration snapshot.

Prohibited in CP-16A: parameter optimization, held-out tuning, Plan B,
held-out hypothesis tests (p-values / CIs), IBM Runtime access, or QPU jobs.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import importlib.metadata as importlib_metadata
import io
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import time
from typing import Any

import numpy as np
from qiskit import QuantumCircuit, qpy
from qiskit_aer import AerSimulator

from qaoa_model_selection.circuits.qaoa import build_qaoa_circuit
from qaoa_model_selection.dynamics.multi_instance import (
    CP13_ARRAYS_REL,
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
from qaoa_model_selection.optimisation.exact_solver import (
    solve_dynamic_programming,
    solve_exhaustive,
)
from qaoa_model_selection.optimisation.qaoa_optimizer import (
    compute_cost_normalization,
    mixer_spectral_width,
    normalized_to_circuit_angles,
)
from qaoa_model_selection.simulation.cp14_protocol import (
    CP14_2_PLAN_A_HASH_SALT,
    CP14_PROTECTED_RELS,
    CP14_PROTOCOL_JSON_REL,
    select_plan_a_group_subset,
    validate_cp14_protocol_consistency,
)
from qaoa_model_selection.simulation.hardware_pilot import (
    compute_circuit_sha256,
    estimate_circuit_duration_seconds,
)
from qaoa_model_selection.simulation.noise_model import (
    compute_snapshot_sha256,
    reconstruct_frozen_backend_and_noise_model,
)
from qaoa_model_selection.simulation.noisy_benchmark import (
    compile_qaoa_circuit_for_backend,
    evaluate_counts_metrics,
    validate_compiled_circuit_equivalence,
)
from qaoa_model_selection.simulation.statevector import evaluate_qaoa_statevector

CP16A_SCHEMA_VERSION = "1.0.0"
CP16A_RESULTS_DIR_REL = "results/cp16a_plan_a_level_b"
CP16A_DOCS_REL = "docs/cp16a_plan_a_level_b.md"

CP16A_SNAPSHOT_REL = (
    "configs/backend_snapshots/ibm_fez_calibration_cp10_20261219T154053Z.json"
)
EXPECTED_CP10_3_SNAPSHOT_FILE_SHA256 = (
    "da9a385864e89352849dacf31b81b79791ec39242338b83c8a8d868063dcc36e"
)
EXPECTED_CP10_3_SNAPSHOT_CANONICAL_SHA256 = (
    "8679a79a6323b5c07ef15acc11ef390cf1aef1899c0f780416d3f2907ee3c511"
)
EXPECTED_CP10_3_NOISE_MODEL_SHA256 = (
    "b66e897b813a46c3f46ca9a1d26f3a6ad9ca7db7d9c934329d211bdb0268c25a"
)

CP15_CHECKSUMS_REL = "results/cp15_plan_a_level_a/cp15_artifact_checksums.json"
CP15_POLICIES_REL = "results/cp15_plan_a_level_a/cp15_selected_shared_policies.json"
CP15_MANIFEST_REL = "results/cp15_plan_a_level_a/cp15_execution_manifest.json"
EXPECTED_CP15_POLICIES_SHA256 = (
    "fc8811fcb8bb5f9a4477d74312e8d953a2494469e6af9a03b1a22fd661cc73cd"
)
EXPECTED_CP15_MANIFEST_SHA256 = (
    "a1566b037cf4111bd543d2db66726884f79c59ca3da403d073221c59f0dc1c8d"
)

CP16A_AUTHORITATIVE_LAYOUT: tuple[int, ...] = (140, 141, 142, 143, 144, 145, 136, 123, 124, 122)
CP16A_ENCODINGS: tuple[str, ...] = ("one_hot", "domain_wall", "binary_grover")
CP16A_EVAL_DEPTHS: tuple[int, ...] = (0, 1, 2)
CP16A_AER_SEEDS: tuple[int, ...] = (2000, 2001, 2002, 2003, 2004)
CP16A_SHOTS_PER_SEED = 2048
CP16A_OPTIMIZATION_LEVEL = 1
CP16A_SEED_TRANSPILER = 42
CP16A_TROTTER_STEPS = 1
CP16A_UNCONDITIONAL_OBJECTIVE_CONVENTION = (
    "feasible_sum_zero_for_invalid_bitstrings_no_artificial_penalty"
)

_WORKER_SIMULATOR: AerSimulator | None = None
_WORKER_LAYOUT: tuple[int, ...] | None = None


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _encoding_by_name(name: str) -> OneHotEncoding | DomainWallEncoding | BinaryGroverEncoding:
    registry = {
        "one_hot": OneHotEncoding(),
        "domain_wall": DomainWallEncoding(),
        "binary_grover": BinaryGroverEncoding(),
    }
    if name not in registry:
        raise ValueError(f"Unsupported encoding {name!r}; expected one of {tuple(registry)}.")
    return registry[name]


def _json_safe_float(value: float | None) -> float | None:
    if value is None:
        return None
    f = float(value)
    return f if math.isfinite(f) else None


def _write_json(path: Path, payload: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8")
    return _file_sha256(path)


def _git_info(repo_root: Path) -> dict[str, Any]:
    def _run(args: list[str]) -> str:
        res = subprocess.run(
            ["git", *args],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        return res.stdout.strip()

    return {
        "branch": _run(["rev-parse", "--abbrev-ref", "HEAD"]),
        "head_commit": _run(["rev-parse", "HEAD"]),
        "is_dirty_tree": bool(_run(["status", "--porcelain"])),
    }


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
    versions: dict[str, str] = {"python": platform.python_version()}
    for pkg in pkgs:
        try:
            versions[pkg] = importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            versions[pkg] = "not-installed"
    return versions


def _normalize_gate_param(param: Any) -> Any:
    if isinstance(param, np.ndarray):
        return [_normalize_gate_param(x) for x in param.tolist()]
    if isinstance(param, (list, tuple)):
        return [_normalize_gate_param(x) for x in param]
    if isinstance(param, (complex, np.complexfloating)):
        return {"real": float(param.real), "imag": float(param.imag)}
    return float(param)


def _compute_logical_circuit_sha256(circuit: QuantumCircuit) -> str:
    """Compute a deterministic SHA-256 over a logical circuit including complex/matrix gates."""
    ops: list[list[Any]] = []
    for inst in circuit.data:
        qargs = [int(circuit.find_bit(q).index) for q in inst.qubits]
        cargs = [int(circuit.find_bit(c).index) for c in inst.clbits]
        params = [_normalize_gate_param(p) for p in inst.operation.params]
        ops.append([str(inst.operation.name), params, qargs, cargs])
    payload = {
        "name": str(circuit.name),
        "num_qubits": int(circuit.num_qubits),
        "num_clbits": int(circuit.num_clbits),
        "ops": ops,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _canonical_counts(counts: Mapping[str, int]) -> dict[str, int]:
    return {str(k).replace(" ", ""): int(v) for k, v in sorted(counts.items()) if int(v) > 0}


def _pool_counts(count_dicts: Sequence[Mapping[str, int]]) -> dict[str, int]:
    pooled: dict[str, int] = {}
    for counts in count_dicts:
        for bs, cnt in counts.items():
            key = str(bs).replace(" ", "")
            pooled[key] = pooled.get(key, 0) + int(cnt)
    return {k: pooled[k] for k in sorted(pooled)}


def _descriptive_stats(values: Sequence[float | None]) -> dict[str, Any]:
    cleaned = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    n = len(cleaned)
    if n == 0:
        return {"n_valid": 0, "mean": None, "std": None, "min": None, "max": None}
    arr = np.asarray(cleaned, dtype=np.float64)
    return {
        "n_valid": n,
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if n > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _evaluate_cp16a_counts_metrics(
    counts: Mapping[str, int],
    encoding: OneHotEncoding | DomainWallEncoding | BinaryGroverEncoding,
    raw_matrix: np.ndarray,
    gamma_s: float,
    ideal_feasible_dist: Mapping[tuple[str, ...], float],
    optimal_labels: tuple[str, ...],
    runner_up_labels: tuple[str, ...],
    classical_min_cost: float,
    cost_range: float,
) -> dict[str, Any]:
    """Compute feasibility, conditional, and clearly distinguished unconditional metrics."""
    base = evaluate_counts_metrics(
        counts=counts,
        encoding=encoding,
        cost_matrix=raw_matrix,
        switching_penalty=gamma_s,
        ideal_feasible_distribution=ideal_feasible_dist,
        optimal_labels=optimal_labels,
        runner_up_labels=runner_up_labels,
        classical_min_cost=classical_min_cost,
    )
    feas_prob = float(base["feasible_probability"])
    inv_prob = float(base["invalid_probability"])
    if not math.isclose(feas_prob + inv_prob, 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise AssertionError(f"Feasible + invalid probabilities != 1: {feas_prob + inv_prob}")

    feas_shots = int(base["feasible_shots"])
    cond_cost = _json_safe_float(base["conditional_expected_cost"])
    cond_gap = _json_safe_float(base["conditional_optimality_gap"])
    norm_cond_gap = (
        float(cond_gap / cost_range) if cond_gap is not None and cost_range > 0.0 else None
    )

    opt_key = "|".join(optimal_labels)
    run_key = "|".join(runner_up_labels)
    cond_dist = base["empirical_conditional_probabilities"]
    opt_cond_prob = float(cond_dist[opt_key]) if feas_shots > 0 else None
    run_cond_prob = float(cond_dist[run_key]) if feas_shots > 0 else None

    # Unconditional expected objective assigns 0 contribution to invalid shots
    # because classical model-selection cost C(s) is undefined outside F:
    # sum_{s in F} (n_s / N_shots) * C(s) = P_feas * E[C | F].
    uncond_feasible_sum = (
        float(feas_prob * cond_cost) if (feas_shots > 0 and cond_cost is not None) else 0.0
    )

    tvd_full = float(base["tvd_full_vs_ideal_statevector"])
    if tvd_full + 1e-12 < inv_prob:
        raise AssertionError(f"TVD_full ({tvd_full}) < P_invalid ({inv_prob})")

    return {
        "total_shots": int(base["total_shots"]),
        "feasible_shots": feas_shots,
        "invalid_shots": int(base["invalid_shots"]),
        "feasible_probability": feas_prob,
        "invalid_probability": inv_prob,
        "optimal_probability": float(base["optimal_probability"]),
        "runner_up_probability": float(base["runner_up_probability"]),
        "optimal_conditional_probability": opt_cond_prob,
        "runner_up_conditional_probability": run_cond_prob,
        "conditional_expected_cost": cond_cost,
        "conditional_optimality_gap": cond_gap,
        "normalized_conditional_optimality_gap": norm_cond_gap,
        "unconditional_feasible_sum_objective": uncond_feasible_sum,
        "unconditional_objective_convention": CP16A_UNCONDITIONAL_OBJECTIVE_CONVENTION,
        "tvd_full_vs_ideal_statevector": tvd_full,
        "tvd_conditional_feasible_vs_ideal_statevector": float(
            base["tvd_conditional_feasible_vs_ideal_statevector"]
        ),
    }


def load_and_verify_cp16a_inputs(repo_root: str | Path) -> dict[str, Any]:
    """Verify CP-13/14/15/10.3 prerequisites offline and load Plan A instances + frozen policies."""
    root = Path(repo_root).resolve()

    # 1. Verify CP-14.3 finalized protocol & protected hashes.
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
        raise RuntimeError(
            f"CP-13 manifest SHA-256 mismatch: {manifest_sha} != {EXPECTED_CP13_MANIFEST_SHA256}"
        )
    if arrays_sha != EXPECTED_CP13_ARRAYS_SHA256:
        raise RuntimeError(
            f"CP-13 arrays SHA-256 mismatch: {arrays_sha} != {EXPECTED_CP13_ARRAYS_SHA256}"
        )

    # 3. Verify CP-15 checksums, selected policies, and execution manifest.
    cp15_checksums_doc = json.loads((root / CP15_CHECKSUMS_REL).read_text(encoding="utf-8"))
    cp15_verified_checksums: dict[str, str] = {}
    for rel, expected_sha in cp15_checksums_doc["sha256"].items():
        fpath = root / rel
        if not fpath.is_file():
            raise FileNotFoundError(f"CP-15 artifact missing: {fpath}")
        actual_sha = _file_sha256(fpath)
        if actual_sha != expected_sha:
            raise RuntimeError(
                f"CP-15 checksum mismatch for {rel}: expected {expected_sha}, got {actual_sha}"
            )
        cp15_verified_checksums[rel] = actual_sha

    if cp15_verified_checksums[CP15_POLICIES_REL] != EXPECTED_CP15_POLICIES_SHA256:
        raise RuntimeError(
            "CP-15 selected policies SHA-256 mismatch: "
            f"{cp15_verified_checksums[CP15_POLICIES_REL]} != {EXPECTED_CP15_POLICIES_SHA256}"
        )
    if cp15_verified_checksums[CP15_MANIFEST_REL] != EXPECTED_CP15_MANIFEST_SHA256:
        raise RuntimeError(
            "CP-15 execution manifest SHA-256 mismatch: "
            f"{cp15_verified_checksums[CP15_MANIFEST_REL]} != {EXPECTED_CP15_MANIFEST_SHA256}"
        )

    policies_doc = json.loads((root / CP15_POLICIES_REL).read_text(encoding="utf-8"))
    policies_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    for pol in policies_doc["selected_policies"]:
        if int(pol["held_out_instances_used"]) != 0:
            raise RuntimeError(f"CP-15 policy contamination: held_out_instances_used != 0 in {pol}")
        key = (str(pol["encoding_name"]), int(pol["depth_p"]))
        policies_by_key[key] = dict(pol)

    expected_policy_keys = {(enc, p) for enc in CP16A_ENCODINGS for p in (1, 2)}
    if set(policies_by_key.keys()) != expected_policy_keys:
        raise RuntimeError(
            f"Expected policy keys {sorted(expected_policy_keys)}, got {sorted(policies_by_key)}"
        )

    # 4. Verify frozen CP-10.3 snapshot & reconstruct noise model offline.
    snap_path = root / CP16A_SNAPSHOT_REL
    snap_file_sha = _file_sha256(snap_path)
    if snap_file_sha != EXPECTED_CP10_3_SNAPSHOT_FILE_SHA256:
        raise RuntimeError(
            f"CP-10.3 snapshot file SHA-256 mismatch: {snap_file_sha} != {EXPECTED_CP10_3_SNAPSHOT_FILE_SHA256}"
        )
    frozen_backend, noise_bundle, snapshot, noise_model_sha = (
        reconstruct_frozen_backend_and_noise_model(
            snap_path,
            simulation_method="density_matrix",
        )
    )
    snap_canonical_sha = compute_snapshot_sha256(snapshot)
    if snap_canonical_sha != EXPECTED_CP10_3_SNAPSHOT_CANONICAL_SHA256:
        raise RuntimeError(
            f"CP-10.3 snapshot canonical SHA-256 mismatch: {snap_canonical_sha} != "
            f"{EXPECTED_CP10_3_SNAPSHOT_CANONICAL_SHA256}"
        )
    if noise_model_sha != EXPECTED_CP10_3_NOISE_MODEL_SHA256:
        raise RuntimeError(
            f"CP-10.3 noise-model SHA-256 mismatch: {noise_model_sha} != "
            f"{EXPECTED_CP10_3_NOISE_MODEL_SHA256}"
        )

    # Verify protocol pre-registered layout & Level B schedule match CP16A constants.
    proto_layout = tuple(
        int(q)
        for q in protocol["evaluation_hierarchy"]["level_b_frozen_aer"][
            "authoritative_physical_layout"
        ]["ordered_10q_prefix"]
    )
    if proto_layout != CP16A_AUTHORITATIVE_LAYOUT:
        raise RuntimeError(f"Protocol layout {proto_layout} != {CP16A_AUTHORITATIVE_LAYOUT}")
    plan_a_design = protocol["execution_plans"]["plan_a_conservative"]["design"]
    if int(plan_a_design["aer_repetitions_per_circuit"]) != len(CP16A_AER_SEEDS):
        raise RuntimeError("Protocol Plan A aer_repetitions_per_circuit mismatch.")
    if int(plan_a_design["aer_shots_per_repetition"]) != CP16A_SHOTS_PER_SEED:
        raise RuntimeError("Protocol Plan A aer_shots_per_repetition mismatch.")

    # 5. Load all 30 Plan A instances (15 train + 15 held-out) with exact classical references.
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    npz = np.load(arrays_path)
    all_raw_costs = np.asarray(npz["raw_costs"], dtype=np.float64)

    plan_a_sel = select_plan_a_group_subset(
        manifest, salt=CP14_2_PLAN_A_HASH_SALT, train_k=5, test_k=5
    )
    proto_subset = protocol["execution_plans"]["plan_a_conservative"]["group_selection"]
    if (
        plan_a_sel["train_groups_subset"] != proto_subset["train_groups_subset"]
        or plan_a_sel["test_groups_subset"] != proto_subset["test_groups_subset"]
    ):
        raise RuntimeError("Plan A subset mismatch between selector and protocol JSON.")

    train_groups = list(plan_a_sel["train_groups_subset"])
    test_groups = list(plan_a_sel["test_groups_subset"])
    train_id_set = set(plan_a_sel["train_instance_ids"])
    test_id_set = set(plan_a_sel["test_instance_ids"])
    selected_id_set = train_id_set | test_id_set
    if len(train_id_set) != 15 or len(test_id_set) != 15 or (train_id_set & test_id_set):
        raise RuntimeError("Invalid Plan A train/test instance ID sets.")

    candidate_labels = tuple(str(m["label"]) for m in manifest["candidate_models"])
    plan_a_instances: list[dict[str, Any]] = []
    group_counts: dict[str, int] = {g: 0 for g in [*train_groups, *test_groups]}

    for idx, entry in enumerate(manifest["instances"]):
        inst_id = str(entry["instance_id"])
        if inst_id not in selected_id_set:
            continue
        seq_key = str(entry["true_sequence_key"])
        expected_split = "train" if inst_id in train_id_set else "test"
        allowed_groups = train_groups if expected_split == "train" else test_groups
        if entry["split"] != expected_split or seq_key not in allowed_groups:
            raise RuntimeError(f"Plan A partition error for {inst_id!r}.")
        group_counts[seq_key] += 1

        raw_matrix = np.asarray(all_raw_costs[idx], dtype=np.float64).copy()
        gamma_s = float(entry["switching_penalty"])
        exh = solve_exhaustive(
            raw_matrix, switching_penalty=gamma_s, candidate_labels=candidate_labels
        )
        dp = solve_dynamic_programming(
            raw_matrix, switching_penalty=gamma_s, candidate_labels=candidate_labels
        )
        if exh.best_labels != dp.best_labels or not math.isclose(
            exh.min_cost, dp.min_cost, rel_tol=1e-12, abs_tol=1e-12
        ):
            raise RuntimeError(f"Exact DP/exhaustive mismatch on {inst_id}.")
        if list(dp.best_labels or ()) != list(entry["dp_optimal_labels"]):
            raise RuntimeError(f"Saved manifest DP optimal labels mismatch on {inst_id}.")

        norm_info = compute_cost_normalization(raw_matrix, gamma_s)
        optimal_labels = tuple(str(lbl) for lbl in (exh.best_labels or ()))
        runner_up_labels = tuple(str(lbl) for lbl in (exh.second_best_labels or ()))
        if len(optimal_labels) != 2 or len(runner_up_labels) != 2:
            raise RuntimeError(f"Invalid optimal/runner-up labels on {inst_id}.")

        plan_a_instances.append(
            {
                "instance_index": idx,
                "instance_id": inst_id,
                "sequence_group": seq_key,
                "true_labels": list(entry["true_labels"]),
                "realization_index": int(entry["realization_index"]),
                "split": expected_split,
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

    if len(plan_a_instances) != 30 or any(c != 3 for c in group_counts.values()):
        raise RuntimeError(f"Plan A instance/group count mismatch: {group_counts}")
    plan_a_instances.sort(key=lambda r: int(r["instance_index"]))

    return {
        "repo_root": root,
        "protocol_json_sha256": _file_sha256(root / CP14_PROTOCOL_JSON_REL),
        "manifest_sha256": manifest_sha,
        "arrays_sha256": arrays_sha,
        "protected_hashes": protected_hashes,
        "cp15_checksums": cp15_verified_checksums,
        "policies_by_key": policies_by_key,
        "frozen_backend": frozen_backend,
        "noise_bundle": noise_bundle,
        "snapshot": snapshot,
        "snapshot_file_sha256": snap_file_sha,
        "snapshot_canonical_sha256": snap_canonical_sha,
        "noise_model_sha256": noise_model_sha,
        "train_groups": train_groups,
        "test_groups": test_groups,
        "train_instance_ids": [r["instance_id"] for r in plan_a_instances if r["split"] == "train"],
        "test_instance_ids": [r["instance_id"] for r in plan_a_instances if r["split"] == "test"],
        "plan_a_instances": plan_a_instances,
    }


def _init_aer_worker(snapshot_path_str: str) -> None:
    """Reconstruct the frozen density-matrix AerSimulator once per worker process."""
    global _WORKER_SIMULATOR, _WORKER_LAYOUT
    frozen_backend, bundle, _, noise_sha = reconstruct_frozen_backend_and_noise_model(
        Path(snapshot_path_str),
        simulation_method="density_matrix",
    )
    if noise_sha != EXPECTED_CP10_3_NOISE_MODEL_SHA256:
        raise RuntimeError(f"Worker noise SHA mismatch: {noise_sha}")
    sim = bundle.simulator
    if not bool(getattr(sim.options, "enable_truncation", False)):
        sim.set_options(enable_truncation=True)
    _WORKER_SIMULATOR = sim
    _WORKER_LAYOUT = CP16A_AUTHORITATIVE_LAYOUT


def _run_circuit_seeds_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Execute one pre-compiled QPY circuit across the 5 pre-registered Aer seeds."""
    if _WORKER_SIMULATOR is None:
        raise RuntimeError("Worker AerSimulator not initialized.")
    qpy_bytes = task["compiled_qpy_bytes"]
    loaded = qpy.load(io.BytesIO(qpy_bytes))
    if len(loaded) != 1:
        raise RuntimeError(f"Expected 1 QPY circuit, got {len(loaded)}")
    compiled_circuit: QuantumCircuit = loaded[0]
    if compute_circuit_sha256(compiled_circuit) != str(task["compiled_circuit_sha256"]):
        raise RuntimeError(
            f"Compiled circuit SHA mismatch inside worker for {task['circuit_id']}"
        )

    shots = int(task["shots_per_seed"])
    seeds = tuple(int(s) for s in task["seeds"])
    per_seed_counts: list[dict[str, Any]] = []
    for seed in seeds:
        t0 = time.perf_counter()
        result = _WORKER_SIMULATOR.run(compiled_circuit, shots=shots, seed_simulator=seed).result()
        elapsed_s = time.perf_counter() - t0
        raw_counts = _canonical_counts(result.get_counts(0))
        if int(sum(raw_counts.values())) != shots:
            raise RuntimeError(
                f"Shot sum mismatch for {task['circuit_id']} seed={seed}: "
                f"{sum(raw_counts.values())} != {shots}"
            )
        per_seed_counts.append(
            {
                "aer_seed": seed,
                "shots": shots,
                "elapsed_seconds": float(elapsed_s),
                "raw_counts": raw_counts,
            }
        )

    return {
        "circuit_id": str(task["circuit_id"]),
        "per_seed_counts": per_seed_counts,
    }


def _build_and_compile_circuit_entry(
    inst: Mapping[str, Any],
    encoding_name: str,
    depth_p: int,
    policy: Mapping[str, Any] | None,
    frozen_backend: Any,
    snapshot: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], bytes]:
    """Build logical QAOA circuit, compute ideal SV ref, transpile, and validate."""
    encoding = _encoding_by_name(encoding_name)
    raw_matrix = np.asarray(inst["raw_cost_matrix"], dtype=np.float64)
    gamma_s = float(inst["switching_penalty"])
    cost_range = float(inst["cost_range_r_c"])
    _, delta_total = mixer_spectral_width(encoding, num_windows=2)

    if depth_p == 0:
        if policy is not None:
            raise ValueError("p=0 must be parameter-free and receive policy=None.")
        norm_gammas: list[float] = []
        norm_betas: list[float] = []
        gammas: tuple[float, ...] = ()
        betas: tuple[float, ...] = ()
        policy_id = "p0_parameter_free"
        policy_type = "parameter_free_uniform_superposition"
        policy_source_id = "none"
    else:
        if policy is None:
            raise ValueError(f"Missing frozen CP-15 policy for ({encoding_name}, p={depth_p}).")
        norm_gammas = [float(x) for x in policy["selected_normalized_gammas"]]
        norm_betas = [float(x) for x in policy["selected_normalized_betas"]]
        if len(norm_gammas) != depth_p or len(norm_betas) != depth_p:
            raise ValueError(f"Policy length mismatch for ({encoding_name}, p={depth_p}).")
        gammas, betas = normalized_to_circuit_angles(
            norm_gammas,
            norm_betas,
            cost_range=cost_range,
            mixer_total_width=float(delta_total),
        )
        policy_id = str(policy["candidate_id"])
        policy_type = str(policy["candidate_type"])
        policy_source_id = str(policy["source_instance_id"])

    qaoa_art = build_qaoa_circuit(
        encoding=encoding,
        cost_matrix=raw_matrix,
        switching_penalty=gamma_s,
        gammas=gammas,
        betas=betas,
        trotter_steps=CP16A_TROTTER_STEPS,
    )
    sv_res = evaluate_qaoa_statevector(qaoa_art)
    if abs(float(sv_res.feasible_probability) - 1.0) > 1e-10:
        raise RuntimeError(
            f"Ideal feasibility leakage on {inst['instance_id']} {encoding_name} p={depth_p}: "
            f"{sv_res.feasible_probability}"
        )

    optimal_labels = tuple(inst["classical_optimal_labels"])
    runner_up_labels = tuple(inst["classical_runner_up_labels"])
    ideal_feasible_dist = dict(sv_res.feasible_distribution)
    ideal_opt_prob = float(ideal_feasible_dist.get(optimal_labels, 0.0))
    ideal_runner_prob = float(ideal_feasible_dist.get(runner_up_labels, 0.0))
    ideal_expected_cost = float(sv_res.expected_objective)
    ideal_opt_gap = ideal_expected_cost - float(inst["classical_min_cost"])

    compiled_art = compile_qaoa_circuit_for_backend(
        qaoa_art,
        backend=frozen_backend,
        physical_qubits_prefix=CP16A_AUTHORITATIVE_LAYOUT,
        snapshot=snapshot,
        optimization_level=CP16A_OPTIMIZATION_LEVEL,
        seed_transpiler=CP16A_SEED_TRANSPILER,
    )
    eq_check = validate_compiled_circuit_equivalence(
        compiled_art,
        encoding=encoding,
        ideal_sv_result=sv_res,
        num_windows=2,
        atol=1e-10,
    )
    if not bool(eq_check["passed"]):
        raise RuntimeError(
            f"Transpiled noiseless equivalence failed for {inst['instance_id']} "
            f"{encoding_name} p={depth_p}: {eq_check}"
        )
    cal_audit = dict(compiled_art.calibration_audit)
    if not bool(cal_audit.get("all_used_instructions_covered", False)):
        raise RuntimeError(
            f"Missing calibration entries on transpiled circuit {inst['instance_id']} "
            f"{encoding_name} p={depth_p}: {cal_audit}"
        )

    logical_sha = _compute_logical_circuit_sha256(qaoa_art.circuit)
    compiled_sha = compute_circuit_sha256(compiled_art.compiled_circuit)
    duration_s = estimate_circuit_duration_seconds(compiled_art.compiled_circuit, snapshot)
    buf = io.BytesIO()
    qpy.dump(compiled_art.compiled_circuit, buf)
    qpy_bytes = buf.getvalue()

    circuit_id = f"{inst['instance_id']}__{encoding_name}__p{depth_p}"
    metadata = {
        "circuit_id": circuit_id,
        "instance_index": int(inst["instance_index"]),
        "instance_id": str(inst["instance_id"]),
        "sequence_group": str(inst["sequence_group"]),
        "true_labels": list(inst["true_labels"]),
        "realization_index": int(inst["realization_index"]),
        "split": str(inst["split"]),
        "dataset_seed": int(inst["dataset_seed"]),
        "encoding_name": encoding_name,
        "depth_p": int(depth_p),
        "trotter_steps": CP16A_TROTTER_STEPS,
        "policy_candidate_id": policy_id,
        "policy_type": policy_type,
        "policy_source_instance_id": policy_source_id,
        "normalized_gammas": norm_gammas,
        "normalized_betas": norm_betas,
        "circuit_gammas": [float(g) for g in gammas],
        "circuit_betas": [float(b) for b in betas],
        "cost_range_r_c": cost_range,
        "mixer_spectral_width_delta_total": float(delta_total),
        "classical_optimal_labels": list(optimal_labels),
        "classical_runner_up_labels": list(runner_up_labels),
        "classical_min_cost": float(inst["classical_min_cost"]),
        "classical_runner_up_cost": float(inst["classical_runner_up_cost"]),
        "num_logical_qubits": int(qaoa_art.circuit.num_qubits),
        "physical_layout": list(compiled_art.initial_layout),
        "logical_depth": int(qaoa_art.circuit.depth()),
        "transpiled_depth": int(compiled_art.transpiled_depth),
        "one_qubit_gate_count": int(compiled_art.one_qubit_gate_count),
        "two_qubit_gate_count": int(compiled_art.two_qubit_gate_count),
        "cz_count": int(compiled_art.cz_count),
        "swap_count": int(compiled_art.swap_count),
        "decomposed_gate_counts": dict(compiled_art.decomposed_gate_counts),
        "duration_seconds": _json_safe_float(duration_s),
        "logical_circuit_sha256": logical_sha,
        "compiled_circuit_sha256": compiled_sha,
        "noiseless_equivalence_max_abs_diff": float(eq_check["max_feasible_probability_diff"]),
        "noiseless_equivalence_passed": bool(eq_check["passed"]),
        "calibration_missing_count": 0,
        "ideal_feasible_probability": float(sv_res.feasible_probability),
        "ideal_optimal_probability": ideal_opt_prob,
        "ideal_runner_up_probability": ideal_runner_prob,
        "ideal_expected_cost": ideal_expected_cost,
        "ideal_optimality_gap": ideal_opt_gap,
        "ideal_normalized_optimality_gap": float(ideal_opt_gap / cost_range),
    }
    runtime_context = {
        "encoding": encoding,
        "raw_matrix": raw_matrix,
        "gamma_s": gamma_s,
        "ideal_feasible_dist": ideal_feasible_dist,
        "optimal_labels": optimal_labels,
        "runner_up_labels": runner_up_labels,
        "classical_min_cost": float(inst["classical_min_cost"]),
        "cost_range": cost_range,
    }
    return metadata, runtime_context, qpy_bytes


def _summarize_group_records(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute descriptive summary over pooled circuit records for one stratum."""
    n_circuits = len(records)
    if n_circuits == 0:
        return {"num_circuits": 0}
    first = records[0]
    p_feas_vals = [float(r["pooled_metrics"]["feasible_probability"]) for r in records]
    p_inv_vals = [float(r["pooled_metrics"]["invalid_probability"]) for r in records]
    p_opt_vals = [float(r["pooled_metrics"]["optimal_probability"]) for r in records]
    p_opt_cond_vals = [r["pooled_metrics"]["optimal_conditional_probability"] for r in records]
    cond_cost_vals = [r["pooled_metrics"]["conditional_expected_cost"] for r in records]
    cond_gap_vals = [r["pooled_metrics"]["conditional_optimality_gap"] for r in records]
    norm_cond_gap_vals = [r["pooled_metrics"]["normalized_conditional_optimality_gap"] for r in records]
    uncond_cost_vals = [r["pooled_metrics"]["unconditional_feasible_sum_objective"] for r in records]
    tvd_full_vals = [float(r["pooled_metrics"]["tvd_full_vs_ideal_statevector"]) for r in records]
    ideal_opt_vals = [float(r["ideal_optimal_probability"]) for r in records]
    ideal_cost_vals = [float(r["ideal_expected_cost"]) for r in records]

    # Compute equal-weight sequence-group means (3 noise realizations per group).
    by_group: dict[str, list[Mapping[str, Any]]] = {}
    for rec in records:
        by_group.setdefault(str(rec["sequence_group"]), []).append(rec)

    def _group_mean(extractor: Any) -> dict[str, Any]:
        grp_means: list[float] = []
        for g_recs in by_group.values():
            vals = [float(v) for v in (extractor(r) for r in g_recs) if v is not None]
            if len(vals) == len(g_recs) and vals:
                grp_means.append(float(np.mean(vals)))
        return _descriptive_stats(grp_means)

    return {
        "split": str(first["split"]),
        "encoding_name": str(first["encoding_name"]),
        "depth_p": int(first["depth_p"]),
        "num_circuits": n_circuits,
        "num_sequence_groups": len(by_group),
        "total_shots": int(sum(int(r["pooled_metrics"]["total_shots"]) for r in records)),
        "mean_transpiled_depth": float(np.mean([r["transpiled_depth"] for r in records])),
        "mean_cz_count": float(np.mean([r["cz_count"] for r in records])),
        "mean_swap_count": float(np.mean([r["swap_count"] for r in records])),
        "ideal_optimal_probability": _descriptive_stats(ideal_opt_vals),
        "ideal_expected_cost": _descriptive_stats(ideal_cost_vals),
        "pooled_feasible_probability": _descriptive_stats(p_feas_vals),
        "pooled_invalid_probability": _descriptive_stats(p_inv_vals),
        "pooled_optimal_probability": _descriptive_stats(p_opt_vals),
        "pooled_optimal_conditional_probability": _descriptive_stats(p_opt_cond_vals),
        "pooled_conditional_expected_cost": _descriptive_stats(cond_cost_vals),
        "pooled_conditional_optimality_gap": _descriptive_stats(cond_gap_vals),
        "pooled_normalized_conditional_optimality_gap": _descriptive_stats(norm_cond_gap_vals),
        "pooled_unconditional_feasible_sum_objective": _descriptive_stats(uncond_cost_vals),
        "pooled_tvd_full_vs_ideal": _descriptive_stats(tvd_full_vals),
        "sequence_group_means": {
            "feasible_probability": _group_mean(
                lambda r: r["pooled_metrics"]["feasible_probability"]
            ),
            "optimal_probability": _group_mean(
                lambda r: r["pooled_metrics"]["optimal_probability"]
            ),
            "conditional_expected_cost": _group_mean(
                lambda r: r["pooled_metrics"]["conditional_expected_cost"]
            ),
            "unconditional_feasible_sum_objective": _group_mean(
                lambda r: r["pooled_metrics"]["unconditional_feasible_sum_objective"]
            ),
        },
        "unconditional_objective_convention": CP16A_UNCONDITIONAL_OBJECTIVE_CONVENTION,
    }


def run_cp16a_plan_a_level_b(
    repo_root: str | Path = ".",
    *,
    aer_seeds: Sequence[int] = CP16A_AER_SEEDS,
    shots_per_seed: int = CP16A_SHOTS_PER_SEED,
    max_workers: int | None = None,
    write_outputs: bool = True,
) -> dict[str, Any]:
    """Execute the complete CP-16A Plan A Level B frozen-noise Aer benchmark."""
    wall_t0 = time.perf_counter()
    inputs = load_and_verify_cp16a_inputs(repo_root)
    root: Path = inputs["repo_root"]
    snap_path = root / CP16A_SNAPSHOT_REL

    seeds = tuple(int(s) for s in aer_seeds)
    if len(seeds) == 0 or len(set(seeds)) != len(seeds):
        raise ValueError(f"Invalid aer_seeds: {aer_seeds}")
    if int(shots_per_seed) <= 0:
        raise ValueError(f"shots_per_seed must be positive, got {shots_per_seed}")
    if write_outputs and (seeds != CP16A_AER_SEEDS or int(shots_per_seed) != CP16A_SHOTS_PER_SEED):
        raise ValueError(
            "write_outputs=True requires the pre-registered CP-16A schedule: "
            f"aer_seeds={CP16A_AER_SEEDS}, shots_per_seed={CP16A_SHOTS_PER_SEED}."
        )

    instances = inputs["plan_a_instances"]
    policies_by_key = inputs["policies_by_key"]
    frozen_backend = inputs["frozen_backend"]
    snapshot = inputs["snapshot"]

    # Stage 1: Build, compute ideal statevector ref, transpile & validate all 270 circuits.
    circuit_entries: list[dict[str, Any]] = []
    runtime_ctx_by_id: dict[str, dict[str, Any]] = {}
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

    if len(circuit_entries) != 270:
        raise RuntimeError(f"Expected 270 unique Plan A circuits, built {len(circuit_entries)}.")

    # Stage 2: Execute all 270 x len(seeds) = 1,350 Aer density-matrix simulations.
    if max_workers is None:
        worker_count = max(1, min(os.cpu_count() or 1, 8))
    else:
        worker_count = max(1, int(max_workers))

    sim_t0 = time.perf_counter()
    raw_results_by_cid: dict[str, list[dict[str, Any]]] = {}
    if worker_count == 1:
        _init_aer_worker(str(snap_path))
        for task in worker_tasks:
            res = _run_circuit_seeds_worker(task)
            raw_results_by_cid[res["circuit_id"]] = res["per_seed_counts"]
    else:
        with ProcessPoolExecutor(
            max_workers=worker_count,
            initializer=_init_aer_worker,
            initargs=(str(snap_path),),
        ) as pool:
            for res in pool.map(_run_circuit_seeds_worker, worker_tasks):
                raw_results_by_cid[res["circuit_id"]] = res["per_seed_counts"]
    sim_elapsed_s = time.perf_counter() - sim_t0

    # Stage 3: Evaluate per-seed and pooled metrics deterministically.
    per_seed_records: list[dict[str, Any]] = []
    pooled_circuit_records: list[dict[str, Any]] = []

    for meta in circuit_entries:
        cid = str(meta["circuit_id"])
        rctx = runtime_ctx_by_id[cid]
        seed_runs = sorted(raw_results_by_cid[cid], key=lambda x: int(x["aer_seed"]))
        seed_metrics_list: list[dict[str, Any]] = []

        for srun in seed_runs:
            metrics = _evaluate_cp16a_counts_metrics(
                counts=srun["raw_counts"],
                encoding=rctx["encoding"],
                raw_matrix=rctx["raw_matrix"],
                gamma_s=rctx["gamma_s"],
                ideal_feasible_dist=rctx["ideal_feasible_dist"],
                optimal_labels=rctx["optimal_labels"],
                runner_up_labels=rctx["runner_up_labels"],
                classical_min_cost=rctx["classical_min_cost"],
                cost_range=rctx["cost_range"],
            )
            seed_rec = {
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
                "raw_counts": srun["raw_counts"],
                "metrics": metrics,
            }
            per_seed_records.append(seed_rec)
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
            "feasible_probability": _descriptive_stats(
                [m["feasible_probability"] for m in seed_metrics_list]
            ),
            "invalid_probability": _descriptive_stats(
                [m["invalid_probability"] for m in seed_metrics_list]
            ),
            "optimal_probability": _descriptive_stats(
                [m["optimal_probability"] for m in seed_metrics_list]
            ),
            "runner_up_probability": _descriptive_stats(
                [m["runner_up_probability"] for m in seed_metrics_list]
            ),
            "conditional_expected_cost": _descriptive_stats(
                [m["conditional_expected_cost"] for m in seed_metrics_list]
            ),
            "unconditional_feasible_sum_objective": _descriptive_stats(
                [m["unconditional_feasible_sum_objective"] for m in seed_metrics_list]
            ),
            "tvd_full_vs_ideal_statevector": _descriptive_stats(
                [m["tvd_full_vs_ideal_statevector"] for m in seed_metrics_list]
            ),
        }

        pooled_circuit_records.append(
            {
                **meta,
                "aer_seeds": list(seeds),
                "shots_per_seed": int(shots_per_seed),
                "pooled_total_shots": int(pooled_metrics["total_shots"]),
                "pooled_raw_counts": pooled_counts,
                "pooled_metrics": pooled_metrics,
                "across_seed_summary": across_seed_summary,
            }
        )

    # Stage 4: Descriptive summaries by split x encoding x depth (NO held-out inference).
    stratified_summaries: list[dict[str, Any]] = []
    for split in ("train", "test"):
        for enc_name in CP16A_ENCODINGS:
            for depth_p in CP16A_EVAL_DEPTHS:
                sub = [
                    rec
                    for rec in pooled_circuit_records
                    if rec["split"] == split
                    and rec["encoding_name"] == enc_name
                    and int(rec["depth_p"]) == int(depth_p)
                ]
                stratified_summaries.append(_summarize_group_records(sub))

    summary_doc = {
        "schema_version": CP16A_SCHEMA_VERSION,
        "checkpoint": "CP-16A",
        "scope_note": (
            "Descriptive Plan A Level B Aer noise evaluation only. Does NOT perform "
            "held-out hypothesis testing (p-values, bootstrap CIs), parameter tuning, or QPU execution."
        ),
        "unconditional_objective_convention": CP16A_UNCONDITIONAL_OBJECTIVE_CONVENTION,
        "unconditional_objective_note": (
            "unconditional_feasible_sum_objective = sum_{s in F} P_hat(s) * C(s) = P_feas * E[C | F], "
            "assigning zero cost contribution to invalid bitstrings rather than inventing a synthetic penalty, "
            "strictly distinguished from conditional_expected_cost = E[C | F]."
        ),
        "strata_by_split_encoding_depth": stratified_summaries,
    }

    total_aer_runs = len(per_seed_records)
    total_shots = int(sum(int(r["shots"]) for r in per_seed_records))
    total_wall_s = time.perf_counter() - wall_t0

    validation_checks = {
        "unique_circuits_eq_270": len(circuit_entries) == 270,
        "total_aer_runs_eq_1350": total_aer_runs == 1350,
        "total_shots_eq_2764800": total_shots == 2_764_800,
        "train_circuits_eq_135": sum(1 for c in circuit_entries if c["split"] == "train") == 135,
        "held_out_circuits_eq_135": sum(1 for c in circuit_entries if c["split"] == "test") == 135,
        "all_noiseless_equivalence_passed": all(
            bool(c["noiseless_equivalence_passed"]) for c in circuit_entries
        ),
        "all_calibration_missing_zero": all(
            int(c["calibration_missing_count"]) == 0 for c in circuit_entries
        ),
        "all_ideal_feasible_prob_one": all(
            math.isclose(float(c["ideal_feasible_probability"]), 1.0, abs_tol=1e-10)
            for c in circuit_entries
        ),
        "all_per_seed_feasible_plus_invalid_eq_one": all(
            math.isclose(
                float(r["metrics"]["feasible_probability"])
                + float(r["metrics"]["invalid_probability"]),
                1.0,
                abs_tol=1e-12,
            )
            for r in per_seed_records
        ),
        "all_pooled_feasible_plus_invalid_eq_one": all(
            math.isclose(
                float(c["pooled_metrics"]["feasible_probability"])
                + float(c["pooled_metrics"]["invalid_probability"]),
                1.0,
                abs_tol=1e-12,
            )
            for c in pooled_circuit_records
        ),
        "all_per_seed_tvd_ge_invalid": all(
            float(r["metrics"]["tvd_full_vs_ideal_statevector"]) + 1e-12
            >= float(r["metrics"]["invalid_probability"])
            for r in per_seed_records
        ),
        "all_pooled_tvd_ge_invalid": all(
            float(c["pooled_metrics"]["tvd_full_vs_ideal_statevector"]) + 1e-12
            >= float(c["pooled_metrics"]["invalid_probability"])
            for c in pooled_circuit_records
        ),
        "cp15_held_out_zero_verified": True,
        "frozen_noise_model_sha256_verified": (
            inputs["noise_model_sha256"] == EXPECTED_CP10_3_NOISE_MODEL_SHA256
        ),
        "protected_artifact_hashes_verified": True,
        "cp15_artifact_checksums_verified": True,
    }
    if not all(validation_checks.values()):
        raise RuntimeError(f"CP-16A validation check failed: {validation_checks}")

    validation_report = {
        "schema_version": CP16A_SCHEMA_VERSION,
        "all_passed": True,
        "checks": validation_checks,
        "max_noiseless_equivalence_abs_diff": max(
            float(c["noiseless_equivalence_max_abs_diff"]) for c in circuit_entries
        ),
        "min_pooled_feasible_shots": min(
            int(c["pooled_metrics"]["feasible_shots"]) for c in pooled_circuit_records
        ),
        "min_per_seed_feasible_shots": min(
            int(r["metrics"]["feasible_shots"]) for r in per_seed_records
        ),
    }

    resource_ledger = {
        "schema_version": CP16A_SCHEMA_VERSION,
        "checkpoint": "CP-16A",
        "plan_id": "Plan_A_Level_B_Aer_Noise_Evaluation",
        "unique_circuit_configurations": len(circuit_entries),
        "unique_circuit_configurations_train": 135,
        "unique_circuit_configurations_held_out": 135,
        "aer_seeds": list(seeds),
        "shots_per_aer_run": int(shots_per_seed),
        "total_aer_simulation_runs": total_aer_runs,
        "total_measurement_shots": total_shots,
        "optimizer_objective_evaluations_executed": 0,
        "oracle_optimization_problems_executed": 0,
        "ibm_runtime_accessed": False,
        "qpu_jobs_submitted": 0,
        "qpu_shots_executed": 0,
        "aer_simulation_wall_seconds": float(sim_elapsed_s),
        "total_wall_seconds": float(total_wall_s),
        "worker_processes_used": int(worker_count),
    }

    manifest_doc = {
        "schema_version": CP16A_SCHEMA_VERSION,
        "checkpoint": "CP-16A",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git": _git_info(root),
        "software_versions": _package_versions(),
        "execution_flags": {
            "cp16a_mode": "plan_a_level_b_aer_noise_evaluation_only",
            "parameter_optimization_executed": False,
            "held_out_policy_tuning_executed": False,
            "held_out_hypothesis_tests_executed": False,
            "plan_b_executed": False,
            "ibm_runtime_accessed": False,
            "live_calibration_retrieved": False,
            "qpu_job_submitted": False,
        },
        "input_verification": {
            "protocol_json_relpath": CP14_PROTOCOL_JSON_REL,
            "protocol_json_sha256": inputs["protocol_json_sha256"],
            "cp13_manifest_sha256": inputs["manifest_sha256"],
            "cp13_arrays_sha256": inputs["arrays_sha256"],
            "cp15_policies_relpath": CP15_POLICIES_REL,
            "cp15_policies_sha256": inputs["cp15_checksums"][CP15_POLICIES_REL],
            "cp15_manifest_relpath": CP15_MANIFEST_REL,
            "cp15_manifest_sha256": inputs["cp15_checksums"][CP15_MANIFEST_REL],
            "cp10_snapshot_relpath": CP16A_SNAPSHOT_REL,
            "cp10_snapshot_file_sha256": inputs["snapshot_file_sha256"],
            "cp10_snapshot_canonical_sha256": inputs["snapshot_canonical_sha256"],
            "cp10_noise_model_sha256": inputs["noise_model_sha256"],
            "noise_model_summary": dict(inputs["noise_bundle"].inspection),
        },
        "simulation_configuration": {
            "simulator_backend": "AerSimulator.from_backend(frozen_cp10_3_ibm_fez)",
            "simulation_method": "density_matrix",
            "enable_truncation": True,
            "authoritative_physical_layout_10q": list(CP16A_AUTHORITATIVE_LAYOUT),
            "optimization_level": CP16A_OPTIMIZATION_LEVEL,
            "seed_transpiler": CP16A_SEED_TRANSPILER,
            "trotter_steps": CP16A_TROTTER_STEPS,
            "aer_seeds": list(seeds),
            "shots_per_seed": int(shots_per_seed),
            "total_shots_per_circuit": int(shots_per_seed) * len(seeds),
            "unconditional_objective_convention": CP16A_UNCONDITIONAL_OBJECTIVE_CONVENTION,
        },
        "plan_a_instances": {
            "total_instances": 30,
            "train_groups": inputs["train_groups"],
            "held_out_groups": inputs["test_groups"],
            "train_instance_ids": inputs["train_instance_ids"],
            "held_out_instance_ids": inputs["test_instance_ids"],
        },
        "frozen_policies_consumed": [
            dict(policies_by_key[(enc, p)])
            for enc in CP16A_ENCODINGS
            for p in (1, 2)
        ],
    }

    circuit_table_doc = {
        "schema_version": CP16A_SCHEMA_VERSION,
        "num_circuits": len(circuit_entries),
        "circuits": circuit_entries,
    }
    per_seed_doc = {
        "schema_version": CP16A_SCHEMA_VERSION,
        "num_runs": len(per_seed_records),
        "unconditional_objective_convention": CP16A_UNCONDITIONAL_OBJECTIVE_CONVENTION,
        "runs": per_seed_records,
    }
    pooled_doc = {
        "schema_version": CP16A_SCHEMA_VERSION,
        "num_circuits": len(pooled_circuit_records),
        "unconditional_objective_convention": CP16A_UNCONDITIONAL_OBJECTIVE_CONVENTION,
        "circuits": pooled_circuit_records,
    }

    artifact_checksums: dict[str, str] = {}
    if write_outputs:
        out_dir = root / CP16A_RESULTS_DIR_REL
        artifacts = {
            f"{CP16A_RESULTS_DIR_REL}/cp16a_execution_manifest.json": manifest_doc,
            f"{CP16A_RESULTS_DIR_REL}/cp16a_circuit_policy_table.json": circuit_table_doc,
            f"{CP16A_RESULTS_DIR_REL}/cp16a_per_seed_runs.json": per_seed_doc,
            f"{CP16A_RESULTS_DIR_REL}/cp16a_pooled_circuit_results.json": pooled_doc,
            f"{CP16A_RESULTS_DIR_REL}/cp16a_summary_by_split_encoding_depth.json": summary_doc,
            f"{CP16A_RESULTS_DIR_REL}/cp16a_resource_ledger.json": resource_ledger,
            f"{CP16A_RESULTS_DIR_REL}/cp16a_validation_report.json": validation_report,
        }
        for rel, doc in artifacts.items():
            artifact_checksums[rel] = _write_json(root / rel, doc)
        _write_json(
            out_dir / "cp16a_artifact_checksums.json",
            {
                "schema_version": CP16A_SCHEMA_VERSION,
                "sha256": artifact_checksums,
                "verified_input_sha256": {
                    CP16A_SNAPSHOT_REL: inputs["snapshot_file_sha256"],
                    "frozen_cp10_noise_model": inputs["noise_model_sha256"],
                    CP15_POLICIES_REL: inputs["cp15_checksums"][CP15_POLICIES_REL],
                    CP15_MANIFEST_REL: inputs["cp15_checksums"][CP15_MANIFEST_REL],
                    CP13_MANIFEST_REL: inputs["manifest_sha256"],
                    CP13_ARRAYS_REL: inputs["arrays_sha256"],
                },
            },
        )

    return {
        "execution_manifest": manifest_doc,
        "circuit_policy_table": circuit_table_doc,
        "per_seed_runs": per_seed_doc,
        "pooled_circuit_results": pooled_doc,
        "summary_by_split_encoding_depth": summary_doc,
        "resource_ledger": resource_ledger,
        "validation_report": validation_report,
        "artifact_checksums": artifact_checksums,
    }

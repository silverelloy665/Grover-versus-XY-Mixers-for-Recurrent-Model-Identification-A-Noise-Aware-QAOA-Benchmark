"""CP-16B: Plan A held-out zero-shot evaluation and statistical inference.

Strictly offline statistical evaluation of the frozen CP-15 shared policies
evaluated in CP-16A on the five pre-registered Plan A held-out sequence groups
(15 held-out instances x 3 encodings x 3 depths = 135 circuits; 5 Aer seeds
2000..2004 x 2,048 shots/seed).

Prohibited in CP-16B: parameter optimization, Aer simulation, Plan B execution,
held-out policy reselection, IBM Runtime access, or QPU execution.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata as importlib_metadata
import json
import math
from pathlib import Path
import platform
import subprocess
from typing import Any

import numpy as np
from scipy.stats import t as student_t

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
from qaoa_model_selection.optimisation.objective import evaluate_objective
from qaoa_model_selection.optimisation.qaoa_optimizer import compute_cost_normalization
from qaoa_model_selection.simulation.cp14_protocol import (
    CP14_2_PLAN_A_HASH_SALT,
    CP14_PROTECTED_RELS,
    CP14_PROTOCOL_JSON_REL,
    H2_BOOTSTRAP_RESAMPLES,
    H2_BOOTSTRAP_SEED,
    H2_ENCODING_ORDER,
    H2_PAIR_ORDER,
    H2_TIE_TOLERANCE,
    _kendalls_w_from_matrix,
    compute_h2_depth_family_analysis,
    compute_kendalls_w_feasibility,
    select_plan_a_group_subset,
    validate_cp14_protocol_consistency,
)
from qaoa_model_selection.simulation.cp16a_plan_a_level_b import (
    CP15_CHECKSUMS_REL,
    CP15_MANIFEST_REL,
    CP15_POLICIES_REL,
    CP16A_AER_SEEDS,
    CP16A_ENCODINGS,
    CP16A_EVAL_DEPTHS,
    CP16A_RESULTS_DIR_REL,
    CP16A_SHOTS_PER_SEED,
    CP16A_SNAPSHOT_REL,
    CP16A_UNCONDITIONAL_OBJECTIVE_CONVENTION,
    EXPECTED_CP10_3_NOISE_MODEL_SHA256,
    EXPECTED_CP10_3_SNAPSHOT_CANONICAL_SHA256,
    EXPECTED_CP10_3_SNAPSHOT_FILE_SHA256,
    EXPECTED_CP15_MANIFEST_SHA256,
    EXPECTED_CP15_POLICIES_SHA256,
    _pool_counts,
)
from qaoa_model_selection.simulation.noise_model import compute_snapshot_sha256
from qaoa_model_selection.simulation.noisy_benchmark import decode_bitstring_to_labels

CP16B_SCHEMA_VERSION = "1.0.0"
CP16B_RESULTS_DIR_REL = "results/cp16b_plan_a_held_out_inference"
CP16B_DOCS_REL = "docs/cp16b_plan_a_held_out_inference.md"

EXPECTED_CP15_COMMIT = "35d051aea52c7827ad08762d51483e5e8fcd3ba1"
EXPECTED_CP16A_COMMIT = "0ae0a1615f15c8012f88ab8a787584972a3e65d6"
CP16A_CHECKSUMS_REL = f"{CP16A_RESULTS_DIR_REL}/cp16a_artifact_checksums.json"
CP13_RECOVERY_AUDIT_REL = "results/cp13_multi_instance_audit.json"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _encoding_by_name(name: str) -> OneHotEncoding | DomainWallEncoding | BinaryGroverEncoding:
    registry = {
        "one_hot": OneHotEncoding(),
        "domain_wall": DomainWallEncoding(),
        "binary_grover": BinaryGroverEncoding(),
    }
    if name not in registry:
        raise ValueError(f"Unsupported encoding {name!r}.")
    return registry[name]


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


def _git_metadata(repo_root: Path) -> dict[str, Any]:
    def _git(args: Sequence[str]) -> tuple[int, str]:
        proc = subprocess.run(
            ["git", *args],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        return proc.returncode, proc.stdout.strip()

    _, branch = _git(["rev-parse", "--abbrev-ref", "HEAD"])
    _, head = _git(["rev-parse", "HEAD"])
    _, porcelain = _git(["status", "--porcelain"])
    rc15, _ = _git(["merge-base", "--is-ancestor", EXPECTED_CP15_COMMIT, "HEAD"])
    rc16a, _ = _git(["merge-base", "--is-ancestor", EXPECTED_CP16A_COMMIT, "HEAD"])
    return {
        "repo_root": str(repo_root),
        "branch": branch,
        "head_commit": head,
        "is_dirty_tree": bool(porcelain),
        "cp15_is_ancestor": rc15 == 0,
        "cp16a_is_ancestor": rc16a == 0,
        "expected_cp15_commit": EXPECTED_CP15_COMMIT,
        "expected_cp16a_commit": EXPECTED_CP16A_COMMIT,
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
    out: dict[str, str] = {"python": platform.python_version()}
    for pkg in pkgs:
        try:
            out[pkg] = importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            out[pkg] = "not-installed"
    return out


def _paired_t_summary(diffs: Sequence[float]) -> dict[str, Any]:
    """Compute two-sided paired Student-t summary with df = n - 1 over paired differences."""
    arr = np.asarray(diffs, dtype=np.float64)
    n = int(arr.size)
    if n < 2:
        raise ValueError(f"Need at least 2 paired observations, got {n}.")
    df = n - 1
    mean_d = float(np.mean(arr))
    std_d = float(np.std(arr, ddof=1))
    sem_d = std_d / math.sqrt(n)
    t_crit = float(student_t.ppf(0.975, df=df))
    hw = t_crit * sem_d
    if std_d == 0.0:
        t_stat = 0.0 if abs(mean_d) <= H2_TIE_TOLERANCE else float(math.copysign(float("inf"), mean_d))
        p_val = 1.0 if abs(mean_d) <= H2_TIE_TOLERANCE else 0.0
    else:
        t_stat = mean_d / sem_d
        p_val = float(2.0 * student_t.sf(abs(t_stat), df=df))
    return {
        "n_groups": n,
        "df": df,
        "mean_diff": mean_d,
        "std_diff": std_d,
        "sem_diff": sem_d,
        "t_critical_975": t_crit,
        "ci95_student_t": [mean_d - hw, mean_d + hw],
        "t_statistic": float(t_stat) if math.isfinite(t_stat) else None,
        "unadjusted_p_value": p_val,
    }


def _descriptive_stats(values: Sequence[float | None]) -> dict[str, Any]:
    cleaned = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    n = len(cleaned)
    if n == 0:
        return {"n": 0, "mean": None, "std": None, "min": None, "median": None, "max": None}
    arr = np.asarray(cleaned, dtype=np.float64)
    return {
        "n": n,
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if n > 1 else 0.0,
        "min": float(np.min(arr)),
        "median": float(np.median(arr)),
        "max": float(np.max(arr)),
    }


def reconstruct_metrics_from_raw_counts(
    raw_counts: Mapping[str, int],
    *,
    encoding_name: str,
    raw_cost_matrix: np.ndarray,
    switching_penalty: float,
    optimal_labels: tuple[str, ...],
    runner_up_labels: tuple[str, ...],
    classical_min_cost: float,
    cost_range: float,
) -> dict[str, Any]:
    """Recompute all held-out CP-16B metrics directly from raw measurement counts."""
    encoding = _encoding_by_name(encoding_name)
    num_windows = len(optimal_labels)
    total_shots = int(sum(int(v) for v in raw_counts.values()))
    if total_shots <= 0:
        raise ValueError(f"Shot counts must sum to a positive integer, got {total_shots}.")
    if cost_range <= 0.0 or not math.isfinite(cost_range):
        raise ValueError(f"Invalid cost_range={cost_range!r}.")

    label_to_idx = {lbl: idx for idx, lbl in enumerate(encoding.candidate_labels)}
    feasible_shots = 0
    invalid_shots = 0
    optimal_shots = 0
    runner_up_shots = 0
    weighted_cost_sum = 0.0

    for bitstring, count in raw_counts.items():
        cnt = int(count)
        if cnt <= 0:
            continue
        decoded = decode_bitstring_to_labels(str(bitstring), encoding, num_windows=num_windows)
        if decoded is None:
            invalid_shots += cnt
            continue
        feasible_shots += cnt
        if decoded == optimal_labels:
            optimal_shots += cnt
        if decoded == runner_up_labels:
            runner_up_shots += cnt
        assignment = tuple(label_to_idx[lbl] for lbl in decoded)
        seq_cost = evaluate_objective(
            raw_cost_matrix,
            assignment=assignment,
            switching_penalty=switching_penalty,
            candidate_labels=encoding.candidate_labels,
        ).total_cost
        weighted_cost_sum += float(cnt) * float(seq_cost)

    if feasible_shots + invalid_shots != total_shots:
        raise AssertionError("Shot partition invariant violated.")

    p_feas = float(feasible_shots) / float(total_shots)
    p_invalid = float(invalid_shots) / float(total_shots)
    if not math.isclose(p_feas + p_invalid, 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise AssertionError(f"P_feas + P_invalid != 1: {p_feas + p_invalid}")

    p_opt = float(optimal_shots) / float(total_shots)
    p_runner = float(runner_up_shots) / float(total_shots)
    feasible_contribution = weighted_cost_sum / float(total_shots)

    if feasible_shots > 0:
        p_opt_cond: float | None = float(optimal_shots) / float(feasible_shots)
        p_runner_cond: float | None = float(runner_up_shots) / float(feasible_shots)
        cond_expected_cost: float | None = weighted_cost_sum / float(feasible_shots)
        cond_opt_gap: float | None = float(cond_expected_cost - classical_min_cost)
        norm_cond_obj: float | None = float(cond_opt_gap / cost_range)
    else:
        p_opt_cond = None
        p_runner_cond = None
        cond_expected_cost = None
        cond_opt_gap = None
        norm_cond_obj = None

    return {
        "total_shots": total_shots,
        "feasible_shots": feasible_shots,
        "invalid_shots": invalid_shots,
        "optimal_shots": optimal_shots,
        "runner_up_shots": runner_up_shots,
        "feasible_probability": p_feas,
        "invalid_probability": p_invalid,
        "optimal_probability": p_opt,
        "runner_up_probability": p_runner,
        "optimal_conditional_probability": p_opt_cond,
        "runner_up_conditional_probability": p_runner_cond,
        "conditional_expected_cost": cond_expected_cost,
        "conditional_optimality_gap": cond_opt_gap,
        "normalized_conditional_objective": norm_cond_obj,
        "feasible_contribution_to_objective": float(feasible_contribution),
        "feasible_contribution_convention": CP16A_UNCONDITIONAL_OBJECTIVE_CONVENTION,
    }


def load_and_verify_cp16b_inputs(repo_root: str | Path) -> dict[str, Any]:
    """Verify all historical, CP-15, and CP-16A hashes offline and load immutable inputs."""
    root = Path(repo_root).resolve()

    # 1. Verify CP-14 protocol & all 22 protected historical artifact hashes.
    protocol = json.loads((root / CP14_PROTOCOL_JSON_REL).read_text(encoding="utf-8"))
    consistency = validate_cp14_protocol_consistency(repo_root=root)
    if not all(consistency.values()):
        raise RuntimeError(f"CP-14 protocol consistency failed: {consistency}")

    protected_hashes: dict[str, str] = {}
    recorded_protected = protocol.get("protected_artifact_hashes", {})
    for rel in CP14_PROTECTED_RELS:
        path = root / rel
        if not path.is_file():
            raise FileNotFoundError(f"Missing protected artifact: {path}")
        actual = _file_sha256(path)
        if rel in recorded_protected and actual != recorded_protected[rel]:
            raise RuntimeError(
                f"Protected hash mismatch for {rel}: {actual} != {recorded_protected[rel]}"
            )
        protected_hashes[rel] = actual

    # 2. Verify CP-13 manifest, arrays, and CP-13.1 recovery audit.
    manifest_sha = _file_sha256(root / CP13_MANIFEST_REL)
    arrays_sha = _file_sha256(root / CP13_ARRAYS_REL)
    if manifest_sha != EXPECTED_CP13_MANIFEST_SHA256:
        raise RuntimeError(f"CP-13 manifest SHA mismatch: {manifest_sha}")
    if arrays_sha != EXPECTED_CP13_ARRAYS_SHA256:
        raise RuntimeError(f"CP-13 arrays SHA mismatch: {arrays_sha}")

    cp13_manifest = json.loads((root / CP13_MANIFEST_REL).read_text(encoding="utf-8"))
    cp13_audit = json.loads((root / CP13_RECOVERY_AUDIT_REL).read_text(encoding="utf-8"))
    cp13_npz = np.load(root / CP13_ARRAYS_REL)
    all_raw_costs = np.asarray(cp13_npz["raw_costs"], dtype=np.float64)

    # 3. Verify CP-10.3 snapshot hashes offline (without running Aer or Runtime).
    snapshot_path = root / CP16A_SNAPSHOT_REL
    snapshot_file_sha = _file_sha256(snapshot_path)
    if snapshot_file_sha != EXPECTED_CP10_3_SNAPSHOT_FILE_SHA256:
        raise RuntimeError(f"CP-10.3 snapshot file SHA mismatch: {snapshot_file_sha}")
    snapshot_doc = json.loads(snapshot_path.read_text(encoding="utf-8"))
    snapshot_canonical_sha = compute_snapshot_sha256(snapshot_doc)
    if snapshot_canonical_sha != EXPECTED_CP10_3_SNAPSHOT_CANONICAL_SHA256:
        raise RuntimeError(f"CP-10.3 snapshot canonical SHA mismatch: {snapshot_canonical_sha}")

    # 4. Verify all 8 CP-15 artifacts and frozen policies.
    cp15_checksums_doc = json.loads((root / CP15_CHECKSUMS_REL).read_text(encoding="utf-8"))
    cp15_verified_hashes: dict[str, str] = {}
    for rel, expected in cp15_checksums_doc["sha256"].items():
        actual = _file_sha256(root / rel)
        if actual != expected:
            raise RuntimeError(f"CP-15 checksum mismatch for {rel}: {actual} != {expected}")
        cp15_verified_hashes[rel] = actual
    if cp15_verified_hashes[CP15_POLICIES_REL] != EXPECTED_CP15_POLICIES_SHA256:
        raise RuntimeError(
            f"CP-15 policies SHA mismatch: {cp15_verified_hashes[CP15_POLICIES_REL]}"
        )
    if cp15_verified_hashes[CP15_MANIFEST_REL] != EXPECTED_CP15_MANIFEST_SHA256:
        raise RuntimeError(
            f"CP-15 manifest SHA mismatch: {cp15_verified_hashes[CP15_MANIFEST_REL]}"
        )
    cp15_policies_doc = json.loads((root / CP15_POLICIES_REL).read_text(encoding="utf-8"))
    cp15_manifest_doc = json.loads((root / CP15_MANIFEST_REL).read_text(encoding="utf-8"))
    policies_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    for pol in cp15_policies_doc["selected_policies"]:
        if int(pol["held_out_instances_used"]) != 0:
            raise RuntimeError(f"CP-15 policy contamination detected: {pol}")
        policies_by_key[(str(pol["encoding_name"]), int(pol["depth_p"]))] = dict(pol)
    if set(policies_by_key) != {(e, p) for e in CP16A_ENCODINGS for p in (1, 2)}:
        raise RuntimeError("Missing frozen CP-15 policy entry.")

    # 5. Verify all CP-16A artifact checksums and provenance.
    cp16a_dir = root / CP16A_RESULTS_DIR_REL
    cp16a_checksums_doc = json.loads((root / CP16A_CHECKSUMS_REL).read_text(encoding="utf-8"))
    cp16a_verified_hashes: dict[str, str] = {}
    for rel, expected in cp16a_checksums_doc["sha256"].items():
        actual = _file_sha256(root / rel)
        if actual != expected:
            raise RuntimeError(f"CP-16A checksum mismatch for {rel}: {actual} != {expected}")
        cp16a_verified_hashes[rel] = actual

    cp16a_manifest = json.loads(
        (cp16a_dir / "cp16a_execution_manifest.json").read_text(encoding="utf-8")
    )
    cp16a_circuits = json.loads(
        (cp16a_dir / "cp16a_circuit_policy_table.json").read_text(encoding="utf-8")
    )
    cp16a_per_seed = json.loads(
        (cp16a_dir / "cp16a_per_seed_runs.json").read_text(encoding="utf-8")
    )
    cp16a_pooled = json.loads(
        (cp16a_dir / "cp16a_pooled_circuit_results.json").read_text(encoding="utf-8")
    )
    cp16a_summary = json.loads(
        (cp16a_dir / "cp16a_summary_by_split_encoding_depth.json").read_text(encoding="utf-8")
    )
    cp16a_ledger = json.loads(
        (cp16a_dir / "cp16a_resource_ledger.json").read_text(encoding="utf-8")
    )
    cp16a_validation = json.loads(
        (cp16a_dir / "cp16a_validation_report.json").read_text(encoding="utf-8")
    )

    if (
        cp16a_manifest["input_verification"]["cp10_noise_model_sha256"]
        != EXPECTED_CP10_3_NOISE_MODEL_SHA256
    ):
        raise RuntimeError("CP-16A manifest noise-model hash mismatch.")
    if cp16a_manifest["input_verification"]["cp15_policies_sha256"] != EXPECTED_CP15_POLICIES_SHA256:
        raise RuntimeError("CP-16A manifest CP-15 policy hash mismatch.")
    if not bool(cp16a_validation.get("all_passed")):
        raise RuntimeError("CP-16A validation report indicates failure.")

    # 6. Reconstruct exact Plan A subset and classical references per instance.
    plan_a_sel = select_plan_a_group_subset(
        cp13_manifest, salt=CP14_2_PLAN_A_HASH_SALT, train_k=5, test_k=5
    )
    train_groups = list(plan_a_sel["train_groups_subset"])
    held_out_groups = list(plan_a_sel["test_groups_subset"])
    train_id_set = set(plan_a_sel["train_instance_ids"])
    held_out_id_set = set(plan_a_sel["test_instance_ids"])
    candidate_labels = tuple(str(m["label"]) for m in cp13_manifest["candidate_models"])

    instances_by_id: dict[str, dict[str, Any]] = {}
    for idx, entry in enumerate(cp13_manifest["instances"]):
        inst_id = str(entry["instance_id"])
        if inst_id not in (train_id_set | held_out_id_set):
            continue
        split = "train" if inst_id in train_id_set else "test"
        raw_mat = np.asarray(all_raw_costs[idx], dtype=np.float64).copy()
        gamma_s = float(entry["switching_penalty"])
        exh = solve_exhaustive(raw_mat, switching_penalty=gamma_s, candidate_labels=candidate_labels)
        dp = solve_dynamic_programming(
            raw_mat, switching_penalty=gamma_s, candidate_labels=candidate_labels
        )
        if exh.best_labels != dp.best_labels or not math.isclose(
            exh.min_cost, dp.min_cost, rel_tol=1e-12, abs_tol=1e-12
        ):
            raise RuntimeError(f"CP-02 DP/exhaustive disagreement on {inst_id}.")
        norm_info = compute_cost_normalization(raw_mat, gamma_s)
        instances_by_id[inst_id] = {
            "instance_index": idx,
            "instance_id": inst_id,
            "sequence_group": str(entry["true_sequence_key"]),
            "true_labels": list(entry["true_labels"]),
            "realization_index": int(entry["realization_index"]),
            "split": split,
            "dataset_seed": int(entry["seed"]),
            "switching_penalty": gamma_s,
            "raw_cost_matrix": raw_mat,
            "classical_optimal_assignment": list(exh.best_assignment),
            "classical_optimal_labels": tuple(str(x) for x in (exh.best_labels or ())),
            "classical_min_cost": float(exh.min_cost),
            "classical_runner_up_assignment": (
                list(exh.second_best_assignment)
                if exh.second_best_assignment is not None
                else None
            ),
            "classical_runner_up_labels": tuple(str(x) for x in (exh.second_best_labels or ())),
            "classical_runner_up_cost": float(exh.runner_up_cost or exh.min_cost),
            "classical_max_cost": float(norm_info.c_max),
            "cost_range_r_c": float(norm_info.cost_range),
        }

    return {
        "repo_root": root,
        "protocol": protocol,
        "protected_hashes": protected_hashes,
        "cp13_manifest_sha256": manifest_sha,
        "cp13_arrays_sha256": arrays_sha,
        "cp13_audit": cp13_audit,
        "snapshot_file_sha256": snapshot_file_sha,
        "snapshot_canonical_sha256": snapshot_canonical_sha,
        "cp15_verified_hashes": cp15_verified_hashes,
        "cp15_policies_doc": cp15_policies_doc,
        "cp15_manifest_doc": cp15_manifest_doc,
        "policies_by_key": policies_by_key,
        "cp16a_verified_hashes": cp16a_verified_hashes,
        "cp16a_manifest": cp16a_manifest,
        "cp16a_circuits": cp16a_circuits,
        "cp16a_per_seed": cp16a_per_seed,
        "cp16a_pooled": cp16a_pooled,
        "cp16a_summary": cp16a_summary,
        "cp16a_ledger": cp16a_ledger,
        "cp16a_validation": cp16a_validation,
        "train_groups": train_groups,
        "held_out_groups": held_out_groups,
        "train_instance_ids": sorted(
            [k for k, v in instances_by_id.items() if v["split"] == "train"],
            key=lambda iid: instances_by_id[iid]["instance_index"],
        ),
        "held_out_instance_ids": sorted(
            [k for k, v in instances_by_id.items() if v["split"] == "test"],
            key=lambda iid: instances_by_id[iid]["instance_index"],
        ),
        "instances_by_id": instances_by_id,
    }


def _reconstruct_all_circuits(
    inputs: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], float]:
    """Reconstruct and cross-verify metrics from CP-16A raw counts for all 270 circuits."""
    per_seed_by_cid: dict[str, list[dict[str, Any]]] = {}
    for run in inputs["cp16a_per_seed"]["runs"]:
        per_seed_by_cid.setdefault(str(run["circuit_id"]), []).append(run)

    instances_by_id = inputs["instances_by_id"]
    policies_by_key = inputs["policies_by_key"]
    max_reconstruct_diff = 0.0
    records: list[dict[str, Any]] = []

    for prec in inputs["cp16a_pooled"]["circuits"]:
        cid = str(prec["circuit_id"])
        inst_id = str(prec["instance_id"])
        inst = instances_by_id[inst_id]
        enc_name = str(prec["encoding_name"])
        depth_p = int(prec["depth_p"])

        if prec["split"] != inst["split"] or prec["sequence_group"] != inst["sequence_group"]:
            raise RuntimeError(f"Split/group metadata mismatch on {cid}.")
        if depth_p == 0:
            if prec["policy_candidate_id"] != "p0_parameter_free" or prec["normalized_gammas"] != []:
                raise RuntimeError(f"p=0 baseline invariant violated on {cid}.")
        else:
            pol = policies_by_key[(enc_name, depth_p)]
            if (
                prec["policy_candidate_id"] != pol["candidate_id"]
                or prec["normalized_gammas"] != pol["selected_normalized_gammas"]
                or prec["normalized_betas"] != pol["selected_normalized_betas"]
            ):
                raise RuntimeError(f"Frozen CP-15 policy mismatch on {cid}.")

        seed_runs = sorted(per_seed_by_cid[cid], key=lambda r: int(r["aer_seed"]))
        if [int(r["aer_seed"]) for r in seed_runs] != list(CP16A_AER_SEEDS):
            raise RuntimeError(f"Unexpected Aer seeds on {cid}.")
        if prec["pooled_raw_counts"] != _pool_counts([r["raw_counts"] for r in seed_runs]):
            raise RuntimeError(f"Pooled raw counts mismatch on {cid}.")

        # Verify each individual seed run from raw counts
        reconstructed_seed_metrics: list[dict[str, Any]] = []
        for srun in seed_runs:
            rm = reconstruct_metrics_from_raw_counts(
                srun["raw_counts"],
                encoding_name=enc_name,
                raw_cost_matrix=inst["raw_cost_matrix"],
                switching_penalty=inst["switching_penalty"],
                optimal_labels=inst["classical_optimal_labels"],
                runner_up_labels=inst["classical_runner_up_labels"],
                classical_min_cost=inst["classical_min_cost"],
                cost_range=inst["cost_range_r_c"],
            )
            saved = srun["metrics"]
            for key in (
                "feasible_probability",
                "invalid_probability",
                "optimal_probability",
                "runner_up_probability",
                "conditional_expected_cost",
            ):
                diff = abs(float(rm[key]) - float(saved[key]))
                max_reconstruct_diff = max(max_reconstruct_diff, diff)
                if diff > 1e-12:
                    raise AssertionError(f"Seed metric {key} mismatch on {cid} seed={srun['aer_seed']}: {diff}")
            diff_uncond = abs(
                float(rm["feasible_contribution_to_objective"])
                - float(saved["unconditional_feasible_sum_objective"])
            )
            max_reconstruct_diff = max(max_reconstruct_diff, diff_uncond)
            if diff_uncond > 1e-12:
                raise AssertionError(f"Seed unconditional cost mismatch on {cid}: {diff_uncond}")
            reconstructed_seed_metrics.append({"aer_seed": int(srun["aer_seed"]), **rm})

        # Reconstruct pooled metrics directly from pooled_raw_counts
        pm = reconstruct_metrics_from_raw_counts(
            prec["pooled_raw_counts"],
            encoding_name=enc_name,
            raw_cost_matrix=inst["raw_cost_matrix"],
            switching_penalty=inst["switching_penalty"],
            optimal_labels=inst["classical_optimal_labels"],
            runner_up_labels=inst["classical_runner_up_labels"],
            classical_min_cost=inst["classical_min_cost"],
            cost_range=inst["cost_range_r_c"],
        )
        saved_pm = prec["pooled_metrics"]
        for key in (
            "feasible_probability",
            "invalid_probability",
            "optimal_probability",
            "runner_up_probability",
            "conditional_expected_cost",
        ):
            diff = abs(float(pm[key]) - float(saved_pm[key]))
            max_reconstruct_diff = max(max_reconstruct_diff, diff)
            if diff > 1e-12:
                raise AssertionError(f"Pooled metric {key} mismatch on {cid}: {diff}")
        diff_pool_uncond = abs(
            float(pm["feasible_contribution_to_objective"])
            - float(saved_pm["unconditional_feasible_sum_objective"])
        )
        max_reconstruct_diff = max(max_reconstruct_diff, diff_pool_uncond)
        if diff_pool_uncond > 1e-12:
            raise AssertionError(f"Pooled unconditional cost mismatch on {cid}: {diff_pool_uncond}")

        records.append(
            {
                "circuit_id": cid,
                "instance_index": inst["instance_index"],
                "instance_id": inst_id,
                "sequence_group": inst["sequence_group"],
                "true_labels": inst["true_labels"],
                "realization_index": inst["realization_index"],
                "split": inst["split"],
                "encoding_name": enc_name,
                "depth_p": depth_p,
                "policy_candidate_id": prec["policy_candidate_id"],
                "policy_type": prec["policy_type"],
                "normalized_gammas": prec["normalized_gammas"],
                "normalized_betas": prec["normalized_betas"],
                "classical_optimal_assignment": inst["classical_optimal_assignment"],
                "classical_optimal_labels": list(inst["classical_optimal_labels"]),
                "classical_min_cost": inst["classical_min_cost"],
                "classical_runner_up_assignment": inst["classical_runner_up_assignment"],
                "classical_runner_up_labels": list(inst["classical_runner_up_labels"]),
                "classical_runner_up_cost": inst["classical_runner_up_cost"],
                "cost_range_r_c": inst["cost_range_r_c"],
                "transpiled_depth": int(prec["transpiled_depth"]),
                "cz_count": int(prec["cz_count"]),
                "swap_count": int(prec["swap_count"]),
                "ideal_optimal_probability": float(prec["ideal_optimal_probability"]),
                "ideal_expected_cost": float(prec["ideal_expected_cost"]),
                "ideal_normalized_optimality_gap": float(prec["ideal_normalized_optimality_gap"]),
                "pooled_metrics": {
                    **pm,
                    "tvd_full_vs_ideal_statevector": float(
                        saved_pm["tvd_full_vs_ideal_statevector"]
                    ),
                    "tvd_conditional_feasible_vs_ideal_statevector": float(
                        saved_pm["tvd_conditional_feasible_vs_ideal_statevector"]
                    ),
                },
                "per_seed_summary": {
                    "feasible_probability": _descriptive_stats(
                        [m["feasible_probability"] for m in reconstructed_seed_metrics]
                    ),
                    "optimal_probability": _descriptive_stats(
                        [m["optimal_probability"] for m in reconstructed_seed_metrics]
                    ),
                    "conditional_expected_cost": _descriptive_stats(
                        [m["conditional_expected_cost"] for m in reconstructed_seed_metrics]
                    ),
                    "normalized_conditional_objective": _descriptive_stats(
                        [m["normalized_conditional_objective"] for m in reconstructed_seed_metrics]
                    ),
                    "feasible_contribution_to_objective": _descriptive_stats(
                        [m["feasible_contribution_to_objective"] for m in reconstructed_seed_metrics]
                    ),
                },
            }
        )

    records.sort(key=lambda r: (r["instance_index"], r["encoding_name"], r["depth_p"]))
    return records, max_reconstruct_diff


def _aggregate_group_rows(
    records: Sequence[Mapping[str, Any]],
    group_order: Sequence[str],
) -> list[dict[str, Any]]:
    """Aggregate realization-level metrics into sequence-group means (3 realizations/group)."""
    by_key: dict[tuple[str, str, int], list[Mapping[str, Any]]] = {}
    for rec in records:
        by_key.setdefault(
            (str(rec["sequence_group"]), str(rec["encoding_name"]), int(rec["depth_p"])), []
        ).append(rec)

    group_rows: list[dict[str, Any]] = []
    metric_keys = (
        "feasible_probability",
        "invalid_probability",
        "optimal_probability",
        "runner_up_probability",
        "optimal_conditional_probability",
        "runner_up_conditional_probability",
        "conditional_expected_cost",
        "conditional_optimality_gap",
        "normalized_conditional_objective",
        "feasible_contribution_to_objective",
        "tvd_full_vs_ideal_statevector",
    )
    for grp in group_order:
        for enc_name in CP16A_ENCODINGS:
            for depth_p in CP16A_EVAL_DEPTHS:
                reals = sorted(
                    by_key[(grp, enc_name, depth_p)],
                    key=lambda r: int(r["realization_index"]),
                )
                if len(reals) != 3:
                    raise RuntimeError(f"Expected 3 realizations for {(grp, enc_name, depth_p)}.")
                group_means = {
                    k: float(np.mean([float(r["pooled_metrics"][k]) for r in reals]))
                    for k in metric_keys
                }
                group_rows.append(
                    {
                        "sequence_group": grp,
                        "split": str(reals[0]["split"]),
                        "encoding_name": enc_name,
                        "depth_p": depth_p,
                        "policy_candidate_id": str(reals[0]["policy_candidate_id"]),
                        "n_realizations": 3,
                        "instance_ids": [str(r["instance_id"]) for r in reals],
                        "realization_feasible_probabilities": [
                            float(r["pooled_metrics"]["feasible_probability"]) for r in reals
                        ],
                        "mean_ideal_optimal_probability": float(
                            np.mean([float(r["ideal_optimal_probability"]) for r in reals])
                        ),
                        "mean_ideal_expected_cost": float(
                            np.mean([float(r["ideal_expected_cost"]) for r in reals])
                        ),
                        "group_mean_metrics": group_means,
                    }
                )
    return group_rows


def _build_realization_map(
    held_out_records: Sequence[Mapping[str, Any]],
    held_out_groups: Sequence[str],
    depth_p: int,
) -> dict[str, dict[str, list[float]]]:
    mapping: dict[str, dict[str, list[float]]] = {
        enc: {grp: [] for grp in held_out_groups} for enc in H2_ENCODING_ORDER
    }
    subset = [r for r in held_out_records if int(r["depth_p"]) == depth_p]
    subset.sort(key=lambda r: int(r["realization_index"]))
    for rec in subset:
        mapping[str(rec["encoding_name"])][str(rec["sequence_group"])].append(
            float(rec["pooled_metrics"]["feasible_probability"])
        )
    return mapping


def _build_secondary_analyses(
    held_out_records: Sequence[Mapping[str, Any]],
    held_out_group_rows: Sequence[Mapping[str, Any]],
    held_out_groups: Sequence[str],
    held_out_instance_ids: Sequence[str],
) -> dict[str, Any]:
    """Compute secondary p=0 vs p=1,2 depth comparisons & descriptive encoding diffs."""
    by_inst_enc_depth = {
        (str(r["instance_id"]), str(r["encoding_name"]), int(r["depth_p"])): r
        for r in held_out_records
    }
    by_grp_enc_depth = {
        (str(g["sequence_group"]), str(g["encoding_name"]), int(g["depth_p"])): g
        for g in held_out_group_rows
    }

    sec_metrics = (
        "feasible_probability",
        "invalid_probability",
        "optimal_probability",
        "runner_up_probability",
        "conditional_expected_cost",
        "normalized_conditional_objective",
        "feasible_contribution_to_objective",
    )

    depth_vs_p0_instance_level: list[dict[str, Any]] = []
    depth_vs_p0_group_level: list[dict[str, Any]] = []
    for enc_name in CP16A_ENCODINGS:
        for target_p in (1, 2):
            inst_diffs_by_metric: dict[str, list[float]] = {k: [] for k in sec_metrics}
            grp_diffs_by_metric: dict[str, list[float]] = {k: [] for k in sec_metrics}

            for iid in held_out_instance_ids:
                r0 = by_inst_enc_depth[(iid, enc_name, 0)]["pooled_metrics"]
                rp = by_inst_enc_depth[(iid, enc_name, target_p)]["pooled_metrics"]
                for k in sec_metrics:
                    inst_diffs_by_metric[k].append(float(rp[k]) - float(r0[k]))

            per_group_delta_rows: list[dict[str, Any]] = []
            for grp in held_out_groups:
                g0 = by_grp_enc_depth[(grp, enc_name, 0)]["group_mean_metrics"]
                gp = by_grp_enc_depth[(grp, enc_name, target_p)]["group_mean_metrics"]
                deltas = {k: float(gp[k]) - float(g0[k]) for k in sec_metrics}
                for k in sec_metrics:
                    grp_diffs_by_metric[k].append(deltas[k])
                per_group_delta_rows.append({"sequence_group": grp, "deltas_p_minus_p0": deltas})

            depth_vs_p0_instance_level.append(
                {
                    "encoding_name": enc_name,
                    "comparison": f"p{target_p}_minus_p0",
                    "n_instances": len(held_out_instance_ids),
                    "scope_note": "Descriptive realization-level paired summary only (15 realizations across 5 groups; not independent).",
                    "metric_deltas": {k: _descriptive_stats(v) for k, v in inst_diffs_by_metric.items()},
                }
            )
            depth_vs_p0_group_level.append(
                {
                    "encoding_name": enc_name,
                    "comparison": f"p{target_p}_minus_p0",
                    "n_groups": len(held_out_groups),
                    "df": len(held_out_groups) - 1,
                    "scope_note": (
                        "Group-level H6 zero-shot transfer comparison against matched p=0 uniform baseline "
                        "(df=4; kept separate from the 6-comparison primary H2 Holm family)."
                    ),
                    "per_group_deltas": per_group_delta_rows,
                    "metric_group_paired_summaries": {
                        k: _paired_t_summary(v) for k, v in grp_diffs_by_metric.items()
                    },
                }
            )

    # Descriptive pairwise encoding contrasts at p=0, 1, 2 across secondary metrics
    descriptive_encoding_pairs: list[dict[str, Any]] = []
    for depth_p in CP16A_EVAL_DEPTHS:
        for enc_a, enc_b in H2_PAIR_ORDER:
            grp_diffs: dict[str, list[float]] = {k: [] for k in sec_metrics}
            inst_diffs: dict[str, list[float]] = {k: [] for k in sec_metrics}
            for grp in held_out_groups:
                ga = by_grp_enc_depth[(grp, enc_a, depth_p)]["group_mean_metrics"]
                gb = by_grp_enc_depth[(grp, enc_b, depth_p)]["group_mean_metrics"]
                for k in sec_metrics:
                    grp_diffs[k].append(float(ga[k]) - float(gb[k]))
            for iid in held_out_instance_ids:
                ra = by_inst_enc_depth[(iid, enc_a, depth_p)]["pooled_metrics"]
                rb = by_inst_enc_depth[(iid, enc_b, depth_p)]["pooled_metrics"]
                for k in sec_metrics:
                    inst_diffs[k].append(float(ra[k]) - float(rb[k]))
            descriptive_encoding_pairs.append(
                {
                    "depth_p": depth_p,
                    "comparison": f"{enc_a}_minus_{enc_b}",
                    "encoding_a": enc_a,
                    "encoding_b": enc_b,
                    "group_level_descriptive": {k: _descriptive_stats(v) for k, v in grp_diffs.items()},
                    "instance_level_descriptive": {k: _descriptive_stats(v) for k, v in inst_diffs.items()},
                }
            )

    return {
        "schema_version": CP16B_SCHEMA_VERSION,
        "scope_note": (
            "Secondary analyses only. p=0 is the parameter-free baseline within each encoding (never a 4th encoding). "
            "H6 group-level p=1,2 vs p=0 summaries use df=4 and remain separate from the primary H2 Holm family."
        ),
        "depth_vs_p0_instance_level": depth_vs_p0_instance_level,
        "depth_vs_p0_group_level": depth_vs_p0_group_level,
        "descriptive_encoding_contrasts_across_depths": descriptive_encoding_pairs,
    }


def _build_train_vs_held_out_summary(
    all_records: Sequence[Mapping[str, Any]],
    all_group_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Build purely descriptive side-by-side training vs held-out summary across all 30 instances."""
    metrics = (
        "feasible_probability",
        "invalid_probability",
        "optimal_probability",
        "runner_up_probability",
        "conditional_expected_cost",
        "normalized_conditional_objective",
        "feasible_contribution_to_objective",
        "tvd_full_vs_ideal_statevector",
    )
    rows: list[dict[str, Any]] = []
    for enc_name in CP16A_ENCODINGS:
        for depth_p in CP16A_EVAL_DEPTHS:
            split_payload: dict[str, Any] = {}
            for split_name in ("train", "test"):
                inst_sub = [
                    r
                    for r in all_records
                    if r["split"] == split_name
                    and r["encoding_name"] == enc_name
                    and int(r["depth_p"]) == depth_p
                ]
                grp_sub = [
                    g
                    for g in all_group_rows
                    if g["split"] == split_name
                    and g["encoding_name"] == enc_name
                    and int(g["depth_p"]) == depth_p
                ]
                split_payload[split_name] = {
                    "n_instances": len(inst_sub),
                    "n_groups": len(grp_sub),
                    "ideal_optimal_probability_mean": float(
                        np.mean([float(r["ideal_optimal_probability"]) for r in inst_sub])
                    ),
                    "instance_level_stats": {
                        k: _descriptive_stats([float(r["pooled_metrics"][k]) for r in inst_sub])
                        for k in metrics
                    },
                    "group_level_stats": {
                        k: _descriptive_stats([float(g["group_mean_metrics"][k]) for g in grp_sub])
                        for k in metrics
                    },
                }
            # Descriptive test minus train difference in group means (NOT an inferential test)
            grp_diff_test_minus_train = {
                k: (
                    float(split_payload["test"]["group_level_stats"][k]["mean"])
                    - float(split_payload["train"]["group_level_stats"][k]["mean"])
                )
                for k in metrics
            }
            rows.append(
                {
                    "encoding_name": enc_name,
                    "depth_p": depth_p,
                    "train": split_payload["train"],
                    "held_out": split_payload["test"],
                    "descriptive_held_out_minus_train_group_mean": grp_diff_test_minus_train,
                }
            )

    return {
        "schema_version": CP16B_SCHEMA_VERSION,
        "scope_note": (
            "Strictly descriptive training vs held-out comparison across 5 training groups (15 instances) "
            "and 5 held-out groups (15 instances). No train-vs-held-out hypothesis test is performed; "
            "CP-13 recovery failure groups (D->E and E->D) reside solely in training."
        ),
        "comparisons": rows,
    }


def run_cp16b_held_out_inference(
    repo_root: str | Path = ".",
    *,
    write_outputs: bool = True,
) -> dict[str, Any]:
    """Execute CP-16B offline held-out zero-shot evaluation and statistical inference."""
    inputs = load_and_verify_cp16b_inputs(repo_root)
    root: Path = inputs["repo_root"]
    git_meta = _git_metadata(root)

    # 1. Reconstruct and verify metrics from CP-16A raw counts for all 270 Plan A circuits.
    all_records, max_reconstruct_diff = _reconstruct_all_circuits(inputs)
    held_out_records = [r for r in all_records if r["split"] == "test"]
    train_records = [r for r in all_records if r["split"] == "train"]

    held_out_groups = list(inputs["held_out_groups"])
    train_groups = list(inputs["train_groups"])
    held_out_ids = list(inputs["held_out_instance_ids"])
    train_ids = list(inputs["train_instance_ids"])

    # Strict held-out isolation guards
    if set(held_out_groups) & set(train_groups):
        raise RuntimeError("Train/held-out sequence group overlap detected.")
    if set(held_out_ids) & set(train_ids):
        raise RuntimeError("Train/held-out instance ID overlap detected.")
    if len(held_out_groups) != 5 or len(held_out_ids) != 15 or len(held_out_records) != 135:
        raise RuntimeError(
            f"Unexpected held-out cardinalities: groups={len(held_out_groups)}, "
            f"ids={len(held_out_ids)}, circuits={len(held_out_records)}"
        )

    # 2. Aggregate realization-level metrics to sequence-group level (3 realizations/group).
    held_out_group_rows = _aggregate_group_rows(held_out_records, held_out_groups)
    train_group_rows = _aggregate_group_rows(train_records, train_groups)
    all_group_rows = [*train_group_rows, *held_out_group_rows]

    # 3. Primary H2 Statistical Analysis (6 comparisons: 3 encoding pairs x p in {1, 2}, df=4).
    d1_realizations = _build_realization_map(held_out_records, held_out_groups, depth_p=1)
    d2_realizations = _build_realization_map(held_out_records, held_out_groups, depth_p=2)
    h2_family = compute_h2_depth_family_analysis(
        d1_realizations,
        d2_realizations,
        tie_tol=H2_TIE_TOLERANCE,
        bootstrap_resamples=H2_BOOTSTRAP_RESAMPLES,
        bootstrap_seed=H2_BOOTSTRAP_SEED,
        expected_realizations_per_group=3,
    )

    h2_comparisons: list[dict[str, Any]] = []
    bootstrap_entries: list[dict[str, Any]] = []
    holm_rows: list[dict[str, Any]] = []

    for depth_p, depth_key, r_map in (
        (1, "depth_p1", d1_realizations),
        (2, "depth_p2", d2_realizations),
    ):
        depth_res = h2_family[depth_key]
        groups_ordered = list(depth_res["groups"])
        for enc_a, enc_b in H2_PAIR_ORDER:
            pair_key = f"{enc_a}_minus_{enc_b}"
            entry = dict(depth_res["pairs"][pair_key])
            group_obs: list[dict[str, Any]] = []
            for grp in groups_ordered:
                vals_a = [float(x) for x in r_map[enc_a][grp]]
                vals_b = [float(x) for x in r_map[enc_b][grp]]
                mean_a = float(np.mean(vals_a))
                mean_b = float(np.mean(vals_b))
                group_obs.append(
                    {
                        "sequence_group": grp,
                        "mean_a": mean_a,
                        "mean_b": mean_b,
                        "paired_diff": mean_a - mean_b,
                        "realizations_a": vals_a,
                        "realizations_b": vals_b,
                    }
                )
            holm_p = float(entry["holm_adjusted_p_6_family"])
            unadj_p = float(entry["unadjusted_p_value"])
            comp_id = f"p{depth_p}__{pair_key}"
            comp_row = {
                "comparison_id": comp_id,
                "depth_p": depth_p,
                "pair_key": pair_key,
                **entry,
                "unadjusted_p_below_0_05": bool(unadj_p < 0.05),
                "holm_significant_at_0_05": bool(holm_p < 0.05),
                "group_observations": group_obs,
            }
            h2_comparisons.append(comp_row)
            bootstrap_entries.append(
                {
                    "comparison_id": comp_id,
                    "depth_p": depth_p,
                    "pair_key": pair_key,
                    "resampling_unit": "held_out_sequence_group_with_3_realizations_retained",
                    "n_groups_resampled": len(groups_ordered),
                    "bootstrap_resamples": int(entry["bootstrap_resamples"]),
                    "bootstrap_seed": int(entry["bootstrap_seed"]),
                    "observed_mean_paired_group_diff": float(entry["mean_paired_group_diff"]),
                    "ci95_group_cluster_bootstrap": list(entry["ci95_group_cluster_bootstrap"]),
                    "ci95_excludes_zero": bool(
                        entry["ci95_group_cluster_bootstrap"][0] > 0.0
                        or entry["ci95_group_cluster_bootstrap"][1] < 0.0
                    ),
                }
            )
            holm_rows.append(
                {
                    "comparison_id": comp_id,
                    "depth_p": depth_p,
                    "pair_key": pair_key,
                    "mean_paired_group_diff": float(entry["mean_paired_group_diff"]),
                    "t_statistic": float(entry["t_statistic"]),
                    "df": int(entry["df"]),
                    "unadjusted_p_value": unadj_p,
                    "holm_adjusted_p_6_family": holm_p,
                    "unadjusted_p_below_0_05": bool(unadj_p < 0.05),
                    "holm_significant_at_0_05": bool(holm_p < 0.05),
                }
            )

    # Annotate explicit Holm step-down order/multipliers
    sorted_idx = sorted(range(len(holm_rows)), key=lambda i: holm_rows[i]["unadjusted_p_value"])
    for step_rank, idx in enumerate(sorted_idx):
        holm_rows[idx]["holm_sort_rank"] = step_rank + 1
        holm_rows[idx]["holm_multiplier"] = len(holm_rows) - step_rank
    holm_rows_sorted = [holm_rows[i] for i in sorted_idx]

    # 4. Secondary Kendall's W at p=1 and p=2 separately across 5 held-out groups.
    kendall_p1 = compute_kendalls_w_feasibility(
        d1_realizations,
        tie_tol=H2_TIE_TOLERANCE,
        bootstrap_resamples=H2_BOOTSTRAP_RESAMPLES,
        bootstrap_seed=H2_BOOTSTRAP_SEED,
        expected_realizations_per_group=3,
    )
    kendall_p2 = compute_kendalls_w_feasibility(
        d2_realizations,
        tie_tol=H2_TIE_TOLERANCE,
        bootstrap_resamples=H2_BOOTSTRAP_RESAMPLES,
        bootstrap_seed=H2_BOOTSTRAP_SEED,
        expected_realizations_per_group=3,
    )

    def _group_rank_details(r_map: Mapping[str, Mapping[str, Sequence[float]]]) -> list[dict[str, Any]]:
        mat = np.column_stack(
            [
                np.asarray([float(np.mean(r_map[enc][grp])) for grp in held_out_groups], dtype=np.float64)
                for enc in H2_ENCODING_ORDER
            ]
        )
        _, _, ranks = _kendalls_w_from_matrix(mat, H2_TIE_TOLERANCE)
        details: list[dict[str, Any]] = []
        for g_idx, grp in enumerate(held_out_groups):
            details.append(
                {
                    "sequence_group": grp,
                    "group_mean_feasible_prob": {
                        enc: float(mat[g_idx, e_idx])
                        for e_idx, enc in enumerate(H2_ENCODING_ORDER)
                    },
                    "ranks_higher_feas_is_1": {
                        enc: float(ranks[g_idx, e_idx])
                        for e_idx, enc in enumerate(H2_ENCODING_ORDER)
                    },
                }
            )
        return details

    kendalls_w_doc = {
        "schema_version": CP16B_SCHEMA_VERSION,
        "scope_note": (
            "Secondary descriptive concordance only. Kendall's W measures agreement among the 5 "
            "held-out sequence groups on relative encoding ordering; it does NOT establish statistical superiority."
        ),
        "p1": {**kendall_p1, "group_ranks": _group_rank_details(d1_realizations)},
        "p2": {**kendall_p2, "group_ranks": _group_rank_details(d2_realizations)},
    }

    # 5. Secondary performance & train-vs-held-out descriptive summaries.
    secondary_doc = _build_secondary_analyses(
        held_out_records=held_out_records,
        held_out_group_rows=held_out_group_rows,
        held_out_groups=held_out_groups,
        held_out_instance_ids=held_out_ids,
    )
    train_vs_held_out_doc = _build_train_vs_held_out_summary(
        all_records=all_records,
        all_group_rows=all_group_rows,
    )

    # 6. Build mapping, provenance, limitations, ledger, validation docs.
    held_out_mapping_doc = {
        "schema_version": CP16B_SCHEMA_VERSION,
        "held_out_groups": held_out_groups,
        "train_groups_excluded": train_groups,
        "num_held_out_groups": len(held_out_groups),
        "num_held_out_instances": len(held_out_ids),
        "realizations_per_group": 3,
        "cp15_policies_unchanged": [
            dict(inputs["policies_by_key"][(enc, p)])
            for enc in CP16A_ENCODINGS
            for p in (1, 2)
        ],
        "held_out_instances": [
            {
                "instance_index": inputs["instances_by_id"][iid]["instance_index"],
                "instance_id": iid,
                "sequence_group": inputs["instances_by_id"][iid]["sequence_group"],
                "true_labels": inputs["instances_by_id"][iid]["true_labels"],
                "realization_index": inputs["instances_by_id"][iid]["realization_index"],
                "split": inputs["instances_by_id"][iid]["split"],
                "classical_optimal_assignment": inputs["instances_by_id"][iid][
                    "classical_optimal_assignment"
                ],
                "classical_optimal_labels": list(
                    inputs["instances_by_id"][iid]["classical_optimal_labels"]
                ),
                "classical_min_cost": inputs["instances_by_id"][iid]["classical_min_cost"],
                "classical_runner_up_assignment": inputs["instances_by_id"][iid][
                    "classical_runner_up_assignment"
                ],
                "classical_runner_up_labels": list(
                    inputs["instances_by_id"][iid]["classical_runner_up_labels"]
                ),
                "classical_runner_up_cost": inputs["instances_by_id"][iid][
                    "classical_runner_up_cost"
                ],
                "cost_range_r_c": inputs["instances_by_id"][iid]["cost_range_r_c"],
                "cp15_policy_ids": {
                    f"{enc}_p{p}": inputs["policies_by_key"][(enc, p)]["candidate_id"]
                    for enc in CP16A_ENCODINGS
                    for p in (1, 2)
                },
                "cp16a_circuit_ids": [
                    f"{iid}__{enc}__p{p}" for enc in CP16A_ENCODINGS for p in CP16A_EVAL_DEPTHS
                ],
            }
            for iid in held_out_ids
        ],
    }

    hash_verification_doc = {
        "schema_version": CP16B_SCHEMA_VERSION,
        "all_verified": True,
        "cp13_manifest_sha256": inputs["cp13_manifest_sha256"],
        "cp13_arrays_sha256": inputs["cp13_arrays_sha256"],
        "cp10_snapshot_file_sha256": inputs["snapshot_file_sha256"],
        "cp10_snapshot_canonical_sha256": inputs["snapshot_canonical_sha256"],
        "cp16a_noise_model_sha256": EXPECTED_CP10_3_NOISE_MODEL_SHA256,
        "cp15_artifact_sha256": inputs["cp15_verified_hashes"],
        "cp16a_artifact_sha256": inputs["cp16a_verified_hashes"],
        "cp14_protected_artifact_sha256": inputs["protected_hashes"],
    }

    h2_primary_doc = {
        "schema_version": CP16B_SCHEMA_VERSION,
        "hypothesis": "H2",
        "independent_statistical_unit": "held_out_sequence_group",
        "n_groups": len(held_out_groups),
        "df": len(held_out_groups) - 1,
        "realizations_per_group": 3,
        "bootstrap_resamples": H2_BOOTSTRAP_RESAMPLES,
        "bootstrap_seed": H2_BOOTSTRAP_SEED,
        "tie_tolerance": H2_TIE_TOLERANCE,
        "multiplicity_procedure": h2_family["multiplicity_procedure"],
        "comparisons": h2_comparisons,
    }
    bootstrap_doc = {
        "schema_version": CP16B_SCHEMA_VERSION,
        "bootstrap_resamples": H2_BOOTSTRAP_RESAMPLES,
        "bootstrap_seed": H2_BOOTSTRAP_SEED,
        "resampling_unit": "held_out_sequence_group",
        "comparisons": bootstrap_entries,
    }
    holm_doc = {
        "schema_version": CP16B_SCHEMA_VERSION,
        "family_size": 6,
        "procedure": "Holm-Bonferroni step-down",
        "alpha": 0.05,
        "num_unadjusted_below_0_05": sum(1 for r in holm_rows if r["unadjusted_p_below_0_05"]),
        "num_holm_significant_0_05": sum(1 for r in holm_rows if r["holm_significant_at_0_05"]),
        "sorted_comparisons": holm_rows_sorted,
    }

    # Summarize structured scientific findings based strictly on computed results
    any_holm_sig = holm_doc["num_holm_significant_0_05"] > 0
    limitations_doc = {
        "schema_version": CP16B_SCHEMA_VERSION,
        "cp13_classical_recovery_limitation": {
            "non_recovered_classical_instances": list(
                inputs["protocol"]["dataset_reference"]["non_recovered_classical_instances"]
            ),
            "failing_groups": ["D->E", "E->D"],
            "split_location": "train",
            "absent_from_plan_a_held_out": ("D->E" not in held_out_groups and "E->D" not in held_out_groups),
            "disclosure": (
                "Both classical recovery failure groups (D->E and E->D, 6/75 total failures) belong to "
                "the training partition and do not appear among Plan A's 5 held-out groups. Zero-shot "
                "results therefore do not test generalization to those difficult sequences."
            ),
        },
        "power_and_scope_limitations": [
            "Effective independent sample size for Plan A held-out inference is n=5 sequence groups (df=4); 15 realizations are nested within those 5 groups and are not independent sequence types.",
            "Kendall's W quantifies rank-order concordance across the 5 held-out raters and cannot substitute for paired significance testing.",
            "No quantum advantage or universal encoding superiority is claimed beyond this fixed synthetic Duffing benchmark under frozen Dec 19 ibm_fez calibration noise.",
        ],
        "holm_summary": {
            "any_holm_significant_at_0_05": any_holm_sig,
            "num_holm_significant_0_05": holm_doc["num_holm_significant_0_05"],
            "num_unadjusted_below_0_05": holm_doc["num_unadjusted_below_0_05"],
        },
    }

    execution_manifest_doc = {
        "schema_version": CP16B_SCHEMA_VERSION,
        "checkpoint": "CP-16B",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git": git_meta,
        "software_versions": _package_versions(),
        "execution_flags": {
            "cp16b_mode": "offline_held_out_zero_shot_statistical_inference_only",
            "parameter_optimization_executed": False,
            "aer_simulation_executed": False,
            "held_out_policy_tuning_executed": False,
            "plan_b_executed": False,
            "ibm_runtime_accessed": False,
            "live_calibration_retrieved": False,
            "qpu_job_submitted": False,
            "quantum_advantage_claimed": False,
        },
        "input_sources": {
            "cp15_policies_relpath": CP15_POLICIES_REL,
            "cp15_policies_sha256": EXPECTED_CP15_POLICIES_SHA256,
            "cp16a_results_dir_relpath": CP16A_RESULTS_DIR_REL,
            "cp16a_noise_model_sha256": EXPECTED_CP10_3_NOISE_MODEL_SHA256,
            "cp13_manifest_sha256": EXPECTED_CP13_MANIFEST_SHA256,
            "cp13_arrays_sha256": EXPECTED_CP13_ARRAYS_SHA256,
        },
    }

    resource_ledger_doc = {
        "schema_version": CP16B_SCHEMA_VERSION,
        "checkpoint": "CP-16B",
        "new_optimizer_objective_evaluations": 0,
        "new_aer_simulation_runs": 0,
        "new_aer_shots": 0,
        "new_qpu_jobs_submitted": 0,
        "new_qpu_shots": 0,
        "consumed_cp16a_total_circuits": 270,
        "consumed_cp16a_held_out_circuits": len(held_out_records),
        "consumed_cp16a_held_out_aer_runs": len(held_out_records) * len(CP16A_AER_SEEDS),
        "consumed_cp16a_held_out_shots": (
            len(held_out_records) * len(CP16A_AER_SEEDS) * CP16A_SHOTS_PER_SEED
        ),
    }

    validation_checks = {
        "cp15_commit_is_ancestor": bool(git_meta["cp15_is_ancestor"]),
        "cp16a_commit_is_ancestor": bool(git_meta["cp16a_is_ancestor"]),
        "cp15_policy_hash_verified": True,
        "cp16a_checksums_verified": True,
        "protected_artifact_hashes_verified": True,
        "held_out_groups_eq_5": len(held_out_groups) == 5,
        "held_out_instances_eq_15": len(held_out_ids) == 15,
        "held_out_circuits_eq_135": len(held_out_records) == 135,
        "train_groups_excluded_from_held_out": not bool(set(held_out_groups) & set(train_groups)),
        "exact_3_realizations_per_held_out_group": all(
            int(g["n_realizations"]) == 3 for g in held_out_group_rows
        ),
        "raw_count_metric_reconstruction_matches_cp16a": max_reconstruct_diff <= 1e-12,
        "all_p_feas_plus_p_invalid_eq_one": all(
            math.isclose(
                float(r["pooled_metrics"]["feasible_probability"])
                + float(r["pooled_metrics"]["invalid_probability"]),
                1.0,
                abs_tol=1e-12,
            )
            for r in all_records
        ),
        "h2_six_comparisons_df4": (
            len(h2_comparisons) == 6 and all(int(c["df"]) == 4 for c in h2_comparisons)
        ),
        "kendalls_w_computed_separately_for_p1_p2": (
            int(kendall_p1["n_raters_groups"]) == 5 and int(kendall_p2["n_raters_groups"]) == 5
        ),
        "cp13_failure_groups_excluded_flagged": bool(
            limitations_doc["cp13_classical_recovery_limitation"]["absent_from_plan_a_held_out"]
        ),
        "zero_new_optimization_aer_or_qpu": True,
    }
    if not all(validation_checks.values()):
        raise RuntimeError(f"CP-16B validation check failed: {validation_checks}")

    validation_report_doc = {
        "schema_version": CP16B_SCHEMA_VERSION,
        "all_passed": True,
        "max_raw_count_reconstruction_abs_diff": float(max_reconstruct_diff),
        "checks": validation_checks,
    }

    per_instance_doc = {
        "schema_version": CP16B_SCHEMA_VERSION,
        "num_circuits": len(held_out_records),
        "circuits": held_out_records,
    }
    per_group_doc = {
        "schema_version": CP16B_SCHEMA_VERSION,
        "num_group_encoding_depth_rows": len(held_out_group_rows),
        "groups": held_out_group_rows,
    }

    # Prepare CSV tables for easy inspection
    per_instance_csv_rows = [
        {
            "circuit_id": r["circuit_id"],
            "instance_id": r["instance_id"],
            "sequence_group": r["sequence_group"],
            "realization_index": r["realization_index"],
            "encoding_name": r["encoding_name"],
            "depth_p": r["depth_p"],
            "policy_candidate_id": r["policy_candidate_id"],
            "classical_min_cost": r["classical_min_cost"],
            "cost_range_r_c": r["cost_range_r_c"],
            "feasible_probability": r["pooled_metrics"]["feasible_probability"],
            "invalid_probability": r["pooled_metrics"]["invalid_probability"],
            "optimal_probability": r["pooled_metrics"]["optimal_probability"],
            "runner_up_probability": r["pooled_metrics"]["runner_up_probability"],
            "conditional_expected_cost": r["pooled_metrics"]["conditional_expected_cost"],
            "normalized_conditional_objective": r["pooled_metrics"][
                "normalized_conditional_objective"
            ],
            "feasible_contribution_to_objective": r["pooled_metrics"][
                "feasible_contribution_to_objective"
            ],
            "ideal_optimal_probability": r["ideal_optimal_probability"],
            "ideal_expected_cost": r["ideal_expected_cost"],
        }
        for r in held_out_records
    ]
    per_group_csv_rows = [
        {
            "sequence_group": g["sequence_group"],
            "encoding_name": g["encoding_name"],
            "depth_p": g["depth_p"],
            "policy_candidate_id": g["policy_candidate_id"],
            "feasible_probability": g["group_mean_metrics"]["feasible_probability"],
            "invalid_probability": g["group_mean_metrics"]["invalid_probability"],
            "optimal_probability": g["group_mean_metrics"]["optimal_probability"],
            "runner_up_probability": g["group_mean_metrics"]["runner_up_probability"],
            "conditional_expected_cost": g["group_mean_metrics"]["conditional_expected_cost"],
            "normalized_conditional_objective": g["group_mean_metrics"][
                "normalized_conditional_objective"
            ],
            "feasible_contribution_to_objective": g["group_mean_metrics"][
                "feasible_contribution_to_objective"
            ],
        }
        for g in held_out_group_rows
    ]
    h2_csv_rows = [
        {
            "comparison_id": c["comparison_id"],
            "depth_p": c["depth_p"],
            "encoding_a": c["encoding_a"],
            "encoding_b": c["encoding_b"],
            "n_groups": c["n_groups"],
            "df": c["df"],
            "mean_a": c["mean_a"],
            "mean_b": c["mean_b"],
            "mean_paired_group_diff": c["mean_paired_group_diff"],
            "std_paired_group_diff": c["std_paired_group_diff"],
            "sem_paired_group_diff": c["sem_paired_group_diff"],
            "t_statistic": c["t_statistic"],
            "ci95_t_low": c["ci95_paired_student_t"][0],
            "ci95_t_high": c["ci95_paired_student_t"][1],
            "ci95_boot_low": c["ci95_group_cluster_bootstrap"][0],
            "ci95_boot_high": c["ci95_group_cluster_bootstrap"][1],
            "unadjusted_p_value": c["unadjusted_p_value"],
            "holm_adjusted_p_6_family": c["holm_adjusted_p_6_family"],
            "holm_significant_at_0_05": c["holm_significant_at_0_05"],
            "strict_wins": c["strict_wins"],
            "ties": c["ties"],
            "strict_losses": c["strict_losses"],
        }
        for c in h2_comparisons
    ]

    artifact_checksums: dict[str, str] = {}
    if write_outputs:
        out_dir = root / CP16B_RESULTS_DIR_REL
        json_artifacts = {
            f"{CP16B_RESULTS_DIR_REL}/cp16b_execution_manifest.json": execution_manifest_doc,
            f"{CP16B_RESULTS_DIR_REL}/cp16b_hash_verification_report.json": hash_verification_doc,
            f"{CP16B_RESULTS_DIR_REL}/cp16b_held_out_mapping.json": held_out_mapping_doc,
            f"{CP16B_RESULTS_DIR_REL}/cp16b_per_instance_metrics.json": per_instance_doc,
            f"{CP16B_RESULTS_DIR_REL}/cp16b_per_group_metrics.json": per_group_doc,
            f"{CP16B_RESULTS_DIR_REL}/cp16b_h2_primary_comparisons.json": h2_primary_doc,
            f"{CP16B_RESULTS_DIR_REL}/cp16b_h2_group_cluster_bootstrap.json": bootstrap_doc,
            f"{CP16B_RESULTS_DIR_REL}/cp16b_h2_holm_correction.json": holm_doc,
            f"{CP16B_RESULTS_DIR_REL}/cp16b_kendalls_w.json": kendalls_w_doc,
            f"{CP16B_RESULTS_DIR_REL}/cp16b_secondary_comparisons.json": secondary_doc,
            f"{CP16B_RESULTS_DIR_REL}/cp16b_train_vs_held_out_summary.json": train_vs_held_out_doc,
            f"{CP16B_RESULTS_DIR_REL}/cp16b_limitations_and_interpretation.json": limitations_doc,
            f"{CP16B_RESULTS_DIR_REL}/cp16b_resource_ledger.json": resource_ledger_doc,
            f"{CP16B_RESULTS_DIR_REL}/cp16b_validation_report.json": validation_report_doc,
        }
        for rel, doc in json_artifacts.items():
            artifact_checksums[rel] = _write_json(root / rel, doc)

        csv_specs = {
            f"{CP16B_RESULTS_DIR_REL}/cp16b_per_instance_metrics.csv": (
                list(per_instance_csv_rows[0].keys()),
                per_instance_csv_rows,
            ),
            f"{CP16B_RESULTS_DIR_REL}/cp16b_per_group_metrics.csv": (
                list(per_group_csv_rows[0].keys()),
                per_group_csv_rows,
            ),
            f"{CP16B_RESULTS_DIR_REL}/cp16b_h2_primary_comparisons.csv": (
                list(h2_csv_rows[0].keys()),
                h2_csv_rows,
            ),
        }
        for rel, (cols, rows) in csv_specs.items():
            artifact_checksums[rel] = _write_csv(root / rel, cols, rows)

        _write_json(
            out_dir / "cp16b_artifact_checksums.json",
            {
                "schema_version": CP16B_SCHEMA_VERSION,
                "sha256": artifact_checksums,
                "verified_upstream_sha256": {
                    CP15_POLICIES_REL: EXPECTED_CP15_POLICIES_SHA256,
                    CP15_MANIFEST_REL: EXPECTED_CP15_MANIFEST_SHA256,
                    CP13_MANIFEST_REL: EXPECTED_CP13_MANIFEST_SHA256,
                    CP13_ARRAYS_REL: EXPECTED_CP13_ARRAYS_SHA256,
                    "frozen_cp10_noise_model": EXPECTED_CP10_3_NOISE_MODEL_SHA256,
                    CP16A_SNAPSHOT_REL: EXPECTED_CP10_3_SNAPSHOT_FILE_SHA256,
                },
            },
        )

    return {
        "execution_manifest": execution_manifest_doc,
        "hash_verification_report": hash_verification_doc,
        "held_out_mapping": held_out_mapping_doc,
        "per_instance_metrics": per_instance_doc,
        "per_group_metrics": per_group_doc,
        "h2_primary_comparisons": h2_primary_doc,
        "h2_group_cluster_bootstrap": bootstrap_doc,
        "h2_holm_correction": holm_doc,
        "kendalls_w": kendalls_w_doc,
        "secondary_comparisons": secondary_doc,
        "train_vs_held_out_summary": train_vs_held_out_doc,
        "limitations_and_interpretation": limitations_doc,
        "resource_ledger": resource_ledger_doc,
        "validation_report": validation_report_doc,
        "artifact_checksums": artifact_checksums,
    }

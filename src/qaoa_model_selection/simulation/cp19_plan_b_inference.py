"""CP-19: Plan B Held-Out Statistical Inference (Strictly Offline).

Evaluates the preregistered H2 primary hypothesis (noisy feasibility separation
between one_hot, domain_wall, and binary_grover at p=1 and p=2) and secondary
descriptive Kendall's W on the 10 held-out Plan B sequence groups (30 held-out
instances = 270 circuits x 10 Aer seeds = 2,700 runs = 5,529,600 shots) from
frozen CP-18 / CP-18.1 artifacts.

Prohibited: IBM Runtime / QPU calls, live calibration, Aer simulations,
QAOA/COBYLA optimization, changing frozen policies/splits/data, promoting
exploratory comparisons (e.g., vs p=0) to confirmatory hypotheses, or pooling
30 instances / 10 Aer seeds as independent inferential units.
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

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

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
from qaoa_model_selection.optimisation.exact_solver import solve_dynamic_programming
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
    compute_h2_depth_family_analysis,
    compute_kendalls_w_feasibility,
    select_plan_a_group_subset,
    validate_cp14_protocol_consistency,
)
from qaoa_model_selection.simulation.cp16a_plan_a_level_b import (
    CP16A_ENCODINGS,
    CP16A_EVAL_DEPTHS,
    CP16A_SNAPSHOT_REL,
    CP16A_UNCONDITIONAL_OBJECTIVE_CONVENTION,
    EXPECTED_CP10_3_NOISE_MODEL_SHA256,
    EXPECTED_CP10_3_SNAPSHOT_CANONICAL_SHA256,
    EXPECTED_CP10_3_SNAPSHOT_FILE_SHA256,
    _pool_counts,
)
from qaoa_model_selection.simulation.cp18_plan_b_aer import (
    CP17_MANIFEST_REL,
    CP17_POLICIES_REL,
    CP18_AER_SEEDS,
    CP18_RESULTS_DIR_REL,
    CP18_SHOTS_PER_SEED,
    EXPECTED_CP17_MANIFEST_SHA256,
    EXPECTED_CP17_POLICIES_SHA256,
)
from qaoa_model_selection.simulation.noise_model import compute_snapshot_sha256
from qaoa_model_selection.simulation.noisy_benchmark import decode_bitstring_to_labels

CP19_SCHEMA_VERSION = "1.0.0"
CP19_RESULTS_DIR_REL = "results/cp19_plan_b_held_out_inference"
CP19_DOCS_REL = "docs/cp19_plan_b_held_out_inference.md"
CP18_1_DIR_REL = "results/cp18_1_independent_audit"

EXPECTED_CP18_COMMIT = "e92c86ba71f7386899002d04f24f06e89cdf327b"
EXPECTED_CP18_1_COMMIT = "418da539b8d8cfa533469889a091e776ef36998c"
EXPECTED_CP18_QPY_SHA256 = "aaf9e1ec8f1fa40eda8b996e0779e90f7c8b01813e6194c94c68078a5388e699"

ENCODING_LABELS_HUMAN: dict[str, str] = {
    "one_hot": "One-hot XY",
    "domain_wall": "Domain-wall path mixer",
    "binary_grover": "Binary rank-one Grover-style projector mixer",
}


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _write_json(path: Path, payload: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return _file_sha256(path)


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
    return _file_sha256(path)


def _encoding_by_name(name: str) -> OneHotEncoding | DomainWallEncoding | BinaryGroverEncoding:
    if name == "one_hot":
        return OneHotEncoding()
    if name == "domain_wall":
        return DomainWallEncoding()
    if name == "binary_grover":
        return BinaryGroverEncoding()
    raise ValueError(f"Unsupported encoding {name!r}")


def _git_metadata(repo_root: Path) -> dict[str, Any]:
    def _git(args: Sequence[str]) -> tuple[int, str]:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
        return proc.returncode, (proc.stdout or "").strip()

    _, branch = _git(["rev-parse", "--abbrev-ref", "HEAD"])
    _, head = _git(["rev-parse", "HEAD"])
    _, porcelain = _git(["status", "--porcelain"])
    rc18, _ = _git(["merge-base", "--is-ancestor", EXPECTED_CP18_COMMIT, "HEAD"])
    rc18_1, _ = _git(["merge-base", "--is-ancestor", EXPECTED_CP18_1_COMMIT, "HEAD"])
    return {
        "repo_root": str(repo_root),
        "branch": branch,
        "head_commit": head,
        "cp18_is_ancestor": rc18 == 0,
        "cp18_1_is_ancestor": rc18_1 == 0,
        "expected_cp18_commit": EXPECTED_CP18_COMMIT,
        "expected_cp18_1_commit": EXPECTED_CP18_1_COMMIT,
        "pre_existing_status_lines": [ln for ln in porcelain.splitlines() if ln.strip()],
    }


def _package_versions() -> dict[str, str]:
    pkgs = ("qiskit", "qiskit-aer", "qiskit-ibm-runtime", "numpy", "scipy", "matplotlib", "pytest")
    out = {"python": platform.python_version()}
    for pkg in pkgs:
        out[pkg] = importlib_metadata.version(pkg)
    return out


def _descriptive_stats(values: Sequence[float]) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {"n": 0, "mean": None, "std": None, "sem": None, "median": None, "min": None, "max": None}
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    sem = float(std / math.sqrt(n)) if n > 1 else 0.0
    return {
        "n": n,
        "mean": float(np.mean(arr)),
        "std": std,
        "sem": sem,
        "median": float(np.median(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _load_and_freeze_inputs(repo_root: Path) -> dict[str, Any]:
    """Verify CP-13/CP-14.2/CP-17/CP-18/CP-18.1 integrity offline and freeze Plan B held-out inputs."""
    protocol_path = repo_root / CP14_PROTOCOL_JSON_REL
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    consistency = validate_cp14_protocol_consistency(repo_root=repo_root)
    if not all(consistency.values()):
        raise RuntimeError(f"CP-14 protocol consistency failed: {consistency}")

    protected_hashes: dict[str, str] = {}
    for rel, exp in protocol.get("protected_artifact_hashes", {}).items():
        fpath = repo_root / rel
        actual = _file_sha256(fpath)
        if actual != exp:
            raise RuntimeError(f"Protected artifact hash mismatch for {rel}: {actual} != {exp}")
        protected_hashes[rel] = actual

    manifest_path = repo_root / CP13_MANIFEST_REL
    arrays_path = repo_root / CP13_ARRAYS_REL
    manifest_sha = _file_sha256(manifest_path)
    arrays_sha = _file_sha256(arrays_path)
    if manifest_sha != EXPECTED_CP13_MANIFEST_SHA256:
        raise RuntimeError(f"CP-13 manifest SHA mismatch: {manifest_sha}")
    if arrays_sha != EXPECTED_CP13_ARRAYS_SHA256:
        raise RuntimeError(f"CP-13 arrays SHA mismatch: {arrays_sha}")
    cp13_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    npz = np.load(arrays_path)
    raw_costs = np.asarray(npz["raw_costs"], dtype=np.float64)
    npz_instance_ids = [str(x) for x in npz["instance_ids"]]

    # Verify CP-17 frozen policies
    pol_sha = _file_sha256(repo_root / CP17_POLICIES_REL)
    man17_sha = _file_sha256(repo_root / CP17_MANIFEST_REL)
    if pol_sha != EXPECTED_CP17_POLICIES_SHA256 or man17_sha != EXPECTED_CP17_MANIFEST_SHA256:
        raise RuntimeError("CP-17 frozen policy or manifest hash mismatch.")
    cp17_policies = json.loads((repo_root / CP17_POLICIES_REL).read_text(encoding="utf-8"))
    if int(cp17_policies["held_out_instances_used"]) != 0:
        raise RuntimeError("CP-17 policies unexpectedly used held-out instances.")

    # Verify CP-10.3 snapshot + CP-18/CP-18.1 audits and checksums
    snap_path = repo_root / CP16A_SNAPSHOT_REL
    snap_file_sha = _file_sha256(snap_path)
    snap_doc = json.loads(snap_path.read_text(encoding="utf-8"))
    snap_canon_sha = compute_snapshot_sha256(snap_doc)
    if snap_file_sha != EXPECTED_CP10_3_SNAPSHOT_FILE_SHA256 or snap_canon_sha != EXPECTED_CP10_3_SNAPSHOT_CANONICAL_SHA256:
        raise RuntimeError("CP-10.3 calibration snapshot hash mismatch.")

    cp18_dir = repo_root / CP18_RESULTS_DIR_REL
    cp18_checksums = json.loads((cp18_dir / "cp18_artifact_checksums.json").read_text(encoding="utf-8"))
    for rel, exp in cp18_checksums["sha256"].items():
        actual = _file_sha256(repo_root / rel)
        if actual != exp:
            raise RuntimeError(f"CP-18 checksum mismatch for {rel}: {actual} != {exp}")
    if cp18_checksums["sha256"][f"{CP18_RESULTS_DIR_REL}/cp18_compiled_circuits_675.qpy"] != EXPECTED_CP18_QPY_SHA256:
        raise RuntimeError("CP-18 QPY SHA mismatch.")

    cp18_1_dir = repo_root / CP18_1_DIR_REL
    cp18_1_val = json.loads((cp18_1_dir / "cp18_1_validation_report.json").read_text(encoding="utf-8"))
    if not cp18_1_val["all_checks_passed"]:
        raise RuntimeError("CP-18.1 audit validation report is not passed.")
    cp18_1_sha = json.loads((cp18_1_dir / "cp18_1_sha256_manifest.json").read_text(encoding="utf-8"))
    for rel, exp in cp18_1_sha["sha256"].items():
        actual = _file_sha256(repo_root / rel)
        if actual != exp:
            raise RuntimeError(f"CP-18.1 checksum mismatch for {rel}: {actual} != {exp}")

    # Extract Plan B held-out & train groups dynamically from CP-13 manifest
    train_groups = sorted("->".join(s) for s in cp13_manifest["split_config"]["train_sequences"])
    held_out_groups = sorted("->".join(s) for s in cp13_manifest["split_config"]["test_sequences"])
    if len(train_groups) != 15 or len(held_out_groups) != 10:
        raise RuntimeError(f"Unexpected split counts: train={len(train_groups)}, test={len(held_out_groups)}")
    if set(train_groups) & set(held_out_groups):
        raise RuntimeError("Train and held-out sequence groups overlap.")

    # Track Plan A held-out subset ONLY for provenance/distinctness reporting (never mixed!)
    plan_a_sub = select_plan_a_group_subset(cp13_manifest, salt=CP14_2_PLAN_A_HASH_SALT)

    instances_by_id: dict[str, dict[str, Any]] = {}
    held_out_ids: list[str] = []
    train_ids: list[str] = []
    for idx, inst in enumerate(cp13_manifest["instances"]):
        iid = str(inst["instance_id"])
        if npz_instance_ids[idx] != iid:
            raise RuntimeError(f"NPZ mismatch at {idx}: {npz_instance_ids[idx]} != {iid}")
        mat = raw_costs[idx]
        gamma_s = float(inst["switching_penalty"])
        dp_res = solve_dynamic_programming(mat, switching_penalty=gamma_s)
        cost_norm = compute_cost_normalization(mat, switching_penalty=gamma_s)
        rec = {
            "instance_index": idx,
            "instance_id": iid,
            "sequence_group": str(inst["true_sequence_key"]),
            "true_labels": list(inst["true_labels"]),
            "realization_index": int(inst["realization_index"]),
            "split": str(inst["split"]),
            "gamma_s": gamma_s,
            "raw_matrix": mat,
            "classical_min_cost": float(dp_res.min_cost),
            "classical_optimal_labels": tuple(str(x) for x in inst["dp_optimal_labels"]),
            "classical_runner_up_labels": tuple(str(x) for x in inst["runner_up_labels"]),
            "classical_runner_up_cost": float(inst["runner_up_cost"]),
            "cost_range_r_c": float(cost_norm.cost_range),
        }
        instances_by_id[iid] = rec
        if rec["split"] == "test":
            held_out_ids.append(iid)
        elif rec["split"] == "train":
            train_ids.append(iid)

    return {
        "repo_root": repo_root,
        "protocol": protocol,
        "cp13_manifest": cp13_manifest,
        "manifest_sha256": manifest_sha,
        "arrays_sha256": arrays_sha,
        "policies_sha256": pol_sha,
        "cp17_manifest_sha256": man17_sha,
        "snapshot_file_sha256": snap_file_sha,
        "snapshot_canonical_sha256": snap_canon_sha,
        "cp18_checksums": cp18_checksums,
        "cp18_1_validation": cp18_1_val,
        "cp18_1_checksums": cp18_1_sha,
        "protected_hashes": protected_hashes,
        "train_groups": train_groups,
        "held_out_groups": held_out_groups,
        "plan_a_held_out_groups": list(plan_a_sub["test_groups_subset"]),
        "instances_by_id": instances_by_id,
        "held_out_ids": held_out_ids,
        "train_ids": train_ids,
    }


def _reconstruct_metrics_for_split(
    *,
    raw_runs_by_cid: Mapping[str, list[Mapping[str, Any]]],
    cp18_pooled_by_cid: Mapping[str, Mapping[str, Any]],
    instances_by_id: Mapping[str, Mapping[str, Any]],
    target_instance_ids: Sequence[str],
) -> tuple[list[dict[str, Any]], float]:
    """Reconstruct pooled-count instance metrics directly from CP-18 raw per-seed counts."""
    records: list[dict[str, Any]] = []
    max_reconstruct_diff = 0.0
    encodings_map = {e: _encoding_by_name(e) for e in CP16A_ENCODINGS}

    for iid in target_instance_ids:
        inst = instances_by_id[iid]
        mat = inst["raw_matrix"]
        gamma_s = float(inst["gamma_s"])
        r_c = float(inst["cost_range_r_c"])
        c_min = float(inst["classical_min_cost"])
        opt_lbls = tuple(inst["classical_optimal_labels"])
        run_lbls = tuple(inst["classical_runner_up_labels"])

        for enc_name in CP16A_ENCODINGS:
            enc = encodings_map[enc_name]
            label_to_idx = {lbl: i for i, lbl in enumerate(enc.candidate_labels)}
            for dp in CP16A_EVAL_DEPTHS:
                cid = f"{iid}__{enc_name}__p{dp}"
                seed_runs = sorted(raw_runs_by_cid[cid], key=lambda x: int(x["aer_seed"]))
                if tuple(int(r["aer_seed"]) for r in seed_runs) != CP18_AER_SEEDS:
                    raise RuntimeError(f"Seed mismatch for {cid}")
                if any(int(r["shots"]) != CP18_SHOTS_PER_SEED for r in seed_runs):
                    raise RuntimeError(f"Shot count mismatch for {cid}")
                if any(str(r["noise_model_sha256"]) != EXPECTED_CP10_3_NOISE_MODEL_SHA256 for r in seed_runs):
                    raise RuntimeError(f"Noise hash mismatch for {cid}")

                pooled_counts = _pool_counts([r["raw_counts"] for r in seed_runs])
                total_shots = int(sum(pooled_counts.values()))
                if total_shots != len(CP18_AER_SEEDS) * CP18_SHOTS_PER_SEED:
                    raise RuntimeError(f"Pooled shots mismatch for {cid}: {total_shots}")

                feasible_counts: dict[tuple[str, ...], int] = {}
                invalid_shots = 0
                for bs, cnt in pooled_counts.items():
                    if int(cnt) <= 0:
                        continue
                    dec = decode_bitstring_to_labels(str(bs), enc, num_windows=2)
                    if dec is None:
                        invalid_shots += int(cnt)
                    else:
                        feasible_counts[dec] = feasible_counts.get(dec, 0) + int(cnt)

                feas_shots = total_shots - invalid_shots
                p_feas = float(feas_shots) / float(total_shots)
                p_inv = float(invalid_shots) / float(total_shots)
                p_opt = float(feasible_counts.get(opt_lbls, 0)) / float(total_shots)
                p_run = float(feasible_counts.get(run_lbls, 0)) / float(total_shots)
                p_opt_cond = float(feasible_counts.get(opt_lbls, 0)) / float(feas_shots)
                p_run_cond = float(feasible_counts.get(run_lbls, 0)) / float(feas_shots)

                cond_cost = 0.0
                for seq_lbls, cnt in feasible_counts.items():
                    assign = tuple(label_to_idx[x] for x in seq_lbls)
                    c_val = evaluate_objective(
                        mat,
                        assignment=assign,
                        switching_penalty=gamma_s,
                        candidate_labels=enc.candidate_labels,
                    ).total_cost
                    cond_cost += (float(cnt) / float(feas_shots)) * float(c_val)
                cond_gap = float(cond_cost - c_min)
                norm_cond_gap = float(cond_gap / r_c)
                uncond_feas_sum = float(p_feas * cond_cost)

                saved = cp18_pooled_by_cid[cid]
                pm = saved["pooled_metrics"]
                checks = (
                    abs(p_feas - float(pm["feasible_probability"])),
                    abs(p_inv - float(pm["invalid_probability"])),
                    abs(p_opt - float(pm["optimal_probability"])),
                    abs(p_run - float(pm["runner_up_probability"])),
                    abs(p_opt_cond - float(pm["optimal_conditional_probability"])),
                    abs(p_run_cond - float(pm["runner_up_conditional_probability"])),
                    abs(cond_cost - float(pm["conditional_expected_cost"])),
                    abs(cond_gap - float(pm["conditional_optimality_gap"])),
                    abs(norm_cond_gap - float(pm["normalized_conditional_optimality_gap"])),
                    abs(uncond_feas_sum - float(pm["unconditional_feasible_sum_objective"])),
                )
                max_reconstruct_diff = max(max_reconstruct_diff, max(checks))
                if max(checks) > 1e-11:
                    raise RuntimeError(f"Reconstructed metric disagrees with CP-18 on {cid}: {max(checks)}")

                records.append(
                    {
                        "circuit_id": cid,
                        "instance_index": inst["instance_index"],
                        "instance_id": iid,
                        "sequence_group": inst["sequence_group"],
                        "true_labels": inst["true_labels"],
                        "realization_index": inst["realization_index"],
                        "split": inst["split"],
                        "encoding_name": enc_name,
                        "depth_p": int(dp),
                        "policy_candidate_id": str(saved["policy_candidate_id"]),
                        "cost_range_r_c": r_c,
                        "classical_min_cost": c_min,
                        "transpiled_depth": int(saved["transpiled_depth"]),
                        "cz_count": int(saved["cz_count"]),
                        "swap_count": int(saved["swap_count"]),
                        "ideal_optimal_probability": float(saved["ideal_optimal_probability"]),
                        "ideal_expected_cost": float(saved["ideal_expected_cost"]),
                        "pooled_total_shots": total_shots,
                        "feasible_shots": feas_shots,
                        "invalid_shots": invalid_shots,
                        "feasible_probability": p_feas,
                        "invalid_probability": p_inv,
                        "optimal_probability": p_opt,
                        "runner_up_probability": p_run,
                        "optimal_conditional_probability": p_opt_cond,
                        "runner_up_conditional_probability": p_run_cond,
                        "conditional_expected_cost": cond_cost,
                        "conditional_optimality_gap": cond_gap,
                        "normalized_conditional_optimality_gap": norm_cond_gap,
                        "unconditional_feasible_sum_objective": uncond_feas_sum,
                        "tvd_full_vs_ideal_statevector": float(pm["tvd_full_vs_ideal_statevector"]),
                        "tvd_conditional_feasible_vs_ideal_statevector": float(
                            pm["tvd_conditional_feasible_vs_ideal_statevector"]
                        ),
                    }
                )

    records.sort(key=lambda r: (int(r["instance_index"]), str(r["encoding_name"]), int(r["depth_p"])))
    return records, max_reconstruct_diff


def _aggregate_groups(
    instance_records: Sequence[Mapping[str, Any]],
    group_order: Sequence[str],
) -> list[dict[str, Any]]:
    """Aggregate 3 realizations per sequence group with equal weighting."""
    metric_keys = (
        "feasible_probability",
        "invalid_probability",
        "optimal_probability",
        "runner_up_probability",
        "optimal_conditional_probability",
        "conditional_expected_cost",
        "conditional_optimality_gap",
        "normalized_conditional_optimality_gap",
        "unconditional_feasible_sum_objective",
        "tvd_full_vs_ideal_statevector",
    )
    by_key: dict[tuple[str, str, int], list[Mapping[str, Any]]] = {}
    for r in instance_records:
        by_key.setdefault((str(r["sequence_group"]), str(r["encoding_name"]), int(r["depth_p"])), []).append(r)

    rows: list[dict[str, Any]] = []
    for grp in group_order:
        for enc_name in CP16A_ENCODINGS:
            for dp in CP16A_EVAL_DEPTHS:
                reals = sorted(by_key[(grp, enc_name, dp)], key=lambda x: int(x["realization_index"]))
                if len(reals) != 3:
                    raise RuntimeError(f"Expected 3 realizations for {(grp, enc_name, dp)}, got {len(reals)}")
                row = {
                    "sequence_group": grp,
                    "split": str(reals[0]["split"]),
                    "encoding_name": enc_name,
                    "depth_p": int(dp),
                    "policy_candidate_id": str(reals[0]["policy_candidate_id"]),
                    "n_realizations": 3,
                    "instance_ids": "|".join(str(x["instance_id"]) for x in reals),
                    "mean_cost_range_r_c": float(np.mean([float(x["cost_range_r_c"]) for x in reals])),
                    "transpiled_depth": float(np.mean([float(x["transpiled_depth"]) for x in reals])),
                    "cz_count": float(np.mean([float(x["cz_count"]) for x in reals])),
                    "mean_ideal_optimal_probability": float(np.mean([float(x["ideal_optimal_probability"]) for x in reals])),
                    "mean_ideal_expected_cost": float(np.mean([float(x["ideal_expected_cost"]) for x in reals])),
                }
                for mk in metric_keys:
                    row[mk] = float(np.mean([float(x[mk]) for x in reals]))
                rows.append(row)
    return rows


def _build_realization_map(
    held_out_records: Sequence[Mapping[str, Any]],
    held_out_groups: Sequence[str],
    depth_p: int,
) -> dict[str, dict[str, list[float]]]:
    mapping: dict[str, dict[str, list[float]]] = {
        enc: {grp: [] for grp in held_out_groups} for enc in H2_ENCODING_ORDER
    }
    subset = [r for r in held_out_records if int(r["depth_p"]) == int(depth_p)]
    subset.sort(key=lambda r: int(r["realization_index"]))
    for rec in subset:
        mapping[str(rec["encoding_name"])][str(rec["sequence_group"])].append(float(rec["feasible_probability"]))
    return mapping


def _build_exploratory_summaries(
    *,
    held_out_group_rows: Sequence[Mapping[str, Any]],
    train_group_rows: Sequence[Mapping[str, Any]],
    held_out_groups: Sequence[str],
    train_groups: Sequence[str],
) -> dict[str, Any]:
    """Build strictly exploratory / descriptive summaries (ZERO confirmatory p-values)."""
    # 1. Group-level descriptive statistics by (encoding, depth) on held-out (n=10 groups)
    held_out_summary_by_enc_depth: list[dict[str, Any]] = []
    for enc in CP16A_ENCODINGS:
        for dp in CP16A_EVAL_DEPTHS:
            sub = [r for r in held_out_group_rows if r["encoding_name"] == enc and int(r["depth_p"]) == int(dp)]
            tr_sub = [r for r in train_group_rows if r["encoding_name"] == enc and int(r["depth_p"]) == int(dp)]
            held_out_summary_by_enc_depth.append(
                {
                    "encoding_name": enc,
                    "encoding_label": ENCODING_LABELS_HUMAN[enc],
                    "depth_p": int(dp),
                    "n_held_out_groups": len(sub),
                    "n_train_groups": len(tr_sub),
                    "mean_cz_count": float(np.mean([float(r["cz_count"]) for r in sub])),
                    "mean_transpiled_depth": float(np.mean([float(r["transpiled_depth"]) for r in sub])),
                    "held_out_group_means": {
                        mk: _descriptive_stats([float(r[mk]) for r in sub])
                        for mk in (
                            "feasible_probability",
                            "optimal_probability",
                            "optimal_conditional_probability",
                            "conditional_expected_cost",
                            "normalized_conditional_optimality_gap",
                            "unconditional_feasible_sum_objective",
                            "tvd_full_vs_ideal_statevector",
                        )
                    },
                    "train_group_means": {
                        mk: _descriptive_stats([float(r[mk]) for r in tr_sub])
                        for mk in (
                            "feasible_probability",
                            "optimal_probability",
                            "normalized_conditional_optimality_gap",
                        )
                    },
                }
            )

    # 2. Exploratory depth contrasts against p=0 and p=2 vs p=1 (point estimates + descriptive 95% CIs ONLY; zero p-values!)
    rng = np.random.default_rng(np.random.SeedSequence(H2_BOOTSTRAP_SEED))
    m = len(held_out_groups)
    boot_idx = rng.integers(0, m, size=(H2_BOOTSTRAP_RESAMPLES, m))

    depth_contrasts_exploratory: list[dict[str, Any]] = []
    by_gep = {(str(r["sequence_group"]), str(r["encoding_name"]), int(r["depth_p"])): r for r in held_out_group_rows}
    for enc in CP16A_ENCODINGS:
        for d_hi, d_lo in ((1, 0), (2, 0), (2, 1)):
            for mk in (
                "feasible_probability",
                "optimal_probability",
                "normalized_conditional_optimality_gap",
                "conditional_expected_cost",
                "unconditional_feasible_sum_objective",
            ):
                diffs = np.array(
                    [float(by_gep[(g, enc, d_hi)][mk]) - float(by_gep[(g, enc, d_lo)][mk]) for g in held_out_groups],
                    dtype=np.float64,
                )
                mean_d = float(np.mean(diffs))
                std_d = float(np.std(diffs, ddof=1))
                boot_m = np.mean(diffs[boot_idx], axis=1)
                depth_contrasts_exploratory.append(
                    {
                        "status": "exploratory_descriptive_only_zero_confirmatory_p_value",
                        "encoding_name": enc,
                        "contrast": f"p{d_hi}_minus_p{d_lo}",
                        "metric": mk,
                        "n_groups": m,
                        "mean_diff": mean_d,
                        "std_diff": std_d,
                        "ci95_group_cluster_bootstrap": [
                            float(np.percentile(boot_m, 2.5)),
                            float(np.percentile(boot_m, 97.5)),
                        ],
                    }
                )

    # 3. Scale-heterogeneity table across the 10 held-out groups (H5 exploratory)
    scale_heterogeneity_10_groups: list[dict[str, Any]] = []
    for g in held_out_groups:
        row_g: dict[str, Any] = {
            "sequence_group": g,
            "mean_cost_range_r_c": float(by_gep[(g, "one_hot", 0)]["mean_cost_range_r_c"]),
        }
        for enc in CP16A_ENCODINGS:
            p2 = by_gep[(g, enc, 2)]
            p0 = by_gep[(g, enc, 0)]
            row_g[f"{enc}_p2_feasible"] = float(p2["feasible_probability"])
            row_g[f"{enc}_p2_opt_prob"] = float(p2["optimal_probability"])
            row_g[f"{enc}_p2_norm_gap"] = float(p2["normalized_conditional_optimality_gap"])
            row_g[f"{enc}_p2_minus_p0_raw_cond_cost"] = float(
                p2["conditional_expected_cost"] - p0["conditional_expected_cost"]
            )
            row_g[f"{enc}_p2_minus_p0_norm_cond_gap"] = float(
                p2["normalized_conditional_optimality_gap"] - p0["normalized_conditional_optimality_gap"]
            )
        scale_heterogeneity_10_groups.append(row_g)

    # 4. H4 exploratory rank/linear correlation across the 9 (encoding x depth) held-out strata
    strata_cz = np.array([float(r["mean_cz_count"]) for r in held_out_summary_by_enc_depth], dtype=np.float64)
    strata_feas = np.array(
        [float(r["held_out_group_means"]["feasible_probability"]["mean"]) for r in held_out_summary_by_enc_depth],
        dtype=np.float64,
    )
    corr_cz_feas = float(np.corrcoef(strata_cz, strata_feas)[0, 1])

    return {
        "schema_version": CP19_SCHEMA_VERSION,
        "status": "exploratory_and_descriptive_only_not_confirmatory",
        "reclassification_note": (
            "Per CP-16B.1, all comparisons against p=0 and non-H2 metrics (P*, raw/normalized conditional objective, "
            "unconditional feasible-sum objective, TVD, H3/H4/H5 diagnostics) are reported purely descriptively "
            "without p-values and excluded from the 6-test Holm primary H2 family."
        ),
        "held_out_vs_train_descriptive_by_encoding_depth": held_out_summary_by_enc_depth,
        "exploratory_depth_contrasts_no_p_values": depth_contrasts_exploratory,
        "held_out_scale_heterogeneity_10_groups": scale_heterogeneity_10_groups,
        "h4_exploratory_associational": {
            "pearson_r_mean_cz_vs_mean_feasibility_across_9_strata": corr_cz_feas,
            "note": "Observational association across 9 encoding x depth strata; does not prove causation.",
        },
        "held_out_group_coverage_note": {
            "n_held_out_groups": len(held_out_groups),
            "n_train_groups": len(train_groups),
            "absent_from_held_out": ["D->E", "E->D"],
            "note": "D->E and E->D lie strictly inside Plan B training; held-out generalization is conditional on the 10 realized held-out groups.",
        },
    }


def _generate_figures(
    *,
    out_fig_dir: Path,
    held_out_groups: Sequence[str],
    held_out_group_rows: Sequence[Mapping[str, Any]],
    h2_comparisons: Sequence[Mapping[str, Any]],
) -> dict[str, str]:
    """Create 3 publication-quality figures (300 dpi PNG) under CP-19 figures directory."""
    out_fig_dir.mkdir(parents=True, exist_ok=True)
    by_gep = {(str(r["sequence_group"]), str(r["encoding_name"]), int(r["depth_p"])): r for r in held_out_group_rows}
    colors = {"one_hot": "#1b4f72", "domain_wall": "#b9770e", "binary_grover": "#196f3d"}
    short_names = {"one_hot": "One-hot XY", "domain_wall": "Domain-wall", "binary_grover": "Binary Grover-style"}

    # Figure 1: Group-level held-out feasibility at p=1 and p=2 (10 groups)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    x = np.arange(len(held_out_groups))
    for ax, dp in zip(axes, (1, 2)):
        for enc in CP16A_ENCODINGS:
            y = [float(by_gep[(g, enc, dp)]["feasible_probability"]) for g in held_out_groups]
            ax.plot(x, y, marker="o", linewidth=1.8, markersize=5.5, color=colors[enc], label=short_names[enc])
        ax.set_xticks(x)
        ax.set_xticklabels(held_out_groups, rotation=35, ha="right", fontsize=9)
        ax.set_title(f"Plan B Held-Out Group Feasibility (p = {dp}, n = 10 groups)", fontsize=11, fontweight="bold")
        ax.set_xlabel("Held-out sequence group (mean of 3 realizations)", fontsize=9.5)
        ax.grid(alpha=0.25, linestyle="--")
        ax.set_ylim(0.45, 0.95)
    axes[0].set_ylabel("Pooled-count Feasibility Probability P(Feas)", fontsize=10)
    axes[1].legend(frameon=True, fontsize=8.5, loc="center right")
    fig.suptitle("CP-19 Plan B Held-Out Sequence-Group Feasibility by Encoding and Depth", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    f1 = out_fig_dir / "cp19_held_out_feasibility_by_group.png"
    fig.savefig(f1, dpi=300)
    plt.close(fig)

    # Figure 2: Forest plot of the 6 primary H2 paired contrasts (Student-t + bootstrap 95% CIs)
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    y_pos = np.arange(len(h2_comparisons))[::-1]
    for yp, row in zip(y_pos, h2_comparisons):
        d = float(row["mean_paired_group_diff"])
        t_lo, t_hi = row["ci95_paired_student_t"]
        b_lo, b_hi = row["ci95_group_cluster_bootstrap"]
        ax.plot([t_lo, t_hi], [yp + 0.10, yp + 0.10], color="#1f618d", linewidth=2.6, label="Student-t 95% CI (df=9)" if yp == y_pos[0] else "")
        ax.plot([b_lo, b_hi], [yp - 0.10, yp - 0.10], color="#d35400", linewidth=2.6, linestyle="-", label="Cluster Bootstrap 95% CI (B=2000)" if yp == y_pos[0] else "")
        ax.scatter([d], [yp], color="#17202a", zorder=5, s=42)
        ax.text(
            max(t_hi, b_hi) + 0.008,
            yp,
            f"d={d:+.4f}, p_holm={row['holm_adjusted_p_6_family']:.3e}",
            va="center",
            fontsize=8.5,
        )
    ax.axvline(0.0, color="#7f8c8d", linestyle="--", linewidth=1.1)
    labels = [f"p={r['depth_p']}: {short_names[r['encoding_a']]} - {short_names[r['encoding_b']]}" for r in h2_comparisons]
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9.5)
    ax.set_xlabel("Paired Group-Level Feasibility Difference (d_g, n = 10 groups)", fontsize=10)
    ax.set_xlim(-0.43, 0.16)
    ax.set_title("CP-19 Six Preregistered H2 Pairwise Contrasts (Holm-Bonferroni 6-Test Family)", fontsize=11.5, fontweight="bold")
    ax.grid(alpha=0.25, axis="x", linestyle="--")
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)
    fig.tight_layout()
    f2 = out_fig_dir / "cp19_h2_paired_differences_forest.png"
    fig.savefig(f2, dpi=300)
    plt.close(fig)

    # Figure 3: H3/H4 descriptive feasibility vs normalized conditional gap & CZ count
    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    markers = {0: "s", 1: "^", 2: "o"}
    label_offsets = {
        ("one_hot", 0): (-8, -32),
        ("one_hot", 1): (8, -30),
        ("one_hot", 2): (8, 8),
        ("domain_wall", 0): (-95, 14),
        ("domain_wall", 1): (-30, -30),
        ("domain_wall", 2): (8, -10),
        ("binary_grover", 0): (-115, -36),
        ("binary_grover", 1): (-10, 14),
        ("binary_grover", 2): (8, 8),
    }
    for enc in CP16A_ENCODINGS:
        for dp in CP16A_EVAL_DEPTHS:
            sub = [r for r in held_out_group_rows if r["encoding_name"] == enc and int(r["depth_p"]) == int(dp)]
            pf = float(np.mean([float(r["feasible_probability"]) for r in sub]))
            ng = float(np.mean([float(r["normalized_conditional_optimality_gap"]) for r in sub]))
            cz = float(np.mean([float(r["cz_count"]) for r in sub]))
            ax.scatter([pf], [ng], s=110, color=colors[enc], marker=markers[dp], edgecolor="black", linewidth=0.7)
            dx, dy = label_offsets[(enc, int(dp))]
            ax.annotate(
                f"{short_names[enc]}\np={dp} (CZ={int(round(cz))})",
                (pf, ng),
                textcoords="offset points",
                xytext=(dx, dy),
                fontsize=8,
                arrowprops={"arrowstyle": "-", "color": "#99a3a4", "lw": 0.7},
            )
    ax.set_xlim(0.47, 1.01)
    ax.set_ylim(0.11, 0.31)
    ax.set_xlabel("Mean Held-Out Group Feasibility Probability P(Feas)", fontsize=10)
    ax.set_ylabel("Mean Normalized Conditional Optimality Gap (lower = better)", fontsize=10)
    ax.set_title("Descriptive Held-Out Feasibility vs. Conditional Objective Quality (H3/H4, Exploratory)", fontsize=11, fontweight="bold")
    ax.grid(alpha=0.25, linestyle="--")
    fig.tight_layout()
    f3 = out_fig_dir / "cp19_feasibility_vs_quality_decoupling.png"
    fig.savefig(f3, dpi=300)
    plt.close(fig)

    return {
        f"{CP19_RESULTS_DIR_REL}/figures/cp19_held_out_feasibility_by_group.png": _file_sha256(f1),
        f"{CP19_RESULTS_DIR_REL}/figures/cp19_h2_paired_differences_forest.png": _file_sha256(f2),
        f"{CP19_RESULTS_DIR_REL}/figures/cp19_feasibility_vs_quality_decoupling.png": _file_sha256(f3),
    }


def run_cp19_plan_b_inference(
    repo_root: str | Path = ".",
    *,
    write_outputs: bool = True,
) -> dict[str, Any]:
    """Execute the preregistered CP-19 Plan B held-out inferential and exploratory analysis."""
    root = Path(repo_root).resolve()
    inputs = _load_and_freeze_inputs(root)
    cp18_dir = root / CP18_RESULTS_DIR_REL

    raw_per_seed = json.loads((cp18_dir / "cp18_per_seed_raw_counts_6750.json").read_text(encoding="utf-8"))
    raw_runs_by_cid: dict[str, list[Mapping[str, Any]]] = {}
    for rec in raw_per_seed["runs"]:
        raw_runs_by_cid.setdefault(str(rec["circuit_id"]), []).append(rec)

    cp18_pooled_doc = json.loads((cp18_dir / "cp18_pooled_circuit_metrics_675.json").read_text(encoding="utf-8"))
    cp18_pooled_by_cid = {str(c["circuit_id"]): c for c in cp18_pooled_doc["circuits"]}

    # Reconstruct held-out (30 instances -> 270 circuits -> 90 group rows) and train (for descriptive contrast only)
    held_out_records, max_ho_diff = _reconstruct_metrics_for_split(
        raw_runs_by_cid=raw_runs_by_cid,
        cp18_pooled_by_cid=cp18_pooled_by_cid,
        instances_by_id=inputs["instances_by_id"],
        target_instance_ids=inputs["held_out_ids"],
    )
    train_records, max_tr_diff = _reconstruct_metrics_for_split(
        raw_runs_by_cid=raw_runs_by_cid,
        cp18_pooled_by_cid=cp18_pooled_by_cid,
        instances_by_id=inputs["instances_by_id"],
        target_instance_ids=inputs["train_ids"],
    )

    held_out_group_rows = _aggregate_groups(held_out_records, inputs["held_out_groups"])
    train_group_rows = _aggregate_groups(train_records, inputs["train_groups"])

    # Verify exact match with CP-18 saved per-group CSV (zero discrepancy)
    with (cp18_dir / "cp18_per_group_summaries_225.csv").open("r", encoding="utf-8", newline="") as f:
        cp18_grp_map = {
            (r["sequence_group"], r["encoding_name"], int(r["depth_p"])): r for r in csv.DictReader(f)
        }
    max_grp_diff = 0.0
    for gr in [*held_out_group_rows, *train_group_rows]:
        ref = cp18_grp_map[(gr["sequence_group"], gr["encoding_name"], int(gr["depth_p"]))]
        max_grp_diff = max(
            max_grp_diff,
            abs(float(gr["feasible_probability"]) - float(ref["mean_feasible_probability"])),
            abs(float(gr["optimal_probability"]) - float(ref["mean_optimal_probability"])),
            abs(float(gr["normalized_conditional_optimality_gap"]) - float(ref["mean_normalized_conditional_optimality_gap"])),
        )
    if max_grp_diff > 1e-11:
        raise RuntimeError(f"Group summary mismatch vs CP-18 CSV: {max_grp_diff}")

    # Primary H2 inference across 10 held-out sequence groups (separately at p=1 and p=2)
    r1_map = _build_realization_map(held_out_records, inputs["held_out_groups"], depth_p=1)
    r2_map = _build_realization_map(held_out_records, inputs["held_out_groups"], depth_p=2)
    h2_family = compute_h2_depth_family_analysis(
        r1_map,
        r2_map,
        tie_tol=H2_TIE_TOLERANCE,
        bootstrap_resamples=H2_BOOTSTRAP_RESAMPLES,
        bootstrap_seed=H2_BOOTSTRAP_SEED,
        expected_realizations_per_group=3,
    )

    h2_rows: list[dict[str, Any]] = []
    for dp, d_key in ((1, "depth_p1"), (2, "depth_p2")):
        d_res = h2_family[d_key]
        for enc_a, enc_b in H2_PAIR_ORDER:
            pkey = f"{enc_a}_minus_{enc_b}"
            pentry = d_res["pairs"][pkey]
            mean_d = float(pentry["mean_paired_group_diff"])
            if abs(mean_d) <= H2_TIE_TOLERANCE:
                direction = "tie"
            elif mean_d > 0:
                direction = f"{enc_a}_higher"
            else:
                direction = f"{enc_b}_higher"
            h2_rows.append(
                {
                    "comparison_id": f"p{dp}_{pkey}",
                    "depth_p": dp,
                    "pair_key": pkey,
                    "encoding_a": enc_a,
                    "encoding_b": enc_b,
                    "n_groups": int(pentry["n_groups"]),
                    "df": int(pentry["df"]),
                    "mean_a": float(pentry["mean_a"]),
                    "mean_b": float(pentry["mean_b"]),
                    "mean_paired_group_diff": mean_d,
                    "std_paired_group_diff": float(pentry["std_paired_group_diff"]),
                    "sem_paired_group_diff": float(pentry["sem_paired_group_diff"]),
                    "t_statistic": float(pentry["t_statistic"]),
                    "unadjusted_p_value": float(pentry["unadjusted_p_value"]),
                    "holm_adjusted_p_6_family": float(pentry["holm_adjusted_p_6_family"]),
                    "significant_holm_0_05": bool(float(pentry["holm_adjusted_p_6_family"]) < 0.05),
                    "ci95_paired_student_t": list(pentry["ci95_paired_student_t"]),
                    "ci95_group_cluster_bootstrap": list(pentry["ci95_group_cluster_bootstrap"]),
                    "strict_wins": int(pentry["strict_wins"]),
                    "ties": int(pentry["ties"]),
                    "strict_losses": int(pentry["strict_losses"]),
                    "direction": direction,
                }
            )

    # Explicit Holm step-down ordering ledger across all 6 H2 comparisons
    indexed_p = sorted(enumerate(h2_rows), key=lambda x: (float(x[1]["unadjusted_p_value"]), x[0]))
    holm_order_table: list[dict[str, Any]] = []
    running_max = 0.0
    for rank_idx, (_, r) in enumerate(indexed_p):
        mult = 6 - rank_idx
        raw_p = float(r["unadjusted_p_value"])
        step_p = min(1.0, raw_p * mult)
        running_max = max(running_max, step_p)
        holm_order_table.append(
            {
                "holm_step_rank": rank_idx + 1,
                "comparison_id": r["comparison_id"],
                "depth_p": r["depth_p"],
                "multiplier": mult,
                "raw_p_value": raw_p,
                "step_product": step_p,
                "holm_adjusted_p": float(r["holm_adjusted_p_6_family"]),
                "monotone_check_diff": abs(running_max - float(r["holm_adjusted_p_6_family"])),
                "significant_at_0_05": bool(r["significant_holm_0_05"]),
            }
        )

    # Secondary descriptive Kendall's W separately at p=1 and p=2
    kendall_p1 = compute_kendalls_w_feasibility(
        r1_map,
        tie_tol=H2_TIE_TOLERANCE,
        bootstrap_resamples=H2_BOOTSTRAP_RESAMPLES,
        bootstrap_seed=H2_BOOTSTRAP_SEED,
        expected_realizations_per_group=3,
    )
    kendall_p2 = compute_kendalls_w_feasibility(
        r2_map,
        tie_tol=H2_TIE_TOLERANCE,
        bootstrap_resamples=H2_BOOTSTRAP_RESAMPLES,
        bootstrap_seed=H2_BOOTSTRAP_SEED,
        expected_realizations_per_group=3,
    )

    exploratory_summary = _build_exploratory_summaries(
        held_out_group_rows=held_out_group_rows,
        train_group_rows=train_group_rows,
        held_out_groups=inputs["held_out_groups"],
        train_groups=inputs["train_groups"],
    )

    protocol_reconstruction = {
        "schema_version": CP19_SCHEMA_VERSION,
        "reconstructed_from": [
            "results/cp14_experimental_protocol.json",
            "src/qaoa_model_selection/simulation/cp14_protocol.py",
            "src/qaoa_model_selection/simulation/cp16b_held_out_inference.py",
            "src/qaoa_model_selection/simulation/cp16b_1_audit.py",
            "results/cp18_plan_b_aer/",
            "results/cp18_1_independent_audit/",
        ],
        "table": {
            "primary_hypothesis": "H2: Under the frozen CP-10 ibm_fez noise model at p in {1, 2}, held-out sequence-group-level feasibility probability differs consistently between encodings.",
            "primary_metric": "Pooled-count feasibility probability P_feas = N_feasible / N_pooled (20,480 shots across seeds 2000..2009) averaged equally over 3 realizations/group.",
            "inferential_unit": "true_two_window_sequence_group",
            "sample_size": "10 held-out Plan B sequence groups (30 nested instances; df = 9).",
            "statistical_test": "Two-sided depth-specific paired Student's t-test (ttest_rel) across 10 group means; depths p=1 and p=2 never pooled.",
            "test_direction": "two-sided",
            "effect_estimate": "Mean paired group difference d_bar_{a,b,p} = (1/10) sum_g (P_bar_{feas,a,g,p} - P_bar_{feas,b,g,p}) over (one_hot-domain_wall, one_hot-binary_grover, domain_wall-binary_grover).",
            "confidence_interval": "95% Student-t CI (df=9) AND 95% group-cluster percentile bootstrap CI.",
            "bootstrap": f"B={H2_BOOTSTRAP_RESAMPLES} replications resampling complete 3-realization sequence groups with replacement, 2.5th/97.5th percentiles, numpy.random.SeedSequence({H2_BOOTSTRAP_SEED}).",
            "multiplicity": "Single Holm-Bonferroni step-down family (alpha = 0.05) across all 6 primary H2 comparisons (3 encoding pairs x 2 depths).",
            "secondary_analysis": "Tie-corrected Kendall's W (objects=3 encodings, raters=10 held-out groups, higher P_feas=rank 1, tie_tol=1e-12) at p=1 and p=2 with B=2,000 SeedSequence(2026142) group-cluster bootstrap 95% CI; descriptive only.",
            "exploratory_analyses": "All p=0 vs p={1,2} contrasts, P*, conditional/unconditional cost, TVD, H3/H4/H5 associations, and train-vs-test comparisons remain exploratory/descriptive with zero confirmatory p-values.",
        },
    }

    limitations_and_claims = {
        "schema_version": CP19_SCHEMA_VERSION,
        "confirmed_primary_claims": [
            f"{r['comparison_id']}: mean_d={r['mean_paired_group_diff']:+.6f}, 95% t-CI={r['ci95_paired_student_t']}, 95% boot-CI={r['ci95_group_cluster_bootstrap']}, p_raw={r['unadjusted_p_value']:.4e}, p_holm={r['holm_adjusted_p_6_family']:.4e} (significant={r['significant_holm_0_05']})."
            for r in h2_rows
        ],
        "secondary_claims": [
            f"Kendall's W at p=1: W={kendall_p1['kendalls_w']:.6f}, 95% boot-CI={kendall_p1['ci95_group_cluster_bootstrap']}.",
            f"Kendall's W at p=2: W={kendall_p2['kendalls_w']:.6f}, 95% boot-CI={kendall_p2['ci95_group_cluster_bootstrap']}.",
        ],
        "prohibited_overclaims": [
            "No claim of quantum advantage or classical-solver replacement (CP-13 D->E and E->D lie in training, not held-out).",
            "No claim of physical QPU hardware validation from Aer-only CP-18/CP-19 analysis.",
            "No claim of universal mixer superiority beyond tested frozen CP-17 policies, switching-Duffing instances, and CP-10.3 ibm_fez noise model.",
            "Plan A (5 held-out groups) and Plan B (10 held-out groups, which include Plan A's 5 groups) are nested, never independent.",
            "Higher feasibility does not establish optimality gap superiority without separate confirmatory testing.",
        ],
    }

    provenance_report = {
        "schema_version": CP19_SCHEMA_VERSION,
        "checkpoint": "CP-19",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git": _git_metadata(root),
        "software_versions": _package_versions(),
        "execution_guardrails": {
            "offline_only": True,
            "aer_simulations_executed": 0,
            "cobyla_evaluations": 0,
            "ibm_runtime_calls": 0,
            "calibration_retrievals": 0,
            "qpu_jobs_submitted": 0,
            "new_confirmatory_tests_added_beyond_h2_family": 0,
            "excel_lock_file_untouched": True,
        },
        "verified_input_sha256": {
            CP13_MANIFEST_REL: inputs["manifest_sha256"],
            CP13_ARRAYS_REL: inputs["arrays_sha256"],
            CP17_POLICIES_REL: inputs["policies_sha256"],
            CP17_MANIFEST_REL: inputs["cp17_manifest_sha256"],
            CP16A_SNAPSHOT_REL: inputs["snapshot_file_sha256"],
            "cp10_3_snapshot_canonical_sha256": inputs["snapshot_canonical_sha256"],
            "cp10_3_noise_model_sha256": EXPECTED_CP10_3_NOISE_MODEL_SHA256,
            f"{CP18_RESULTS_DIR_REL}/cp18_compiled_circuits_675.qpy": EXPECTED_CP18_QPY_SHA256,
        },
        "dataset_validation": {
            "held_out_groups": inputs["held_out_groups"],
            "num_held_out_groups": len(inputs["held_out_groups"]),
            "num_held_out_instances": len(inputs["held_out_ids"]),
            "num_held_out_circuits": len(held_out_records),
            "num_held_out_aer_runs": len(held_out_records) * len(CP18_AER_SEEDS),
            "num_held_out_shots": len(held_out_records) * len(CP18_AER_SEEDS) * CP18_SHOTS_PER_SEED,
            "plan_a_5_groups_nested_subset_identified": inputs["plan_a_held_out_groups"],
            "max_raw_count_reconstruction_diff": max(max_ho_diff, max_tr_diff),
            "max_group_aggregation_diff_vs_cp18_csv": max_grp_diff,
            "train_groups_excluded_from_inference": True,
        },
    }

    sha_manifest: dict[str, str] = {}
    out_dir = root / CP19_RESULTS_DIR_REL
    if write_outputs:
        fig_hashes = _generate_figures(
            out_fig_dir=out_dir / "figures",
            held_out_groups=inputs["held_out_groups"],
            held_out_group_rows=held_out_group_rows,
            h2_comparisons=h2_rows,
        )
        sha_manifest.update(fig_hashes)

        json_outputs = {
            "cp19_provenance_and_protocol.json": {
                "provenance": provenance_report,
                "protocol_reconstruction": protocol_reconstruction,
            },
            "cp19_held_out_instance_metrics.json": {
                "schema_version": CP19_SCHEMA_VERSION,
                "num_circuits": len(held_out_records),
                "unconditional_objective_convention": CP16A_UNCONDITIONAL_OBJECTIVE_CONVENTION,
                "circuits": held_out_records,
            },
            "cp19_held_out_group_metrics.json": {
                "schema_version": CP19_SCHEMA_VERSION,
                "num_rows": len(held_out_group_rows),
                "n_groups": len(inputs["held_out_groups"]),
                "groups": held_out_group_rows,
            },
            "cp19_h2_primary_comparisons.json": {
                "schema_version": CP19_SCHEMA_VERSION,
                "hypothesis": "H2",
                "inferential_unit": "true_two_window_sequence_group",
                "n_groups": 10,
                "df": 9,
                "bootstrap_resamples": H2_BOOTSTRAP_RESAMPLES,
                "bootstrap_seed": H2_BOOTSTRAP_SEED,
                "multiplicity_family_size": 6,
                "familywise_alpha": 0.05,
                "comparisons": h2_rows,
                "holm_step_down_table": holm_order_table,
            },
            "cp19_kendalls_w.json": {
                "schema_version": CP19_SCHEMA_VERSION,
                "status": "secondary_descriptive_only_not_primary_h2_measure",
                "depth_p1": kendall_p1,
                "depth_p2": kendall_p2,
            },
            "cp19_exploratory_and_descriptive.json": exploratory_summary,
            "cp19_limitations_and_claims.json": limitations_and_claims,
        }
        for fname, payload in json_outputs.items():
            rel = f"{CP19_RESULTS_DIR_REL}/{fname}"
            sha_manifest[rel] = _write_json(root / rel, payload)

        inst_csv_fields = [k for k in held_out_records[0].keys() if k != "true_labels"]
        sha_manifest[f"{CP19_RESULTS_DIR_REL}/cp19_held_out_instance_metrics.csv"] = _write_csv(
            out_dir / "cp19_held_out_instance_metrics.csv", inst_csv_fields, held_out_records
        )
        grp_csv_fields = list(held_out_group_rows[0].keys())
        sha_manifest[f"{CP19_RESULTS_DIR_REL}/cp19_held_out_group_metrics.csv"] = _write_csv(
            out_dir / "cp19_held_out_group_metrics.csv", grp_csv_fields, held_out_group_rows
        )
        h2_csv_fields = [
            "comparison_id", "depth_p", "pair_key", "encoding_a", "encoding_b",
            "n_groups", "df", "mean_a", "mean_b", "mean_paired_group_diff",
            "std_paired_group_diff", "sem_paired_group_diff", "t_statistic",
            "unadjusted_p_value", "holm_adjusted_p_6_family", "significant_holm_0_05",
            "strict_wins", "ties", "strict_losses", "direction",
        ]
        sha_manifest[f"{CP19_RESULTS_DIR_REL}/cp19_h2_primary_comparisons.csv"] = _write_csv(
            out_dir / "cp19_h2_primary_comparisons.csv", h2_csv_fields, h2_rows
        )

    return {
        "provenance": provenance_report,
        "protocol_reconstruction": protocol_reconstruction,
        "held_out_records": held_out_records,
        "held_out_group_rows": held_out_group_rows,
        "train_group_rows": train_group_rows,
        "h2_rows": h2_rows,
        "holm_order_table": holm_order_table,
        "kendall_p1": kendall_p1,
        "kendall_p2": kendall_p2,
        "exploratory_summary": exploratory_summary,
        "limitations_and_claims": limitations_and_claims,
        "sha_manifest": sha_manifest,
    }

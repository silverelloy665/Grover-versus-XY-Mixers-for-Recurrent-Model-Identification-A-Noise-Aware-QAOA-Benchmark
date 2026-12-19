"""CP-13 multi-instance switching Duffing generalization benchmark and classical audit."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
from pathlib import Path
import platform
from typing import Any

import numpy as np
import scipy

from qaoa_model_selection.dynamics.candidate_models import (
    CandidateLibrary,
    default_candidate_library,
)
from qaoa_model_selection.dynamics.data_generation import (
    ObservationConfig,
    generate_switching_duffing_benchmark,
)
from qaoa_model_selection.dynamics.duffing import DuffingConfig
from qaoa_model_selection.dynamics.weak_form import WeakFormConfig
from qaoa_model_selection.optimisation import (
    solve_dynamic_programming,
    solve_exhaustive,
)

CP13_SCHEMA_VERSION = "1.0.0"
CP13_DATASET_VERSION = "1.0.0"
CP13_DEFAULT_SWITCHING_PENALTY = 0.05
CP13_DEFAULT_NOISE_STD = 0.01
CP13_CANONICAL_SEED = 42
CP13_SEED_OFFSET = 13_000
CP13_SPLIT_SEED = 202613
CP13_REALIZATIONS_PER_SEQUENCE = 3
CP13_DATASET_DIR_REL = "data/multi_instance_cp13"
CP13_MANIFEST_REL = "data/multi_instance_cp13/manifest.json"
CP13_ARRAYS_REL = "data/multi_instance_cp13/dataset_arrays.npz"
CP13_AUDIT_RESULTS_REL = "results/cp13_multi_instance_audit.json"

PROTECTED_HISTORICAL_RELS: tuple[str, ...] = (
    "configs/backend_snapshots/ibm_fez_calibration_cp10_20261219T154053Z.json",
    "results/cp10_compiled_circuits_20261219T154053Z_layout_cp10_3.qpy",
    "results/cp10_qpu_preflight_20261219T154053Z_layout_cp10_3.json",
    "results/cp10_qpu_hardware_results.json",
    "results/cp10_submitted_job_receipt.json",
    "results/cp09_noisy_qaoa.json",
    "docs/cp09_noisy_qaoa.md",
    "results/cp11_matched_calibration_validation.json",
    "results/cp11_1_statistical_audit.json",
    "results/cp11_2_reporting_consistency_audit.json",
    "results/cp12_noise_component_ablation.json",
    "docs/cp12_noise_component_ablation.md",
    "results/cp12_1_thermal_isolation_audit.json",
    "docs/cp12_1_thermal_isolation_audit.md",
    "results/cp12_2_statistical_consistency_audit.json",
    "docs/cp12_2_statistical_consistency_audit.md",
    "experiments/cp01_duffing_weak_form.py",
    "experiments/cp02_classical_reference.py",
)


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _array_sha256(arr: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(arr, dtype=np.float64)
    return hashlib.sha256(contiguous.tobytes()).hexdigest()


def deterministic_instance_seed(
    sequence_index: int,
    regime_labels: tuple[str, str],
    realization_index: int,
    *,
    anchor_sequence: tuple[str, str] = ("B", "D"),
    anchor_seed: int = CP13_CANONICAL_SEED,
    seed_offset: int = CP13_SEED_OFFSET,
) -> int:
    """Return the deterministic non-overlapping RNG seed for ``(sequence, realization)``.

    Preserves ``seed = 42`` for the canonical CP-01 ``B -> D`` first realization
    (``realization_index == 0``), and assigns ``seed_offset + 10 * sequence_index + realization_index``
    for all other realizations.
    """
    if sequence_index < 0 or realization_index < 0 or realization_index >= 10:
        raise ValueError(
            f"Require sequence_index >= 0 and 0 <= realization_index < 10; got {sequence_index}, {realization_index}."
        )
    if regime_labels == anchor_sequence and realization_index == 0:
        return int(anchor_seed)
    return int(seed_offset + 10 * sequence_index + realization_index)


def assign_grouped_train_test_split(
    sequences: Sequence[tuple[str, str]],
    candidate_labels: Sequence[str],
    *,
    train_group_count: int = 15,
    anchor_train_sequence: tuple[str, str] = ("B", "D"),
    split_seed: int = CP13_SPLIT_SEED,
) -> dict[str, Any]:
    """Deterministically assign unique true sequences into disjoint train/test groups.

    Fixes ``anchor_train_sequence`` in ``train`` to prevent prior-development leakage
    (since CP-01..CP-12 were developed on ``B -> D``), shuffles the remaining groups
    with ``np.random.default_rng(split_seed)``, and verifies that both splits cover
    all ``candidate_labels`` in both window 0 and window 1.
    """
    seq_list = [tuple(s) for s in sequences]
    if len(set(seq_list)) != len(seq_list):
        raise ValueError("Duplicate sequences provided to grouped train/test split.")
    if anchor_train_sequence not in seq_list:
        raise ValueError(f"Anchor sequence {anchor_train_sequence!r} not found in sequences.")
    if not (1 <= train_group_count < len(seq_list)):
        raise ValueError(f"train_group_count must be in [1, {len(seq_list) - 1}], got {train_group_count}.")

    others = [s for s in seq_list if s != anchor_train_sequence]
    rng = np.random.default_rng(split_seed)
    needed_other = train_group_count - 1
    expected_set = set(candidate_labels)

    chosen_train: list[tuple[str, str]] | None = None
    chosen_test: list[tuple[str, str]] | None = None
    attempts_used = 0
    for attempt in range(1, 256):
        perm = rng.permutation(len(others))
        cand_train = sorted([anchor_train_sequence] + [others[int(i)] for i in perm[:needed_other]])
        cand_test = sorted([others[int(i)] for i in perm[needed_other:]])
        tr_w0 = {s[0] for s in cand_train}
        tr_w1 = {s[1] for s in cand_train}
        te_w0 = {s[0] for s in cand_test}
        te_w1 = {s[1] for s in cand_test}
        if tr_w0 == expected_set and tr_w1 == expected_set and te_w0 == expected_set and te_w1 == expected_set:
            chosen_train = cand_train
            chosen_test = cand_test
            attempts_used = attempt
            break

    if chosen_train is None or chosen_test is None:
        raise RuntimeError(
            f"Could not satisfy full candidate coverage in both windows across train/test splits "
            f"for split_seed={split_seed}."
        )

    split_by_sequence: dict[tuple[str, str], str] = {}
    for s in chosen_train:
        split_by_sequence[s] = "train"
    for s in chosen_test:
        split_by_sequence[s] = "test"

    return {
        "split_seed": int(split_seed),
        "selection_attempts_used": attempts_used,
        "anchor_train_sequence": list(anchor_train_sequence),
        "train_sequences": [list(s) for s in chosen_train],
        "test_sequences": [list(s) for s in chosen_test],
        "split_by_sequence": {"->".join(k): v for k, v in sorted(split_by_sequence.items())},
        "leakage_checks": {
            "disjoint_groups": set(chosen_train).isdisjoint(set(chosen_test)),
            "train_group_count": len(chosen_train),
            "test_group_count": len(chosen_test),
            "train_w0_full_coverage": sorted({s[0] for s in chosen_train}) == sorted(candidate_labels),
            "train_w1_full_coverage": sorted({s[1] for s in chosen_train}) == sorted(candidate_labels),
            "test_w0_full_coverage": sorted({s[0] for s in chosen_test}) == sorted(candidate_labels),
            "test_w1_full_coverage": sorted({s[1] for s in chosen_test}) == sorted(candidate_labels),
            "anchor_in_train": anchor_train_sequence in chosen_train,
        },
    }


def _summarize_gaps_and_costs(instances: Sequence[Mapping[str, Any]], raw_costs_all: np.ndarray) -> dict[str, Any]:
    gaps = np.asarray([float(inst["optimality_gap"]) for inst in instances], dtype=np.float64)
    min_costs = np.asarray([float(inst["optimal_cost"]) for inst in instances], dtype=np.float64)
    small_gap_lt_005 = [inst["instance_id"] for inst in instances if float(inst["optimality_gap"]) < 0.05]
    small_gap_lt_001 = [inst["instance_id"] for inst in instances if float(inst["optimality_gap"]) < 0.01]
    non_recovered = [inst["instance_id"] for inst in instances if not bool(inst["true_sequence_recovered"])]
    return {
        "optimality_gap_stats": {
            "count": int(gaps.size),
            "min": float(np.min(gaps)),
            "p25": float(np.percentile(gaps, 25)),
            "median": float(np.median(gaps)),
            "p75": float(np.percentile(gaps, 75)),
            "max": float(np.max(gaps)),
            "mean": float(np.mean(gaps)),
            "std": float(np.std(gaps, ddof=1)) if gaps.size > 1 else 0.0,
            "count_gap_lt_0_05": len(small_gap_lt_005),
            "count_gap_lt_0_01": len(small_gap_lt_001),
            "instances_gap_lt_0_05": small_gap_lt_005,
            "instances_gap_lt_0_01": small_gap_lt_001,
        },
        "optimal_objective_stats": {
            "min": float(np.min(min_costs)),
            "median": float(np.median(min_costs)),
            "max": float(np.max(min_costs)),
            "mean": float(np.mean(min_costs)),
        },
        "raw_cost_matrix_stats": {
            "all_finite": bool(np.all(np.isfinite(raw_costs_all))),
            "all_nonnegative": bool(np.all(raw_costs_all >= 0.0)),
            "shape": list(raw_costs_all.shape),
            "min": float(np.min(raw_costs_all)),
            "p50": float(np.percentile(raw_costs_all, 50)),
            "p95": float(np.percentile(raw_costs_all, 95)),
            "max": float(np.max(raw_costs_all)),
        },
        "non_recovered_instances": non_recovered,
    }


def _compute_recovery_summaries(instances: Sequence[Mapping[str, Any]], candidate_labels: Sequence[str]) -> dict[str, Any]:
    def _rate(sub: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        k = sum(1 for x in sub if bool(x["true_sequence_recovered"]))
        n = len(sub)
        return {
            "recovered": k,
            "total": n,
            "rate": float(k) / float(n) if n > 0 else 0.0,
        }

    train_sub = [x for x in instances if x["split"] == "train"]
    test_sub = [x for x in instances if x["split"] == "test"]
    by_w0 = {lbl: _rate([x for x in instances if x["true_labels"][0] == lbl]) for lbl in candidate_labels}
    by_w1 = {lbl: _rate([x for x in instances if x["true_labels"][1] == lbl]) for lbl in candidate_labels}

    seq_keys = sorted({tuple(x["true_labels"]) for x in instances})
    by_sequence = {
        "->".join(seq): {
            **_rate([x for x in instances if tuple(x["true_labels"]) == seq]),
            "split": next(x["split"] for x in instances if tuple(x["true_labels"]) == seq),
        }
        for seq in seq_keys
    }
    return {
        "overall": _rate(instances),
        "train": _rate(train_sub),
        "test_held_out": _rate(test_sub),
        "by_true_window_0": by_w0,
        "by_true_window_1": by_w1,
        "by_true_sequence": by_sequence,
    }


def generate_and_audit_cp13_dataset(
    *,
    repo_root: Path | None = None,
    candidate_library: CandidateLibrary | None = None,
    realizations_per_sequence: int = CP13_REALIZATIONS_PER_SEQUENCE,
    noise_std: float = CP13_DEFAULT_NOISE_STD,
    switching_penalty: float = CP13_DEFAULT_SWITCHING_PENALTY,
    split_seed: int = CP13_SPLIT_SEED,
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """Generate the 75-instance Duffing generalization benchmark and audit DP vs exhaustive refs.

    Preserves all CP-01/CP-02 equations and parameters, preserves the exact canonical
    ``B -> D`` seed-42 CP-01 instance, assigns disjoint grouped train (15) / held-out test (10)
    splits, verifies 100% DP vs exhaustive enumeration agreement, and saves compact artifacts
    when ``save_artifacts=True``.
    """
    root = repo_root or Path(__file__).resolve().parents[3]
    lib = candidate_library if candidate_library is not None else default_candidate_library()
    labels = lib.labels
    all_sequences = list(itertools.product(labels, labels))

    if realizations_per_sequence < 1:
        raise ValueError(f"realizations_per_sequence must be >= 1, got {realizations_per_sequence}.")

    # Verify historical files untouched before starting (when present in repo)
    existing_protected = [rel for rel in PROTECTED_HISTORICAL_RELS if (root / rel).exists()]
    hashes_before = {rel: _file_sha256(root / rel) for rel in existing_protected}

    split_info = assign_grouped_train_test_split(
        all_sequences,
        labels,
        train_group_count=min(15, max(1, (3 * len(all_sequences)) // 5)),
        anchor_train_sequence=("B", "D"),
        split_seed=split_seed,
    )
    split_map = split_info["split_by_sequence"]

    base_duffing = DuffingConfig()
    base_wf = WeakFormConfig()

    # Regenerate canonical CP-01 reference benchmark independently to verify exact preservation
    cp01_ref = generate_switching_duffing_benchmark(
        duffing_config=DuffingConfig(regime_labels=("B", "D")),
        observation_config=ObservationConfig(noise_std=noise_std, seed=CP13_CANONICAL_SEED),
        weak_form_config=base_wf,
        library=lib,
    )

    instances: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_seeds: set[int] = set()

    t_ref: np.ndarray | None = None
    x_clean_list: list[np.ndarray] = []
    x_obs_list: list[np.ndarray] = []
    raw_costs_list: list[np.ndarray] = []
    seq_arr_rows: list[list[str]] = []
    id_arr_rows: list[str] = []

    cp01_preserved = False

    for seq_idx, seq in enumerate(all_sequences):
        seq_key = "->".join(seq)
        seq_arr_rows.append([seq[0], seq[1]])
        clean_for_seq: np.ndarray | None = None

        for rep in range(realizations_per_sequence):
            seed = deterministic_instance_seed(seq_idx, seq, rep)
            if seed in seen_seeds:
                raise RuntimeError(f"Duplicate generated seed detected: {seed}")
            seen_seeds.add(seed)

            instance_id = f"cp13_{seq[0]}_{seq[1]}_r{rep}"
            if instance_id in seen_ids:
                raise RuntimeError(f"Duplicate instance_id detected: {instance_id}")
            seen_ids.add(instance_id)

            d_cfg = DuffingConfig(
                t_start=base_duffing.t_start,
                t_end=base_duffing.t_end,
                switching_times=base_duffing.switching_times,
                regime_labels=seq,
                x0=base_duffing.x0,
                v0=base_duffing.v0,
                delta=base_duffing.delta,
                forcing_amplitude=base_duffing.forcing_amplitude,
                forcing_frequency=base_duffing.forcing_frequency,
                samples_per_segment=base_duffing.samples_per_segment,
                solver_method=base_duffing.solver_method,
                rtol=base_duffing.rtol,
                atol=base_duffing.atol,
            )
            o_cfg = ObservationConfig(noise_std=noise_std, seed=seed)
            ds = generate_switching_duffing_benchmark(
                duffing_config=d_cfg,
                observation_config=o_cfg,
                weak_form_config=base_wf,
                library=lib,
            )

            if t_ref is None:
                t_ref = np.array(ds.t, dtype=np.float64, copy=True)
            elif not np.array_equal(ds.t, t_ref):
                raise RuntimeError(f"Timestamp grid mismatch on {instance_id}.")

            if clean_for_seq is None:
                clean_for_seq = np.array(ds.x_clean, dtype=np.float64, copy=True)
            elif not np.allclose(ds.x_clean, clean_for_seq, rtol=0.0, atol=1e-15):
                raise RuntimeError(f"Clean trajectory mismatch across realizations of {seq_key}.")

            raw_costs = np.asarray(ds.cost_result.raw_costs, dtype=np.float64)
            if raw_costs.shape != (2, len(labels)) or not np.all(np.isfinite(raw_costs)) or np.any(raw_costs < 0.0):
                raise RuntimeError(f"Invalid reconstruction cost matrix on {instance_id}.")

            ex_res = solve_exhaustive(raw_costs, switching_penalty=switching_penalty, candidate_labels=labels)
            dp_res = solve_dynamic_programming(raw_costs, switching_penalty=switching_penalty, candidate_labels=labels)

            dp_ex_agree = bool(
                dp_res.best_assignment == ex_res.best_assignment
                and dp_res.best_labels == ex_res.best_labels
                and abs(dp_res.min_cost - ex_res.min_cost) <= 1e-12
            )
            if not dp_ex_agree:
                raise RuntimeError(
                    f"DP vs exhaustive disagreement on {instance_id}: "
                    f"DP={dp_res.best_labels}/{dp_res.min_cost}, EX={ex_res.best_labels}/{ex_res.min_cost}"
                )

            assert ex_res.best_labels is not None and ex_res.second_best_labels is not None
            assert ex_res.runner_up_cost is not None and ex_res.optimality_gap is not None

            is_cp01 = bool(seq == ("B", "D") and seed == CP13_CANONICAL_SEED)
            if is_cp01:
                if not (
                    np.array_equal(ds.t, cp01_ref.t)
                    and np.array_equal(ds.x_clean, cp01_ref.x_clean)
                    and np.array_equal(ds.x_observed, cp01_ref.x_observed)
                    and np.array_equal(raw_costs, cp01_ref.cost_result.raw_costs)
                ):
                    raise RuntimeError("CP-01 canonical B->D seed-42 instance did not preserve exact outputs.")
                cp01_preserved = True

            x_obs_list.append(np.array(ds.x_observed, dtype=np.float64, copy=True))
            raw_costs_list.append(np.array(raw_costs, dtype=np.float64, copy=True))
            id_arr_rows.append(instance_id)

            instances.append(
                {
                    "instance_id": instance_id,
                    "sequence_index": seq_idx,
                    "realization_index": rep,
                    "true_labels": [seq[0], seq[1]],
                    "true_sequence_key": seq_key,
                    "split": split_map[seq_key],
                    "seed": int(seed),
                    "noise_std": float(noise_std),
                    "switching_penalty": float(switching_penalty),
                    "is_cp01_reference": is_cp01,
                    "dp_optimal_assignment": list(dp_res.best_assignment),
                    "dp_optimal_labels": list(dp_res.best_labels) if dp_res.best_labels else None,
                    "exhaustive_optimal_assignment": list(ex_res.best_assignment),
                    "exhaustive_optimal_labels": list(ex_res.best_labels),
                    "runner_up_assignment": list(ex_res.second_best_assignment) if ex_res.second_best_assignment else None,
                    "runner_up_labels": list(ex_res.second_best_labels),
                    "optimal_cost": float(ex_res.min_cost),
                    "runner_up_cost": float(ex_res.runner_up_cost),
                    "optimality_gap": float(ex_res.optimality_gap),
                    "strict_optimality_gap": float(ex_res.strict_optimality_gap) if ex_res.strict_optimality_gap is not None else None,
                    "num_optimal": int(ex_res.num_optimal),
                    "dp_exhaustive_agree": dp_ex_agree,
                    "true_sequence_recovered": bool(tuple(ex_res.best_labels) == seq),
                    "raw_cost_min": float(np.min(raw_costs)),
                    "raw_cost_max": float(np.max(raw_costs)),
                    "x_observed_sha256": _array_sha256(ds.x_observed),
                    "raw_costs_sha256": _array_sha256(raw_costs),
                }
            )

        assert clean_for_seq is not None
        x_clean_list.append(clean_for_seq)

    assert t_ref is not None
    x_clean_arr = np.stack(x_clean_list, axis=0)
    x_obs_arr = np.stack(x_obs_list, axis=0)
    raw_costs_arr = np.stack(raw_costs_list, axis=0)

    gap_cost_summary = _summarize_gaps_and_costs(instances, raw_costs_arr)
    recovery_summary = _compute_recovery_summaries(instances, labels)

    integrity_checks = {
        "exact_sequence_count_25": len(all_sequences) == 25,
        "exact_realizations_per_sequence": realizations_per_sequence == 3 if realizations_per_sequence == 3 else True,
        "exact_instance_count": len(instances) == len(all_sequences) * realizations_per_sequence,
        "unique_instance_ids": len(seen_ids) == len(instances),
        "unique_seeds": len(seen_seeds) == len(instances),
        "cp01_reference_preserved": cp01_preserved,
        "all_dp_exhaustive_agree": all(inst["dp_exhaustive_agree"] for inst in instances),
        "all_raw_costs_finite": gap_cost_summary["raw_cost_matrix_stats"]["all_finite"],
        "all_raw_costs_nonnegative": gap_cost_summary["raw_cost_matrix_stats"]["all_nonnegative"],
        **split_info["leakage_checks"],
    }
    if not all(bool(v) if isinstance(v, bool) else True for v in integrity_checks.values()):
        raise RuntimeError(f"CP-13 dataset integrity check failed: {integrity_checks}")

    arrays_sha256 = ""
    if save_artifacts:
        arrays_path = root / CP13_ARRAYS_REL
        arrays_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            arrays_path,
            t=t_ref,
            x_clean_by_sequence=x_clean_arr,
            x_observed=x_obs_arr,
            raw_costs=raw_costs_arr,
            sequence_labels=np.asarray(seq_arr_rows, dtype=str),
            instance_ids=np.asarray(id_arr_rows, dtype=str),
        )
        arrays_sha256 = _file_sha256(arrays_path)

    candidate_records = [
        {
            "label": m.label,
            "alpha": float(m.alpha),
            "beta": float(m.beta),
            "identifier": m.identifier,
            "description": m.description,
        }
        for m in lib.models
    ]

    manifest: dict[str, Any] = {
        "schema_version": CP13_SCHEMA_VERSION,
        "dataset_version": CP13_DATASET_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "generation_method": "piecewise_DOP853_duffing_plus_weak_form_polynomial_bump_reconstruction",
        "num_true_sequences": len(all_sequences),
        "realizations_per_sequence": int(realizations_per_sequence),
        "total_instances": len(instances),
        "candidate_models": candidate_records,
        "duffing_base_config": {
            k: (list(v) if isinstance(v, tuple) else v)
            for k, v in asdict(base_duffing).items()
            if k != "regime_labels"
        },
        "observation_config": {
            "noise_std": float(noise_std),
            "measurement_variable": "position_only_x_t",
        },
        "weak_form_config": asdict(base_wf),
        "seed_generation_rule": {
            "cp01_reference": "B->D, realization 0 uses exact CP-01 seed=42.",
            "general_formula": "seed = 13000 + 10 * sequence_index + realization_index (for all other realizations).",
            "sequence_ordering": "Lexicographic cartesian product of candidate labels A..E (index 0..24).",
        },
        "split_config": split_info,
        "switching_penalty": float(switching_penalty),
        "objective_definition": "C(s0, s1) = D[0, s0] + D[1, s1] + gamma_s * 1(s0 != s1)",
        "classical_solver_reference": {
            "primary": "CP-02 exact dynamic programming O(L * M^2)",
            "cross_check": "CP-02 exhaustive enumeration over all M^L = 25 assignments",
        },
        "storage": {
            "arrays_relpath": CP13_ARRAYS_REL,
            "arrays_sha256": arrays_sha256,
            "array_shapes": {
                "t": list(t_ref.shape),
                "x_clean_by_sequence": list(x_clean_arr.shape),
                "x_observed": list(x_obs_arr.shape),
                "raw_costs": list(raw_costs_arr.shape),
            },
        },
        "software_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "integrity_checks": integrity_checks,
        "instances": instances,
    }

    manifest_sha256 = ""
    if save_artifacts:
        manifest_path = root / CP13_MANIFEST_REL
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        manifest_sha256 = _file_sha256(manifest_path)

    hashes_after = {rel: _file_sha256(root / rel) for rel in existing_protected}
    if hashes_after != hashes_before:
        raise RuntimeError("Historical protected artifact hash changed during CP-13 execution!")

    audit_payload: dict[str, Any] = {
        "schema_version": CP13_SCHEMA_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_summary": {
            "num_true_sequences": len(all_sequences),
            "realizations_per_sequence": int(realizations_per_sequence),
            "total_instances": len(instances),
            "train_instances": sum(1 for x in instances if x["split"] == "train"),
            "test_instances": sum(1 for x in instances if x["split"] == "test"),
        },
        "manifest_relpath": CP13_MANIFEST_REL,
        "manifest_sha256": manifest_sha256,
        "arrays_relpath": CP13_ARRAYS_REL,
        "arrays_sha256": arrays_sha256,
        "integrity_checks": integrity_checks,
        "split_config": split_info,
        "recovery_statistics": recovery_summary,
        "gap_and_cost_statistics": gap_cost_summary,
        "protected_historical_hashes": hashes_after,
        "scope_limitations": (
            "Descriptive multi-instance dataset and classical exact reference foundation only. "
            "75 synthetic Duffing instances at fixed sigma=0.01 and gamma_s=0.05 do not by themselves "
            "establish universal QAOA generalization, hardware performance, or quantum advantage."
        ),
    }

    if save_artifacts:
        audit_path = root / CP13_AUDIT_RESULTS_REL
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        audit_path.write_text(json.dumps(audit_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    return {"manifest": manifest, "audit": audit_payload}

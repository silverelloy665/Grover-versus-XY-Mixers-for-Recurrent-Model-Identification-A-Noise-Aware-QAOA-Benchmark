"""CP-14 / CP-14.2 multi-instance QAOA benchmark experimental protocol specification and audit.

Design-only checkpoint: defines hypotheses, evaluation hierarchy (Levels A/B/C),
exact H2/H6 statistical rules, deterministic Plan A hash-based subset selection,
unit-separated Plan A / Plan B resource budgets, and offline consistency audits.
Performs zero QAOA optimization, zero Aer simulation, zero IBM Runtime access, and
zero QPU submissions.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.stats import rankdata, t as student_t, ttest_rel

from qaoa_model_selection.circuits.qaoa import build_qaoa_circuit
from qaoa_model_selection.dynamics.candidate_models import default_candidate_library
from qaoa_model_selection.dynamics.multi_instance import (
    CP13_ARRAYS_REL,
    CP13_AUDIT_RESULTS_REL,
    CP13_CANONICAL_SEED,
    CP13_DEFAULT_NOISE_STD,
    CP13_DEFAULT_SWITCHING_PENALTY,
    CP13_MANIFEST_REL,
    CP13_SPLIT_SEED,
    PROTECTED_HISTORICAL_RELS,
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
from qaoa_model_selection.optimisation.qaoa_optimizer import (
    COBYLAOptimizerConfig,
    compute_cost_normalization,
    mixer_spectral_width,
    normalize_expected_cost,
    normalized_to_circuit_angles,
    optimize_qaoa_parameters,
)
from qaoa_model_selection.simulation.matched_validation import (
    CP11_SEED_SCHEDULE,
    CP11_SHOTS_PER_REP,
    EXPECTED_CP10_MANIFEST_REL,
    EXPECTED_CP10_NOISE_MODEL_SHA256,
    EXPECTED_CP10_QPY_REL,
    EXPECTED_CP10_QPY_SHA256,
    EXPECTED_CP10_SNAPSHOT_REL,
    EXPECTED_CP10_SNAPSHOT_SHA256,
)
from qaoa_model_selection.simulation.noise_ablation import _holm_bonferroni

CP14_SCHEMA_VERSION = "1.0.0"
CP14_AUDIT_REVISION = "CP-14.3"
CP14_PROTOCOL_JSON_REL = "results/cp14_experimental_protocol.json"
CP14_PROTOCOL_DOCS_REL = "docs/cp14_experimental_protocol.md"
CP09_RESULTS_REL = "results/cp09_noisy_qaoa.json"
CP14_2_PLAN_A_HASH_SALT = "CP14.2-PlanA-v1|"

H2_ENCODING_ORDER: tuple[str, ...] = ("one_hot", "domain_wall", "binary_grover")
H2_PAIR_ORDER: tuple[tuple[str, str], ...] = (
    ("one_hot", "domain_wall"),
    ("one_hot", "binary_grover"),
    ("domain_wall", "binary_grover"),
)
H2_TIE_TOLERANCE = 1e-12
H2_BOOTSTRAP_RESAMPLES = 2000
H2_BOOTSTRAP_SEED = 2026142
H6_TIE_TOLERANCE = 1e-12

CP14_PROTECTED_RELS: tuple[str, ...] = PROTECTED_HISTORICAL_RELS + (
    CP13_ARRAYS_REL,
    CP13_MANIFEST_REL,
    CP13_AUDIT_RESULTS_REL,
    "docs/cp13_multi_instance_dataset.md",
)


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select_plan_a_group_subset(
    manifest: Mapping[str, Any],
    *,
    salt: str = CP14_2_PLAN_A_HASH_SALT,
    train_k: int = 5,
    test_k: int = 5,
) -> dict[str, Any]:
    """Deterministically select Plan A train and test sequence groups from CP-13 via salted SHA-256."""
    split_cfg = manifest["split_config"]
    train_groups_all = ["->".join(seq) for seq in split_cfg["train_sequences"]]
    test_groups_all = ["->".join(seq) for seq in split_cfg["test_sequences"]]

    if set(train_groups_all) & set(test_groups_all):
        raise ValueError("Source CP-13 manifest train and test sequence groups overlap.")

    def _hash_rank(groups: Sequence[str]) -> list[tuple[str, str]]:
        ranked = [
            (hashlib.sha256((salt + g).encode("utf-8")).hexdigest(), g)
            for g in groups
        ]
        ranked.sort(key=lambda item: (item[0], item[1]))
        return ranked

    train_ranked = _hash_rank(train_groups_all)
    test_ranked = _hash_rank(test_groups_all)

    selected_train = [g for _, g in train_ranked[:train_k]]
    selected_test = [g for _, g in test_ranked[:test_k]]

    if len(selected_train) != train_k or len(selected_test) != test_k:
        raise RuntimeError("Failed to select requested number of Plan A groups.")
    if set(selected_train) & set(selected_test):
        raise RuntimeError("Plan A train and test subsets overlap.")

    instances = manifest["instances"]
    train_inst_ids: list[str] = []
    test_inst_ids: list[str] = []
    for g in selected_train:
        matches = [
            inst["instance_id"]
            for inst in instances
            if inst["true_sequence_key"] == g and inst["split"] == "train"
        ]
        if len(matches) != 3:
            raise RuntimeError(f"Expected 3 train realizations for {g}, got {len(matches)}.")
        train_inst_ids.extend(matches)

    for g in selected_test:
        matches = [
            inst["instance_id"]
            for inst in instances
            if inst["true_sequence_key"] == g and inst["split"] == "test"
        ]
        if len(matches) != 3:
            raise RuntimeError(f"Expected 3 test realizations for {g}, got {len(matches)}.")
        test_inst_ids.extend(matches)

    return {
        "selection_algorithm": "salted_sha256_ascending_hex_with_group_name_tiebreak",
        "salt": salt,
        "train_groups_ranked": [{"group": g, "sha256": h} for h, g in train_ranked],
        "test_groups_ranked": [{"group": g, "sha256": h} for h, g in test_ranked],
        "train_groups_subset": selected_train,
        "test_groups_subset": selected_test,
        "train_instance_ids": train_inst_ids,
        "test_instance_ids": test_inst_ids,
        "train_instance_count": len(train_inst_ids),
        "test_instance_count": len(test_inst_ids),
        "realizations_per_group": 3,
    }


def _validate_group_realizations(
    group_realizations_by_encoding: Mapping[str, Mapping[str, Sequence[float]]],
    *,
    expected_realizations_per_group: int = 3,
) -> tuple[list[str], dict[str, list[float]]]:
    """Validate and average 3-realization group feasibility probabilities per encoding."""
    if set(group_realizations_by_encoding.keys()) != set(H2_ENCODING_ORDER):
        raise ValueError(
            f"Expected encodings {H2_ENCODING_ORDER}, got {tuple(group_realizations_by_encoding.keys())}."
        )

    group_sets = [set(group_realizations_by_encoding[e].keys()) for e in H2_ENCODING_ORDER]
    if not all(gs == group_sets[0] for gs in group_sets):
        raise ValueError("All three encodings must cover identical held-out sequence groups.")
    groups = sorted(group_sets[0])
    if len(groups) < 2:
        raise ValueError(f"Need at least 2 sequence groups for H2 inference, got {len(groups)}.")

    group_means: dict[str, list[float]] = {enc: [] for enc in H2_ENCODING_ORDER}
    for enc in H2_ENCODING_ORDER:
        for g in groups:
            vals = [float(v) for v in group_realizations_by_encoding[enc][g]]
            if len(vals) != expected_realizations_per_group:
                raise ValueError(
                    f"Group {g!r} under {enc!r} has {len(vals)} realizations; expected {expected_realizations_per_group}."
                )
            if not all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in vals):
                raise ValueError(
                    f"Feasibility values must be finite in [0, 1] for ({enc}, {g}): {vals}"
                )
            group_means[enc].append(float(np.mean(np.asarray(vals, dtype=np.float64))))
    return groups, group_means


def compute_h2_paired_group_analysis(
    group_realizations_by_encoding: Mapping[str, Mapping[str, Sequence[float]]],
    *,
    tie_tol: float = H2_TIE_TOLERANCE,
    bootstrap_resamples: int = H2_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = H2_BOOTSTRAP_SEED,
    expected_realizations_per_group: int = 3,
) -> dict[str, Any]:
    """Compute depth-specific paired group-level H2 differences, Student-t CIs, and cluster bootstrap CIs."""
    groups, group_means = _validate_group_realizations(
        group_realizations_by_encoding,
        expected_realizations_per_group=expected_realizations_per_group,
    )
    m = len(groups)
    df = m - 1
    t_crit = float(student_t.ppf(0.975, df=df))

    rng = np.random.default_rng(np.random.SeedSequence(bootstrap_seed))
    boot_indices = rng.integers(0, m, size=(bootstrap_resamples, m))

    pair_results: dict[str, dict[str, Any]] = {}
    for enc_a, enc_b in H2_PAIR_ORDER:
        arr_a = np.asarray(group_means[enc_a], dtype=np.float64)
        arr_b = np.asarray(group_means[enc_b], dtype=np.float64)
        diffs = arr_a - arr_b

        mean_d = float(np.mean(diffs))
        std_d = float(np.std(diffs, ddof=1))
        sem_d = std_d / math.sqrt(m)
        hw = t_crit * sem_d

        if std_d == 0.0:
            t_stat = 0.0 if abs(mean_d) <= tie_tol else float(math.copysign(float("inf"), mean_d))
            p_val = 1.0 if abs(mean_d) <= tie_tol else 0.0
        else:
            res = ttest_rel(arr_a, arr_b)
            t_stat = float(res.statistic)
            p_val = float(res.pvalue)

        strict_wins = int(np.sum(diffs > tie_tol))
        ties = int(np.sum(np.abs(diffs) <= tie_tol))
        strict_losses = int(np.sum(diffs < -tie_tol))

        boot_means = np.mean(diffs[boot_indices], axis=1)
        boot_ci = [
            float(np.percentile(boot_means, 2.5)),
            float(np.percentile(boot_means, 97.5)),
        ]

        pair_key = f"{enc_a}_minus_{enc_b}"
        pair_results[pair_key] = {
            "encoding_a": enc_a,
            "encoding_b": enc_b,
            "n_groups": m,
            "n_realizations_per_group": expected_realizations_per_group,
            "total_observations_nested": m * expected_realizations_per_group,
            "df": df,
            "tie_tolerance": float(tie_tol),
            "mean_a": float(np.mean(arr_a)),
            "mean_b": float(np.mean(arr_b)),
            "mean_paired_group_diff": mean_d,
            "std_paired_group_diff": std_d,
            "sem_paired_group_diff": sem_d,
            "t_critical_975": t_crit,
            "ci95_paired_student_t": [mean_d - hw, mean_d + hw],
            "ci95_group_cluster_bootstrap": boot_ci,
            "bootstrap_resamples": int(bootstrap_resamples),
            "bootstrap_seed": int(bootstrap_seed),
            "t_statistic": t_stat,
            "unadjusted_p_value": p_val,
            "strict_wins": strict_wins,
            "ties": ties,
            "strict_losses": strict_losses,
        }

    return {
        "groups": groups,
        "n_groups": m,
        "df": df,
        "pairs": pair_results,
    }


def compute_h2_depth_family_analysis(
    depth1_realizations: Mapping[str, Mapping[str, Sequence[float]]],
    depth2_realizations: Mapping[str, Mapping[str, Sequence[float]]],
    *,
    tie_tol: float = H2_TIE_TOLERANCE,
    bootstrap_resamples: int = H2_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = H2_BOOTSTRAP_SEED,
    expected_realizations_per_group: int = 3,
) -> dict[str, Any]:
    """Evaluate H2 separately at p=1 and p=2 with 6-comparison Holm multiplicity adjustment."""
    d1 = compute_h2_paired_group_analysis(
        depth1_realizations,
        tie_tol=tie_tol,
        bootstrap_resamples=bootstrap_resamples,
        bootstrap_seed=bootstrap_seed,
        expected_realizations_per_group=expected_realizations_per_group,
    )
    d2 = compute_h2_paired_group_analysis(
        depth2_realizations,
        tie_tol=tie_tol,
        bootstrap_resamples=bootstrap_resamples,
        bootstrap_seed=bootstrap_seed,
        expected_realizations_per_group=expected_realizations_per_group,
    )

    family_refs: list[dict[str, Any]] = []
    raw_pvals: list[float] = []
    for depth_res in (d1, d2):
        for enc_a, enc_b in H2_PAIR_ORDER:
            entry = depth_res["pairs"][f"{enc_a}_minus_{enc_b}"]
            family_refs.append(entry)
            raw_pvals.append(float(entry["unadjusted_p_value"]))

    holm_vals = _holm_bonferroni(raw_pvals)
    for entry, adj_p in zip(family_refs, holm_vals):
        entry["holm_adjusted_p_6_family"] = float(adj_p)

    return {
        "depth_p1": d1,
        "depth_p2": d2,
        "multiplicity_procedure": "Holm-Bonferroni across 6 primary pairwise comparisons (3 pairs x 2 depths p=1,2)",
        "family_size": len(raw_pvals),
    }


def _kendalls_w_from_matrix(
    rank_source_matrix: NDArray[np.float64],
    tie_tol: float,
) -> tuple[float, float, NDArray[np.float64]]:
    """Compute tie-corrected Kendall's W for shape (m_raters, k_objects) with higher=rank 1."""
    m, k = rank_source_matrix.shape
    ranks = np.zeros((m, k), dtype=np.float64)
    tie_correction_sum = 0.0
    for g_idx in range(m):
        row = rank_source_matrix[g_idx]
        ordered = np.argsort(-row)
        snapped = row.copy()
        for pos in range(1, k):
            if abs(snapped[ordered[pos]] - snapped[ordered[pos - 1]]) <= tie_tol:
                snapped[ordered[pos]] = snapped[ordered[pos - 1]]
        row_ranks = rankdata(-snapped, method="average")
        ranks[g_idx] = row_ranks
        _, counts = np.unique(row_ranks, return_counts=True)
        tie_correction_sum += float(np.sum(counts**3 - counts))

    col_sums = np.sum(ranks, axis=0)
    r_bar = 0.5 * m * (k + 1)
    s_stat = float(np.sum((col_sums - r_bar) ** 2))
    denom = float(m**2 * (k**3 - k) - m * tie_correction_sum)
    w_val = 0.0 if denom <= 0.0 else float((12.0 * s_stat) / denom)
    w_val = max(0.0, min(1.0, w_val))
    return w_val, float(tie_correction_sum), ranks


def compute_kendalls_w_feasibility(
    group_realizations_by_encoding: Mapping[str, Mapping[str, Sequence[float]]],
    *,
    tie_tol: float = H2_TIE_TOLERANCE,
    bootstrap_resamples: int = H2_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = H2_BOOTSTRAP_SEED,
    expected_realizations_per_group: int = 3,
) -> dict[str, Any]:
    """Compute secondary descriptive Kendall's W (objects=3 encodings, raters=sequence groups)."""
    groups, group_means = _validate_group_realizations(
        group_realizations_by_encoding,
        expected_realizations_per_group=expected_realizations_per_group,
    )
    m = len(groups)
    mat = np.column_stack([np.asarray(group_means[e], dtype=np.float64) for e in H2_ENCODING_ORDER])
    w_obs, tie_sum, ranks = _kendalls_w_from_matrix(mat, tie_tol)

    rng = np.random.default_rng(np.random.SeedSequence(bootstrap_seed))
    boot_indices = rng.integers(0, m, size=(bootstrap_resamples, m))
    boot_ws = [_kendalls_w_from_matrix(mat[idx], tie_tol)[0] for idx in boot_indices]

    return {
        "status": "secondary_descriptive_only_not_primary_h2_measure",
        "objects_ranked": list(H2_ENCODING_ORDER),
        "raters_unit": "held_out_sequence_groups",
        "n_raters_groups": m,
        "higher_feasibility_gets_better_rank_1": True,
        "tie_handling": "average mid-ranks within tie_tol=1e-12 with standard Kendall tie correction",
        "kendalls_w": w_obs,
        "tie_correction_sum": tie_sum,
        "mean_ranks_by_encoding": {
            enc: float(val) for enc, val in zip(H2_ENCODING_ORDER, np.mean(ranks, axis=0))
        },
        "ci95_group_cluster_bootstrap": [
            float(np.percentile(boot_ws, 2.5)),
            float(np.percentile(boot_ws, 97.5)),
        ],
        "bootstrap_resamples": int(bootstrap_resamples),
        "bootstrap_seed": int(bootstrap_seed),
        "interpretation_limitation": (
            "Measures agreement among held-out sequence groups on the relative ordering of the three "
            "encodings; does not independently establish that any encoding is universally superior."
        ),
    }


def select_best_training_restart(
    restarts: Sequence[Mapping[str, Any]],
    *,
    tie_tol: float = H6_TIE_TOLERANCE,
) -> dict[str, Any]:
    """Select the single best restart deterministically: lowest finite cost -> highest P* -> lowest index."""
    finite_restarts = [
        dict(r)
        for r in restarts
        if math.isfinite(float(r["final_normalized_cost"]))
        and math.isfinite(float(r["final_optimal_probability"]))
    ]
    if not finite_restarts:
        raise ValueError("No finite restart available for selection.")

    min_cost = min(float(r["final_normalized_cost"]) for r in finite_restarts)
    cost_tied = [
        r for r in finite_restarts if float(r["final_normalized_cost"]) <= min_cost + tie_tol
    ]
    max_prob = max(float(r["final_optimal_probability"]) for r in cost_tied)
    prob_tied = [
        r for r in cost_tied if float(r["final_optimal_probability"]) >= max_prob - tie_tol
    ]
    prob_tied.sort(key=lambda r: int(r["restart_index"]))
    return prob_tied[0]


def evaluate_h6_candidate_on_instance(
    normalized_params: Sequence[float],
    *,
    encoding: Any,
    cost_matrix: NDArray[np.float64],
    switching_penalty: float,
    depth_p: int,
    trotter_steps: int = 1,
) -> tuple[float, float]:
    """Evaluate one shared candidate policy on one training instance using CP-07 normalization."""
    from qaoa_model_selection.simulation.statevector import evaluate_qaoa_statevector

    if len(normalized_params) != 2 * depth_p:
        raise ValueError(
            f"Expected 2*depth_p={2 * depth_p} normalized parameters, got {len(normalized_params)}."
        )
    norm_info = compute_cost_normalization(cost_matrix, switching_penalty)
    _, mixer_total_width = mixer_spectral_width(encoding, num_windows=cost_matrix.shape[0])
    gammas_norm = tuple(float(v) for v in normalized_params[:depth_p])
    betas_norm = tuple(float(v) for v in normalized_params[depth_p:])
    gammas_circ, betas_circ = normalized_to_circuit_angles(
        gammas_norm,
        betas_norm,
        norm_info.cost_range,
        mixer_total_width,
    )
    circuit_artifact = build_qaoa_circuit(
        encoding=encoding,
        cost_matrix=cost_matrix,
        switching_penalty=switching_penalty,
        gammas=gammas_circ,
        betas=betas_circ,
        trotter_steps=trotter_steps,
    )
    sim = evaluate_qaoa_statevector(circuit_artifact)
    norm_cost = normalize_expected_cost(sim.expected_objective, norm_info)
    return float(norm_cost), float(sim.optimal_assignment_probability)


def compute_group_balanced_centroid(
    group_instance_vectors: Mapping[str, Sequence[Sequence[float]]],
) -> tuple[float, ...]:
    """Average instance vectors within each group first, then average groups with equal weight."""
    if not group_instance_vectors:
        raise ValueError("group_instance_vectors must be non-empty.")
    group_means: list[NDArray[np.float64]] = []
    expected_dim: int | None = None
    for group_name in sorted(group_instance_vectors.keys()):
        vecs = group_instance_vectors[group_name]
        if not vecs:
            raise ValueError(f"Training group {group_name!r} has zero parameter vectors.")
        arr = np.asarray(vecs, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D vectors for group {group_name!r}, got shape {arr.shape}.")
        if expected_dim is None:
            expected_dim = arr.shape[1]
        elif arr.shape[1] != expected_dim:
            raise ValueError(f"Inconsistent parameter dimension in group {group_name!r}.")
        group_means.append(np.mean(arr, axis=0))

    overall_mean = np.mean(np.stack(group_means, axis=0), axis=0)
    return tuple(float(v) for v in overall_mean)


def select_shared_training_policy(
    train_instance_records: Sequence[Mapping[str, Any]],
    candidate_scorer: Callable[[tuple[float, ...], str], tuple[float, float]],
    *,
    allowed_train_ids: set[str] | frozenset[str],
    tie_tol: float = H6_TIE_TOLERANCE,
) -> dict[str, Any]:
    """Select one frozen shared training policy from training-only instances with strict leakage guard."""
    if not train_instance_records:
        raise ValueError("train_instance_records must be non-empty.")

    grouped_instances: dict[str, list[dict[str, Any]]] = {}
    grouped_vectors: dict[str, list[tuple[float, ...]]] = {}
    for rec in train_instance_records:
        inst_id = str(rec["instance_id"])
        if inst_id not in allowed_train_ids:
            raise ValueError(
                f"Leakage guard violation: instance_id {inst_id!r} is outside allowed training split."
            )
        if str(rec.get("split", "train")) != "train":
            raise ValueError(f"Leakage guard violation: non-train split record {inst_id!r}.")
        g_name = str(rec["group_name"])
        params = tuple(float(x) for x in rec["best_normalized_params"])
        grouped_instances.setdefault(g_name, []).append(dict(rec))
        grouped_vectors.setdefault(g_name, []).append(params)

    centroid = compute_group_balanced_centroid(grouped_vectors)
    candidates: list[dict[str, Any]] = [
        {
            "candidate_type": "group_balanced_centroid",
            "centroid_priority": 0,
            "source_instance_index": -1,
            "source_instance_id": "group_balanced_centroid",
            "params": centroid,
        }
    ]
    for rec in sorted(train_instance_records, key=lambda r: int(r["instance_index"])):
        candidates.append(
            {
                "candidate_type": "training_instance_optimal",
                "centroid_priority": 1,
                "source_instance_index": int(rec["instance_index"]),
                "source_instance_id": str(rec["instance_id"]),
                "params": tuple(float(x) for x in rec["best_normalized_params"]),
            }
        )

    evaluated_candidates: list[dict[str, Any]] = []
    candidate_instance_evaluations = 0
    group_names = sorted(grouped_instances.keys())
    for cand in candidates:
        group_j_means: list[float] = []
        group_p_means: list[float] = []
        for g in group_names:
            inst_costs: list[float] = []
            inst_probs: list[float] = []
            for rec in grouped_instances[g]:
                norm_c, opt_p = candidate_scorer(cand["params"], str(rec["instance_id"]))
                candidate_instance_evaluations += 1
                inst_costs.append(float(norm_c))
                inst_probs.append(float(opt_p))
            group_j_means.append(float(np.mean(np.asarray(inst_costs, dtype=np.float64))))
            group_p_means.append(float(np.mean(np.asarray(inst_probs, dtype=np.float64))))
        evaluated_candidates.append(
            {
                **cand,
                "group_weighted_j_train": float(np.mean(np.asarray(group_j_means, dtype=np.float64))),
                "group_weighted_opt_prob": float(np.mean(np.asarray(group_p_means, dtype=np.float64))),
            }
        )

    expected_eval_count = len(evaluated_candidates) * len(train_instance_records)
    if candidate_instance_evaluations != expected_eval_count:
        raise RuntimeError(
            f"Candidate-scoring evaluation mismatch: {candidate_instance_evaluations} != {expected_eval_count}."
        )

    min_j = min(c["group_weighted_j_train"] for c in evaluated_candidates)
    j_tied = [c for c in evaluated_candidates if c["group_weighted_j_train"] <= min_j + tie_tol]
    max_p = max(c["group_weighted_opt_prob"] for c in j_tied)
    p_tied = [c for c in j_tied if c["group_weighted_opt_prob"] >= max_p - tie_tol]
    p_tied.sort(key=lambda c: (int(c["centroid_priority"]), int(c["source_instance_index"])))
    winner = p_tied[0]

    return {
        "selected_policy": winner,
        "num_train_groups": len(group_names),
        "num_train_instances": len(train_instance_records),
        "candidate_pool_size": len(evaluated_candidates),
        "candidate_instance_evaluations": candidate_instance_evaluations,
        "held_out_instances_used": 0,
        "tie_tolerance": float(tie_tol),
    }


def package_oracle_diagnostic_output(
    oracle_records: Sequence[Mapping[str, Any]],
    *,
    allowed_test_ids: set[str] | frozenset[str],
) -> dict[str, Any]:
    """Package Plan B per-instance held-out optimizations strictly as isolated oracle diagnostics."""
    validated_records: list[dict[str, Any]] = []
    for rec in oracle_records:
        inst_id = str(rec["instance_id"])
        if inst_id not in allowed_test_ids:
            raise ValueError(f"Oracle diagnostic record {inst_id!r} is not in held-out test IDs.")
        validated_records.append(dict(rec))

    return {
        "classification": "IN_SAMPLE_ORACLE_DIAGNOSTIC_NOT_GENERALIZATION",
        "is_oracle_diagnostic": True,
        "influences_primary_policy": False,
        "influences_primary_zero_shot_evaluation": False,
        "record_count": len(validated_records),
        "records": validated_records,
    }


def compute_plan_resource_budget(
    *,
    plan_id: str,
    num_train_instances: int,
    num_test_instances: int,
    num_train_groups: int,
    num_test_groups: int,
    num_encodings: int,
    opt_depths: tuple[int, ...],
    eval_depths: tuple[int, ...],
    restarts: int,
    max_evals_per_restart: int,
    include_secondary_per_instance_test_opt: bool,
    aer_seeds: int,
    aer_shots_per_seed: int,
    assumed_ms_per_statevector_eval: float,
    assumed_sec_per_aer_circuit_run: float,
    qpu_candidate_circuits_min: int,
    qpu_candidate_circuits_max: int,
    qpu_shots_per_circuit: int,
) -> dict[str, Any]:
    """Compute strictly unit-separated resource arithmetic for an experimental plan."""
    total_instances = int(num_train_instances + num_test_instances)
    n_opt_depths = len(opt_depths)
    n_eval_depths = len(eval_depths)

    # 1. Optimizer objective evaluations (Statevector COBYLA)
    train_opt_problems = num_train_instances * num_encodings * n_opt_depths
    train_opt_restarts = train_opt_problems * restarts
    train_max_optimizer_evals = train_opt_restarts * max_evals_per_restart

    sec_test_opt_problems = (
        (num_test_instances * num_encodings * n_opt_depths)
        if include_secondary_per_instance_test_opt
        else 0
    )
    sec_test_opt_restarts = sec_test_opt_problems * restarts
    sec_test_max_optimizer_evals = sec_test_opt_restarts * max_evals_per_restart
    combined_max_optimizer_evals = train_max_optimizer_evals + sec_test_max_optimizer_evals

    # 1b. H6 shared-policy candidate-instance scoring evaluations (training set only)
    encoding_depth_pairs = num_encodings * n_opt_depths
    candidates_per_pair = num_train_instances + 1  # all training instance optima + 1 group-balanced centroid
    h6_evals_per_pair = candidates_per_pair * num_train_instances
    h6_candidate_scoring_evals = h6_evals_per_pair * encoding_depth_pairs
    aggregate_primary_statevector_evals = train_max_optimizer_evals + h6_candidate_scoring_evals

    # 2. Unique circuit configurations (explicitly includes p=0, p=1, p=2 in eval_depths)
    primary_circuits_total = total_instances * num_encodings * n_eval_depths
    primary_circuits_train = num_train_instances * num_encodings * n_eval_depths
    primary_circuits_test = num_test_instances * num_encodings * n_eval_depths
    primary_circuits_per_depth = total_instances * num_encodings
    additional_oracle_circuits = sec_test_opt_problems
    total_circuit_configurations = primary_circuits_total + additional_oracle_circuits

    # 3. Aer simulation runs & 4. Shots (reconciled over both primary & additional oracle configurations)
    primary_aer_runs = primary_circuits_total * aer_seeds
    additional_oracle_aer_runs = additional_oracle_circuits * aer_seeds
    total_aer_runs = primary_aer_runs + additional_oracle_aer_runs

    primary_measurement_shots = primary_aer_runs * aer_shots_per_seed
    additional_oracle_measurement_shots = additional_oracle_aer_runs * aer_shots_per_seed
    total_measurement_shots = primary_measurement_shots + additional_oracle_measurement_shots

    # 5. Heuristic serial runtime estimates (NOT measured runtime; kept strictly by stage)
    est_level_a_primary_opt_minutes = (
        train_max_optimizer_evals * assumed_ms_per_statevector_eval
    ) / (1000.0 * 60.0)
    est_level_a_secondary_opt_minutes = (
        sec_test_max_optimizer_evals * assumed_ms_per_statevector_eval
    ) / (1000.0 * 60.0)
    est_level_a_frozen_eval_minutes = (
        primary_circuits_total * assumed_ms_per_statevector_eval
    ) / (1000.0 * 60.0)
    est_level_a_h6_scoring_seconds = (
        h6_candidate_scoring_evals * assumed_ms_per_statevector_eval
    ) / 1000.0
    est_level_a_h6_scoring_minutes = est_level_a_h6_scoring_seconds / 60.0
    est_level_b_primary_hours = (primary_aer_runs * assumed_sec_per_aer_circuit_run) / 3600.0
    est_level_b_oracle_hours = (additional_oracle_aer_runs * assumed_sec_per_aer_circuit_run) / 3600.0
    est_level_b_total_hours = (total_aer_runs * assumed_sec_per_aer_circuit_run) / 3600.0

    return {
        "plan_id": plan_id,
        "instances": {
            "total": total_instances,
            "train": int(num_train_instances),
            "test": int(num_test_instances),
            "train_sequence_groups": int(num_train_groups),
            "test_sequence_groups": int(num_test_groups),
        },
        "design": {
            "num_encodings": int(num_encodings),
            "optimization_depths": list(opt_depths),
            "evaluation_depths": list(eval_depths),
            "evaluation_depths_includes_p0": 0 in eval_depths,
            "optimization_restarts": int(restarts),
            "max_evaluations_per_restart": int(max_evals_per_restart),
            "include_secondary_per_instance_test_optimization": bool(include_secondary_per_instance_test_opt),
            "aer_repetitions_per_circuit": int(aer_seeds),
            "aer_shots_per_repetition": int(aer_shots_per_seed),
            "aer_shots_per_circuit_total": int(aer_seeds * aer_shots_per_seed),
        },
        "optimizer_objective_evaluations": {
            "unit": "statevector_cobyla_objective_evaluations",
            "evaluation_count_semantics": "maximum_permitted_evaluations_not_actual_measured",
            "primary_train_optimization_problems": int(train_opt_problems),
            "primary_train_restarts": int(train_opt_restarts),
            "primary_train_max_evaluations": int(train_max_optimizer_evals),
            "secondary_test_oracle_problems": int(sec_test_opt_problems),
            "secondary_test_oracle_restarts": int(sec_test_opt_restarts),
            "secondary_test_oracle_max_evaluations": int(sec_test_max_optimizer_evals),
            "total_max_optimizer_evaluations": int(combined_max_optimizer_evals),
            "note": "Maximum permitted COBYLA objective evaluations only; never mixed with circuit configs, Aer runs, or shots.",
        },
        "h6_candidate_scoring_evaluations": {
            "unit": "statevector_h6_candidate_instance_evaluations",
            "training_instances": int(num_train_instances),
            "candidates_per_encoding_depth_pair": int(candidates_per_pair),
            "encoding_depth_pairs": int(encoding_depth_pairs),
            "evaluations_per_encoding_depth_pair": int(h6_evals_per_pair),
            "candidate_instance_scoring_evaluations": int(h6_candidate_scoring_evals),
            "aggregate_primary_statevector_objective_evaluations": int(aggregate_primary_statevector_evals),
            "includes_secondary_held_out_oracle": False,
            "note": (
                "Full H6 candidate-pool scoring on training instances only; kept strictly separate from COBYLA evals, "
                "final zero-shot circuit configurations (270/675), oracle circuits (180), Aer runs, and shots."
            ),
        },
        "unique_circuit_configurations": {
            "unit": "unique_logical_and_transpiled_circuits",
            "evaluation_depths_included": list(eval_depths),
            "includes_p0_p1_p2": tuple(eval_depths) == (0, 1, 2),
            "primary_circuit_configurations": int(primary_circuits_total),
            "primary_circuit_configurations_train": int(primary_circuits_train),
            "primary_circuit_configurations_test": int(primary_circuits_test),
            "primary_circuit_configurations_per_depth": int(primary_circuits_per_depth),
            "additional_oracle_circuit_configurations": int(additional_oracle_circuits),
            "total_circuit_configurations": int(total_circuit_configurations),
            "note": "Primary zero-shot evaluation covers p=0, 1, 2; additional oracle circuits (Plan B only) cover per-instance held-out p=1, 2.",
        },
        "aer_simulation_runs": {
            "unit": "aer_density_matrix_simulator_executions",
            "primary_aer_runs": int(primary_aer_runs),
            "additional_oracle_aer_runs": int(additional_oracle_aer_runs),
            "total_aer_runs": int(total_aer_runs),
            "repetitions_per_circuit": int(aer_seeds),
        },
        "shots": {
            "unit": "measurement_shots",
            "shots_per_aer_run": int(aer_shots_per_seed),
            "shots_per_unique_circuit": int(aer_seeds * aer_shots_per_seed),
            "primary_measurement_shots": int(primary_measurement_shots),
            "additional_oracle_measurement_shots": int(additional_oracle_measurement_shots),
            "total_measurement_shots": int(total_measurement_shots),
        },
        "estimated_serial_execution_time": {
            "is_measured_runtime": False,
            "is_heuristic_estimate": True,
            "assumption_ms_per_statevector_eval": float(assumed_ms_per_statevector_eval),
            "level_a_primary_optimizer_minutes": round(est_level_a_primary_opt_minutes, 2),
            "level_a_secondary_oracle_minutes": round(est_level_a_secondary_opt_minutes, 2),
            "level_a_h6_candidate_scoring_seconds": round(est_level_a_h6_scoring_seconds, 2),
            "level_a_h6_candidate_scoring_minutes": round(est_level_a_h6_scoring_minutes, 3),
            "level_a_primary_policy_eval_minutes": round(est_level_a_frozen_eval_minutes, 4),
            "assumption_sec_per_aer_run": float(assumed_sec_per_aer_circuit_run),
            "level_b_aer_primary_hours": round(est_level_b_primary_hours, 2),
            "level_b_aer_oracle_hours": round(est_level_b_oracle_hours, 2),
            "level_b_aer_total_hours": round(est_level_b_total_hours, 2),
            "note": "Heuristic planning estimates ONLY (never measured runtimes); Level B scales linearly across workers.",
        },
        "potential_qpu_circuit_submissions": {
            "authorized_in_cp14": False,
            "qpu_circuit_count_range": [int(qpu_candidate_circuits_min), int(qpu_candidate_circuits_max)],
            "shots_per_circuit": int(qpu_shots_per_circuit),
            "total_qpu_shots_range": [
                int(qpu_candidate_circuits_min * qpu_shots_per_circuit),
                int(qpu_candidate_circuits_max * qpu_shots_per_circuit),
            ],
            "note": "Deferred Level C only; strictly separate from Level A/B budgets and conditional on explicit per-manifest approval.",
        },
    }


def build_cp14_experimental_protocol(*, repo_root: Path | None = None, save_json: bool = True) -> dict[str, Any]:
    """Assemble and validate the machine-readable CP-14 experimental protocol."""
    root = repo_root or Path(__file__).resolve().parents[3]

    # Verify protected historical and CP-13/13.1 files are intact before reading
    missing = [rel for rel in CP14_PROTECTED_RELS if not (root / rel).exists()]
    if missing:
        raise FileNotFoundError(f"Missing required prerequisite artifacts: {missing}")

    hashes_before = {rel: _file_sha256(root / rel) for rel in CP14_PROTECTED_RELS}
    assert hashes_before[CP13_ARRAYS_REL] == EXPECTED_CP13_ARRAYS_SHA256
    assert hashes_before[CP13_MANIFEST_REL] == EXPECTED_CP13_MANIFEST_SHA256

    manifest = json.loads((root / CP13_MANIFEST_REL).read_text(encoding="utf-8"))
    cp13_audit = json.loads((root / CP13_AUDIT_RESULTS_REL).read_text(encoding="utf-8"))
    cp10_manifest = json.loads((root / EXPECTED_CP10_MANIFEST_REL).read_text(encoding="utf-8"))
    cp09_results = json.loads((root / CP09_RESULTS_REL).read_text(encoding="utf-8"))

    # Derive authoritative CP-10.3 layout directly from the saved CP-10.3 preflight manifest
    cp10_3_layout_block = cp10_manifest["physical_layout"]
    cp10_3_ordered_10q = [int(q) for q in cp10_3_layout_block["ordered_10q_prefix"]]
    cp10_3_encoding_layouts = {
        enc_name: [int(q) for q in qubits]
        for enc_name, qubits in cp10_3_layout_block["encoding_initial_layouts"].items()
    }
    cp09_historical_10q = [int(q) for q in cp09_results["physical_subgraph"]["ordered_10q_prefix"]]
    cp09_historical_encoding_layouts = {
        enc_name: [int(q) for q in qubits]
        for enc_name, qubits in cp09_results["physical_subgraph"]["encoding_initial_layouts"].items()
    }
    assert cp10_3_ordered_10q != cp09_historical_10q

    # Confirm frozen CP-13 counts & splits directly from manifest
    instances = manifest["instances"]
    train_insts = [x for x in instances if x["split"] == "train"]
    test_insts = [x for x in instances if x["split"] == "test"]
    if len(instances) != 75 or len(train_insts) != 45 or len(test_insts) != 30:
        raise RuntimeError(f"Unexpected CP-13 split counts: total={len(instances)}, train={len(train_insts)}, test={len(test_insts)}")

    # Plan A conservative subset: strictly salted SHA-256 deterministic selection without outcome inspection
    plan_a_selection = select_plan_a_group_subset(manifest, salt=CP14_2_PLAN_A_HASH_SALT, train_k=5, test_k=5)

    lib = default_candidate_library()
    enc_objs = (OneHotEncoding(), DomainWallEncoding(), BinaryGroverEncoding())
    mixer_ids = {
        "one_hot": "first_order_xy_path_product_formula",
        "domain_wall": "first_order_domain_wall_conditional_rx_product_formula",
        "binary_grover": "binary_rank_one_grover_projector",
    }
    cp07_cfg = COBYLAOptimizerConfig()
    spectral_widths = {enc.name: mixer_spectral_width(enc, num_windows=2) for enc in enc_objs}

    plan_a_budget = compute_plan_resource_budget(
        plan_id="Plan_A_Conservative",
        num_train_instances=15,
        num_test_instances=15,
        num_train_groups=5,
        num_test_groups=5,
        num_encodings=3,
        opt_depths=(1, 2),
        eval_depths=(0, 1, 2),
        restarts=4,
        max_evals_per_restart=200,
        include_secondary_per_instance_test_opt=False,
        aer_seeds=5,
        aer_shots_per_seed=CP11_SHOTS_PER_REP,
        assumed_ms_per_statevector_eval=12.0,
        assumed_sec_per_aer_circuit_run=8.0,
        qpu_candidate_circuits_min=9,
        qpu_candidate_circuits_max=18,
        qpu_shots_per_circuit=CP11_SHOTS_PER_REP,
    )
    plan_b_budget = compute_plan_resource_budget(
        plan_id="Plan_B_Full_Benchmark",
        num_train_instances=45,
        num_test_instances=30,
        num_train_groups=15,
        num_test_groups=10,
        num_encodings=3,
        opt_depths=(1, 2),
        eval_depths=(0, 1, 2),
        restarts=cp07_cfg.num_restarts,
        max_evals_per_restart=cp07_cfg.max_evaluations,
        include_secondary_per_instance_test_opt=True,
        aer_seeds=len(CP11_SEED_SCHEDULE),
        aer_shots_per_seed=CP11_SHOTS_PER_REP,
        assumed_ms_per_statevector_eval=12.0,
        assumed_sec_per_aer_circuit_run=8.0,
        qpu_candidate_circuits_min=15,
        qpu_candidate_circuits_max=36,
        qpu_shots_per_circuit=CP11_SHOTS_PER_REP,
    )

    protocol: dict[str, Any] = {
        "schema_version": CP14_SCHEMA_VERSION,
        "audit_revision": CP14_AUDIT_REVISION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "execution_status": {
            "cp14_mode": "design_and_protocol_definition_only",
            "qaoa_optimization_executed": False,
            "aer_benchmark_executed": False,
            "ibm_runtime_accessed": False,
            "qpu_job_submitted": False,
            "quantum_advantage_claimed": False,
        },
        "dataset_reference": {
            "manifest_relpath": CP13_MANIFEST_REL,
            "manifest_sha256": EXPECTED_CP13_MANIFEST_SHA256,
            "arrays_relpath": CP13_ARRAYS_REL,
            "arrays_sha256": EXPECTED_CP13_ARRAYS_SHA256,
            "audit_relpath": CP13_AUDIT_RESULTS_REL,
            "audit_sha256": hashes_before[CP13_AUDIT_RESULTS_REL],
            "num_true_sequences": 25,
            "realizations_per_sequence": 3,
            "total_instances": 75,
            "train_instances": 45,
            "train_sequence_groups": 15,
            "held_out_instances": 30,
            "held_out_sequence_groups": 10,
            "split_seed": CP13_SPLIT_SEED,
            "cp01_reference_instance": {"instance_id": "cp13_B_D_r0", "seed": CP13_CANONICAL_SEED, "split": "train"},
            "non_recovered_classical_instances": cp13_audit["gap_and_cost_statistics"]["non_recovered_instances"],
            "held_out_difficulty_limitation": cp13_audit["held_out_split_difficulty_audit"]["interpretation_qualification"],
        },
        "problem_formulation": {
            "objective_formula": "C(i, j) = D[0, i] + D[1, j] + gamma_s * 1(i != j)",
            "num_windows": 2,
            "num_candidate_models": len(lib),
            "candidate_labels": list(lib.labels),
            "switching_penalty_gamma_s": CP13_DEFAULT_SWITCHING_PENALTY,
            "noise_std_sigma": CP13_DEFAULT_NOISE_STD,
            "classical_reference_solver": "CP-02 exact dynamic programming O(L * M^2) verified against exhaustive 5^2 enumeration",
        },
        "encodings_and_mixers": [
            {
                "encoding_name": enc.name,
                "qubits_per_window": enc.qubits_per_window,
                "total_logical_qubits_two_windows": 2 * enc.qubits_per_window,
                "mixer_identifier": mixer_ids[enc.name],
                "mixer_description": (
                    "Binary rank-one Grover-style projector mixer H_M = |s_5><s_5| (NOT Grover amplitude-amplification search)."
                    if enc.name == "binary_grover"
                    else f"First-order even-odd product-formula approximation to path-graph mixer ({enc.name})."
                ),
                "spectral_width_total_delta": float(spectral_widths[enc.name][1]),
                "code_module_reference": f"{build_qaoa_circuit.__module__}.{build_qaoa_circuit.__name__}",
            }
            for enc in enc_objs
        ],
        "central_research_question": (
            "Do the relative performance characteristics of one-hot XY, domain-wall path, and binary Grover-style "
            "rank-one projector mixers remain consistent across different underlying model sequences and noise "
            "realizations, and can their performance differences be explained by circuit resources and noise sensitivity?"
        ),
        "research_hypotheses": [
            {
                "id": "H1",
                "title": "Feasibility preservation (established invariant)",
                "status": "established_implementation_property_verify_only",
                "statement": "Under ideal Statevector evolution, all three mixers restrict amplitude to their 25-state feasible subspace (P_feas = 1.0 up to floating-point precision).",
            },
            {
                "id": "H2",
                "title": "Noisy feasibility separation",
                "status": "testable_primary",
                "statement": "Under the frozen CP-10 ibm_fez noise model at p in {1, 2}, held-out sequence-group-level feasibility probability differs consistently between encodings.",
                "operational_definition": {
                    "primary_estimand": (
                        "Depth-specific paired held-out sequence-group mean feasibility differences "
                        "d_{g,a,b,p} = P_bar_{feas,a,g,p} - P_bar_{feas,b,g,p}, where "
                        "P_bar_{feas,e,g,p} = (1/3) * sum_{r=1}^3 P_{feas,e,g,r,p}. "
                        "Evaluated separately at p=1 and p=2 for all 3 pairs "
                        "(one_hot vs domain_wall, one_hot vs binary_grover, domain_wall vs binary_grover); depths are never pooled."
                    ),
                    "independent_statistical_unit": "true_two_window_sequence_group",
                    "num_held_out_groups_plan_b": 10,
                    "df_paired_t_plan_b": 9,
                    "num_held_out_groups_plan_a": 5,
                    "df_paired_t_plan_a": 4,
                    "tie_tolerance": H2_TIE_TOLERANCE,
                    "win_tie_loss_reporting": "Report strict_wins (d > 1e-12), ties (|d| <= 1e-12), strict_losses (d < -1e-12), and exact group count per depth and pair.",
                    "confidence_intervals": (
                        "Paired group-level 95% Student-t CI (df=4 for Plan A, df=9 for Plan B) and "
                        "group-cluster percentile bootstrap 95% CI (B=2000 resamples retaining complete 3-realization groups, fixed seed=2026142)."
                    ),
                    "multiple_comparisons": (
                        "Holm-Bonferroni step-down correction across the 6 primary pairwise comparisons "
                        "(3 encoding pairs x 2 depths p=1,2), keeping unadjusted effect sizes and CIs visible regardless of adjusted p-values."
                    ),
                    "kendalls_w_secondary_descriptive": {
                        "status": "secondary_descriptive_only_not_primary_h2_measure",
                        "objects_ranked": list(H2_ENCODING_ORDER),
                        "raters": "held_out_sequence_groups (5 raters in Plan A; 10 raters in Plan B)",
                        "ranking_rule": "Within each group, rank the 3 encodings on P_bar_{feas,e,g,p} with higher feasibility receiving better rank (rank 1); ties receive average mid-ranks.",
                        "tie_handling": "Standard tie-corrected Kendall's W within tolerance 1e-12, computed separately at p=1 and p=2.",
                        "uncertainty": "Group-cluster bootstrap 95% CI (B=2000, seed=2026142).",
                        "interpretation_limitation": "Measures agreement among held-out groups about relative encoding ordering; does not independently establish universal superiority.",
                    },
                },
            },
            {
                "id": "H3",
                "title": "Solution quality decoupling from feasibility",
                "status": "testable_primary",
                "statement": "Higher noisy P_feas does not necessarily imply proportionally higher exact-optimum probability P* or lower conditional objective E[C | F] across varying instance landscapes.",
            },
            {
                "id": "H4",
                "title": "Circuit-resource and noise-exposure dependence",
                "status": "testable_exploratory_associational",
                "statement": "Between-encoding differences associate with transpiled physical qubits, CZ count, 2Q depth, and snapshot CZ/readout error exposure; correlations are observational and do not prove causation.",
            },
            {
                "id": "H5",
                "title": "Classical identifiability and optimization difficulty",
                "status": "testable_exploratory",
                "statement": "Classical optimality gap (Delta_gap = C_2 - C*), cost span R_C = C_max - C_min, and feasible-cost spread relate to P* concentration and transferability (including D->E and E->D failure cases).",
            },
            {
                "id": "H6",
                "title": "Grouped out-of-sample parameter transfer",
                "status": "testable_primary",
                "statement": "Normalized parameters learned exclusively on training sequence groups improve E[C | F] and P* over p = 0 uniform baselines when transferred zero-shot to held-out sequence groups (analyzed at sequence-group level).",
                "operational_definition": {
                    "training_objective": "Minimize instance-normalized Statevector expected cost C_tilde = (E[C] - C_min) / R_C via COBYLA over [0, 2*pi]^{2p}.",
                    "instance_restart_selection_order": [
                        "1. Lowest finite final_normalized_cost (comparing within 1e-12)",
                        "2. Highest final_optimal_probability P*",
                        "3. Lowest restart_index",
                    ],
                    "candidate_pool_and_group_balanced_centroid": (
                        "Candidate pool per (encoding, p) contains all training-instance-optimal vectors (15 in Plan A, 45 in Plan B) "
                        "plus one group-balanced Euclidean centroid constructed by averaging the 3 instance vectors within each training group first, "
                        "then averaging those group centroids equally (1/5 in Plan A, 1/15 in Plan B)."
                    ),
                    "group_weighting": "Group-weighted training objective J_train(theta) weights each training sequence group equally (1/G_train), preventing replicate count or single instances such as B->D from dominating.",
                    "policy_tie_break_hierarchy": [
                        "1. Lowest equal-group-weighted training objective J_train (ties declared within tolerance 1e-12)",
                        "2. Highest equal-group-weighted training optimal probability P* (within 1e-12)",
                        "3. Group-balanced centroid strictly prioritized over individual-instance candidates",
                        "4. Lowest source_instance_index",
                    ],
                    "held_out_zero_shot_isolation": "Held-out instances (15 in Plan A, 30 in Plan B) never influence restart selection, centroid computation, candidate scoring, or tie-breaking; selected parameters are frozen prior to zero-shot evaluation.",
                    "p0_comparison_and_evaluation": "Evaluate frozen policy zero-shot on held-out instances via gamma_circuit = gamma_tilde / R_C and beta_circuit = beta_tilde / Delta_total; compare paired group-level differences against the matched encoding p=0 uniform baseline using exact group-level inference (df=4 Plan A, df=9 Plan B).",
                    "plan_b_secondary_oracle_isolation": {
                        "classification": "IN_SAMPLE_ORACLE_DIAGNOSTIC_NOT_GENERALIZATION",
                        "workload": "30 held-out instances x 3 encodings x 2 depths = 180 oracle problems (max 360,000 COBYLA evals; 180 Aer configs; 1,800 Aer runs; 3,686,400 shots).",
                        "influences_primary_policy": False,
                        "influences_primary_zero_shot_evaluation": False,
                        "reporting_requirement": "Must reside in isolated secondary_oracle_diagnostics section and never be mixed with primary zero-shot results or labeled generalization.",
                    },
                },
            },
        ],
        "evaluation_hierarchy": {
            "level_a_ideal": {
                "backend": "qiskit.quantum_info.Statevector (noiseless exact)",
                "optimization_performed_here": True,
                "near_zero_cost_handling": (
                    "Because classical min_cost can be ~1.5e-5 (e.g. A->A, near zero), unscaled approximation ratios "
                    "C/C* are ill-conditioned and MUST NOT be used. Report normalized objective gap "
                    "Delta_norm = (E[C] - C_min) / (C_max - C_min) in [0, 1] and raw optimality gap E[C] - C*."
                ),
            },
            "level_b_frozen_aer": {
                "simulator": "AerSimulator(method='density_matrix', enable_truncation=True)",
                "frozen_calibration_snapshot": EXPECTED_CP10_SNAPSHOT_REL,
                "frozen_calibration_canonical_sha256": EXPECTED_CP10_SNAPSHOT_SHA256,
                "frozen_calibration_file_sha256": hashes_before[EXPECTED_CP10_SNAPSHOT_REL],
                "frozen_noise_model_sha256": EXPECTED_CP10_NOISE_MODEL_SHA256,
                "authoritative_qpy_reference": EXPECTED_CP10_QPY_REL,
                "authoritative_qpy_sha256": EXPECTED_CP10_QPY_SHA256,
                "authoritative_manifest_reference": EXPECTED_CP10_MANIFEST_REL,
                "authoritative_physical_layout": {
                    "source_artifact": EXPECTED_CP10_MANIFEST_REL,
                    "selection_decision": cp10_3_layout_block["selection_decision"],
                    "ordered_10q_prefix": cp10_3_ordered_10q,
                    "encoding_initial_layouts": cp10_3_encoding_layouts,
                },
                "historical_superseded_cp09_layout": {
                    "source_artifact": CP09_RESULTS_REL,
                    "calibration_date_utc": cp09_results["frozen_calibration"]["calibration_last_update_utc"],
                    "ordered_10q_prefix": cp09_historical_10q,
                    "encoding_initial_layouts": cp09_historical_encoding_layouts,
                    "status": "superseded_in_cp10_3_never_mix_without_explicit_label",
                    "reason_superseded": cp10_manifest["supersedes_manifest"]["reason"],
                },
                "transpiler_options": {
                    "optimization_level": 1,
                    "seed_transpiler": 42,
                    "dynamical_decoupling": False,
                    "twirling": False,
                },
                "historical_comparability_warning": (
                    "Do NOT pool CP-09 (2026-12-18 calibration 5f8f49ed..., layout [0,1,2,3,4,16,5,23,6,22], 8192 shots) "
                    "with CP-10.3/11/12 (2026-12-19 calibration b66e897b..., authoritative layout [140,141,142,143,144,145,136,123,124,122], 2048 shots) "
                    "without explicit separation."
                ),
            },
            "level_c_future_qpu": {
                "status": "deferred_future_stage_requires_explicit_manifest_authorization",
                "requires_explicit_user_approval": True,
                "assumes_free_allocation": False,
                "required_manifest_fields": [
                    "backend_name",
                    "fresh_calibration_snapshot_and_sha256",
                    "circuit_ids_and_pub_order",
                    "compiled_qpy_sha256",
                    "shots_per_circuit",
                    "num_jobs_and_mode (SamplerV2 job mode)",
                    "estimated_qpu_seconds_and_max_budget",
                    "verified_account_allocation_timestamp",
                    "retry_policy (zero blind retries)",
                    "expected_result_paths",
                    "explicit_stop_conditions",
                ],
            },
        },
        "train_test_and_transfer_protocol": {
            "frozen_split_counts": {"train_groups": 15, "train_instances": 45, "test_groups": 10, "test_instances": 30},
            "primary_design": "train_group_equal_weight_zero_shot_parameter_transfer",
            "primary_design_steps": [
                "1. Optimize normalized (gamma_tilde, beta_tilde) in Level-A Statevector per training instance (45 instances).",
                "2. Select one frozen shared normalized parameter policy per (encoding, p) minimizing equal-weighted (1/15 per group) mean normalized objective across the 15 training sequence groups (anchoring B->D to 1/15 group weight).",
                "3. Freeze shared normalized angles and apply instance-specific denormalization (gamma_circuit = gamma_tilde / R_C, beta_circuit = beta_tilde / Delta_total) zero-shot to the 10 held-out test groups (30 instances) in Level A and Level B.",
            ],
            "secondary_design": {
                "name": "per_instance_ideal_optimization_oracle_diagnostic",
                "classification": "IN_SAMPLE_ORACLE_DIAGNOSTIC_NOT_GENERALIZATION",
                "applies_to_plan": "Plan_B_Full_Benchmark",
                "influences_primary_policy": False,
                "influences_primary_zero_shot_evaluation": False,
                "description": (
                    "Independent per-instance held-out optimizations (180 problems, max 360,000 COBYLA evals, "
                    "180 Aer circuits, 1,800 Aer runs, 3,686,400 shots) evaluated strictly as isolated upper-bound "
                    "oracle diagnostics in a separate secondary_oracle_diagnostics section; never mixed with primary "
                    "shared-policy results or labeled generalization."
                ),
            },
            "alternatives_considered": [
                "Raw B->D (CP-07) anchor transfer to all 75 instances (secondary comparator baseline).",
                "Pure per-instance optimization across all 75 instances (rejected as primary because it precludes out-of-sample generalization claims).",
                "Joint multi-instance COBYLA directly inside noisy Aer density_matrix (rejected due to shot-noise confounding and ~10^5-10^6 runtime cost).",
            ],
        },
        "qaoa_optimization_config": {
            "recommended_primary_depths": [1, 2],
            "zero_depth_baseline": 0,
            "optimizer": "COBYLA",
            "bounds_normalized": [0.0, float(2.0 * math.pi)],
            "rhobeg": cp07_cfg.rhobeg,
            "tol": cp07_cfg.tol,
            "trotter_steps": cp07_cfg.trotter_steps,
            "restarts_plan_b_baseline": cp07_cfg.num_restarts,
            "max_evaluations_plan_b_baseline": cp07_cfg.max_evaluations,
            "restarts_plan_a_conservative": 4,
            "max_evaluations_plan_a_conservative": 200,
            "seed_policy": "CP-07 B->D retains seed=42; per-instance restart seed = 42 + instance_index * 100 (deterministic, non-overlapping).",
            "cost_normalization": "C_tilde = (<C> - C_min) / R_C where R_C = C_max - C_min over all 25 feasible states; gamma_circuit = gamma_tilde / R_C.",
            "mixer_normalization": "beta_circuit = beta_tilde / Delta_total where Delta_total = L * Delta_local (4*sqrt(3) for one_hot/domain_wall; 2.0 for binary_grover; L=2 windows).",
            "implementation_reference": {
                "module": optimize_qaoa_parameters.__module__,
                "functions": [
                    compute_cost_normalization.__name__,
                    normalize_expected_cost.__name__,
                    mixer_spectral_width.__name__,
                    normalized_to_circuit_angles.__name__,
                    optimize_qaoa_parameters.__name__,
                ],
                "verified_match_cp07": True,
            },
            "failed_restart_handling": "Retain all restarts in JSON (never drop eval-limit hits or non-converged restarts); select minimum best-objective finite restart for downstream evaluation.",
            "optimization_vs_evaluation_separation": "Optimization executes exclusively in noiseless exact Statevector; noisy Aer evaluation runs strictly on frozen final angles with disjoint seed schedule 2000..2009.",
        },
        "evaluation_metrics": {
            "primary_metrics": {
                "feasibility_probability": {"formula": "P_feas = sum_{x in F} P(x)", "zero_feas_handling": "Bounded in [0, 1]."},
                "optimal_solution_probability": {"formula": "P* = sum_{x in argmin_F C(x)} P(x)", "reference": "Exact CP-02 optimum."},
                "conditional_expected_cost": {"formula": "E[C | F] = (sum_{x in F} P(x) C(x)) / P_feas", "zero_feas_handling": "Undefined (NaN/null + flagged failure) if P_feas == 0; never substitute C_max or 0."},
                "full_space_tvd": {"formula": "TVD_full(P, Q) = 0.5 * sum_{x in Omega} |P(x) - Q(x)|", "references": ["Level B vs Level A ideal", "Level C QPU vs Level B baseline"]},
            },
            "secondary_metrics": {
                "runner_up_probability": "P_2 = P(x_2) where x_2 is CP-02 second-best assignment",
                "normalized_expected_cost_gap": "Delta_norm = (E[C | F] - C_min) / R_C (replaces ill-defined C/C* ratio when C* ~ 0)",
                "conditional_feasible_tvd": "TVD_cond(P, Q) = 0.5 * sum_{x in F} |P(x|F) - Q(x|F)| (kept strictly separate from TVD_full)",
                "circuit_resources": ["logical_qubits", "physical_qubits", "1q_gate_count", "cz_gate_count", "circuit_depth", "2q_depth", "calibration_error_exposure_estimate"],
                "classical_identifiability": ["optimality_gap", "cost_span_R_C", "true_sequence_recovered", "cp02_optimal_assignment", "near_optimal_count_within_0_05"],
            },
        },
        "statistical_analysis_plan": {
            "independent_generalization_unit": "true_two_window_sequence_group (N_train=15, N_test=10 in Plan B; N_train=5, N_test=5 in Plan A; 3 realizations nested per group, averaged within group before group-level inference).",
            "pairing_unit": "Same sequence group across encodings (paired differences d_{g,a,b,p}) and matched (instance_id, seed_schedule) across encodings.",
            "confidence_intervals": (
                "Held-out between-encoding contrasts use depth-specific paired group-level Student-t intervals "
                "(df = 4 for Plan A [5 groups]; df = 9 for Plan B [10 groups]) plus nonparametric group-cluster "
                "bootstrap 95% CIs (B=2000 resamples retaining all 3 realizations within each resampled group, fixed seed=2026142); "
                "per-instance shot uncertainty uses Newcombe-Wilson / multinomial bootstrap."
            ),
            "h2_multiplicity_family": (
                "Holm-Bonferroni step-down correction applied across the 6 primary pairwise H2 comparisons "
                "(3 encoding pairs x 2 depths p=1,2), retaining unadjusted effect sizes and CIs."
            ),
            "secondary_kendalls_w": {
                "status": "secondary_descriptive_only",
                "objects_ranked": list(H2_ENCODING_ORDER),
                "raters_unit": "held_out_sequence_groups (5 in Plan A; 10 in Plan B)",
                "higher_feasibility_gets_rank_1": True,
                "tie_handling": "average mid-ranks with standard tie correction (tolerance 1e-12), computed separately at p=1 and p=2",
                "bootstrap_resamples": H2_BOOTSTRAP_RESAMPLES,
                "bootstrap_seed": H2_BOOTSTRAP_SEED,
            },
            "held_out_limitation_preserved": (
                "All test-set reports must explicitly retain that D->E and E->D are absent from the 10 held-out groups; "
                "held-out generalization is conditional on these realized groups rather than difficulty-balanced."
            ),
            "traceability_fields_required": [
                "instance_id",
                "encoding_name",
                "depth_p",
                "optimizer_config",
                "seed",
                "calibration_snapshot_sha256",
                "compiled_circuit_sha256",
                "shot_count",
                "execution_id",
            ],
        },
        "execution_plans": {
            "plan_a_conservative": {
                **plan_a_budget,
                "group_selection": plan_a_selection,
                "train_groups_subset": plan_a_selection["train_groups_subset"],
                "test_groups_subset": plan_a_selection["test_groups_subset"],
                "purpose": "Deterministic salted SHA-256 30-instance smoke subset before full 75-instance Plan B execution.",
            },
            "plan_b_full_benchmark": {
                **plan_b_budget,
                "purpose": "Complete 75-instance (45 train / 30 held-out) ideal and frozen-calibration Aer generalization benchmark including isolated oracle Aer workload.",
            },
        },
        "scientific_limitations": [
            "The CP-13 benchmark dataset is entirely synthetic.",
            "The dataset contains 75 instances across 25 true two-window sequence groups with 3 noise realizations per group.",
            "Only one fixed observation noise level (sigma=0.01) and one fixed switching penalty (gamma_s=0.05) are evaluated.",
            "Held-out inference rests on 10 independent sequence groups in Plan B (df=9) and 5 independent sequence groups in Plan A (df=4).",
            "Held-out findings remain conditional on the fixed CP-13 grouped random split rather than universal across arbitrary splits.",
            "The two classical recovery failure groups (D->E and E->D) appear in CP-13 training and are absent from the held-out partition.",
            "Plan A is a deterministic salted-hash smoke-test subset derived from CP-13, not an independent external dataset.",
            "All Level A and Level B runtime figures are heuristic planning estimates (is_measured_runtime=false), not measured benchmark timings.",
            "Live IBM Quantum allocation and hardware availability remain unverified until a future Level-C authorization step.",
            "No quantum advantage is claimed or established.",
        ],
        "unresolved_design_questions": [
            "Whether cross-instance transfer medoid vs. equal-weighted group centroid converges better at p=2 across heterogeneous cost spans R_C (to be verified on training split only in CP-15).",
            "Actual remaining IBM Quantum Open Plan rolling allocation at the time of future Level-C authorization.",
        ],
        "stop_conditions": [
            "Any modification to CP-01/CP-02 equations, CP-13 arrays/manifest, or CP-09..CP-12.2 historical files.",
            "Optimizing QAOA angles on held-out test instances and claiming held-out parameter generalization.",
            "Comparing encodings with mismatched optimization restart/eval budgets without explicit justification.",
            "Submitting QPU jobs without separate explicit user approval of exact manifest and QPY hashes.",
        ],
        "protected_artifact_hashes": hashes_before,
    }

    if save_json:
        out_path = root / CP14_PROTOCOL_JSON_REL
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(protocol, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    # Verify zero mutation of any prerequisite file
    hashes_after = {rel: _file_sha256(root / rel) for rel in CP14_PROTECTED_RELS}
    assert hashes_after == hashes_before

    return protocol


def validate_cp14_protocol_consistency(
    *,
    repo_root: Path | None = None,
    protocol_json_rel: str = CP14_PROTOCOL_JSON_REL,
    protocol_docs_rel: str = CP14_PROTOCOL_DOCS_REL,
) -> dict[str, Any]:
    """Validate internal consistency across protocol JSON, Markdown doc, CP-10.3/CP-13 manifests, and code."""
    root = repo_root or Path(__file__).resolve().parents[3]
    proto = json.loads((root / protocol_json_rel).read_text(encoding="utf-8"))
    md_text = (root / protocol_docs_rel).read_text(encoding="utf-8")
    manifest = json.loads((root / CP13_MANIFEST_REL).read_text(encoding="utf-8"))
    cp10_manifest = json.loads((root / EXPECTED_CP10_MANIFEST_REL).read_text(encoding="utf-8"))
    cp09_results = json.loads((root / CP09_RESULTS_REL).read_text(encoding="utf-8"))

    # 1. Execution strictly disabled
    exec_st = proto["execution_status"]
    execution_disabled = (
        exec_st["qaoa_optimization_executed"] is False
        and exec_st["aer_benchmark_executed"] is False
        and exec_st["ibm_runtime_accessed"] is False
        and exec_st["qpu_job_submitted"] is False
        and exec_st["quantum_advantage_claimed"] is False
    )

    # 2. Dataset & split checks against live manifest
    ds_ref = proto["dataset_reference"]
    dataset_matches_manifest = (
        ds_ref["manifest_sha256"] == _file_sha256(root / CP13_MANIFEST_REL)
        and ds_ref["arrays_sha256"] == _file_sha256(root / CP13_ARRAYS_REL)
        and ds_ref["total_instances"] == manifest["total_instances"] == 75
        and ds_ref["train_instances"] == 45
        and ds_ref["held_out_instances"] == 30
        and ds_ref["train_sequence_groups"] == 15
        and ds_ref["held_out_sequence_groups"] == 10
        and ds_ref["split_seed"] == manifest["split_config"]["split_seed"] == CP13_SPLIT_SEED
    )

    # 3. Encodings & spectral widths match validated CP-03/07 codebase
    enc_objs = (OneHotEncoding(), DomainWallEncoding(), BinaryGroverEncoding())
    enc_names = [e["encoding_name"] for e in proto["encodings_and_mixers"]]
    encodings_valid = enc_names == ["one_hot", "domain_wall", "binary_grover"] and all(
        math.isclose(
            entry["spectral_width_total_delta"],
            mixer_spectral_width(enc, num_windows=2)[1],
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
        for entry, enc in zip(proto["encodings_and_mixers"], enc_objs)
    )

    # 4. Authoritative CP-10.3 layout vs historical CP-09 layout
    lb = proto["evaluation_hierarchy"]["level_b_frozen_aer"]
    auth_layout = lb["authoritative_physical_layout"]
    hist_layout = lb["historical_superseded_cp09_layout"]
    layout_valid = (
        "physical_layout" not in lb
        and auth_layout["ordered_10q_prefix"] == cp10_manifest["physical_layout"]["ordered_10q_prefix"]
        == [140, 141, 142, 143, 144, 145, 136, 123, 124, 122]
        and auth_layout["encoding_initial_layouts"] == cp10_manifest["physical_layout"]["encoding_initial_layouts"]
        and hist_layout["ordered_10q_prefix"] == cp09_results["physical_subgraph"]["ordered_10q_prefix"]
        == [0, 1, 2, 3, 4, 16, 5, 23, 6, 22]
        and auth_layout["ordered_10q_prefix"] != hist_layout["ordered_10q_prefix"]
    )

    # 5. Plan A deterministic salted SHA-256 subset verification
    recomputed_plan_a = select_plan_a_group_subset(manifest, salt=CP14_2_PLAN_A_HASH_SALT, train_k=5, test_k=5)
    pa = proto["execution_plans"]["plan_a_conservative"]
    plan_a_selection_valid = (
        pa["group_selection"] == recomputed_plan_a
        and pa["train_groups_subset"] == recomputed_plan_a["train_groups_subset"]
        and pa["test_groups_subset"] == recomputed_plan_a["test_groups_subset"]
        and len(pa["train_groups_subset"]) == 5
        and len(pa["test_groups_subset"]) == 5
        and not (set(pa["train_groups_subset"]) & set(pa["test_groups_subset"]))
        and recomputed_plan_a["train_instance_count"] == 15
        and recomputed_plan_a["test_instance_count"] == 15
    )

    # 6. Operationalized H2, Kendall's W orientation, H6, oracle isolation & CP-07 normalization checks
    hyps = {h["id"]: h for h in proto["research_hypotheses"]}
    h2_op = hyps["H2"]["operational_definition"]
    kw = h2_op["kendalls_w_secondary_descriptive"]
    h6_op = hyps["H6"]["operational_definition"]
    oracle_iso = h6_op["plan_b_secondary_oracle_isolation"]
    stat_plan = proto["statistical_analysis_plan"]
    hypotheses_operationalized = (
        h2_op["independent_statistical_unit"] == "true_two_window_sequence_group"
        and h2_op["df_paired_t_plan_a"] == 4
        and h2_op["df_paired_t_plan_b"] == 9
        and h2_op["tie_tolerance"] == 1e-12
        and "6 primary pairwise comparisons" in h2_op["multiple_comparisons"]
        and kw["status"] == "secondary_descriptive_only_not_primary_h2_measure"
        and kw["objects_ranked"] == list(H2_ENCODING_ORDER)
        and stat_plan["secondary_kendalls_w"]["higher_feasibility_gets_rank_1"] is True
        and "1/G_train" in h6_op["group_weighting"]
        and len(h6_op["policy_tie_break_hierarchy"]) == 4
        and oracle_iso["classification"] == "IN_SAMPLE_ORACLE_DIAGNOSTIC_NOT_GENERALIZATION"
        and oracle_iso["influences_primary_policy"] is False
        and oracle_iso["influences_primary_zero_shot_evaluation"] is False
        and proto["train_test_and_transfer_protocol"]["secondary_design"]["influences_primary_policy"] is False
        and proto["qaoa_optimization_config"]["implementation_reference"]["verified_match_cp07"] is True
    )

    # 7. Unit-separated Plan A & Plan B reconciled budget verification (including H6 candidate scoring)
    pb = proto["execution_plans"]["plan_b_full_benchmark"]

    def _h6_scoring_valid(plan: Mapping[str, Any], exp_train: int, exp_prim_opt: int) -> bool:
        if "h6_candidate_scoring_evaluations" not in plan:
            return False
        h6b = plan["h6_candidate_scoring_evaluations"]
        exp_cands = exp_train + 1
        exp_pairs = 3 * 2
        exp_evals = exp_cands * exp_train * exp_pairs
        scored = h6b.get("candidate_instance_scoring_evaluations")
        # Explicitly reject conflation with 270 / 675 final zero-shot circuit configurations
        if scored in (270, 675):
            return False
        return (
            h6b.get("training_instances") == exp_train
            and h6b.get("candidates_per_encoding_depth_pair") == exp_cands
            and h6b.get("encoding_depth_pairs") == exp_pairs
            and h6b.get("evaluations_per_encoding_depth_pair") == exp_cands * exp_train
            and scored == exp_evals
            and h6b.get("aggregate_primary_statevector_objective_evaluations") == exp_prim_opt + exp_evals
            and h6b.get("includes_secondary_held_out_oracle") is False
        )

    plan_a_consistent = (
        pa["instances"]["total"] == 30
        and pa["instances"]["train"] == 15
        and pa["instances"]["test"] == 15
        and pa["instances"]["train_sequence_groups"] == 5
        and pa["instances"]["test_sequence_groups"] == 5
        and pa["optimizer_objective_evaluations"]["evaluation_count_semantics"] == "maximum_permitted_evaluations_not_actual_measured"
        and pa["optimizer_objective_evaluations"]["primary_train_optimization_problems"] == 15 * 3 * 2 == 90
        and pa["optimizer_objective_evaluations"]["primary_train_restarts"] == 90 * 4 == 360
        and pa["optimizer_objective_evaluations"]["primary_train_max_evaluations"] == 360 * 200 == 72000
        and pa["optimizer_objective_evaluations"]["secondary_test_oracle_max_evaluations"] == 0
        and pa["optimizer_objective_evaluations"]["total_max_optimizer_evaluations"] == 72000
        and _h6_scoring_valid(pa, exp_train=15, exp_prim_opt=72000)
        and pa["unique_circuit_configurations"]["includes_p0_p1_p2"] is True
        and pa["unique_circuit_configurations"]["primary_circuit_configurations"] == 30 * 3 * 3 == 270
        and pa["unique_circuit_configurations"]["additional_oracle_circuit_configurations"] == 0
        and pa["unique_circuit_configurations"]["total_circuit_configurations"] == 270
        and pa["aer_simulation_runs"]["primary_aer_runs"] == 270 * 5 == 1350
        and pa["aer_simulation_runs"]["additional_oracle_aer_runs"] == 0
        and pa["aer_simulation_runs"]["total_aer_runs"] == 1350
        and pa["shots"]["primary_measurement_shots"] == 1350 * 2048 == 2764800
        and pa["shots"]["additional_oracle_measurement_shots"] == 0
        and pa["shots"]["total_measurement_shots"] == 2764800
        and math.isclose(pa["estimated_serial_execution_time"]["level_a_primary_optimizer_minutes"], 14.40, abs_tol=1e-9)
        and math.isclose(pa["estimated_serial_execution_time"]["level_a_h6_candidate_scoring_seconds"], 17.28, abs_tol=1e-9)
        and math.isclose(pa["estimated_serial_execution_time"]["level_a_h6_candidate_scoring_minutes"], 0.288, abs_tol=1e-9)
        and math.isclose(pa["estimated_serial_execution_time"]["level_a_primary_policy_eval_minutes"], 0.054, abs_tol=1e-9)
        and math.isclose(pa["estimated_serial_execution_time"]["level_b_aer_total_hours"], 3.00, abs_tol=1e-9)
        and pa["estimated_serial_execution_time"]["is_measured_runtime"] is False
        and pa["potential_qpu_circuit_submissions"]["authorized_in_cp14"] is False
    )
    plan_b_consistent = (
        pb["instances"]["total"] == 75
        and pb["instances"]["train"] == 45
        and pb["instances"]["test"] == 30
        and pb["instances"]["train_sequence_groups"] == 15
        and pb["instances"]["test_sequence_groups"] == 10
        and pb["optimizer_objective_evaluations"]["evaluation_count_semantics"] == "maximum_permitted_evaluations_not_actual_measured"
        and pb["optimizer_objective_evaluations"]["primary_train_optimization_problems"] == 45 * 3 * 2 == 270
        and pb["optimizer_objective_evaluations"]["primary_train_restarts"] == 270 * 8 == 2160
        and pb["optimizer_objective_evaluations"]["primary_train_max_evaluations"] == 2160 * 250 == 540000
        and pb["optimizer_objective_evaluations"]["secondary_test_oracle_problems"] == 30 * 3 * 2 == 180
        and pb["optimizer_objective_evaluations"]["secondary_test_oracle_restarts"] == 180 * 8 == 1440
        and pb["optimizer_objective_evaluations"]["secondary_test_oracle_max_evaluations"] == 1440 * 250 == 360000
        and pb["optimizer_objective_evaluations"]["total_max_optimizer_evaluations"] == 540000 + 360000 == 900000
        and _h6_scoring_valid(pb, exp_train=45, exp_prim_opt=540000)
        and pb["unique_circuit_configurations"]["includes_p0_p1_p2"] is True
        and pb["unique_circuit_configurations"]["primary_circuit_configurations"] == 75 * 3 * 3 == 675
        and pb["unique_circuit_configurations"]["additional_oracle_circuit_configurations"] == 180
        and pb["unique_circuit_configurations"]["total_circuit_configurations"] == 675 + 180 == 855
        and pb["aer_simulation_runs"]["primary_aer_runs"] == 675 * 10 == 6750
        and pb["aer_simulation_runs"]["additional_oracle_aer_runs"] == 180 * 10 == 1800
        and pb["aer_simulation_runs"]["total_aer_runs"] == 6750 + 1800 == 8550
        and pb["shots"]["primary_measurement_shots"] == 6750 * 2048 == 13824000
        and pb["shots"]["additional_oracle_measurement_shots"] == 1800 * 2048 == 3686400
        and pb["shots"]["total_measurement_shots"] == 13824000 + 3686400 == 17510400
        and math.isclose(pb["estimated_serial_execution_time"]["level_a_primary_optimizer_minutes"], 108.00, abs_tol=1e-9)
        and math.isclose(pb["estimated_serial_execution_time"]["level_a_secondary_oracle_minutes"], 72.00, abs_tol=1e-9)
        and math.isclose(pb["estimated_serial_execution_time"]["level_a_h6_candidate_scoring_seconds"], 149.04, abs_tol=1e-9)
        and math.isclose(pb["estimated_serial_execution_time"]["level_a_h6_candidate_scoring_minutes"], 2.484, abs_tol=1e-9)
        and math.isclose(pb["estimated_serial_execution_time"]["level_a_primary_policy_eval_minutes"], 0.135, abs_tol=1e-9)
        and math.isclose(pb["estimated_serial_execution_time"]["level_b_aer_total_hours"], 19.00, abs_tol=1e-9)
        and pb["estimated_serial_execution_time"]["is_measured_runtime"] is False
        and pb["potential_qpu_circuit_submissions"]["authorized_in_cp14"] is False
    )

    # 8. Markdown agreement across hashes, layouts, Plan A selection, H2/Kendall/H6, reconciled budgets & limits
    md_required_tokens = (
        EXPECTED_CP13_ARRAYS_SHA256,
        EXPECTED_CP13_MANIFEST_SHA256,
        EXPECTED_CP10_SNAPSHOT_SHA256,
        EXPECTED_CP10_NOISE_MODEL_SHA256,
        "[140, 141, 142, 143, 144, 145, 136, 123, 124, 122]",
        "[0, 1, 2, 3, 4, 16, 5, 23, 6, 22]",
        CP14_2_PLAN_A_HASH_SALT,
        *recomputed_plan_a["train_groups_subset"],
        *recomputed_plan_a["test_groups_subset"],
        "df = 4",
        "df = 9",
        "2026142",
        "Holm",
        "Kendall",
        "72,000",
        "540,000",
        "360,000",
        "900,000",
        "1,440",
        "12,420",
        "73,440",
        "552,420",
        "17.28 s",
        "0.288 min",
        "149.04 s",
        "2.484 min",
        "270",
        "675",
        "180",
        "855",
        "1,350",
        "6,750",
        "1,800",
        "8,550",
        "2,764,800",
        "13,824,000",
        "3,686,400",
        "17,510,400",
        "19.00 hr",
        "14.40 min",
        "108.00 min",
        "72.00 min",
        "COBYLA",
        "rhobeg = 0.5",
        "tol = 1e-4",
        "D->E",
        "E->D",
    )
    md_agreement = (
        all(tok in md_text for tok in md_required_tokens)
        and "sequence group" in md_text.lower()
        and "no quantum advantage" in md_text.lower()
        and "is_measured_runtime = false" in md_text.lower()
        and "900,675" not in md_text
        and "72,270" not in md_text
    )

    # 9. Historical artifact immutability
    hashes_ok = all(
        _file_sha256(root / rel) == exp for rel, exp in proto["protected_artifact_hashes"].items()
    )

    checks = {
        "execution_disabled": execution_disabled,
        "dataset_matches_manifest": dataset_matches_manifest,
        "encodings_valid": encodings_valid,
        "layout_canonical_and_separated": layout_valid,
        "plan_a_hash_selection_verified": plan_a_selection_valid,
        "hypotheses_and_cp07_verified": hypotheses_operationalized,
        "plan_a_budget_consistent": plan_a_consistent,
        "plan_b_budget_consistent": plan_b_consistent,
        "markdown_matches_protocol_json": md_agreement,
        "protected_hashes_preserved": hashes_ok,
    }
    if not all(checks.values()):
        raise RuntimeError(f"CP-14.3 protocol consistency audit failed: {checks}")
    return checks

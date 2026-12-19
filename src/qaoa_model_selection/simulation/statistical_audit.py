"""CP-11.1 statistical audit and estimand-consistent uncertainty analysis.

Independently audits and corrects the CP-11 distribution distances and uncertainty
quantification from the immutable CP-10 hardware artifacts and stored CP-11
simulation distributions without re-running hardware, retrieving live calibrations,
or overwriting original CP-11 JSON records.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import norm, t as student_t

from qaoa_model_selection.dynamics import generate_switching_duffing_benchmark
from qaoa_model_selection.encodings import (
    BinaryGroverEncoding,
    DomainWallEncoding,
    OneHotEncoding,
)
from qaoa_model_selection.encodings.base import BaseDiscreteEncoding
from qaoa_model_selection.optimisation import solve_exhaustive
from qaoa_model_selection.optimisation.objective import evaluate_objective
from qaoa_model_selection.simulation.hardware_pilot import _binomial_wilson_95
from qaoa_model_selection.simulation.matched_validation import (
    EXPECTED_CIRCUIT_ORDER,
    EXPECTED_CP10_HW_RESULTS_REL,
    EXPECTED_CP10_MANIFEST_REL,
    EXPECTED_CP10_MANIFEST_SHA256,
    EXPECTED_CP10_NOISE_MODEL_SHA256,
    EXPECTED_CP10_QPY_REL,
    EXPECTED_CP10_QPY_SHA256,
    EXPECTED_CP10_RECEIPT_REL,
    EXPECTED_CP10_SNAPSHOT_REL,
    EXPECTED_CP10_SNAPSHOT_SHA256,
    compute_conditional_feasible_tvd,
    compute_full_bitstring_tvd,
    compute_partitioned_tvd,
    load_and_verify_cp10_artifacts,
)
from qaoa_model_selection.simulation.noisy_benchmark import decode_bitstring_to_labels

CP11_1_SCHEMA_VERSION = "1.0.0"
CP11_RESULTS_REL_PATH = "results/cp11_matched_calibration_validation.json"
CP09_RESULTS_REL_PATH = "results/cp09_noisy_qaoa.json"
CP09_DOCS_REL_PATH = "docs/cp09_noisy_qaoa.md"
CP11_1_BOOTSTRAP_RESAMPLES = 4000
CP11_1_BOOTSTRAP_SEED = 20261219


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _validate_probability_distribution(
    dist: Mapping[str, float],
    name: str,
    *,
    atol: float = 1e-10,
) -> float:
    total = 0.0
    for key, val in dist.items():
        v = float(val)
        if not math.isfinite(v) or v < -atol:
            raise ValueError(f"Invalid probability value {v!r} for {name}[{key!r}].")
        total += v
    if abs(total - 1.0) > atol:
        raise ValueError(f"Probability distribution {name} sums to {total:.12f} != 1.0.")
    return total


def compute_full_tvd_with_decomposition(
    p_ideal: Mapping[str, float],
    q_empirical: Mapping[str, float],
    feasible_keys: set[str] | frozenset[str],
    *,
    atol: float = 1e-10,
) -> dict[str, Any]:
    """Compute exact full-outcome TVD(P_ideal, Q) and verify the invalid-mass identity.

    When ``P_ideal`` has zero mass on all bitstrings outside ``feasible_keys``:
        TVD(P_ideal, Q) = Q(Invalid) + sum_{x in F} max(0, Q(x) - P_ideal(x)) >= Q(Invalid).
    """
    _validate_probability_distribution(p_ideal, "p_ideal", atol=atol)
    _validate_probability_distribution(q_empirical, "q_empirical", atol=atol)

    ideal_invalid = sum(float(v) for k, v in p_ideal.items() if k not in feasible_keys)
    if ideal_invalid > atol:
        raise ValueError(
            f"Ideal distribution has non-zero invalid probability {ideal_invalid:.3e}."
        )

    all_keys = set(p_ideal.keys()) | set(q_empirical.keys())
    tvd_full = 0.5 * sum(
        abs(float(p_ideal.get(k, 0.0)) - float(q_empirical.get(k, 0.0))) for k in all_keys
    )
    q_invalid = sum(float(v) for k, v in q_empirical.items() if k not in feasible_keys)
    excess_terms = [
        float(q_empirical.get(k, 0.0)) - float(p_ideal.get(k, 0.0))
        for k in feasible_keys
        if float(q_empirical.get(k, 0.0)) > float(p_ideal.get(k, 0.0))
    ]
    feasible_excess = float(sum(excess_terms))

    if tvd_full < q_invalid - 1e-12:
        raise AssertionError(
            f"TVD lower bound violated: tvd_full={tvd_full:.12f} < invalid_prob={q_invalid:.12f}."
        )
    if abs(tvd_full - (q_invalid + feasible_excess)) > 1e-11:
        raise AssertionError(
            f"TVD decomposition identity failed: {tvd_full:.12f} != {q_invalid + feasible_excess:.12f}."
        )

    return {
        "tvd_full": float(tvd_full),
        "q_invalid_probability": float(q_invalid),
        "feasible_excess_above_ideal": feasible_excess,
        "num_feasible_states_above_ideal": len(excess_terms),
        "strictly_exceeds_invalid_mass": bool(feasible_excess > 1e-12),
    }


def newcombe_wilson_diff_ci95(
    k1: int,
    n1: int,
    k2: int,
    n2: int,
) -> dict[str, float]:
    """Compute Newcombe (Method 10) 95% confidence interval for ``p1 - p2``."""
    if n1 <= 0 or n2 <= 0:
        raise ValueError(f"Sample sizes must be positive, got n1={n1}, n2={n2}.")
    p1 = float(k1) / float(n1)
    p2 = float(k2) / float(n2)
    l1, u1, se1 = _binomial_wilson_95(p1, n1)
    l2, u2, se2 = _binomial_wilson_95(p2, n2)
    diff = p1 - p2
    ci_low = max(-1.0, diff - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2))
    ci_high = min(1.0, diff + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2))
    return {
        "p1": p1,
        "p2": p2,
        "diff": diff,
        "se1": se1,
        "se2": se2,
        "combined_se": math.hypot(se1, se2),
        "wilson_ci95_p1": [l1, u1],
        "wilson_ci95_p2": [l2, u2],
        "newcombe_ci95_low": ci_low,
        "newcombe_ci95_high": ci_high,
    }


def _recompute_counts_and_cost_stats(
    counts: Mapping[str, int],
    encoding: BaseDiscreteEncoding,
    cost_matrix: np.ndarray,
    switching_penalty: float,
    classical_min_cost: float,
    optimal_labels: tuple[str, ...],
    runner_up_labels: tuple[str, ...],
    *,
    num_windows: int = 2,
) -> dict[str, Any]:
    total_shots = int(sum(int(v) for v in counts.values()))
    if total_shots <= 0:
        raise ValueError(f"Shot counts must be positive, got {total_shots}.")

    all_feasible_seqs = tuple(
        (a, b) for a in encoding.candidate_labels for b in encoding.candidate_labels
    )
    feasible_counts: dict[tuple[str, ...], int] = {seq: 0 for seq in all_feasible_seqs}
    invalid_shots = 0
    raw_probs: dict[str, float] = {}

    for bs_raw, cnt_raw in sorted(counts.items()):
        c_int = int(cnt_raw)
        if c_int < 0:
            raise ValueError(f"Negative count {c_int} for bitstring {bs_raw!r}.")
        if c_int == 0:
            continue
        bs = str(bs_raw).replace(" ", "")
        raw_probs[bs] = float(c_int) / float(total_shots)
        decoded = decode_bitstring_to_labels(bs, encoding, num_windows=num_windows)
        if decoded is None:
            invalid_shots += c_int
        else:
            feasible_counts[decoded] += c_int

    _validate_probability_distribution(raw_probs, "empirical_raw_probs")
    feasible_shots = total_shots - invalid_shots
    p_feas = float(feasible_shots) / float(total_shots)
    p_inv = float(invalid_shots) / float(total_shots)
    p_opt = float(feasible_counts[optimal_labels]) / float(total_shots)
    p_run = float(feasible_counts[runner_up_labels]) / float(total_shots)

    label_to_idx = {lbl: idx for idx, lbl in enumerate(encoding.candidate_labels)}
    uncond_probs = {
        "|".join(seq): float(cnt) / float(total_shots) for seq, cnt in sorted(feasible_counts.items())
    }
    if feasible_shots > 0:
        cond_probs = {
            "|".join(seq): float(cnt) / float(feasible_shots)
            for seq, cnt in sorted(feasible_counts.items())
        }
        seq_costs = {
            "|".join(seq): float(
                evaluate_objective(
                    cost_matrix,
                    assignment=tuple(label_to_idx[lbl] for lbl in seq),
                    switching_penalty=switching_penalty,
                    candidate_labels=encoding.candidate_labels,
                ).total_cost
            )
            for seq in all_feasible_seqs
        }
        cond_mean = sum(cond_probs[k] * seq_costs[k] for k in cond_probs)
        cond_var = sum(cond_probs[k] * ((seq_costs[k] - cond_mean) ** 2) for k in cond_probs)
        cond_se = math.sqrt(max(0.0, cond_var) / float(feasible_shots)) if feasible_shots > 1 else float("nan")
        cond_gap = cond_mean - classical_min_cost
    else:
        cond_probs = {"|".join(seq): 0.0 for seq in all_feasible_seqs}
        cond_mean = float("nan")
        cond_se = float("nan")
        cond_gap = float("nan")

    return {
        "total_shots": total_shots,
        "feasible_shots": feasible_shots,
        "invalid_shots": invalid_shots,
        "optimal_shots": feasible_counts[optimal_labels],
        "runner_up_shots": feasible_counts[runner_up_labels],
        "feasible_probability": p_feas,
        "invalid_probability": p_inv,
        "optimal_probability": p_opt,
        "runner_up_probability": p_run,
        "conditional_expected_cost": float(cond_mean),
        "conditional_expected_cost_se": float(cond_se),
        "conditional_optimality_gap": float(cond_gap),
        "raw_probabilities": raw_probs,
        "unconditional_feasible_probabilities": uncond_probs,
        "conditional_feasible_probabilities": cond_probs,
    }


def _summarize_bootstrap_estimator(
    point_estimate: float,
    samples: np.ndarray,
    *,
    clip_unit_interval: bool = False,
) -> dict[str, Any]:
    """Summarize a bootstrap distribution consistently with ``point_estimate``.

    Reports both:
    - ``ci95_centered_percentile``: percentile fluctuations around the bootstrap mean
      re-centered strictly onto ``point_estimate`` (so ``point_estimate`` and its interval
      refer to the same empirical estimand even when L1 finite-sample bias is present), and
    - ``ci95_normal``: ``point_estimate +/- 1.96 * bootstrap_se``.
    - ``bootstrap_raw_percentile_95`` and ``finite_sample_bootstrap_bias`` are reported
      explicitly as diagnostic quantities of the resample distribution.
    """
    finite = samples[np.isfinite(samples)]
    boot_mean = float(np.mean(finite))
    boot_se = float(np.std(finite, ddof=1))
    bias = boot_mean - float(point_estimate)
    q_lo, q_hi = float(np.percentile(finite, 2.5)), float(np.percentile(finite, 97.5))

    centered_lo = float(point_estimate) - (boot_mean - q_lo)
    centered_hi = float(point_estimate) + (q_hi - boot_mean)
    z95 = 1.959963984540054
    norm_lo = float(point_estimate) - z95 * boot_se
    norm_hi = float(point_estimate) + z95 * boot_se
    debiased_est = float(point_estimate) - bias

    if clip_unit_interval:
        centered_lo = max(0.0, centered_lo)
        centered_hi = min(1.0, centered_hi)
        norm_lo = max(0.0, norm_lo)
        norm_hi = min(1.0, norm_hi)
        debiased_est = max(0.0, min(1.0, debiased_est))

    return {
        "point_estimate": float(point_estimate),
        "bootstrap_mean": boot_mean,
        "bootstrap_se": boot_se,
        "finite_sample_bootstrap_bias": bias,
        "bias_adjusted_point_estimate": debiased_est,
        "ci95_centered_percentile": [float(centered_lo), float(centered_hi)],
        "ci95_normal": [float(norm_lo), float(norm_hi)],
        "bootstrap_raw_percentile_95": [q_lo, q_hi],
        "point_estimate_inside_centered_ci95": bool(centered_lo <= point_estimate <= centered_hi),
        "point_estimate_inside_normal_ci95": bool(norm_lo <= point_estimate <= norm_hi),
    }


def run_two_sample_multinomial_bootstrap(
    *,
    aer_pooled_counts: Mapping[str, int],
    qpu_counts: Mapping[str, int],
    ideal_bitstring_probs: Mapping[str, float],
    ideal_feasible_dist: Mapping[str, float],
    encoding: BaseDiscreteEncoding,
    cost_matrix: np.ndarray,
    switching_penalty: float,
    optimal_key: str,
    runner_up_key: str,
    n_resamples: int = CP11_1_BOOTSTRAP_RESAMPLES,
    seed: int = CP11_1_BOOTSTRAP_SEED,
    num_windows: int = 2,
) -> dict[str, Any]:
    """Perform independent two-sample multinomial bootstrap for Aer-pooled and QPU statistics."""
    aer_clean = {str(k).replace(" ", ""): int(v) for k, v in aer_pooled_counts.items() if int(v) > 0}
    qpu_clean = {str(k).replace(" ", ""): int(v) for k, v in qpu_counts.items() if int(v) > 0}
    all_keys = sorted(set(ideal_bitstring_probs.keys()) | set(aer_clean.keys()) | set(qpu_clean.keys()))

    aer_vec = np.array([aer_clean.get(k, 0) for k in all_keys], dtype=np.int64)
    qpu_vec = np.array([qpu_clean.get(k, 0) for k in all_keys], dtype=np.int64)
    id_vec = np.array([float(ideal_bitstring_probs.get(k, 0.0)) for k in all_keys], dtype=np.float64)

    n_aer = int(np.sum(aer_vec))
    n_qpu = int(np.sum(qpu_vec))
    if n_aer <= 0 or n_qpu <= 0:
        raise ValueError(f"Both Aer and QPU counts must be positive, got {n_aer}, {n_qpu}.")

    p_aer = aer_vec / float(n_aer)
    p_qpu = qpu_vec / float(n_qpu)

    feasible_keys_sorted = tuple(sorted(ideal_feasible_dist.keys()))
    f_idx_map = {k: i for i, k in enumerate(feasible_keys_sorted)}
    n_feas_labels = len(feasible_keys_sorted)

    label_to_idx = {lbl: idx for idx, lbl in enumerate(encoding.candidate_labels)}
    f_cost_vec = np.zeros(n_feas_labels, dtype=np.float64)
    for k, f_i in f_idx_map.items():
        seq = tuple(k.split("|"))
        assign = tuple(label_to_idx[lbl] for lbl in seq)
        f_cost_vec[f_i] = float(
            evaluate_objective(
                cost_matrix,
                assignment=assign,
                switching_penalty=switching_penalty,
                candidate_labels=encoding.candidate_labels,
            ).total_cost
        )
    id_feas_vec = np.array([float(ideal_feasible_dist[k]) for k in feasible_keys_sorted], dtype=np.float64)

    key_to_fidx = np.full(len(all_keys), -1, dtype=np.int64)
    for j, bs in enumerate(all_keys):
        lbls = decode_bitstring_to_labels(bs, encoding, num_windows=num_windows)
        if lbls is not None:
            key_to_fidx[j] = f_idx_map["|".join(lbls)]

    opt_fidx = f_idx_map[optimal_key]
    run_fidx = f_idx_map[runner_up_key]
    is_feas_mask = key_to_fidx >= 0

    # Matrix M (n_keys x n_feas_labels) maps bitstring probabilities to 25-state feasible probs.
    map_mat = np.zeros((len(all_keys), n_feas_labels), dtype=np.float64)
    for j, fi in enumerate(key_to_fidx):
        if fi >= 0:
            map_mat[j, fi] = 1.0

    # Point estimates on empirical vectors
    pt_tvd_id_aer = float(0.5 * np.sum(np.abs(id_vec - p_aer)))
    pt_tvd_id_qpu = float(0.5 * np.sum(np.abs(id_vec - p_qpu)))
    pt_tvd_aer_qpu = float(0.5 * np.sum(np.abs(p_aer - p_qpu)))

    p_aer_feas_vec = p_aer @ map_mat
    p_qpu_feas_vec = p_qpu @ map_mat
    pt_aer_feas = float(np.sum(p_aer_feas_vec))
    pt_qpu_feas = float(np.sum(p_qpu_feas_vec))
    pt_aer_cond = p_aer_feas_vec / pt_aer_feas
    pt_qpu_cond = p_qpu_feas_vec / pt_qpu_feas

    pt_tvd_cond_id_aer = float(0.5 * np.sum(np.abs(id_feas_vec - pt_aer_cond)))
    pt_tvd_cond_id_qpu = float(0.5 * np.sum(np.abs(id_feas_vec - pt_qpu_cond)))
    pt_tvd_cond_aer_qpu = float(0.5 * np.sum(np.abs(pt_aer_cond - pt_qpu_cond)))

    pt_aer_cost = float(pt_aer_cond @ f_cost_vec)
    pt_qpu_cost = float(pt_qpu_cond @ f_cost_vec)
    pt_diff_feas = pt_qpu_feas - pt_aer_feas
    pt_diff_opt = float(p_qpu_feas_vec[opt_fidx] - p_aer_feas_vec[opt_fidx])
    pt_diff_run = float(p_qpu_feas_vec[run_fidx] - p_aer_feas_vec[run_fidx])
    pt_diff_cost = pt_qpu_cost - pt_aer_cost

    # Independent resamples
    rng = np.random.default_rng(seed)
    aer_draws = rng.multinomial(n_aer, p_aer, size=n_resamples) / float(n_aer)
    qpu_draws = rng.multinomial(n_qpu, p_qpu, size=n_resamples) / float(n_qpu)

    t_id_aer = 0.5 * np.sum(np.abs(id_vec[None, :] - aer_draws), axis=1)
    t_id_qpu = 0.5 * np.sum(np.abs(id_vec[None, :] - qpu_draws), axis=1)
    t_aer_qpu = 0.5 * np.sum(np.abs(aer_draws - qpu_draws), axis=1)

    aer_f_draws = aer_draws @ map_mat
    qpu_f_draws = qpu_draws @ map_mat
    aer_feas_sum = np.sum(aer_draws[:, is_feas_mask], axis=1)
    qpu_feas_sum = np.sum(qpu_draws[:, is_feas_mask], axis=1)

    aer_cond_draws = aer_f_draws / aer_feas_sum[:, None]
    qpu_cond_draws = qpu_f_draws / qpu_feas_sum[:, None]

    t_cond_id_aer = 0.5 * np.sum(np.abs(id_feas_vec[None, :] - aer_cond_draws), axis=1)
    t_cond_id_qpu = 0.5 * np.sum(np.abs(id_feas_vec[None, :] - qpu_cond_draws), axis=1)
    t_cond_aer_qpu = 0.5 * np.sum(np.abs(aer_cond_draws - qpu_cond_draws), axis=1)

    aer_cost_draws = aer_cond_draws @ f_cost_vec
    qpu_cost_draws = qpu_cond_draws @ f_cost_vec

    diff_feas_draws = qpu_feas_sum - aer_feas_sum
    diff_opt_draws = qpu_f_draws[:, opt_fidx] - aer_f_draws[:, opt_fidx]
    diff_run_draws = qpu_f_draws[:, run_fidx] - aer_f_draws[:, run_fidx]
    diff_cost_draws = qpu_cost_draws - aer_cost_draws

    return {
        "method": "independent_two_sample_multinomial_bootstrap",
        "n_resamples": int(n_resamples),
        "bootstrap_seed": int(seed),
        "n_aer_pooled": n_aer,
        "n_qpu": n_qpu,
        "tvd_full": {
            "ideal_vs_aer_pooled": _summarize_bootstrap_estimator(
                pt_tvd_id_aer, t_id_aer, clip_unit_interval=True
            ),
            "ideal_vs_qpu": _summarize_bootstrap_estimator(
                pt_tvd_id_qpu, t_id_qpu, clip_unit_interval=True
            ),
            "aer_pooled_vs_qpu": _summarize_bootstrap_estimator(
                pt_tvd_aer_qpu, t_aer_qpu, clip_unit_interval=True
            ),
        },
        "tvd_conditional_feasible": {
            "ideal_vs_aer_pooled": _summarize_bootstrap_estimator(
                pt_tvd_cond_id_aer, t_cond_id_aer, clip_unit_interval=True
            ),
            "ideal_vs_qpu": _summarize_bootstrap_estimator(
                pt_tvd_cond_id_qpu, t_cond_id_qpu, clip_unit_interval=True
            ),
            "aer_pooled_vs_qpu": _summarize_bootstrap_estimator(
                pt_tvd_cond_aer_qpu, t_cond_aer_qpu, clip_unit_interval=True
            ),
        },
        "qpu_conditional_expected_cost": _summarize_bootstrap_estimator(
            pt_qpu_cost, qpu_cost_draws, clip_unit_interval=False
        ),
        "aer_conditional_expected_cost": _summarize_bootstrap_estimator(
            pt_aer_cost, aer_cost_draws, clip_unit_interval=False
        ),
        "qpu_minus_aer_differences": {
            "feasible_probability": _summarize_bootstrap_estimator(
                pt_diff_feas, diff_feas_draws, clip_unit_interval=False
            ),
            "optimal_probability": _summarize_bootstrap_estimator(
                pt_diff_opt, diff_opt_draws, clip_unit_interval=False
            ),
            "runner_up_probability": _summarize_bootstrap_estimator(
                pt_diff_run, diff_run_draws, clip_unit_interval=False
            ),
            "conditional_expected_cost": _summarize_bootstrap_estimator(
                pt_diff_cost, diff_cost_draws, clip_unit_interval=False
            ),
        },
    }


def run_cp11_1_statistical_audit(
    *,
    repo_root: Path | None = None,
    bootstrap_resamples: int = CP11_1_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = CP11_1_BOOTSTRAP_SEED,
    output_json_rel: str | None = "results/cp11_1_statistical_audit.json",
) -> dict[str, Any]:
    """Run the offline CP-11.1 statistical audit on stored CP-10 and CP-11 records."""
    root = repo_root or Path(__file__).resolve().parents[3]

    # 1. Verify immutable CP-10 & CP-09 artifacts before reading.
    cp10 = load_and_verify_cp10_artifacts(repo_root=root)
    cp11_path = root / CP11_RESULTS_REL_PATH
    cp09_json_path = root / CP09_RESULTS_REL_PATH
    cp09_doc_path = root / CP09_DOCS_REL_PATH
    if not cp11_path.exists():
        raise FileNotFoundError(f"Original CP-11 result JSON missing: {cp11_path}")

    cp11_orig = json.loads(cp11_path.read_text(encoding="utf-8"))
    snapshot_path = root / EXPECTED_CP10_SNAPSHOT_REL

    immutable_hashes = {
        "cp10_snapshot_file_sha256": _file_sha256(snapshot_path),
        "cp10_snapshot_canonical_sha256": EXPECTED_CP10_SNAPSHOT_SHA256,
        "cp10_manifest_canonical_sha256": EXPECTED_CP10_MANIFEST_SHA256,
        "cp10_qpy_file_sha256": cp10.qpy_file_sha256,
        "cp10_hardware_results_file_sha256": cp10.hardware_file_sha256,
        "cp10_job_receipt_file_sha256": cp10.receipt_file_sha256,
        "cp11_original_results_file_sha256": _file_sha256(cp11_path),
        "cp09_results_file_sha256": _file_sha256(cp09_json_path) if cp09_json_path.exists() else None,
        "cp09_docs_file_sha256": _file_sha256(cp09_doc_path) if cp09_doc_path.exists() else None,
    }
    if cp11_orig["frozen_dec19_calibration"]["reconstructed_noise_model_sha256"] != EXPECTED_CP10_NOISE_MODEL_SHA256:
        raise ValueError("CP-11 reconstructed noise model SHA-256 mismatch.")

    # 2. Regenerate classical reference for cost evaluations.
    dataset = generate_switching_duffing_benchmark()
    raw_costs = dataset.cost_result.raw_costs
    labels = dataset.cost_result.candidate_labels
    gamma_s = 0.05
    ex_ref = solve_exhaustive(raw_costs, switching_penalty=gamma_s, candidate_labels=labels)
    assert ex_ref.best_labels is not None and ex_ref.second_best_labels is not None
    optimal_labels = ex_ref.best_labels
    runner_up_labels = ex_ref.second_best_labels
    optimal_key = "|".join(optimal_labels)
    runner_up_key = "|".join(runner_up_labels)

    enc_map: dict[str, BaseDiscreteEncoding] = {
        "one_hot": OneHotEncoding(),
        "domain_wall": DomainWallEncoding(),
        "binary_grover": BinaryGroverEncoding(),
    }

    # Audit findings summary across the 9 circuits
    audit_findings = {
        "estimand_mismatch_bug": (
            "CP-11 previously attached a single-sample QPU multinomial bootstrap raw percentile "
            "interval (whose mean is shifted upward by positive L1/Jensen sparse-histogram bias "
            "E[TVD(Aer, QPU*)] > TVD(Aer, QPU)) to the pooled empirical point estimate TVD(Aer_pooled, QPU). "
            "As a result, the point estimate fell below the lower 2.5% bootstrap quantile on 6 of 9 "
            "circuits (all one_hot and domain_wall depths), mimicking a Method-B per-repetition CI. "
            "CP-11.1 separates Method A (pooled-distribution TVD with two-sample independent bootstrap "
            "and centered-percentile / normal CIs) from Method B (mean 10-repetition TVD with Student-t CIs)."
        ),
        "tvd_equals_invalid_mass_explanation": (
            "Mathematically, when ideal distribution P has zero invalid mass (P(I)=0), "
            "TVD(P, Q) = Q(I) + sum_{x in F} max(0, Q(x) - P(x)). On 4 of 9 circuits "
            "(one_hot_p0, one_hot_p1, domain_wall_p0, binary_grover_p1), depolarizing and readout "
            "attenuation reduces all 25 feasible Aer probabilities below their ideal values "
            "(sum_{x in F} max(0, Q_Aer(x) - P_ideal(x)) = 0), so TVD_full(Ideal, Aer_pooled) = Q_Aer(I) "
            "is mathematically exact even though TVD_cond(Ideal, Aer) > 0. On the remaining 5 circuits, "
            "within-subspace shifts exceed the leakage attenuation on 2 to 14 bitstrings, so TVD_full > Q(I)."
        ),
        "p_value_audit_note": (
            "Unbounded normal-tail p-values such as 1.4e-109 rely on Gaussian tail extrapolation and "
            "test only the sharp null that 2,048 QPU shots came from the fixed December-19 Aer point "
            "model with zero calibration-parameter uncertainty and zero run-to-run drift. CP-11.1 "
            "replaces extreme asymptotic p-values with bounded z-statistics / bootstrap CIs and "
            "effect sizes with explicit uncertainty intervals."
        ),
    }

    audited_rows: list[dict[str, Any]] = []
    indexed_rows: dict[tuple[str, int], dict[str, Any]] = {}

    for idx, (c_rec, hw_rec) in enumerate(
        zip(cp11_orig["circuits"], cp10.hardware_results["circuits"])
    ):
        cid = EXPECTED_CIRCUIT_ORDER[idx]
        if c_rec["circuit_id"] != cid or hw_rec["circuit_id"] != cid:
            raise ValueError(f"Circuit ordering mismatch at index {idx}.")

        enc_name = str(c_rec["encoding_name"])
        p_depth = int(c_rec["depth_p"])
        enc = enc_map[enc_name]

        # Ensure physical counts in CP-11 JSON match immutable CP-10 hardware JSON verbatim.
        if c_rec["physical_qpu"]["raw_counts"] != hw_rec["raw_counts"]:
            raise ValueError(f"Hardware raw_counts mismatch vs immutable CP-10 record for {cid}.")

        ideal_bs = {
            str(k): float(v) for k, v in c_rec["ideal_reference"]["bitstring_probabilities"].items()
        }
        ideal_feas_dist = {
            str(k): float(v) for k, v in c_rec["ideal_reference"]["feasible_distribution"].items()
        }
        _validate_probability_distribution(ideal_bs, f"{cid}.ideal_bitstrings")
        _validate_probability_distribution(ideal_feas_dist, f"{cid}.ideal_feasible")
        feasible_key_set = frozenset(ideal_bs.keys())

        aer_pooled_counts = {
            str(k): int(v) for k, v in c_rec["matched_aer"]["pooled_raw_counts"].items()
        }
        qpu_counts = {str(k): int(v) for k, v in hw_rec["raw_counts"].items()}

        aer_stats = _recompute_counts_and_cost_stats(
            aer_pooled_counts,
            enc,
            raw_costs,
            gamma_s,
            ex_ref.min_cost,
            optimal_labels,
            runner_up_labels,
        )
        qpu_stats = _recompute_counts_and_cost_stats(
            qpu_counts,
            enc,
            raw_costs,
            gamma_s,
            ex_ref.min_cost,
            optimal_labels,
            runner_up_labels,
        )

        # Verify Aer repetition aggregates directly from the stored 10 repetition records.
        reps = c_rec["matched_aer"]["repetitions"]
        if len(reps) != 10:
            raise ValueError(f"{cid}: expected 10 Aer repetitions, found {len(reps)}.")
        rep_shots_sum = sum(int(r["total_shots"]) for r in reps)
        if rep_shots_sum != aer_stats["total_shots"]:
            raise ValueError(f"{cid}: pooled shot count mismatch {rep_shots_sum} != {aer_stats['total_shots']}.")

        def _rep_summary(field: str) -> dict[str, float]:
            vals = np.array([float(r[field]) for r in reps], dtype=np.float64)
            mean_v = float(np.mean(vals))
            sd_v = float(np.std(vals, ddof=1))
            sem_v = sd_v / math.sqrt(len(vals))
            hw = float(student_t.ppf(0.975, df=len(vals) - 1)) * sem_v
            return {
                "n_reps": len(vals),
                "mean": mean_v,
                "std": sd_v,
                "sem": sem_v,
                "ci95_t_low": mean_v - hw,
                "ci95_t_high": mean_v + hw,
                "ci95_t_halfwidth": hw,
            }

        # Ideal-vs-Aer, Ideal-vs-QPU exact decomposition & symmetry check
        decomp_id_aer = compute_full_tvd_with_decomposition(
            ideal_bs, aer_stats["raw_probabilities"], feasible_key_set
        )
        decomp_id_qpu = compute_full_tvd_with_decomposition(
            ideal_bs, qpu_stats["raw_probabilities"], feasible_key_set
        )
        tvd_aer_qpu_full = compute_full_bitstring_tvd(
            aer_stats["raw_probabilities"], qpu_stats["raw_probabilities"]
        )
        tvd_qpu_aer_sym = compute_full_bitstring_tvd(
            qpu_stats["raw_probabilities"], aer_stats["raw_probabilities"]
        )
        assert abs(tvd_aer_qpu_full - tvd_qpu_aer_sym) < 1e-15

        tvd_cond_id_aer = compute_conditional_feasible_tvd(
            ideal_feas_dist, aer_stats["conditional_feasible_probabilities"]
        )
        tvd_cond_id_qpu = compute_conditional_feasible_tvd(
            ideal_feas_dist, qpu_stats["conditional_feasible_probabilities"]
        )
        tvd_cond_aer_qpu = compute_conditional_feasible_tvd(
            aer_stats["conditional_feasible_probabilities"],
            qpu_stats["conditional_feasible_probabilities"],
        )
        tvd_part_aer_qpu = compute_partitioned_tvd(
            aer_stats["unconditional_feasible_probabilities"],
            aer_stats["invalid_probability"],
            qpu_stats["unconditional_feasible_probabilities"],
            qpu_stats["invalid_probability"],
        )

        # Two-sample independent multinomial bootstrap (Method A)
        boot_two = run_two_sample_multinomial_bootstrap(
            aer_pooled_counts=aer_pooled_counts,
            qpu_counts=qpu_counts,
            ideal_bitstring_probs=ideal_bs,
            ideal_feasible_dist=ideal_feas_dist,
            encoding=enc,
            cost_matrix=raw_costs,
            switching_penalty=gamma_s,
            optimal_key=optimal_key,
            runner_up_key=runner_up_key,
            n_resamples=bootstrap_resamples,
            seed=bootstrap_seed,
        )

        # QPU Wilson 95% CIs + Newcombe difference CIs for proportions
        n_qpu = qpu_stats["total_shots"]
        n_aer = aer_stats["total_shots"]
        w_feas_qpu = _binomial_wilson_95(qpu_stats["feasible_probability"], n_qpu)
        w_inv_qpu = _binomial_wilson_95(qpu_stats["invalid_probability"], n_qpu)
        w_opt_qpu = _binomial_wilson_95(qpu_stats["optimal_probability"], n_qpu)
        w_run_qpu = _binomial_wilson_95(qpu_stats["runner_up_probability"], n_qpu)

        diff_feas_newc = newcombe_wilson_diff_ci95(
            qpu_stats["feasible_shots"], n_qpu, aer_stats["feasible_shots"], n_aer
        )
        diff_opt_newc = newcombe_wilson_diff_ci95(
            qpu_stats["optimal_shots"], n_qpu, aer_stats["optimal_shots"], n_aer
        )
        diff_run_newc = newcombe_wilson_diff_ci95(
            qpu_stats["runner_up_shots"], n_qpu, aer_stats["runner_up_shots"], n_aer
        )

        # Two-sample z-stats with explicit qualification (bounded p-value reporting)
        aer_rep_feas = _rep_summary("feasible_probability")
        aer_rep_inv = _rep_summary("invalid_probability")
        aer_rep_opt = _rep_summary("optimal_probability")
        aer_rep_run = _rep_summary("runner_up_probability")
        aer_rep_cost = _rep_summary("conditional_expected_cost")
        aer_rep_gap = _rep_summary("conditional_optimality_gap")
        aer_rep_tvd_id = _rep_summary("tvd_full_bitstring_vs_ideal")
        aer_rep_tvd_qpu = _rep_summary("tvd_full_bitstring_vs_qpu")
        aer_rep_tvd_cond_qpu = _rep_summary("tvd_conditional_feasible_vs_qpu")

        def _qualified_z_test(diff: float, se_comb: float) -> dict[str, Any]:
            z_val = diff / se_comb if se_comb > 0.0 else float("nan")
            raw_p = float(2.0 * norm.sf(abs(z_val))) if math.isfinite(z_val) else float("nan")
            bounded_p = "< 1e-12" if (math.isfinite(raw_p) and raw_p < 1e-12) else f"{raw_p:.4g}"
            return {
                "z_statistic": float(z_val),
                "combined_se": float(se_comb),
                "asymptotic_p_bounded": bounded_p,
                "assumptions": (
                    "Tests sharp null of zero discrepancy between single-job 2,048-shot QPU "
                    "counts and fixed Dec-19 Aer point model; omits calibration parameter uncertainty "
                    "and cross-run hardware drift."
                ),
            }

        diff_cost_val = qpu_stats["conditional_expected_cost"] - aer_stats["conditional_expected_cost"]
        diff_cost_se_analytic = math.hypot(qpu_stats["conditional_expected_cost_se"], aer_rep_cost["sem"])
        z95 = 1.959963984540054

        row = {
            "pub_index": int(c_rec["pub_index"]),
            "circuit_id": cid,
            "encoding_name": enc_name,
            "depth_p": p_depth,
            "ideal_exact": {
                "feasible_probability": 1.0,
                "invalid_probability": 0.0,
                "optimal_probability": float(c_rec["ideal_reference"]["optimal_probability"]),
                "runner_up_probability": float(c_rec["ideal_reference"]["runner_up_probability"]),
                "conditional_expected_cost": float(c_rec["ideal_reference"]["expected_cost"]),
                "optimality_gap": float(c_rec["ideal_reference"]["optimality_gap"]),
            },
            "matched_aer_pooled": {
                "total_shots": n_aer,
                "feasible_probability": aer_stats["feasible_probability"],
                "invalid_probability": aer_stats["invalid_probability"],
                "optimal_probability": aer_stats["optimal_probability"],
                "runner_up_probability": aer_stats["runner_up_probability"],
                "conditional_expected_cost": aer_stats["conditional_expected_cost"],
                "conditional_expected_cost_bootstrap": boot_two["aer_conditional_expected_cost"],
                "conditional_optimality_gap": aer_stats["conditional_optimality_gap"],
                "per_repetition_10x2048_summaries": {
                    "feasible_probability": aer_rep_feas,
                    "invalid_probability": aer_rep_inv,
                    "optimal_probability": aer_rep_opt,
                    "runner_up_probability": aer_rep_run,
                    "conditional_expected_cost": aer_rep_cost,
                    "conditional_optimality_gap": aer_rep_gap,
                },
            },
            "physical_qpu": {
                "job_id": cp10.job_receipt["job_id"],
                "shots": n_qpu,
                "feasible_probability": {
                    "estimate": qpu_stats["feasible_probability"],
                    "binomial_se": w_feas_qpu[2],
                    "wilson_95": [w_feas_qpu[0], w_feas_qpu[1]],
                },
                "invalid_probability": {
                    "estimate": qpu_stats["invalid_probability"],
                    "binomial_se": w_inv_qpu[2],
                    "wilson_95": [w_inv_qpu[0], w_inv_qpu[1]],
                },
                "optimal_probability": {
                    "estimate": qpu_stats["optimal_probability"],
                    "binomial_se": w_opt_qpu[2],
                    "wilson_95": [w_opt_qpu[0], w_opt_qpu[1]],
                },
                "runner_up_probability": {
                    "estimate": qpu_stats["runner_up_probability"],
                    "binomial_se": w_run_qpu[2],
                    "wilson_95": [w_run_qpu[0], w_run_qpu[1]],
                },
                "conditional_expected_cost": {
                    "estimate": qpu_stats["conditional_expected_cost"],
                    "analytic_se": qpu_stats["conditional_expected_cost_se"],
                    "analytic_ci95_normal": [
                        qpu_stats["conditional_expected_cost"] - z95 * qpu_stats["conditional_expected_cost_se"],
                        qpu_stats["conditional_expected_cost"] + z95 * qpu_stats["conditional_expected_cost_se"],
                    ],
                    "bootstrap": boot_two["qpu_conditional_expected_cost"],
                    "conditional_optimality_gap": qpu_stats["conditional_optimality_gap"],
                },
            },
            "tvd_method_a_pooled": {
                "estimand_description": (
                    "Full-bitstring TVD between pooled 20,480-shot Aer distribution (or exact Ideal) "
                    "and 2,048-shot QPU distribution, with independent two-sample multinomial bootstrap "
                    "intervals centered consistently on each pooled point estimate."
                ),
                "ideal_vs_aer_decomposition": decomp_id_aer,
                "ideal_vs_aer_bootstrap": boot_two["tvd_full"]["ideal_vs_aer_pooled"],
                "ideal_vs_qpu_decomposition": decomp_id_qpu,
                "ideal_vs_qpu_bootstrap": boot_two["tvd_full"]["ideal_vs_qpu"],
                "aer_vs_qpu_full_bootstrap": boot_two["tvd_full"]["aer_pooled_vs_qpu"],
                "tvd_conditional_feasible": {
                    "ideal_vs_aer": float(tvd_cond_id_aer),
                    "ideal_vs_qpu": float(tvd_cond_id_qpu),
                    "aer_vs_qpu": float(tvd_cond_aer_qpu),
                    "ideal_vs_aer_bootstrap": boot_two["tvd_conditional_feasible"]["ideal_vs_aer_pooled"],
                    "ideal_vs_qpu_bootstrap": boot_two["tvd_conditional_feasible"]["ideal_vs_qpu"],
                    "aer_vs_qpu_bootstrap": boot_two["tvd_conditional_feasible"]["aer_pooled_vs_qpu"],
                },
                "tvd_partitioned_feasible_plus_invalid_aer_vs_qpu": float(tvd_part_aer_qpu),
            },
            "tvd_method_b_mean_repetition": {
                "estimand_description": (
                    "Mean per-repetition TVD over 10 independent 2,048-shot Aer runs against the "
                    "single fixed 2,048-shot QPU sample (or exact Ideal). Reflects Aer Monte Carlo "
                    "seed variation only; carries additional N=2048 Aer shot-noise L1 upward bias "
                    "relative to Method A's 20,480-shot pooled Aer distribution."
                ),
                "tvd_full_ideal_vs_aer_per_rep": aer_rep_tvd_id,
                "tvd_full_aer_vs_qpu_per_rep": aer_rep_tvd_qpu,
                "tvd_conditional_feasible_aer_vs_qpu_per_rep": aer_rep_tvd_cond_qpu,
            },
            "qpu_minus_aer_differences": {
                "feasible_probability": {
                    "effect_size": diff_feas_newc["diff"],
                    "newcombe_ci95": [diff_feas_newc["newcombe_ci95_low"], diff_feas_newc["newcombe_ci95_high"]],
                    "bootstrap": boot_two["qpu_minus_aer_differences"]["feasible_probability"],
                    "qualified_test": _qualified_z_test(diff_feas_newc["diff"], math.hypot(w_feas_qpu[2], aer_rep_feas["sem"])),
                },
                "optimal_probability": {
                    "effect_size": diff_opt_newc["diff"],
                    "newcombe_ci95": [diff_opt_newc["newcombe_ci95_low"], diff_opt_newc["newcombe_ci95_high"]],
                    "bootstrap": boot_two["qpu_minus_aer_differences"]["optimal_probability"],
                    "qualified_test": _qualified_z_test(diff_opt_newc["diff"], math.hypot(w_opt_qpu[2], aer_rep_opt["sem"])),
                },
                "runner_up_probability": {
                    "effect_size": diff_run_newc["diff"],
                    "newcombe_ci95": [diff_run_newc["newcombe_ci95_low"], diff_run_newc["newcombe_ci95_high"]],
                    "bootstrap": boot_two["qpu_minus_aer_differences"]["runner_up_probability"],
                    "qualified_test": _qualified_z_test(diff_run_newc["diff"], math.hypot(w_run_qpu[2], aer_rep_run["sem"])),
                },
                "conditional_expected_cost": {
                    "effect_size": float(diff_cost_val),
                    "analytic_combined_se": float(diff_cost_se_analytic),
                    "analytic_ci95_normal": [
                        diff_cost_val - z95 * diff_cost_se_analytic,
                        diff_cost_val + z95 * diff_cost_se_analytic,
                    ],
                    "bootstrap": boot_two["qpu_minus_aer_differences"]["conditional_expected_cost"],
                    "qualified_test": _qualified_z_test(diff_cost_val, diff_cost_se_analytic),
                },
            },
        }
        audited_rows.append(row)
        indexed_rows[(enc_name, p_depth)] = row

    # Check p=2 hardware pairwise contrasts with exact uncertainty
    p2_oh = indexed_rows[("one_hot", 2)]["physical_qpu"]
    p2_dw = indexed_rows[("domain_wall", 2)]["physical_qpu"]
    p2_bg = indexed_rows[("binary_grover", 2)]["physical_qpu"]
    p2_hardware_contrasts = {
        "binary_grover_vs_one_hot": {
            "feasible_prob_diff": newcombe_wilson_diff_ci95(
                int(round(p2_bg["feasible_probability"]["estimate"] * 2048)),
                2048,
                int(round(p2_oh["feasible_probability"]["estimate"] * 2048)),
                2048,
            ),
            "optimal_prob_diff": newcombe_wilson_diff_ci95(
                int(round(p2_bg["optimal_probability"]["estimate"] * 2048)),
                2048,
                int(round(p2_oh["optimal_probability"]["estimate"] * 2048)),
                2048,
            ),
            "cond_cost_diff": (
                p2_bg["conditional_expected_cost"]["estimate"]
                - p2_oh["conditional_expected_cost"]["estimate"]
            ),
            "cond_cost_diff_se": math.hypot(
                p2_bg["conditional_expected_cost"]["analytic_se"],
                p2_oh["conditional_expected_cost"]["analytic_se"],
            ),
        },
        "binary_grover_vs_domain_wall": {
            "feasible_prob_diff": newcombe_wilson_diff_ci95(
                int(round(p2_bg["feasible_probability"]["estimate"] * 2048)),
                2048,
                int(round(p2_dw["feasible_probability"]["estimate"] * 2048)),
                2048,
            ),
            "optimal_prob_diff": newcombe_wilson_diff_ci95(
                int(round(p2_bg["optimal_probability"]["estimate"] * 2048)),
                2048,
                int(round(p2_dw["optimal_probability"]["estimate"] * 2048)),
                2048,
            ),
            "cond_cost_diff": (
                p2_bg["conditional_expected_cost"]["estimate"]
                - p2_dw["conditional_expected_cost"]["estimate"]
            ),
            "cond_cost_diff_se": math.hypot(
                p2_bg["conditional_expected_cost"]["analytic_se"],
                p2_dw["conditional_expected_cost"]["analytic_se"],
            ),
        },
        "one_hot_vs_domain_wall": {
            "feasible_prob_diff": newcombe_wilson_diff_ci95(
                int(round(p2_oh["feasible_probability"]["estimate"] * 2048)),
                2048,
                int(round(p2_dw["feasible_probability"]["estimate"] * 2048)),
                2048,
            ),
            "optimal_prob_diff": newcombe_wilson_diff_ci95(
                int(round(p2_oh["optimal_probability"]["estimate"] * 2048)),
                2048,
                int(round(p2_dw["optimal_probability"]["estimate"] * 2048)),
                2048,
            ),
            "cond_cost_diff": (
                p2_oh["conditional_expected_cost"]["estimate"]
                - p2_dw["conditional_expected_cost"]["estimate"]
            ),
            "cond_cost_diff_se": math.hypot(
                p2_oh["conditional_expected_cost"]["analytic_se"],
                p2_dw["conditional_expected_cost"]["analytic_se"],
            ),
        },
    }

    payload: dict[str, Any] = {
        "schema_version": CP11_1_SCHEMA_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "immutable_artifact_hashes": immutable_hashes,
        "audit_findings": audit_findings,
        "bootstrap_configuration": {
            "method": "independent_two_sample_multinomial_bootstrap",
            "n_resamples": int(bootstrap_resamples),
            "seed": int(bootstrap_seed),
        },
        "problem_reference": {
            "classical_optimum_labels": list(optimal_labels),
            "classical_min_cost": float(ex_ref.min_cost),
            "classical_runner_up_labels": list(runner_up_labels),
            "classical_runner_up_cost": float(ex_ref.runner_up_cost),
        },
        "circuits": audited_rows,
        "p2_hardware_contrasts": p2_hardware_contrasts,
    }

    if output_json_rel is not None:
        out_path = root / output_json_rel
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    return payload

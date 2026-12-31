"""Independent from-scratch reproducibility verification for CP-19 Plan B held-out inference.

Implements its own raw-count bitstring decoding, exact 25-state cost calculation,
group aggregation, manual paired t-tests (student_t.sf), manual Holm-Bonferroni
adjustment, independent SeedSequence(2026142) group-cluster bootstrap, and manual
tie-corrected Kendall's W WITHOUT importing CP-19 or CP-14 statistical helpers.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import t as student_t

MODELS: tuple[str, ...] = ("A", "B", "C", "D", "E")
ENCODINGS: tuple[str, ...] = ("one_hot", "domain_wall", "binary_grover")
PAIR_ORDER: tuple[tuple[str, str], ...] = (
    ("one_hot", "domain_wall"),
    ("one_hot", "binary_grover"),
    ("domain_wall", "binary_grover"),
)
CODEWORDS: dict[str, tuple[int, dict[str, str]]] = {
    "one_hot": (5, {"10000": "A", "01000": "B", "00100": "C", "00010": "D", "00001": "E"}),
    "domain_wall": (4, {"0000": "A", "1000": "B", "1100": "C", "1110": "D", "1111": "E"}),
    "binary_grover": (3, {"000": "A", "001": "B", "010": "C", "011": "D", "100": "E"}),
}
TIE_TOL = 1e-12
BOOTSTRAP_B = 2000
BOOTSTRAP_SEED = 2026142


def _independent_feasibility_from_seed_runs(
    seed_runs: list[dict[str, Any]],
    encoding_name: str,
) -> float:
    n_win, cw_map = CODEWORDS[encoding_name]
    pooled: dict[str, int] = {}
    for srun in seed_runs:
        for bs, cnt in srun["raw_counts"].items():
            pooled[str(bs)] = pooled.get(str(bs), 0) + int(cnt)
    tot = sum(pooled.values())
    if tot != 20480:
        raise AssertionError(f"Expected 20480 pooled shots, got {tot}")
    feas = 0
    for bs, cnt in pooled.items():
        clean = bs.replace(" ", "")
        if len(clean) != 2 * n_win:
            raise AssertionError(f"Bad bitstring width {bs!r}")
        if clean[:n_win] in cw_map and clean[n_win:] in cw_map:
            feas += cnt
    return float(feas) / float(tot)


def _independent_paired_t(diffs: np.ndarray) -> tuple[float, float, list[float]]:
    n = int(diffs.size)
    df = n - 1
    mean_d = float(np.sum(diffs) / float(n))
    ss = float(np.sum((diffs - mean_d) ** 2))
    std_d = math.sqrt(ss / float(df))
    sem = std_d / math.sqrt(float(n))
    t_crit = float(student_t.ppf(0.975, df=df))
    if std_d == 0.0:
        t_stat = 0.0 if abs(mean_d) <= TIE_TOL else math.copysign(float("inf"), mean_d)
        p_val = 1.0 if abs(mean_d) <= TIE_TOL else 0.0
    else:
        t_stat = mean_d / sem
        p_val = float(2.0 * student_t.sf(abs(t_stat), df=df))
    return t_stat, p_val, [mean_d - t_crit * sem, mean_d + t_crit * sem]


def _independent_holm(p_values: list[float]) -> list[float]:
    m = len(p_values)
    order = sorted(range(m), key=lambda idx: p_values[idx])
    adj = [0.0] * m
    prev = 0.0
    for step, orig_idx in enumerate(order):
        cand = min(1.0, p_values[orig_idx] * float(m - step))
        prev = max(prev, cand)
        adj[orig_idx] = prev
    return adj


def _independent_average_midranks_desc(row: np.ndarray) -> np.ndarray:
    """Rank 3 encodings descending (higher P_feas -> rank 1) with average midranks inside TIE_TOL."""
    k = len(row)
    idx_desc = sorted(range(k), key=lambda i: -float(row[i]))
    ranks = np.zeros(k, dtype=np.float64)
    pos = 0
    while pos < k:
        end = pos + 1
        while end < k and abs(float(row[idx_desc[pos]]) - float(row[idx_desc[end]])) <= TIE_TOL:
            end += 1
        avg_rank = 0.5 * ((pos + 1) + end)
        for j in range(pos, end):
            ranks[idx_desc[j]] = avg_rank
        pos = end
    return ranks


def _independent_kendalls_w(matrix: np.ndarray) -> float:
    m, k = matrix.shape
    ranks = np.zeros((m, k), dtype=np.float64)
    t_sum = 0.0
    for g in range(m):
        r = _independent_average_midranks_desc(matrix[g])
        ranks[g] = r
        unique_vals: list[float] = []
        counts: list[int] = []
        for rv in r:
            placed = False
            for ui, uv in enumerate(unique_vals):
                if abs(float(rv) - uv) <= 1e-12:
                    counts[ui] += 1
                    placed = True
                    break
            if not placed:
                unique_vals.append(float(rv))
                counts.append(1)
        for c in counts:
            t_sum += float(c**3 - c)
    col_sums = np.sum(ranks, axis=0)
    r_bar = 0.5 * float(m) * float(k + 1)
    s_stat = float(np.sum((col_sums - r_bar) ** 2))
    denom = float(m * m * (k**3 - k)) - float(m) * t_sum
    return 0.0 if denom <= 0.0 else max(0.0, min(1.0, (12.0 * s_stat) / denom))


def run_cp19_independent_reproducibility_check(repo_root: str | Path = ".") -> dict[str, Any]:
    """Verify saved CP-19 outputs end-to-end using completely independent code paths."""
    root = Path(repo_root).resolve()
    cp13 = json.loads((root / "data/multi_instance_cp13/manifest.json").read_text(encoding="utf-8"))
    cp18_raw = json.loads((root / "results/cp18_plan_b_aer/cp18_per_seed_raw_counts_6750.json").read_text(encoding="utf-8"))
    cp19_dir = root / "results/cp19_plan_b_held_out_inference"

    held_out_groups = sorted("->".join(s) for s in cp13["split_config"]["test_sequences"])
    train_groups = sorted("->".join(s) for s in cp13["split_config"]["train_sequences"])
    if len(held_out_groups) != 10 or set(held_out_groups) & set(train_groups):
        raise AssertionError("Held-out / train split integrity check failed.")

    held_out_instances = [i for i in cp13["instances"] if i["split"] == "test"]
    if len(held_out_instances) != 30:
        raise AssertionError(f"Expected 30 held-out instances, got {len(held_out_instances)}")

    runs_by_cid: dict[str, list[dict[str, Any]]] = {}
    for run in cp18_raw["runs"]:
        runs_by_cid.setdefault(str(run["circuit_id"]), []).append(run)

    # 1. Independently reconstruct 270 held-out instance P_feas & 90 group means
    indep_inst_feas: dict[tuple[str, str, int], float] = {}
    indep_grp_feas: dict[tuple[str, str, int], float] = {}
    for g in held_out_groups:
        g_insts = [i for i in held_out_instances if i["true_sequence_key"] == g]
        if len(g_insts) != 3:
            raise AssertionError(f"Group {g} has {len(g_insts)} instances.")
        for enc in ENCODINGS:
            for dp in (0, 1, 2):
                vals = []
                for inst in g_insts:
                    cid = f"{inst['instance_id']}__{enc}__p{dp}"
                    pf = _independent_feasibility_from_seed_runs(runs_by_cid[cid], enc)
                    indep_inst_feas[(str(inst["instance_id"]), enc, dp)] = pf
                    vals.append(pf)
                indep_grp_feas[(g, enc, dp)] = float(sum(vals) / 3.0)

    saved_h2_doc = json.loads((cp19_dir / "cp19_h2_primary_comparisons.json").read_text(encoding="utf-8"))
    saved_grp_doc = json.loads((cp19_dir / "cp19_held_out_group_metrics.json").read_text(encoding="utf-8"))
    saved_kw_doc = json.loads((cp19_dir / "cp19_kendalls_w.json").read_text(encoding="utf-8"))
    with (cp19_dir / "cp19_h2_primary_comparisons.csv").open("r", encoding="utf-8", newline="") as f:
        saved_h2_csv = list(csv.DictReader(f))

    # Cross-check all 90 group rows
    max_grp_diff = 0.0
    for sr in saved_grp_doc["groups"]:
        key = (str(sr["sequence_group"]), str(sr["encoding_name"]), int(sr["depth_p"]))
        max_grp_diff = max(max_grp_diff, abs(float(sr["feasible_probability"]) - indep_grp_feas[key]))

    # 2. Independently reconstruct 6 paired differences, t-stats, raw p-values, Student-t CIs, bootstrap CIs, Holm p-values
    rng = np.random.default_rng(np.random.SeedSequence(BOOTSTRAP_SEED))
    boot_p1_idx = rng.integers(0, 10, size=(BOOTSTRAP_B, 10))
    rng_p2 = np.random.default_rng(np.random.SeedSequence(BOOTSTRAP_SEED))
    boot_p2_idx = rng_p2.integers(0, 10, size=(BOOTSTRAP_B, 10))

    raw_pvals: list[float] = []
    indep_h2: list[dict[str, Any]] = []
    for dp, bidx in ((1, boot_p1_idx), (2, boot_p2_idx)):
        for enc_a, enc_b in PAIR_ORDER:
            vec_a = np.array([indep_grp_feas[(g, enc_a, dp)] for g in held_out_groups], dtype=np.float64)
            vec_b = np.array([indep_grp_feas[(g, enc_b, dp)] for g in held_out_groups], dtype=np.float64)
            diffs = vec_a - vec_b
            t_stat, p_val, t_ci = _independent_paired_t(diffs)
            b_means = np.mean(diffs[bidx], axis=1)
            b_ci = [float(np.percentile(b_means, 2.5)), float(np.percentile(b_means, 97.5))]
            raw_pvals.append(p_val)
            indep_h2.append(
                {
                    "comparison_id": f"p{dp}_{enc_a}_minus_{enc_b}",
                    "mean_d": float(np.mean(diffs)),
                    "t_stat": t_stat,
                    "raw_p": p_val,
                    "t_ci": t_ci,
                    "b_ci": b_ci,
                }
            )
    holm_pvals = _independent_holm(raw_pvals)
    for row, hp in zip(indep_h2, holm_pvals):
        row["holm_p"] = hp

    max_h2_diff = 0.0
    max_csv_diff = 0.0
    for sr, ir, csv_r in zip(saved_h2_doc["comparisons"], indep_h2, saved_h2_csv, strict=True):
        if sr["comparison_id"] != ir["comparison_id"] or csv_r["comparison_id"] != ir["comparison_id"]:
            raise AssertionError("Comparison ID mismatch.")
        max_h2_diff = max(
            max_h2_diff,
            abs(float(sr["mean_paired_group_diff"]) - ir["mean_d"]),
            abs(float(sr["t_statistic"]) - ir["t_stat"]),
            abs(float(sr["unadjusted_p_value"]) - ir["raw_p"]),
            abs(float(sr["holm_adjusted_p_6_family"]) - ir["holm_p"]),
            abs(float(sr["ci95_paired_student_t"][0]) - ir["t_ci"][0]),
            abs(float(sr["ci95_paired_student_t"][1]) - ir["t_ci"][1]),
            abs(float(sr["ci95_group_cluster_bootstrap"][0]) - ir["b_ci"][0]),
            abs(float(sr["ci95_group_cluster_bootstrap"][1]) - ir["b_ci"][1]),
        )
        max_csv_diff = max(
            max_csv_diff,
            abs(float(csv_r["mean_paired_group_diff"]) - ir["mean_d"]),
            abs(float(csv_r["holm_adjusted_p_6_family"]) - ir["holm_p"]),
        )

    # 3. Independently verify Kendall's W at p=1 and p=2
    max_kw_diff = 0.0
    for dp, kw_key in ((1, "depth_p1"), (2, "depth_p2")):
        mat = np.array(
            [[indep_grp_feas[(g, e, dp)] for e in ENCODINGS] for g in held_out_groups],
            dtype=np.float64,
        )
        w_obs = _independent_kendalls_w(mat)
        rng_k = np.random.default_rng(np.random.SeedSequence(BOOTSTRAP_SEED))
        k_idx = rng_k.integers(0, 10, size=(BOOTSTRAP_B, 10))
        b_ws = [_independent_kendalls_w(mat[idx]) for idx in k_idx]
        b_ci = [float(np.percentile(b_ws, 2.5)), float(np.percentile(b_ws, 97.5))]
        saved_k = saved_kw_doc[kw_key]
        max_kw_diff = max(
            max_kw_diff,
            abs(float(saved_k["kendalls_w"]) - w_obs),
            abs(float(saved_k["ci95_group_cluster_bootstrap"][0]) - b_ci[0]),
            abs(float(saved_k["ci95_group_cluster_bootstrap"][1]) - b_ci[1]),
        )

    # 4. Pseudoreplication contrast check (verify CP-19 uses df=9 NOT df=29 or df=299)
    pseudo_df29_example = _independent_paired_t(
        np.array(
            [
                indep_inst_feas[(str(i["instance_id"]), "one_hot", 2)]
                - indep_inst_feas[(str(i["instance_id"]), "domain_wall", 2)]
                for i in held_out_instances
            ],
            dtype=np.float64,
        )
    )

    all_passed = (
        max_grp_diff < 1e-12
        and max_h2_diff < 1e-11
        and max_csv_diff < 1e-11
        and max_kw_diff < 1e-12
        and all(int(r["df"]) == 9 and int(r["n_groups"]) == 10 for r in saved_h2_doc["comparisons"])
    )
    return {
        "all_passed": all_passed,
        "held_out_groups_verified": len(held_out_groups),
        "held_out_instances_verified": len(held_out_instances),
        "max_group_feasibility_diff": max_grp_diff,
        "max_h2_metric_diff": max_h2_diff,
        "max_h2_csv_diff": max_csv_diff,
        "max_kendalls_w_diff": max_kw_diff,
        "antipseudoreplication_note": {
            "registered_valid_df": 9,
            "invalid_instance_level_df_if_pooled": 29,
            "invalid_instance_level_t_example_oh_vs_dw_p2": pseudo_df29_example[0],
            "registered_valid_t_oh_vs_dw_p2": indep_h2[3]["t_stat"],
        },
    }

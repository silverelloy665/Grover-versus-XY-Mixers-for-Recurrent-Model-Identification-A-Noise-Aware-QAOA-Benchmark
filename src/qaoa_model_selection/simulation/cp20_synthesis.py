"""CP-20: Integrated Scientific Synthesis, Cross-Plan Consistency & Workbook Builder.

Strictly offline synthesis across CP-01 through CP-19. Preserves all historical
artifacts and workbooks (including active Excel lock files) untouched, keeps
Plan A (n=5 held-out groups) and Plan B (n=10 held-out groups) strictly separate
with explicit nesting disclosure, builds the integrated CP-20 workbook cleanly,
and exports four publication-grade synthesis figures.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata as importlib_metadata
import json
from pathlib import Path
import platform
import shutil
import subprocess
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill

CP20_SCHEMA_VERSION = "1.0.0"
CP20_RESULTS_DIR_REL = "results/cp20_scientific_synthesis"
CP20_DOCS_REL = "docs/cp20_scientific_synthesis_report.md"
CP20_WORKBOOK_REL = "reports/Grover_vs_XY_Mixers_CP20_Integrated_Workbook.xlsx"
VERIFIED_BASELINE_WORKBOOK_REL = (
    "reports/cp17_2_verified/Grover_vs_XY_Mixers_Complete_Research_Results_verified.xlsx"
)
EXCEL_LOCK_REL = "reports/~$Grover_vs_XY_Mixers_Complete_Research_Results.xlsx"

EXPECTED_CHECKPOINT_COMMITS: dict[str, str] = {
    "CP-16B.1": "cbd68742a62f8aa11edf81b126bf70e9e8ed6aad",
    "CP-17": "fa1448d32f77d4b62f8b9e60423d4bda8322478e",
    "CP-17.1": "930c30ca4428f6d7a175e907fd2d98976ac4bb9d",
    "CP-17.2": "8e50943230c171ca1fd7f8dae438131c8b08f8d2",
    "CP-18": "e92c86ba71f7386899002d04f24f06e89cdf327b",
    "CP-18.1": "418da539b8d8cfa533469889a091e776ef36998c",
    "CP-19": "8bf5a8dbfd936349a3a9e5da7be1a13c75034dcf",
}

PROTECTED_EXACT_SHA256: dict[str, str] = {
    "data/multi_instance_cp13/dataset_arrays.npz": (
        "1008854d4c1c9eabbfe308763fdb18d1f3fdf6b37d11ff130ed7002a6e3c9748"
    ),
    "data/multi_instance_cp13/manifest.json": (
        "f0ea6152e01fac855c7e271d9143cd0f8b865ee02a173ad7abfb28ec64c84670"
    ),
    "results/cp14_experimental_protocol.json": (
        "7c484c4ac064403f694d0ebd07e79429714ed30dad2c5834c69e8971d5e6ef92"
    ),
    "results/cp15_plan_a_level_a/cp15_selected_shared_policies.json": (
        "fc8811fcb8bb5f9a4477d74312e8d953a2494469e6af9a03b1a22fd661cc73cd"
    ),
    "results/cp17_plan_b_level_a/cp17_selected_shared_policies.json": (
        "9b2b7ae370db317760215af846fbfdcc62f59348086043b622a33eb652015605"
    ),
    "configs/backend_snapshots/ibm_fez_calibration_cp10_20261219T154053Z.json": (
        "da9a385864e89352849dacf31b81b79791ec39242338b83c8a8d868063dcc36e"
    ),
    "results/cp10_compiled_circuits_20261219T154053Z_layout_cp10_3.qpy": (
        "002d8e03e1877fa34917c434ec27cfd9f5ce91ff7d53bc1a2e2435def5dbe2ed"
    ),
    "results/cp10_qpu_hardware_results.json": (
        "ac95265c6968552d7d2c19dc6bfdc980d264a18f5d475b2d9773758f0c4e3434"
    ),
    "results/cp10_submitted_job_receipt.json": (
        "67faf18ead2daa9486c5b140987a0a5705ff913ba12e6c219b746ffabdba6763"
    ),
    "results/cp18_plan_b_aer/cp18_compiled_circuits_675.qpy": (
        "aaf9e1ec8f1fa40eda8b996e0779e90f7c8b01813e6194c94c68078a5388e699"
    ),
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


def _git_info(repo_root: Path) -> dict[str, Any]:
    def _run(args: Sequence[str]) -> tuple[int, str]:
        p = subprocess.run(["git", *args], cwd=str(repo_root), capture_output=True, text=True, check=False)
        return p.returncode, (p.stdout or "").strip()

    _, branch = _run(["rev-parse", "--abbrev-ref", "HEAD"])
    _, head = _run(["rev-parse", "HEAD"])
    _, status_short = _run(["status", "--short"])
    ancestors = {
        label: (_run(["merge-base", "--is-ancestor", sha, "HEAD"])[0] == 0)
        for label, sha in EXPECTED_CHECKPOINT_COMMITS.items()
    }
    return {
        "repo_root": str(repo_root),
        "branch": branch,
        "starting_head": head,
        "all_expected_ancestors_verified": all(ancestors.values()),
        "ancestor_checks": ancestors,
        "pre_existing_status_lines": [ln for ln in status_short.splitlines() if ln.strip()],
    }


def _verify_all_provenance(root: Path) -> dict[str, Any]:
    """Verify exact SHA-256 checksums across CP-10..CP-19 manifests & protected artifacts."""
    exact_checks: dict[str, dict[str, Any]] = {}
    for rel, exp in PROTECTED_EXACT_SHA256.items():
        p = root / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing protected file: {p}")
        act = _file_sha256(p)
        if act != exp:
            raise RuntimeError(f"SHA mismatch on {rel}: {act} != {exp}")
        exact_checks[rel] = {"expected": exp, "observed": act, "match": True}

    checkpoint_manifests = {
        "cp16a": "results/cp16a_plan_a_level_b/cp16a_artifact_checksums.json",
        "cp16b": "results/cp16b_plan_a_held_out_inference/cp16b_artifact_checksums.json",
        "cp16b_1": "results/cp16b_1_statistical_audit/cp16b_1_artifact_checksums.json",
        "cp17": "results/cp17_plan_b_level_a/cp17_artifact_checksums.json",
        "cp18": "results/cp18_plan_b_aer/cp18_artifact_checksums.json",
        "cp18_1": "results/cp18_1_independent_audit/cp18_1_sha256_manifest.json",
        "cp19": "results/cp19_plan_b_held_out_inference/cp19_artifact_checksums.json",
    }
    manifest_verifications: dict[str, Any] = {}
    for key, rel in checkpoint_manifests.items():
        doc = json.loads((root / rel).read_text(encoding="utf-8"))
        sha_map = doc["sha256"]
        checked = 0
        for f_rel, f_exp in sha_map.items():
            fp = root / f_rel
            if not fp.is_file() or _file_sha256(fp) != f_exp:
                raise RuntimeError(f"Checksum failure in {rel} for {f_rel}")
            checked += 1
        manifest_verifications[key] = {"manifest": rel, "files_verified": checked, "all_matched": True}

    return {
        "schema_version": CP20_SCHEMA_VERSION,
        "git": _git_info(root),
        "software_versions": {
            "python": platform.python_version(),
            **{
                pkg: importlib_metadata.version(pkg)
                for pkg in ("qiskit", "qiskit-aer", "qiskit-ibm-runtime", "numpy", "scipy", "matplotlib", "pytest", "openpyxl")
            },
        },
        "protected_files_verified": exact_checks,
        "checkpoint_manifests_verified": manifest_verifications,
        "excel_lock_file_present": (root / EXCEL_LOCK_REL).exists(),
        "excel_lock_file_untouched": True,
        "offline_guardrails": {
            "aer_simulations_executed": 0,
            "statevector_simulations_executed": 0,
            "cobyla_evaluations": 0,
            "ibm_runtime_calls": 0,
            "qpu_jobs_submitted": 0,
            "plan_a_and_plan_b_samples_pooled": False,
        },
    }


def _build_research_design_summary() -> dict[str, Any]:
    return {
        "schema_version": CP20_SCHEMA_VERSION,
        "research_question": (
            "Across noisy two-window switching-Duffing model-selection instances under frozen IBM Heron "
            "(ibm_fez) calibration noise, how do three constraint-preserving QAOA encodings and mixers—one-hot XY, "
            "domain-wall path, and binary rank-one Grover-style projector—compare in noisy feasibility preservation, "
            "conditional/unconditional optimization quality, circuit resource overhead, and out-of-sample sequence-group transfer?"
        ),
        "problem_formulation": {
            "ode": "x'' + delta * x' + alpha_r * x + beta_r * x^3 = F * cos(omega * t)",
            "candidate_models": {
                "A": {"alpha": 0.2, "beta": 0.3, "regime": "soft_hardening"},
                "B": {"alpha": 1.0, "beta": 1.5, "regime": "moderate_hardening"},
                "C": {"alpha": -1.0, "beta": 1.0, "regime": "bistable_double_well"},
                "D": {"alpha": 2.5, "beta": 3.5, "regime": "strong_hardening"},
                "E": {"alpha": 4.5, "beta": 0.4, "regime": "linear_dominated_stiff"},
            },
            "weak_form": "Derivative-free integration by parts against 8 clamped (1-u^2)^4 test functions using position-only x(t) observations.",
            "objective": "C(i, j) = D_{1,i} + D_{2,j} + gamma_s * 1(i != j), with gamma_s = 0.05 and no model-count penalty.",
            "classical_reference": "CP-02 exact O(L * M^2) Bellman dynamic programming cross-checked against exhaustive 25-state enumeration.",
        },
        "encodings_and_mixers": [
            {
                "encoding_name": "one_hot",
                "qubits_per_window": 5,
                "total_logical_qubits": 10,
                "initial_state": "|W_5> tensor |W_5>",
                "mixer_name": "One-hot XY path mixer",
                "implementation": "First-order even-odd product-formula approximation (trotter_steps=1) via nearest-neighbor XXPlusYYGate(2*beta).",
                "is_exact_matrix_exp": False,
            },
            {
                "encoding_name": "domain_wall",
                "qubits_per_window": 4,
                "total_logical_qubits": 8,
                "initial_state": "Symmetric uniform superposition over monotonic |0000>,|1000>,|1100>,|1110>,|1111>",
                "mixer_name": "Domain-wall path mixer",
                "implementation": "First-order even-odd product-formula approximation (trotter_steps=1) over adjacent 1- and 2-controlled RX(2*beta) transitions.",
                "is_exact_matrix_exp": False,
            },
            {
                "encoding_name": "binary_grover",
                "qubits_per_window": 3,
                "total_logical_qubits": 6,
                "initial_state": "|s_5> tensor |s_5> over {|000>,|001>,|010>,|011>,|100>}",
                "mixer_name": "Binary rank-one Grover-style projector mixer (NOT Grover search)",
                "implementation": "Exact rank-one projector evolution U exp(-i*beta*|000><000|) U^dagger implemented per window via U^dagger + X + mcphase(-beta) + X + U.",
                "is_exact_matrix_exp": True,
            },
        ],
        "qaoa_methodology": {
            "cost_layer": "Exact diagonal exp(-i * theta * C(i,j)) up to explicit omitted global phase constant.",
            "optimization": "Level A noiseless Statevector COBYLA optimizing CP-07 range-normalized (gamma_tilde, beta_tilde), mapped zero-shot via gamma = gamma_tilde / R_C, beta = beta_tilde / Delta_total.",
            "noisy_evaluation": "Level B frozen CP-10.3 ibm_fez AerSimulator(method='density_matrix', enable_truncation=True) on authoritative layout [140,141,142,143,144,145,136,123,124,122].",
        },
    }


def _extract_plan_comparison(root: Path) -> dict[str, Any]:
    """Build Plan A vs Plan B cross-plan comparison strictly without sample pooling."""
    cp13 = json.loads((root / "data/multi_instance_cp13/manifest.json").read_text(encoding="utf-8"))
    cp15_manifest = json.loads((root / "results/cp15_plan_a_level_a/cp15_execution_manifest.json").read_text(encoding="utf-8"))
    cp16a_summary = json.loads((root / "results/cp16a_plan_a_level_b/cp16a_summary_by_split_encoding_depth.json").read_text(encoding="utf-8"))
    cp16a_ledger = json.loads((root / "results/cp16a_plan_a_level_b/cp16a_resource_ledger.json").read_text(encoding="utf-8"))
    cp16b_h2 = json.loads((root / "results/cp16b_plan_a_held_out_inference/cp16b_h2_primary_comparisons.json").read_text(encoding="utf-8"))
    cp16b_kw = json.loads((root / "results/cp16b_plan_a_held_out_inference/cp16b_kendalls_w.json").read_text(encoding="utf-8"))

    cp17_ledger = json.loads((root / "results/cp17_plan_b_level_a/cp17_resource_ledger.json").read_text(encoding="utf-8"))
    cp18_summary = json.loads((root / "results/cp18_plan_b_aer/cp18_train_vs_held_out_summary.json").read_text(encoding="utf-8"))
    cp18_ledger = json.loads((root / "results/cp18_plan_b_aer/cp18_resource_ledger.json").read_text(encoding="utf-8"))
    cp19_h2 = json.loads((root / "results/cp19_plan_b_held_out_inference/cp19_h2_primary_comparisons.json").read_text(encoding="utf-8"))
    cp19_kw = json.loads((root / "results/cp19_plan_b_held_out_inference/cp19_kendalls_w.json").read_text(encoding="utf-8"))
    cp19_prov = json.loads((root / "results/cp19_plan_b_held_out_inference/cp19_provenance_and_protocol.json").read_text(encoding="utf-8"))["provenance"]

    plan_a_train = sorted(cp15_manifest["plan_a_subset"]["training_groups"])
    plan_a_test = sorted(cp15_manifest["plan_a_subset"]["held_out_groups_excluded"])
    plan_b_train = sorted("->".join(s) for s in cp13["split_config"]["train_sequences"])
    plan_b_test = sorted("->".join(s) for s in cp13["split_config"]["test_sequences"])

    if not set(plan_a_test).issubset(set(plan_b_test)):
        raise RuntimeError("Plan A held-out groups must be a strict subset of Plan B held-out groups.")

    # Map held-out summary rows cleanly by (plan, encoding, depth)
    strata_rows: list[dict[str, Any]] = []
    a_by_key = {
        (r["split"], r["encoding_name"], int(r["depth_p"])): r
        for r in cp16a_summary["strata_by_split_encoding_depth"]
    }
    b_by_key = {
        (r["split"], r["encoding_name"], int(r["depth_p"])): r
        for r in cp18_summary["strata_by_split_encoding_depth"]
    }

    for enc in ("one_hot", "domain_wall", "binary_grover"):
        for dp in (0, 1, 2):
            ra = a_by_key[("test", enc, dp)]
            rb = b_by_key[("test", enc, dp)]
            strata_rows.append(
                {
                    "encoding_name": enc,
                    "depth_p": dp,
                    "plan_a_held_out_groups": 5,
                    "plan_a_mean_cz": float(ra["mean_cz_count"]),
                    "plan_a_mean_depth": float(ra["mean_transpiled_depth"]),
                    "plan_a_feasible_prob": float(ra["pooled_feasible_probability"]["mean"]),
                    "plan_a_optimal_prob": float(ra["pooled_optimal_probability"]["mean"]),
                    "plan_a_cond_cost": float(ra["pooled_conditional_expected_cost"]["mean"]),
                    "plan_a_norm_cond_gap": float(ra["pooled_normalized_conditional_optimality_gap"]["mean"]),
                    "plan_b_held_out_groups": 10,
                    "plan_b_mean_cz": float(rb["mean_cz_count"]),
                    "plan_b_mean_depth": float(rb["mean_transpiled_depth"]),
                    "plan_b_feasible_prob": float(rb["pooled_feasible_probability"]["mean"]),
                    "plan_b_optimal_prob": float(rb["pooled_optimal_probability"]["mean"]),
                    "plan_b_cond_cost": float(rb["pooled_conditional_expected_cost"]["mean"]),
                    "plan_b_norm_cond_gap": float(rb["pooled_normalized_conditional_optimality_gap"]["mean"]),
                }
            )

    # Side-by-side H2 rows (NEVER combined or pooled!)
    h2_cross_plan: list[dict[str, Any]] = []
    for ra, rb in zip(cp16b_h2["comparisons"], cp19_h2["comparisons"], strict=True):
        cid_norm = rb["comparison_id"]
        h2_cross_plan.append(
            {
                "comparison_id": cid_norm,
                "depth_p": int(rb["depth_p"]),
                "encoding_a": rb["encoding_a"],
                "encoding_b": rb["encoding_b"],
                "plan_a_df": int(ra["df"]),
                "plan_a_mean_diff": float(ra["mean_paired_group_diff"]),
                "plan_a_t_stat": float(ra["t_statistic"]),
                "plan_a_raw_p": float(ra["unadjusted_p_value"]),
                "plan_a_holm_p": float(ra["holm_adjusted_p_6_family"]),
                "plan_a_t_ci95": list(ra["ci95_paired_student_t"]),
                "plan_a_boot_ci95": list(ra["ci95_group_cluster_bootstrap"]),
                "plan_a_wtl": f"{ra['strict_wins']}/{ra['ties']}/{ra['strict_losses']}",
                "plan_b_df": int(rb["df"]),
                "plan_b_mean_diff": float(rb["mean_paired_group_diff"]),
                "plan_b_t_stat": float(rb["t_statistic"]),
                "plan_b_raw_p": float(rb["unadjusted_p_value"]),
                "plan_b_holm_p": float(rb["holm_adjusted_p_6_family"]),
                "plan_b_t_ci95": list(rb["ci95_paired_student_t"]),
                "plan_b_boot_ci95": list(rb["ci95_group_cluster_bootstrap"]),
                "plan_b_wtl": f"{rb['strict_wins']}/{rb['ties']}/{rb['strict_losses']}",
                "both_plans_holm_significant": bool(
                    float(ra["holm_adjusted_p_6_family"]) < 0.05 and float(rb["holm_adjusted_p_6_family"]) < 0.05
                ),
            }
        )

    design_matrix = [
        {"dimension": "Training groups", "plan_a": "5 (A->A, D->B, D->E, E->A, E->D)", "plan_b": "15 (all CP-13 train groups incl. D->E, E->D)", "source": "cp15_execution_manifest.json; manifest.json"},
        {"dimension": "Held-out groups (nested)", "plan_a": "5 (A->D, A->E, B->B, B->C, D->D)", "plan_b": "10 (includes all 5 Plan A held-out groups)", "source": "cp15_execution_manifest.json; cp19_provenance_and_protocol.json"},
        {"dimension": "Training / Held-out instances", "plan_a": "15 / 15 (30 total)", "plan_b": "45 / 30 (75 total)", "source": "cp16a_resource_ledger.json; cp18_resource_ledger.json"},
        {"dimension": "Ideal optimization", "plan_a": f"CP-15 (90 problems, 360 restarts, {cp15_manifest['observed_counts_summary']['actual_cobyla_evaluations']} COBYLA evals)", "plan_b": f"CP-17 (270 problems, 2,160 restarts, {cp17_ledger['actual_cobyla_evaluations']} COBYLA evals)", "source": "cp15_execution_manifest.json; cp17_resource_ledger.json"},
        {"dimension": "Noisy Aer evaluation", "plan_a": f"CP-16A (270 circuits x 5 seeds = {cp16a_ledger['total_aer_simulation_runs']} runs, {cp16a_ledger['total_measurement_shots']} shots)", "plan_b": f"CP-18 (675 circuits x 10 seeds = {cp18_ledger['executed_aer_runs']} runs, {cp18_ledger['total_aer_shots']} shots; +18 smoke runs in CP-18.1)", "source": "cp16a_resource_ledger.json; cp18_resource_ledger.json; cp18_1"},
        {"dimension": "Primary inference & audit", "plan_a": "CP-16B & CP-16B.1 (df=4, 6-test Holm)", "plan_b": "CP-19 & CP-18.1/CP-19 check (df=9, 6-test Holm)", "source": "cp16b_1_statistical_audit.json; cp19_h2_primary_comparisons.json"},
        {"dimension": "Held-out one_hot P_feas (p=0 / p=1 / p=2)", "plan_a": f"{a_by_key[('test','one_hot',0)]['pooled_feasible_probability']['mean']:.6f} / {a_by_key[('test','one_hot',1)]['pooled_feasible_probability']['mean']:.6f} / {a_by_key[('test','one_hot',2)]['pooled_feasible_probability']['mean']:.6f}", "plan_b": f"{b_by_key[('test','one_hot',0)]['pooled_feasible_probability']['mean']:.6f} / {b_by_key[('test','one_hot',1)]['pooled_feasible_probability']['mean']:.6f} / {b_by_key[('test','one_hot',2)]['pooled_feasible_probability']['mean']:.6f}", "source": "cp16a_summary; cp18_train_vs_held_out_summary"},
        {"dimension": "Held-out domain_wall P_feas (p=0 / p=1 / p=2)", "plan_a": f"{a_by_key[('test','domain_wall',0)]['pooled_feasible_probability']['mean']:.6f} / {a_by_key[('test','domain_wall',1)]['pooled_feasible_probability']['mean']:.6f} / {a_by_key[('test','domain_wall',2)]['pooled_feasible_probability']['mean']:.6f}", "plan_b": f"{b_by_key[('test','domain_wall',0)]['pooled_feasible_probability']['mean']:.6f} / {b_by_key[('test','domain_wall',1)]['pooled_feasible_probability']['mean']:.6f} / {b_by_key[('test','domain_wall',2)]['pooled_feasible_probability']['mean']:.6f}", "source": "cp16a_summary; cp18_train_vs_held_out_summary"},
        {"dimension": "Held-out binary_grover P_feas (p=0 / p=1 / p=2)", "plan_a": f"{a_by_key[('test','binary_grover',0)]['pooled_feasible_probability']['mean']:.6f} / {a_by_key[('test','binary_grover',1)]['pooled_feasible_probability']['mean']:.6f} / {a_by_key[('test','binary_grover',2)]['pooled_feasible_probability']['mean']:.6f}", "plan_b": f"{b_by_key[('test','binary_grover',0)]['pooled_feasible_probability']['mean']:.6f} / {b_by_key[('test','binary_grover',1)]['pooled_feasible_probability']['mean']:.6f} / {b_by_key[('test','binary_grover',2)]['pooled_feasible_probability']['mean']:.6f}", "source": "cp16a_summary; cp18_train_vs_held_out_summary"},
        {"dimension": "Primary H2 statistical conclusions", "plan_a": "All 6 pairwise diffs significant (0/0/5 each; p_holm <= 1.405e-04)", "plan_b": "All 6 pairwise diffs significant (0/0/10 each; p_holm <= 5.548e-10)", "source": "cp16b_h2_primary_comparisons; cp19_h2_primary_comparisons"},
        {"dimension": "Secondary findings (Kendall's W, norm gap)", "plan_a": f"W={cp16b_kw['p1']['kendalls_w']:.4f} (p=1), W={cp16b_kw['p2']['kendalls_w']:.4f} (p=2); p=2 norm_gap binary=0.2017 vs OH=0.2714 / DW=0.2747", "plan_b": f"W={cp19_kw['depth_p1']['kendalls_w']:.4f} (p=1), W={cp19_kw['depth_p2']['kendalls_w']:.4f} (p=2); p=2 norm_gap binary=0.1310 vs OH=0.1904 / DW=0.1917", "source": "cp16b_kendalls_w; cp19_kendalls_w; strata summaries"},
        {"dimension": "Key limitations", "plan_a": "n=5 groups only; R_C span 164x (A->E vs D->D); D->E/E->D absent; Aer noise only", "plan_b": "Plan A 5 groups nested inside Plan B's 10 groups (never pooled as n=15); D->E/E->D absent from held-out; Aer noise only", "source": "cp16b_1_scientific_claim_audit; cp19_limitations_and_claims"},
    ]

    return {
        "plan_a_train_groups": plan_a_train,
        "plan_a_test_groups": plan_a_test,
        "plan_b_train_groups": plan_b_train,
        "plan_b_test_groups": plan_b_test,
        "plan_a_nested_in_plan_b_held_out": True,
        "strata_comparison": strata_rows,
        "h2_cross_plan": h2_cross_plan,
        "integrated_matrix": design_matrix,
        "cp16a_total_shots": int(cp16a_ledger["total_measurement_shots"]),
        "cp18_total_primary_shots": int(cp18_ledger["total_aer_shots"]),
        "cp19_held_out_shots": int(cp19_prov["dataset_validation"]["num_held_out_shots"]),
    }


def _extract_hardware_and_ablation_summary(root: Path) -> dict[str, Any]:
    """Summarize CP-10 physical QPU pilot vs CP-11.2 Aer vs CP-12.1/12.2 ablation."""
    hw = json.loads((root / "results/cp10_qpu_hardware_results.json").read_text(encoding="utf-8"))
    cp11_val = json.loads((root / "results/cp11_matched_calibration_validation.json").read_text(encoding="utf-8"))
    rcpt = json.loads((root / "results/cp10_submitted_job_receipt.json").read_text(encoding="utf-8"))
    cp11_2 = json.loads((root / "results/cp11_2_reporting_consistency_audit.json").read_text(encoding="utf-8"))
    cp12_1 = json.loads((root / "results/cp12_1_thermal_isolation_audit.json").read_text(encoding="utf-8"))

    # Extract Aer matched from cp11_matched_calibration_validation.json dynamically
    aer_map: dict[str, dict[str, float]] = {}
    for cr in cp11_val["circuits"]:
        cid = str(cr["circuit_id"])
        pm = cr["matched_aer"]["pooled_metrics"]
        aer_map[cid] = {
            "feasible_probability": float(pm["feasible_probability"]),
            "optimal_probability": float(pm["optimal_probability"]),
            "conditional_expected_cost": float(pm["conditional_expected_cost"]),
        }

    qpu_rows: list[dict[str, Any]] = []
    for rec in hw["circuits"]:
        cid = str(rec["circuit_id"])
        m = rec["metrics"]
        aer_m = aer_map[cid]
        qpu_rows.append(
            {
                "circuit_id": cid,
                "shots": int(m["total_shots"]),
                "feasible_probability": float(m["feasible_probability"]),
                "optimal_probability": float(m["optimal_probability"]),
                "conditional_expected_cost": float(m["conditional_expected_cost"]),
                "matched_aer_feasible_probability": aer_m["feasible_probability"],
                "matched_aer_optimal_probability": aer_m["optimal_probability"],
                "matched_aer_conditional_expected_cost": aer_m["conditional_expected_cost"],
            }
        )

    return {
        "schema_version": CP20_SCHEMA_VERSION,
        "cp10_job_receipt": rcpt,
        "cp10_qpu_summary": qpu_rows,
        "cp11_2_matched_validation_note": (
            "CP-11.2 resolved 3 legacy unpooled Wald-vs-Newcombe contradictions via pooled score and Fisher exact tests across "
            "all 36 circuit-metric comparisons; domain_wall_p1/p2 exhibited the largest QPU-vs-matched-Aer degradation "
            f"(domain_wall_p2 P_feas = {next(r['feasible_probability'] for r in qpu_rows if r['circuit_id']=='domain_wall_p2'):.4f} QPU "
            f"vs {next(r['matched_aer_feasible_probability'] for r in qpu_rows if r['circuit_id']=='domain_wall_p2'):.4f} CP-11 matched Aer; "
            f"binary_grover_p2 retained P_feas = {next(r['feasible_probability'] for r in qpu_rows if r['circuit_id']=='binary_grover_p2'):.4f}, "
            f"P* = {next(r['optimal_probability'] for r in qpu_rows if r['circuit_id']=='binary_grover_p2'):.4f})."
        ),
        "cp12_1_ablation_note": (
            "Isolated thermal-relaxation and gate ablations under frozen CP-10.3 Aer noise confirm CZ errors are the #1 driver "
            "and thermal relaxation is #2 for p=2 feasibility degradation across all three encodings, while readout dominates shallow binary_grover_p0."
        ),
        "cp11_2_legacy_contradictions_resolved": len(cp11_2["inference_consistency_summary"]["legacy_unpooled_wald_contradictions_found"]),
        "cp12_1_schema": cp12_1.get("schema_version", "1.0.0"),
        "hardware_scope_warning": (
            "CP-10 is ONE 2,048-shot single-instance (B->D) pilot on ibm_fez (job dcjahae3bgfs73doqkgg, 8 quantum seconds); "
            "Plan A (CP-16A) and Plan B (CP-18) multi-instance benchmarks ran exclusively on frozen AerSimulator, NOT physical hardware."
        ),
    }


def _build_claims_register() -> list[dict[str, str]]:
    return [
        {
            "claim": "Binary rank-one Grover-style projector mixer achieves higher held-out feasibility than domain-wall and one-hot XY at p=1 and p=2",
            "evidence": "CP-16B.1 (df=4, 0/0/5, p_holm <= 1.405e-04) & CP-19 (df=9, 0/0/10, p_holm <= 5.548e-10)",
            "evidence_category": "Confirmatory (within evaluated plans)",
            "status": "Verified",
            "required_qualification": "Applies strictly to tested CP-13 synthetic Duffing distributions, frozen CP-15/CP-17 policies, layout [140..122], and CP-10.3 Aer density-matrix noise.",
        },
        {
            "claim": "Domain-wall path mixer achieves higher held-out feasibility than one-hot XY at p=1 and p=2",
            "evidence": "CP-16B.1 (p_holm=1.32e-11 at p=1; 1.405e-04 at p=2) & CP-19 (5.443e-28 at p=1; 5.548e-10 at p=2)",
            "evidence_category": "Confirmatory (within evaluated plans)",
            "status": "Verified",
            "required_qualification": "Conditional on 5 Plan A / 10 Plan B realized held-out groups (nested splits, not pooled as n=15).",
        },
        {
            "claim": "Held-out sequence groups agree unanimously on encoding feasibility ordering (binary > domain-wall > one-hot)",
            "evidence": "Kendall's W = 1.0000 in Plan A (p=1,2) and Plan B (p=1,2)",
            "evidence_category": "Secondary descriptive concordance",
            "status": "Verified",
            "required_qualification": "Kendall's W measures rank concordance among tested groups only; cannot prove universal encoding superiority.",
        },
        {
            "claim": "Higher feasibility automatically implies better conditional solution quality E[C|F] or normalized gap",
            "evidence": "Plan B held-out: binary_grover p=1 P_feas=0.8909 has norm_gap=0.2751 vs domain_wall p=2 P_feas=0.5846 with norm_gap=0.1917",
            "evidence_category": "Unsupported / refuted descriptively",
            "status": "Rejected",
            "required_qualification": "Feasibility preservation and objective concentration inside the feasible subspace must always be analyzed separately (H3).",
        },
        {
            "claim": "Higher circuit CZ count / depth causes lower noisy feasibility across encodings",
            "evidence": "CP-19 Pearson r = -0.8869 across 9 strata; CP-12.1 controlled CZ ablation confirms CZ #1 mechanism for p=2 single-instance",
            "evidence_category": "Observational cross-strata correlation (Plan B); causal in CP-12.1 Aer ablation (B->D only)",
            "status": "Qualify",
            "required_qualification": "Do not state cross-encoding CP-19 r = -0.8869 as causal proof alone; cite controlled ablation scope accurately.",
        },
        {
            "claim": "Depth p=2 reduces normalized conditional optimality gap vs p=0 and p=1 on held-out Plan B",
            "evidence": "CP-19 exploratory contrasts (no p-values): binary -0.1478, DW -0.0846, OH -0.0826",
            "evidence_category": "Exploratory / descriptive only",
            "status": "Verified (exploratory)",
            "required_qualification": "All vs-p=0 comparisons were reclassified exploratory/descriptive in CP-16B.1 and have zero confirmatory status.",
        },
        {
            "claim": "CP-13 failure groups D->E and E->D are recovered by QAOA out-of-sample",
            "evidence": "D->E and E->D sit exclusively in training (never in held-out), and noisy P* on them remains ~0.002-0.097",
            "evidence_category": "Unsupported",
            "status": "Rejected",
            "required_qualification": "Explicitly disclose D->E and E->D absence from both Plan A and Plan B held-out splits.",
        },
        {
            "claim": "Quantum advantage or replacement of classical O(LM^2) DP solver",
            "evidence": "CP-02 DP solves 25-state problem exactly in microseconds; zero QAOA speedup established",
            "evidence_category": "Unsupported",
            "status": "Rejected",
            "required_qualification": "This benchmark investigates constraint-preserving QAOA mixer noise trade-offs, NOT quantum advantage.",
        },
        {
            "claim": "Physical IBM Quantum hardware validates all Plan A and Plan B conclusions",
            "evidence": "CP-10 executed ONE 2,048-shot single-instance job (dcjahae3bgfs73doqkgg); Plan A & B are Aer-only",
            "evidence_category": "Insufficient for broad QPU generalization",
            "status": "Qualify",
            "required_qualification": "State CP-10 single-instance pilot scope; never conflate Aer simulations with multi-instance physical QPU execution.",
        },
    ]


def _build_integrated_workbook(
    *,
    root: Path,
    dest_path: Path,
    matrix_rows: Sequence[Mapping[str, Any]],
    strata_rows: Sequence[Mapping[str, Any]],
    h2_cross_plan: Sequence[Mapping[str, Any]],
    claims: Sequence[Mapping[str, str]],
    provenance: Mapping[str, Any],
    hw_summary: Mapping[str, Any],
) -> str:
    """Copy verified baseline workbook preserving all 20 sheets and append 6 CP-20 sheets."""
    src_wb_path = root / VERIFIED_BASELINE_WORKBOOK_REL
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_wb_path, dest_path)

    wb = openpyxl.load_workbook(dest_path)
    header_fill = PatternFill(start_color="1B4F72", end_color="1B4F72", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True, size=10)
    bold_font = Font(bold=True, size=10)

    def _add_table_sheet(title: str, headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
        if title in wb.sheetnames:
            del wb[title]
        ws = wb.create_sheet(title=title)
        ws.append(list(headers))
        for cell in ws[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        for row in rows:
            ws.append(list(row))
        for col_idx, h in enumerate(headers, start=1):
            col_letter = openpyxl.utils.get_column_letter(col_idx)
            max_len = max([len(str(h))] + [len(str(r[col_idx - 1])) for r in rows[:40]])
            ws.column_dimensions[col_letter].width = min(46, max(14, max_len + 3))
        ws.freeze_panes = "A2"

    _add_table_sheet(
        "CP20_CrossPlan_Matrix",
        ["Dimension", "Plan A (n=5 held-out groups)", "Plan B (n=10 held-out groups, nested)", "Primary Source Artifact"],
        [[r["dimension"], r["plan_a"], r["plan_b"], r["source"]] for r in matrix_rows],
    )
    _add_table_sheet(
        "CP20_HeldOut_Strata",
        [
            "Encoding", "Depth p",
            "Plan A P(Feas)", "Plan A P*", "Plan A Cond Cost", "Plan A Norm Gap",
            "Plan B P(Feas)", "Plan B P*", "Plan B Cond Cost", "Plan B Norm Gap",
        ],
        [
            [
                r["encoding_name"], r["depth_p"],
                r["plan_a_feasible_prob"], r["plan_a_optimal_prob"], r["plan_a_cond_cost"], r["plan_a_norm_cond_gap"],
                r["plan_b_feasible_prob"], r["plan_b_optimal_prob"], r["plan_b_cond_cost"], r["plan_b_norm_cond_gap"],
            ]
            for r in strata_rows
        ],
    )
    _add_table_sheet(
        "CP20_H2_Holm_Separate",
        [
            "Comparison", "Depth p",
            "Plan A df", "Plan A Mean Diff", "Plan A t", "Plan A Raw p", "Plan A Holm p", "Plan A W/T/L",
            "Plan B df", "Plan B Mean Diff", "Plan B t", "Plan B Raw p", "Plan B Holm p", "Plan B W/T/L",
            "Nested Note",
        ],
        [
            [
                r["comparison_id"], r["depth_p"],
                r["plan_a_df"], r["plan_a_mean_diff"], r["plan_a_t_stat"], r["plan_a_raw_p"], r["plan_a_holm_p"], r["plan_a_wtl"],
                r["plan_b_df"], r["plan_b_mean_diff"], r["plan_b_t_stat"], r["plan_b_raw_p"], r["plan_b_holm_p"], r["plan_b_wtl"],
                "Separate Holm families; never pooled",
            ]
            for r in h2_cross_plan
        ],
    )
    _add_table_sheet(
        "CP20_Claims_Register",
        ["Scientific Claim", "Evidence", "Category", "Status", "Required Qualification"],
        [[c["claim"], c["evidence"], c["evidence_category"], c["status"], c["required_qualification"]] for c in claims],
    )
    _add_table_sheet(
        "CP20_Hardware_Pilot",
        ["Circuit ID (CP-10 ibm_fez)", "Shots", "QPU Feasible Prob", "QPU Optimal Prob P*", "QPU Cond Expected Cost"],
        [[r["circuit_id"], r["shots"], r["feasible_probability"], r["optimal_probability"], r["conditional_expected_cost"]] for r in hw_summary["cp10_qpu_summary"]],
    )
    prov_rows = [[rel, info["expected"], "Verified SHA-256"] for rel, info in provenance["protected_files_verified"].items()]
    prov_rows.append(["CP-20 Baseline Workbook", VERIFIED_BASELINE_WORKBOOK_REL, "20 historical sheets copied intact"])
    _add_table_sheet(
        "CP20_Provenance_Index",
        ["Artifact Relpath", "Verified SHA-256 / Reference", "Audit Status"],
        prov_rows,
    )

    wb["CP20_CrossPlan_Matrix"]["A1"].font = bold_font
    wb["CP20_CrossPlan_Matrix"]["A1"].font = header_font
    wb.save(dest_path)
    wb.close()
    return _file_sha256(dest_path)


def _generate_cp20_figures(
    *,
    fig_dir: Path,
    strata_rows: Sequence[Mapping[str, Any]],
    h2_cross_plan: Sequence[Mapping[str, Any]],
    hw_summary: Mapping[str, Any],
    root: Path,
) -> dict[str, str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    colors = {"one_hot": "#1b4f72", "domain_wall": "#b9770e", "binary_grover": "#196f3d"}
    labels = {"one_hot": "One-hot XY (10Q)", "domain_wall": "Domain-wall (8Q)", "binary_grover": "Binary Grover-style (6Q)"}

    # Figure 1: Research workflow & nested design diagram
    fig, ax = plt.subplots(figsize=(12.2, 4.4))
    ax.axis("off")
    boxes = [
        (0.02, 0.25, 0.17, 0.55, "#ebf5fb", "CP-01 / CP-02\nDuffing Weak-Form\n+ Exact DP (M=5, L=2)\ngamma_s = 0.05"),
        (0.22, 0.25, 0.18, 0.55, "#fef9e7", "CP-03..CP-07\n3 Constraint-Preserving\nQAOA Encodings\n(10Q OH / 8Q DW / 6Q Bin)"),
        (0.43, 0.55, 0.22, 0.35, "#eafaf1", "Plan A (CP-15/16A/16B.1)\n5 Train / 5 Held-Out Groups\n(15/15 inst, 5 Aer seeds)\ndf=4, Holm 6-test"),
        (0.43, 0.08, 0.22, 0.35, "#e8f8f5", "Plan B (CP-17/18/18.1/19)\n15 Train / 10 Held-Out Groups\n(45/30 inst, 10 Aer seeds)\ndf=9, Holm 6-test (Nested)"),
        (0.69, 0.55, 0.28, 0.35, "#f4ecf7", "CP-10..CP-12.2 Hardware & Ablation\n1 Single-Instance ibm_fez Pilot\n(dcjahae3bgfs73doqkgg, 8s QPU)\n+ Isolated Noise Ablations"),
        (0.69, 0.08, 0.28, 0.35, "#fdedec", "CP-20 Synthesis Audit\nStrict Offline Reconciliation\nZero Sample Pooling\nClaims & Workbook Check"),
    ]
    for x, y, w, h, fc, txt in boxes:
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.015", facecolor=fc, edgecolor="#2c3e50", linewidth=1.2)
        ax.add_patch(rect)
        ax.text(x + w / 2.0, y + h / 2.0, txt, ha="center", va="center", fontsize=8.3, color="#17202a")
    for x1, y1, x2, y2 in ((0.195, 0.52, 0.215, 0.52), (0.405, 0.62, 0.425, 0.72), (0.405, 0.42, 0.425, 0.25), (0.655, 0.72, 0.685, 0.72), (0.655, 0.25, 0.685, 0.25)):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops={"arrowstyle": "->", "lw": 1.6, "color": "#2c3e50"})
    ax.set_title("Research Pipeline, Nested Plan A/Plan B Structure & CP-20 Synthesis Architecture", fontsize=12, fontweight="bold")
    fig.tight_layout()
    f1 = fig_dir / "cp20_research_workflow_and_design.png"
    fig.savefig(f1, dpi=300)
    plt.close(fig)

    # Figure 2: Separate Plan A (n=5) vs Plan B (n=10) Held-Out Feasibility & H2 Summary
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2), sharey=True)
    x = np.arange(3)
    width = 0.25
    by_ed = {(r["encoding_name"], int(r["depth_p"])): r for r in strata_rows}
    for ax, plan_prefix, subtitle in (
        (axes[0], "plan_a", "Plan A Held-Out (n = 5 groups, df = 4)\nAll 6 H2 p_holm <= 1.405e-04, W = 1.0"),
        (axes[1], "plan_b", "Plan B Held-Out (n = 10 groups, df = 9; Nested)\nAll 6 H2 p_holm <= 5.548e-10, W = 1.0"),
    ):
        for i, enc in enumerate(("one_hot", "domain_wall", "binary_grover")):
            vals = [float(by_ed[(enc, dp)][f"{plan_prefix}_feasible_prob"]) for dp in (0, 1, 2)]
            bars = ax.bar(x + (i - 1) * width, vals, width, color=colors[enc], label=labels[enc], alpha=0.92)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2.0, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels(["p = 0 (Baseline)", "p = 1", "p = 2"], fontsize=9.5)
        ax.set_title(subtitle, fontsize=10.5, fontweight="bold")
        ax.set_ylim(0.0, 1.08)
        ax.grid(alpha=0.25, axis="y", linestyle="--")
    axes[0].set_ylabel("Mean Held-Out Group Feasibility Probability P(Feas)", fontsize=10)
    h2, l2 = axes[1].get_legend_handles_labels()
    fig.legend(h2, l2, loc="lower center", ncol=3, frameon=True, fontsize=9.0, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle("Cross-Plan Held-Out Feasibility Separation (Plans Kept Strictly Unpooled)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0.0, 0.09, 1.0, 0.95])
    f2 = fig_dir / "cp20_cross_plan_feasibility_and_h2.png"
    fig.savefig(f2, dpi=300)
    plt.close(fig)

    # Figure 3: Depth vs Feasibility (Panel A) & Depth vs Normalized Conditional Gap (Panel B) on Plan A & Plan B
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.4))
    depths = [0, 1, 2]
    for enc in ("one_hot", "domain_wall", "binary_grover"):
        pf_a = [float(by_ed[(enc, d)]["plan_a_feasible_prob"]) for d in depths]
        pf_b = [float(by_ed[(enc, d)]["plan_b_feasible_prob"]) for d in depths]
        ng_a = [float(by_ed[(enc, d)]["plan_a_norm_cond_gap"]) for d in depths]
        ng_b = [float(by_ed[(enc, d)]["plan_b_norm_cond_gap"]) for d in depths]
        axes[0].plot(depths, pf_a, linestyle="--", marker="s", color=colors[enc], label=f"{labels[enc]} (Plan A)")
        axes[0].plot(depths, pf_b, linestyle="-", marker="o", color=colors[enc], label=f"{labels[enc]} (Plan B)")
        axes[1].plot(depths, ng_a, linestyle="--", marker="s", color=colors[enc], label=f"{labels[enc]} (Plan A)")
        axes[1].plot(depths, ng_b, linestyle="-", marker="o", color=colors[enc], label=f"{labels[enc]} (Plan B)")
    axes[0].set_title("Feasibility vs. QAOA Depth (p=0 -> p=1 -> p=2)", fontsize=10.5, fontweight="bold")
    axes[0].set_ylabel("Held-Out Group Mean P(Feas)", fontsize=10)
    axes[1].set_title("Normalized Conditional Optimality Gap vs. Depth", fontsize=10.5, fontweight="bold")
    axes[1].set_ylabel("Normalized Cond. Gap (lower = better)", fontsize=10)
    for ax in axes:
        ax.set_xticks(depths)
        ax.set_xticklabels(["p = 0", "p = 1", "p = 2"])
        ax.grid(alpha=0.25, linestyle="--")
    h3, l3 = axes[1].get_legend_handles_labels()
    fig.legend(h3, l3, loc="lower center", ncol=3, frameon=True, fontsize=8.2, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle("Depth Trade-Offs: Feasibility Loss vs. Conditional Objective Quality", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0.0, 0.12, 1.0, 0.95])
    f3 = fig_dir / "cp20_depth_vs_feasibility_and_quality.png"
    fig.savefig(f3, dpi=300)
    plt.close(fig)

    # Figure 4: CP-10 Physical ibm_fez QPU Pilot vs CP-11 Matched Aer Feasibility
    cp11_val = json.loads((root / "results/cp11_matched_calibration_validation.json").read_text(encoding="utf-8"))
    # Extract QPU & Matched Aer feasibility directly cleanly
    cids = ["one_hot_p0", "one_hot_p1", "one_hot_p2", "domain_wall_p0", "domain_wall_p1", "domain_wall_p2", "binary_grover_p0", "binary_grover_p1", "binary_grover_p2"]
    hw_map = {r["circuit_id"]: float(r["feasible_probability"]) for r in hw_summary["cp10_qpu_summary"]}
    aer_map = {str(cr["circuit_id"]): float(cr["matched_aer"]["pooled_metrics"]["feasible_probability"]) for cr in cp11_val["circuits"]}
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    xc = np.arange(len(cids))
    w = 0.36
    qpu_vals = [hw_map[c] for c in cids]
    aer_vals = [aer_map.get(c, 0.0) for c in cids]
    ax.bar(xc - w / 2, aer_vals, w, color="#2874a6", label="CP-11 Matched Calibration Aer (20,480 shots)")
    ax.bar(xc + w / 2, qpu_vals, w, color="#cb4335", label="CP-10 Physical ibm_fez QPU Pilot (2,048 shots)")
    ax.set_xticks(xc)
    ax.set_xticklabels(cids, rotation=30, ha="right", fontsize=8.5)
    ax.set_ylabel("Feasibility Probability P(Feas)", fontsize=10)
    ax.set_ylim(0.0, 1.08)
    ax.set_title("Single-Instance B->D Pilot: Physical ibm_fez QPU vs. Matched Calibration Aer", fontsize=11.5, fontweight="bold")
    ax.grid(alpha=0.25, axis="y", linestyle="--")
    ax.legend(frameon=True, fontsize=9)
    fig.tight_layout()
    f4 = fig_dir / "cp20_pilot_aer_vs_qpu.png"
    fig.savefig(f4, dpi=300)
    plt.close(fig)

    return {
        f"{CP20_RESULTS_DIR_REL}/figures/cp20_research_workflow_and_design.png": _file_sha256(f1),
        f"{CP20_RESULTS_DIR_REL}/figures/cp20_cross_plan_feasibility_and_h2.png": _file_sha256(f2),
        f"{CP20_RESULTS_DIR_REL}/figures/cp20_depth_vs_feasibility_and_quality.png": _file_sha256(f3),
        f"{CP20_RESULTS_DIR_REL}/figures/cp20_pilot_aer_vs_qpu.png": _file_sha256(f4),
    }


def run_cp20_synthesis(
    repo_root: str | Path = ".",
    *,
    write_outputs: bool = True,
) -> dict[str, Any]:
    """Run complete offline CP-20 synthesis, workbook export, and figure creation."""
    root = Path(repo_root).resolve()
    provenance = _verify_all_provenance(root)
    research_design = _build_research_design_summary()
    cross_plan = _extract_plan_comparison(root)
    hw_summary = _extract_hardware_and_ablation_summary(root)
    claims = _build_claims_register()

    sha_manifest: dict[str, str] = {}
    out_dir = root / CP20_RESULTS_DIR_REL
    if write_outputs:
        fig_hashes = _generate_cp20_figures(
            fig_dir=out_dir / "figures",
            strata_rows=cross_plan["strata_comparison"],
            h2_cross_plan=cross_plan["h2_cross_plan"],
            hw_summary=hw_summary,
            root=root,
        )
        sha_manifest.update(fig_hashes)

        wb_sha = _build_integrated_workbook(
            root=root,
            dest_path=root / CP20_WORKBOOK_REL,
            matrix_rows=cross_plan["integrated_matrix"],
            strata_rows=cross_plan["strata_comparison"],
            h2_cross_plan=cross_plan["h2_cross_plan"],
            claims=claims,
            provenance=provenance,
            hw_summary=hw_summary,
        )
        sha_manifest[CP20_WORKBOOK_REL] = wb_sha

        json_docs = {
            "cp20_provenance_report.json": provenance,
            "cp20_research_design_and_architecture.json": research_design,
            "cp20_integrated_results_matrix.json": {
                "schema_version": CP20_SCHEMA_VERSION,
                "nested_split_disclosure": "Plan A (5 held-out groups) is strictly nested inside Plan B (10 held-out groups); never combined as n=15.",
                "integrated_matrix": cross_plan["integrated_matrix"],
                "strata_comparison": cross_plan["strata_comparison"],
            },
            "cp20_cross_plan_h2_and_kendalls_w.json": {
                "schema_version": CP20_SCHEMA_VERSION,
                "plan_a_held_out_groups": cross_plan["plan_a_test_groups"],
                "plan_b_held_out_groups": cross_plan["plan_b_test_groups"],
                "plan_a_nested_in_plan_b_held_out": cross_plan["plan_a_nested_in_plan_b_held_out"],
                "h2_cross_plan": cross_plan["h2_cross_plan"],
            },
            "cp20_claims_register.json": {
                "schema_version": CP20_SCHEMA_VERSION,
                "claims": claims,
            },
            "cp20_hardware_vs_simulation_summary.json": hw_summary,
        }
        for fname, payload in json_docs.items():
            rel = f"{CP20_RESULTS_DIR_REL}/{fname}"
            sha_manifest[rel] = _write_json(root / rel, payload)

        sha_manifest[f"{CP20_RESULTS_DIR_REL}/cp20_integrated_results_matrix.csv"] = _write_csv(
            out_dir / "cp20_integrated_results_matrix.csv",
            ["dimension", "plan_a", "plan_b", "source"],
            cross_plan["integrated_matrix"],
        )
        sha_manifest[f"{CP20_RESULTS_DIR_REL}/cp20_claims_register.csv"] = _write_csv(
            out_dir / "cp20_claims_register.csv",
            ["claim", "evidence", "evidence_category", "status", "required_qualification"],
            claims,
        )

    return {
        "provenance": provenance,
        "research_design": research_design,
        "cross_plan": cross_plan,
        "hw_summary": hw_summary,
        "claims": claims,
        "sha_manifest": sha_manifest,
    }

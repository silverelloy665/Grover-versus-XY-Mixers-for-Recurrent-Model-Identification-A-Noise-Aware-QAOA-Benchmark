"""CP-07 controlled COBYLA variational optimization benchmark (ideal statevector)."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import importlib.metadata as importlib_metadata
import json
from pathlib import Path
import platform

import numpy as np

from qaoa_model_selection.circuits import build_qaoa_circuit
from qaoa_model_selection.dynamics import generate_switching_duffing_benchmark
from qaoa_model_selection.encodings import (
    BinaryGroverEncoding,
    DomainWallEncoding,
    OneHotEncoding,
)
from qaoa_model_selection.optimisation import (
    COBYLAOptimizerConfig,
    compute_cost_normalization,
    normalize_expected_cost,
    optimize_qaoa_parameters,
    solve_exhaustive,
)
from qaoa_model_selection.simulation import evaluate_qaoa_statevector


def _collect_software_versions() -> dict[str, str]:
    """Return installed versions of the pinned scientific/quantum stack."""
    packages = (
        "qiskit",
        "qiskit-aer",
        "qiskit-ibm-runtime",
        "numpy",
        "scipy",
        "matplotlib",
        "pytest",
    )
    versions = {"python": platform.python_version()}
    for pkg in packages:
        versions[pkg] = importlib_metadata.version(pkg)
    return versions


def main() -> None:
    """Run controlled p=0, 1, 2 ideal-statevector optimization benchmark."""
    dataset = generate_switching_duffing_benchmark()
    raw_costs = dataset.cost_result.raw_costs
    labels = dataset.cost_result.candidate_labels
    gamma_s = 0.05

    ex_ref = solve_exhaustive(
        raw_costs, switching_penalty=gamma_s, candidate_labels=labels
    )
    norm_info = compute_cost_normalization(raw_costs, switching_penalty=gamma_s)

    cfg = COBYLAOptimizerConfig(
        num_restarts=8,
        max_evaluations=250,
        rhobeg=0.5,
        tol=1e-4,
        seed=42,
    )
    encodings = (OneHotEncoding(), DomainWallEncoding(), BinaryGroverEncoding())

    print("=== CP-07 Controlled Ideal-Statevector QAOA Optimization Benchmark ===")
    print(f"Classical exact optimum (CP-02):   {ex_ref.best_labels} -> C* = {ex_ref.min_cost:.8f}")
    print(f"Classical runner-up (CP-02):       {ex_ref.second_best_labels} -> C_2 = {ex_ref.runner_up_cost:.8f}")
    print(f"Classical optimality gap:          {ex_ref.optimality_gap:.8f}")
    print(
        f"Cost normalization: C_min={norm_info.c_min:.6f}, C_max={norm_info.c_max:.6f}, "
        f"R_C={norm_info.cost_range:.6f}"
    )
    print(
        f"COBYLA config: restarts={cfg.num_restarts}, max_evals/restart={cfg.max_evaluations}, "
        f"total_budget={cfg.num_restarts * cfg.max_evaluations}, rhobeg={cfg.rhobeg}, "
        f"tol={cfg.tol}, seed={cfg.seed}, bounds=[0, 2*pi]"
    )

    p0_records: list[dict[str, object]] = []
    opt_summaries = []

    print("\n--- p = 0 Unoptimized Uniform Baseline ---")
    for enc in encodings:
        sim0 = evaluate_qaoa_statevector(
            build_qaoa_circuit(enc, raw_costs, gamma_s, gammas=(), betas=())
        )
        norm0 = normalize_expected_cost(sim0.expected_objective, norm_info)
        print(
            f"  {enc.name:<14s} | <C>={sim0.expected_objective:.6f} "
            f"(norm={norm0:.6f}) | P(B,D)={sim0.optimal_assignment_probability:.6f} | "
            f"gap={sim0.expected_objective_gap:.6f} | P(Feas)={sim0.feasible_probability:.8f}"
        )
        p0_records.append(
            {
                "encoding_name": enc.name,
                "depth_p": 0,
                "expected_cost": sim0.expected_objective,
                "normalized_cost": norm0,
                "optimal_probability": sim0.optimal_assignment_probability,
                "optimality_gap": sim0.expected_objective_gap,
                "feasible_probability": sim0.feasible_probability,
                "normalization_error": sim0.normalization_error,
            }
        )

    print("\n--- Controlled COBYLA Optimization Results (p = 1, 2) ---")
    header = (
        f"{'Encoding':<14s} | {'p':>1s} | {'Best <C>':>9s} | {'Med <C>':>9s} | "
        f"{'Mean <C>':>9s} | {'Worst <C>':>9s} | {'Best Norm':>9s} | "
        f"{'Best P*':>8s} | {'Med P*':>8s} | {'Best Gap':>9s} | "
        f"{'Mean Evals':>10s} | {'OK/Lim':>6s}"
    )
    print(header)
    print("-" * len(header))

    for depth_p in (1, 2):
        for enc in encodings:
            summary = optimize_qaoa_parameters(
                encoding=enc,
                cost_matrix=raw_costs,
                switching_penalty=gamma_s,
                depth_p=depth_p,
                config=cfg,
            )
            opt_summaries.append(summary)
            print(
                f"{summary.encoding_name:<14s} | {summary.depth_p:>1d} | "
                f"{summary.best_expected_cost:>9.6f} | {summary.median_expected_cost:>9.6f} | "
                f"{summary.mean_expected_cost:>9.6f} | {summary.worst_expected_cost:>9.6f} | "
                f"{summary.best_normalized_cost:>9.6f} | {summary.best_optimal_probability:>8.6f} | "
                f"{summary.median_optimal_probability:>8.6f} | {summary.best_optimality_gap:>9.6f} | "
                f"{summary.mean_evaluations:>10.2f} | "
                f"{summary.successful_terminations:>2d}/{summary.eval_limit_hits:<3d}"
            )

    print("\n--- Best-Run Normalized vs Circuit Angles ---")
    for summary in opt_summaries:
        best = summary.restarts[summary.best_restart_index]
        print(
            f"  {summary.encoding_name:<14s} (p={summary.depth_p}, restart={best.restart_index}): "
            f"Delta_total={summary.mixer_total_width:.6f}\n"
            f"    norm gammas={[round(v, 6) for v in best.final_normalized_gammas]}, "
            f"norm betas={[round(v, 6) for v in best.final_normalized_betas]}\n"
            f"    circ gammas={[round(v, 6) for v in best.final_circuit_gammas]}, "
            f"circ betas={[round(v, 6) for v in best.final_circuit_betas]}"
        )

    # Check OH vs DW equivalence across p=1 and p=2 best runs
    by_key = {(s.encoding_name, s.depth_p): s for s in opt_summaries}
    print("\n--- One-Hot vs Domain-Wall Equivalence Check ---")
    for p_val in (1, 2):
        s_oh = by_key[("one_hot", p_val)]
        s_dw = by_key[("domain_wall", p_val)]
        cost_diff = abs(s_oh.best_expected_cost - s_dw.best_expected_cost)
        prob_diff = abs(s_oh.best_optimal_probability - s_dw.best_optimal_probability)
        print(
            f"  p={p_val}: |Best<C>_OH - Best<C>_DW| = {cost_diff:.3e}, "
            f"|BestP*_OH - BestP*_DW| = {prob_diff:.3e}"
        )

    # Save machine-readable JSON to results/cp07_ideal_optimization.json
    repo_root = Path(__file__).resolve().parents[1]
    out_path = repo_root / "results" / "cp07_ideal_optimization.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "software_versions": _collect_software_versions(),
        "problem": {
            "true_regimes": list(dataset.true_regime_labels),
            "candidate_labels": list(labels),
            "switching_penalty": gamma_s,
            "raw_cost_matrix": raw_costs.tolist(),
            "classical_optimum_labels": list(ex_ref.best_labels) if ex_ref.best_labels else None,
            "classical_min_cost": ex_ref.min_cost,
            "classical_runner_up_labels": (
                list(ex_ref.second_best_labels) if ex_ref.second_best_labels else None
            ),
            "classical_runner_up_cost": ex_ref.runner_up_cost,
            "classical_optimality_gap": ex_ref.optimality_gap,
            "cost_normalization": asdict(norm_info),
        },
        "optimizer_config": asdict(cfg),
        "p0_baseline": p0_records,
        "optimization_summaries": [asdict(s) for s in opt_summaries],
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved machine-readable results to: {out_path}")


if __name__ == "__main__":
    main()

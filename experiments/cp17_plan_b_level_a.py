"""Experiment script for CP-17: Plan B Level A Statevector optimization and H6 selection."""

from __future__ import annotations

import argparse
from pathlib import Path

from qaoa_model_selection.simulation.cp17_plan_b_level_a import (
    CP17_RESULTS_DIR_REL,
    run_cp17_plan_b_level_a,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run CP-17 Plan B Level A noiseless Statevector COBYLA optimization and H6 selection."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repository root directory.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help="Worker processes for parallel optimization and H6 scoring.",
    )
    args = parser.parse_args()

    out = run_cp17_plan_b_level_a(
        args.repo_root,
        max_workers=args.max_workers,
        write_outputs=True,
    )
    ledger = out["resource_ledger"]
    val = out["validation_report"]
    pols = out["selected_shared_policies"]["selected_policies"]

    print(
        f"CP-17 completed in {ledger['total_wall_seconds']:.2f} s "
        f"(opt={ledger['optimization_wall_seconds']:.2f} s, "
        f"h6={ledger['h6_scoring_wall_seconds']:.2f} s, "
        f"p0={ledger['p0_reference_wall_seconds']:.2f} s, "
        f"workers={ledger['worker_processes_used']})."
    )
    print(
        f"Actual COBYLA evals: {ledger['actual_cobyla_evaluations']} / "
        f"{ledger['configured_max_cobyla_evaluations']} max | "
        f"H6 evals: {ledger['h6_candidate_scoring_evaluations']} | "
        f"p=0 evals: {ledger['p0_training_reference_evaluations']}"
    )
    print(f"Validation all_passed: {val['all_passed']}")
    for p in pols:
        print(
            f"  {p['policy_key']}: cand={p['candidate_id']} | "
            f"J_train={p['group_weighted_j_train']:.6f} | "
            f"P*_train={p['group_weighted_opt_prob']:.6f} | "
            f"held_out_used={p['held_out_instances_used']}"
        )
    print(f"Artifacts saved under: {args.repo_root / CP17_RESULTS_DIR_REL}")


if __name__ == "__main__":
    main()

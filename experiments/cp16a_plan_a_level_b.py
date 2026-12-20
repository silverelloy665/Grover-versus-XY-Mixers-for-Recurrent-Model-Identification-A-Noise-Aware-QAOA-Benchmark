"""Experiment script for CP-16A: Plan A Level B frozen-noise Aer evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path

from qaoa_model_selection.simulation.cp16a_plan_a_level_b import (
    CP16A_RESULTS_DIR_REL,
    run_cp16a_plan_a_level_b,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run CP-16A Plan A Level B Aer density-matrix evaluation under frozen CP-10.3 calibration."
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
        help="Maximum worker processes for Aer simulation (defaults to min(cpu_count, 8)).",
    )
    args = parser.parse_args()

    out = run_cp16a_plan_a_level_b(
        args.repo_root,
        max_workers=args.max_workers,
        write_outputs=True,
    )
    ledger = out["resource_ledger"]
    val = out["validation_report"]
    manifest = out["execution_manifest"]

    print(f"CP-16A completed in {ledger['total_wall_seconds']:.2f} s "
          f"(Aer sim {ledger['aer_simulation_wall_seconds']:.2f} s, "
          f"{ledger['worker_processes_used']} workers).")
    print(f"Circuits: {ledger['unique_circuit_configurations']} "
          f"({ledger['unique_circuit_configurations_train']} train + "
          f"{ledger['unique_circuit_configurations_held_out']} held-out)")
    print(f"Aer runs: {ledger['total_aer_simulation_runs']} | Total shots: {ledger['total_measurement_shots']}")
    print(f"Frozen noise model SHA-256: {manifest['input_verification']['cp10_noise_model_sha256']}")
    print(f"Validation all_passed: {val['all_passed']}")
    print(f"Artifacts written under: {args.repo_root / CP16A_RESULTS_DIR_REL}")


if __name__ == "__main__":
    main()

"""CP-10 Physical IBM QPU Pilot CLI: preflight, gated execution, and offline analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from qaoa_model_selection.simulation.hardware_pilot import (
    DEFAULT_PILOT_SHOTS,
    analyze_hardware_results,
    execute_approved_qpu_job,
    run_preflight_stage,
)
from qaoa_model_selection.simulation.noise_model import PREFERRED_BACKEND_NAME


def _print_preflight_summary(manifest: dict[str, Any]) -> None:
    b = manifest["backend"]
    cal = manifest["calibration_snapshot"]
    usage = manifest["usage_budget"]
    plan = manifest["submission_plan"]
    layout = manifest["physical_layout"]

    print("=== CP-10 Pre-Submission Preflight Report (NO QPU JOB SUBMITTED) ===")
    print(f"Backend:            {b['backend_name']} (v{b['backend_version']}, qubits={b['num_qubits']}, simulator={b['is_simulator']})")
    print(f"Status:             operational={b['operational']} ({b['status_msg']}), pending_jobs={b['pending_jobs']}")
    print(f"Native basis gates: {b['native_basis_gates']}")
    print(f"Snapshot file:      {cal['snapshot_file']}")
    print(f"Snapshot SHA-256:   {cal['snapshot_sha256']}")
    print(f"Retrieved (UTC):    {cal['retrieval_timestamp_utc']}")
    print(f"Calib updated (UTC):{cal['calibration_last_update_utc']}")
    print(f"CP-10 Aer NM hash:  {cal['cp10_local_aer_noise_model_sha256']}")
    print(f"Layout decision:    {layout['selection_decision']}")
    print(f"10Q Subgraph:       {layout['ordered_10q_prefix']}")
    print(f"Instances:          {usage['instances']}")
    usage_checked = usage.get("usage_checked_utc", "unavailable")
    print(
        f"QPU usage (checked {usage_checked}, period {usage['usage_period']}): "
        f"consumed={usage['usage_consumed_seconds']}s / limit={usage['usage_limit_seconds']}s "
        f"(remaining={usage['usage_remaining_seconds']}s, limit_reached={usage['usage_limit_reached']})"
    )
    if manifest.get("supersedes_manifest"):
        sup = manifest["supersedes_manifest"]
        print(f"Supersedes:         {sup['superseded_manifest_file']} ({sup['superseded_manifest_sha256'][:16]}...)")
    print(f"Sampler API:        {plan['sampler_api']} | mode={plan['execution_mode']} | session={plan['session_used']}")
    print(f"Sampler options:    {plan['sampler_options']}")
    print(f"QPY bundle:         {plan['compiled_qpy_file']} (sha256={plan['compiled_qpy_sha256']})")
    print(f"Proposed PUBs:      {plan['num_circuits']} circuits x {plan['shots_per_circuit']} shots = {plan['total_shots']} total shots")
    print(f"Manifest file:      {manifest.get('preflight_manifest_file', 'results/cp10_qpu_preflight.json')}")
    print(f"Manifest SHA-256:   {manifest['manifest_sha256']}")
    print("")
    print("--- Compiled Circuits & Noiseless Validation Gate ---")
    for rec in manifest["circuits"]:
        dur_us = (
            f"{rec['estimated_duration_seconds'] * 1e6:.2f} us"
            if rec["estimated_duration_seconds"] is not None
            else "unavailable"
        )
        print(
            f"  [{rec['pub_index']}] {rec['circuit_id']:16s} | width={rec['compiled_width']} active={rec['active_physical_qubits']} "
            f"| depth={rec['transpiled_depth']:4d} | 1Q={rec['one_qubit_gate_count']:4d} CZ={rec['cz_count']:3d} SWAP={rec['swap_count']:2d} "
            f"| est_dur={dur_us:>10s} | gate_diff={rec['noiseless_equivalence_gate']['max_feasible_probability_diff']:.2e} "
            f"| sha={rec['compiled_circuit_sha256'][:12]}..."
        )
    print("")
    print(f"Preflight manifest written to {manifest.get('preflight_manifest_file', 'results/cp10_qpu_preflight.json')}")
    print("STOPPING BEFORE QPU SUBMISSION. Explicit approval of Manifest SHA-256 is required to execute.")


def _print_analysis_summary(analysis: dict[str, Any]) -> None:
    jm = analysis["job_metadata"]
    prob = analysis["problem"]
    print("=== CP-10 Physical IBM QPU Hardware Analysis ===")
    print(f"Job ID:    {jm.get('job_id')} | Backend: {analysis['backend']['backend_name']} | Status: {jm.get('final_job_status')}")
    print(f"Shots:     {jm.get('shots_per_circuit')} x {jm.get('num_pubs')} = {jm.get('total_shots')}")
    print(f"QPU Usage: {jm.get('qpu_usage_metrics')}")
    print(f"Optimal:   {tuple(prob['classical_optimum_labels'])} -> {prob['classical_min_cost']:.6f}")
    print("")
    for rec in analysis["circuits"]:
        m = rec["metrics"]
        cp9 = rec.get("comparison_vs_cp09_frozen_aer") or {}
        print(
            f"  {rec['circuit_id']:16s} | P(Feas)={m['feasible_probability']:.4f} P(Inv)={m['invalid_probability']:.4f} "
            f"| P*={m['optimal_probability']:.4f} P(B,E)={m['runner_up_probability']:.4f} "
            f"| <C|F>={m['conditional_expected_cost']:.3f} (gap={m['conditional_optimality_gap']:.3f}) "
            f"| TVD(QPU,CP09)={cp9.get('tvd_qpu_vs_cp09_pooled_noisy', float('nan')):.4f}"
        )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CP-10 Physical IBM QPU Pilot Runner")
    sub = parser.add_subparsers(dest="command", required=True)

    p_pre = sub.add_parser("preflight", help="Retrieve fresh calibration, compile & validate 9 circuits, and stop.")
    p_pre.add_argument("--backend", default=PREFERRED_BACKEND_NAME)
    p_pre.add_argument("--shots", type=int, default=DEFAULT_PILOT_SHOTS)
    p_pre.add_argument("--previous-manifest", default=None)

    p_exec = sub.add_parser("execute", help="Submit pre-approved 9-circuit job to physical IBM QPU.")
    p_exec.add_argument(
        "--preflight-json",
        default="results/cp10_qpu_preflight.json",
        help="Path to the approved preflight manifest JSON.",
    )
    p_exec.add_argument(
        "--approve",
        action="store_true",
        default=False,
        help="Explicit authorization flag required to submit QPU job (defaults to False).",
    )
    p_exec.add_argument(
        "--manifest-hash",
        required=True,
        help="Exact manifest_sha256 from results/cp10_qpu_preflight.json.",
    )

    p_ana = sub.add_parser("analyze", help="Analyze saved hardware counts offline without submitting any job.")
    p_ana.add_argument("--preflight-json", default="results/cp10_qpu_preflight.json")
    p_ana.add_argument("--hardware-json", default="results/cp10_qpu_hardware_results.json")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]

    if args.command == "preflight":
        manifest, _ = run_preflight_stage(
            repo_root=root,
            backend_name=args.backend,
            shots_per_circuit=args.shots,
            previous_manifest_path=args.previous_manifest,
        )
        _print_preflight_summary(manifest)
    elif args.command == "execute":
        analysis = execute_approved_qpu_job(
            repo_root=root,
            preflight_json=args.preflight_json,
            approved=bool(args.approve),
            approved_manifest_hash=args.manifest_hash,
        )
        _print_analysis_summary(analysis)
    elif args.command == "analyze":
        manifest = json.loads((root / args.preflight_json).read_text(encoding="utf-8"))
        saved = json.loads((root / args.hardware_json).read_text(encoding="utf-8"))
        counts_map = {str(c["circuit_id"]): c["raw_counts"] for c in saved["circuits"]}
        reanalyzed = analyze_hardware_results(
            manifest,
            counts_map,
            job_metadata=saved["job_metadata"],
            repo_root=root,
        )
        _print_analysis_summary(reanalyzed)


if __name__ == "__main__":
    main()

"""CP-11 offline matched-calibration Aer vs. physical IBM QPU validation."""

from __future__ import annotations

from qaoa_model_selection.simulation.matched_validation import run_cp11_matched_validation


def main() -> None:
    payload = run_cp11_matched_validation()
    ev = payload["immutable_cp10_evidence"]
    cal = payload["frozen_dec19_calibration"]
    prob = payload["problem"]

    print("=== CP-11 Matched-Calibration Aer vs. Physical IBM QPU Validation ===")
    print(f"Hardware Job:    {ev['job_id']} ({ev['backend_name']} v{ev['backend_version']}, status={ev['final_job_status']})")
    print(f"Manifest SHA256: {ev['manifest_sha256']}")
    print(f"QPY SHA256:      {ev['qpy_file_sha256']}")
    print(f"Snapshot SHA256: {cal['snapshot_sha256']} (updated {cal['calibration_last_update_utc']})")
    print(f"Noise SHA256:    {cal['reconstructed_noise_model_sha256']} ({cal['reconstruction_method']})")
    print(
        f"Classical Ref:   {tuple(prob['classical_optimum_labels'])}={prob['classical_min_cost']:.6f} | "
        f"Runner-up {tuple(prob['classical_runner_up_labels'])}={prob['classical_runner_up_cost']:.6f}"
    )
    cfg = payload["aer_simulation_config"]
    print(
        f"Aer Config:      {cfg['shots_per_repetition']} shots x {cfg['num_repetitions']} reps "
        f"(seeds {cfg['seed_schedule'][0]}..{cfg['seed_schedule'][-1]}), "
        f"retranspiled={cfg['retranspiled']}, truncation={cfg['truncation_config']}"
    )
    print("")
    print("--- Compiled QPY & Aer Truncation Summary ---")
    for c in payload["circuits"]:
        r = c["compiled_resources"]
        md = c["matched_aer"]["aer_execution_metadata"]
        eq = c["ideal_reference"]["qpy_equivalence_gate"]
        print(
            f"{c['circuit_id']:16s} | width={r['compiled_width']} active={md['active_simulated_qubits']} "
            f"mem={md['required_memory_mb']}MB depth={r['transpiled_depth']:3d} CZ={r['cz_count']:3d} "
            f"SWAP={r['swap_count']:2d} | sv_diff={eq['max_feasible_probability_diff']:.2e}"
        )

    print("")
    print("--- Three-Way Comparison: Ideal SV vs. Matched Dec-19 Aer (95% CI) vs. ibm_fez QPU ---")
    for c in payload["circuits"]:
        id_ref = c["ideal_reference"]
        aer_a = c["matched_aer"]["aggregates"]
        qpu_m = c["physical_qpu"]["metrics"]
        qpu_u = c["physical_qpu"]["single_run_uncertainty"]
        tvd = c["three_way_comparison"]["tvd_full_bitstring"]
        tcond = c["three_way_comparison"]["tvd_conditional_feasible"]
        print(
            f"{c['circuit_id']:16s} | "
            f"Feas: Id=1.000 Aer={aer_a['feasible_probability']['mean']:.4f}+/-{aer_a['feasible_probability']['ci95_halfwidth']:.4f} "
            f"QPU={qpu_m['feasible_probability']:.4f} [{qpu_u['feasible_probability']['wilson_95'][0]:.4f},{qpu_u['feasible_probability']['wilson_95'][1]:.4f}] | "
            f"P*: Id={id_ref['optimal_probability']:.4f} Aer={aer_a['optimal_probability']['mean']:.4f} "
            f"QPU={qpu_m['optimal_probability']:.4f} | "
            f"<C|F>: Id={id_ref['expected_cost']:6.3f} Aer={aer_a['conditional_expected_cost']['mean']:6.3f}+/-{aer_a['conditional_expected_cost']['ci95_halfwidth']:.3f} "
            f"QPU={qpu_m['conditional_expected_cost']:6.3f}+/-{1.96*qpu_u['conditional_expected_cost_se']:.3f} | "
            f"TVD_full(Id,Aer)={tvd['ideal_vs_aer_pooled']:.4f} TVD_full(Id,QPU)={tvd['ideal_vs_qpu']:.4f} "
            f"TVD_full(Aer,QPU)={tvd['aer_vs_qpu_pooled']:.4f} TVD_cond(Aer,QPU)={tcond['aer_vs_qpu_pooled']:.4f}"
        )

    print("")
    print("Saved machine-readable results to results/cp11_matched_calibration_validation.json")


if __name__ == "__main__":
    main()

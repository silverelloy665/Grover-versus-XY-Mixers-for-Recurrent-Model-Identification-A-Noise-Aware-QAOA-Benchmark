"""CP-12.1 corrective thermal-channel isolation audit and rerun script."""

from __future__ import annotations

from qaoa_model_selection.simulation.matched_validation import EXPECTED_CIRCUIT_ORDER
from qaoa_model_selection.simulation.noise_ablation import (
    CP12_1_RERUN_VARIANTS,
    run_cp12_1_thermal_isolation_audit,
)


def main() -> None:
    payload = run_cp12_1_thermal_isolation_audit()
    cfg = payload["simulation_config"]
    print("=== CP-12.1 Thermal Channel Isolation & Ablation Validity Audit ===")
    print(
        f"Rerun Config: variants={cfg['rerun_variants']} | method={cfg['method']} | "
        f"{cfg['shots_per_repetition']} shots x {cfg['num_repetitions']} seeds "
        f"({cfg['seed_schedule'][0]}..{cfg['seed_schedule'][-1]}) | "
        f"total_rerun_shots={cfg['total_rerun_shots']} | retranspiled={cfg['retranspiled']}"
    )
    print(f"Baseline SHA256: {payload['baseline_noise_audit']['baseline_noise_model_sha256']}")
    print("Isolation checks passed:", all(payload["ablation_isolation_checks"].values()))
    print(
        "Baseline CP-11 exact parity:",
        all(v["exact_pooled_counts_match"] for v in payload["baseline_cp11_reproduction_check"].values()),
    )
    for vid in ("baseline", "thermal_only"):
        print(
            f"CP-12 {vid} exact parity:",
            all(v["exact_pooled_counts_match"] for v in payload["parity_vs_cp12"][vid].values()),
        )

    print("\n--- Original CP-12 vs Corrected CP-12.1 Summary (no_thermal_relaxation & gate_only) ---")
    comp = payload["cp12_vs_cp12_1_comparison"]
    for vid in ("no_thermal_relaxation", "gate_only"):
        print(f"\n[{vid}] (old sha={comp[vid]['cp12_noise_model_sha256'][:12]} -> new sha={comp[vid]['cp12_1_noise_model_sha256'][:12]})")
        for cid in EXPECTED_CIRCUIT_ORDER:
            row = comp[vid]["circuits"][cid]
            dl = payload["corrected_ablation_deltas_vs_baseline"][cid][vid]
            print(
                f"  {cid:17s}: "
                f"Feas {row['cp12_feasible_probability']:.4f} -> {row['cp12_1_feasible_probability']:.4f} "
                f"(d_vs_base={dl['delta_feasible_probability']['delta']:+.4f}, "
                f"q_BH={dl['delta_feasible_probability']['bh_fdr_q']:.3g}) | "
                f"P* {row['cp12_optimal_probability']:.4f} -> {row['cp12_1_optimal_probability']:.4f} | "
                f"<C|F> {row['cp12_conditional_expected_cost']:.3f} -> {row['cp12_1_conditional_expected_cost']:.3f} | "
                f"TVD_f {row['cp12_tvd_full_vs_ideal']:.4f} -> {row['cp12_1_tvd_full_vs_ideal']:.4f} | "
                f"TVD_c {row['cp12_tvd_conditional_vs_ideal']:.4f} -> {row['cp12_1_tvd_conditional_vs_ideal']:.4f}"
            )

    print("\n--- Exploratory p=2 Comparison vs CP-10 Physical QPU (dcjahae3bgfs73doqkgg) ---")
    qpu = payload["exploratory_p2_vs_cp10_qpu"]["circuits"]
    for cid in ("one_hot_p2", "domain_wall_p2", "binary_grover_p2"):
        print(f"\n[{cid}]")
        for vid in CP12_1_RERUN_VARIANTS:
            r = qpu[cid][vid]
            print(
                f"  {vid:22s}: Feas={r['variant_feasible_probability']:.4f} (QPU={r['qpu_feasible_probability']:.4f}) | "
                f"<C|F>={r['variant_conditional_expected_cost']:.3f} (QPU={r['qpu_conditional_expected_cost']:.3f}) | "
                f"TVD_QPU={r['tvd_full_variant_vs_qpu']:.4f}"
            )

    print("\nSaved complete results to results/cp12_1_thermal_isolation_audit.json")


if __name__ == "__main__":
    main()

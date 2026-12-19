"""CP-12 controlled noise-component sensitivity and ablation experiment."""

from __future__ import annotations

from qaoa_model_selection.simulation.noise_ablation import (
    VARIANT_SPECS,
    run_cp12_noise_ablation,
)


def main() -> None:
    payload = run_cp12_noise_ablation()
    cfg = payload["simulation_config"]
    print("=== CP-12 Noise-Component Sensitivity & Ablation Benchmark ===")
    print(
        f"Config: method={cfg['method']} | {cfg['shots_per_repetition']} shots x {cfg['num_repetitions']} seeds "
        f"({cfg['seed_schedule'][0]}..{cfg['seed_schedule'][-1]}) | retranspiled={cfg['retranspiled']}"
    )
    print(f"Baseline SHA256: {payload['baseline_noise_audit']['baseline_noise_model_sha256']}")
    print("Isolation checks passed:", all(payload["ablation_isolation_checks"].values()))
    print(
        "Baseline CP-11 exact parity:",
        all(v["exact_pooled_counts_match"] for v in payload["baseline_cp11_reproduction_check"].values()),
    )

    print("")
    print("--- p=2 Noise Ablation Summary (Mean over 10x2048 seeds; Delta = Ablation - Baseline) ---")
    for cid in ("one_hot_p2", "domain_wall_p2", "binary_grover_p2"):
        print(f"\n[{cid}]")
        base_pm = payload["variants"]["baseline"]["circuits"][cid]["pooled_metrics"]
        print(
            f"  baseline         : Feas={base_pm['feasible_probability']:.4f} "
            f"P*={base_pm['optimal_probability']:.4f} <C|F>={base_pm['conditional_expected_cost']:.3f} "
            f"TVD_full={base_pm['tvd_full_vs_ideal']:.4f} TVD_cond={base_pm['tvd_conditional_vs_ideal']:.4f}"
        )
        for spec in VARIANT_SPECS:
            vid = spec["variant_id"]
            if vid == "baseline":
                continue
            pm = payload["variants"][vid]["circuits"][cid]["pooled_metrics"]
            dl = payload["ablation_deltas_vs_baseline"][cid][vid]
            print(
                f"  {vid:17s}: Feas={pm['feasible_probability']:.4f} ({dl['delta_feasible_probability']['delta']:+.4f}) "
                f"| P*={pm['optimal_probability']:.4f} ({dl['delta_optimal_probability']['delta']:+.4f}) "
                f"| <C|F>={pm['conditional_expected_cost']:.3f} ({dl['delta_conditional_expected_cost']['delta']:+.3f}) "
                f"| TVD_full={pm['tvd_full_vs_ideal']:.4f} ({dl['delta_tvd_full_vs_ideal']['delta']:+.4f}) "
                f"| TVD_cond={pm['tvd_conditional_vs_ideal']:.4f} ({dl['delta_tvd_conditional_vs_ideal']['delta']:+.4f})"
            )

    print("")
    print("Saved complete results to results/cp12_noise_component_ablation.json")


if __name__ == "__main__":
    main()

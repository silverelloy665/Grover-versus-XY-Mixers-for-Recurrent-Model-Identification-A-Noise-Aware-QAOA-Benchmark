"""CP-12.2 offline statistical consistency and scientific claims audit script."""

from __future__ import annotations

from qaoa_model_selection.simulation.cp12_2_audit import (
    run_cp12_2_statistical_consistency_audit,
)


def main() -> None:
    payload = run_cp12_2_statistical_consistency_audit()
    print("=== CP-12.2 Statistical Consistency & Scientific Claims Audit ===")
    print("Protected artifacts verified:", len(payload["protected_artifact_hashes"]))
    print(
        "CP-11/CP-12 baseline parity all exact:",
        all(
            v["matches_cp11_pooled_counts"] and v["matches_cp12_pooled_counts"]
            for v in payload["baseline_parity_vs_cp11_cp12"].values()
        ),
    )

    md_audit = payload["cp12_1_markdown_table_audit"]
    print(f"\nCP-12.1 Markdown table audit rows: {md_audit['rows_audited']}")
    for row in md_audit["findings"][:5]:
        print(
            f"  {row['variant_section']} / {row['circuit_id']}: "
            f"col2={row['displayed_col2_cp12_confounded']:.4f}, col3={row['displayed_col3_cp12_1_isolated']:.4f}, "
            f"col3-col2={row['naive_col3_minus_col2']:+.4f} vs reported_vs_base={row['reported_delta_vs_baseline']:+.4f}"
        )

    bh = payload["bh_fdr_audit"]
    print("\n=== BH-FDR Audit ===")
    print(
        f"  72 feas (shot score): max_q_err={bh['stored_feasible_72']['max_abs_diff_vs_stored_q_bh']:.2e}, "
        f"rejected={bh['stored_feasible_72']['rejected_at_0_05']}/72"
    )
    print(
        f"  72 opt  (shot score): max_q_err={bh['stored_optimal_72']['max_abs_diff_vs_stored_q_bh']:.2e}, "
        f"rejected={bh['stored_optimal_72']['rejected_at_0_05']}/72"
    )
    print(
        f"  36 single-ablation: shot_rejected={bh['corrected_single_ablation_family_36']['shot_score_rejected_at_0_05']}/36, "
        f"paired_t_df9_rejected={bh['corrected_single_ablation_family_36']['paired_t_df9_rejected_at_0_05']}/36"
    )

    print("\n=== p=2 Thermal Ranking Audit (df=9 paired contrast) ===")
    for cid, info in payload["p2_thermal_ranking_audit"].items():
        c_ro = info["paired_feasibility_contrasts"]["thermal_minus_readout"]
        c_1q = info["paired_feasibility_contrasts"]["thermal_minus_1q"]
        print(
            f"  {cid:17s}: rank={info['feasibility_ranking']} | "
            f"strictly_#2_paired={info['thermal_strictly_second_for_feasibility_paired_05']} | "
            f"newcombe_overlap={info['newcombe_unpaired_ci_overlaps_with_third_rank']} | "
            f"th-ro={c_ro['mean_paired_diff']:+.4f} (p={c_ro['paired_t_p_value']:.4g}), "
            f"th-1q={c_1q['mean_paired_diff']:+.4f} (p={c_1q['paired_t_p_value']:.4g})"
        )

    print("\n=== QPU Full-Space TVD Audit (p=2) ===")
    for cid, info in payload["qpu_tvd_audit_p2"].items():
        print(
            f"  {cid:17s}: baseline_lowest={info['baseline_strictly_lowest_among_all_9_variants']} | "
            f"base={info['variant_tvds_full_vs_qpu']['baseline']:.4f} | "
            f"no_th={info['variant_tvds_full_vs_qpu']['no_thermal_relaxation']:.4f} | "
            f"gate_only={info['variant_tvds_full_vs_qpu']['gate_only']:.4f}"
        )

    print("\nSaved complete audit to results/cp12_2_statistical_consistency_audit.json")


if __name__ == "__main__":
    main()

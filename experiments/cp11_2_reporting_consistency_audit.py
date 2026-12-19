"""CP-11.2 reporting consistency and probability-interval audit script."""

from __future__ import annotations

from qaoa_model_selection.simulation.reporting_audit import run_cp11_2_reporting_audit


def main() -> None:
    payload = run_cp11_2_reporting_audit()
    inf = payload["inference_consistency_summary"]

    print("=== CP-11.2 Inference Consistency & Probability-Interval Audit ===")
    print(f"All 36 primary proportion checks consistent: {inf['all_36_proportion_comparisons_primary_consistent']}")
    print(f"Legacy unpooled Wald contradictions traced:   {len(inf['legacy_unpooled_wald_contradictions_found'])}")
    for item in inf["legacy_unpooled_wald_contradictions_found"]:
        print(
            f"  - {item['circuit_id']:16s} {item['metric']:20s}: "
            f"diff={item['difference']:+.6f} Newcombe=[{item['newcombe_ci95'][0]:+.6f},{item['newcombe_ci95'][1]:+.6f}] "
            f"| legacy_wald_p={item['legacy_wald_p']:.5f} -> pooled_score_p={item['pooled_score_p']:.5f}, "
            f"fisher_p={item['fisher_exact_p']:.5f}"
        )

    print("")
    print("--- Complete Probability Intervals (All 9 Circuits: QPU Wilson 95% / Aer 10x2048 Student-t 95% / QPU-Aer Newcombe 95%) ---")
    for c in payload["circuits"]:
        cid = c["circuit_id"]
        print(f"[{cid}]")
        for pkey, lbl in (
            ("feasible_probability", "P(Feas)"),
            ("invalid_probability", "P(Inv)"),
            ("optimal_probability", "P(B,D)"),
            ("runner_up_probability", "P(B,E)"),
        ):
            pa = c["probabilities"][pkey]
            q = pa["qpu"]
            a = pa["aer_simulation_10x2048"]
            d = pa["qpu_minus_aer_inference"]
            print(
                f"  {lbl:7s}: QPU={q['estimate']:.4f} [{q['wilson_95'][0]:.4f},{q['wilson_95'][1]:.4f}] | "
                f"AerSim={a['pooled_estimate']:.4f} (t95=[{a['ten_rep_student_t_95'][0]:.4f},{a['ten_rep_student_t_95'][1]:.4f}], "
                f"poolW=[{a['pooled_wilson_95'][0]:.4f},{a['pooled_wilson_95'][1]:.4f}]) | "
                f"diff={d['difference_qpu_minus_aer']:+.4f} Newc=[{d['newcombe_wilson_ci95'][0]:+.4f},{d['newcombe_wilson_ci95'][1]:+.4f}] "
                f"p_score={d['pooled_score_test']['p_value_bounded']} p_fisher={d['fisher_exact_test']['p_value_bounded']}"
            )

    print("")
    print("Saved machine-readable audit to results/cp11_2_reporting_consistency_audit.json")


if __name__ == "__main__":
    main()

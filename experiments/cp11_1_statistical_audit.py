"""CP-11.1 statistical audit script for matched-calibration QPU validation."""

from __future__ import annotations

from qaoa_model_selection.simulation.statistical_audit import run_cp11_1_statistical_audit


def main() -> None:
    payload = run_cp11_1_statistical_audit()
    h = payload["immutable_artifact_hashes"]
    cfg = payload["bootstrap_configuration"]

    print("=== CP-11.1 Statistical Audit: Estimand-Consistent TVD & Uncertainty ===")
    print(f"QPY SHA256:      {h['cp10_qpy_file_sha256']}")
    print(f"CP-11 JSON SHA:  {h['cp11_original_results_file_sha256']} (preserved immutable)")
    print(f"Bootstrap Config: {cfg['method']} (B={cfg['n_resamples']}, seed={cfg['seed']})")
    print("")
    print("--- Full-Distribution TVD Audit: Method A (Pooled + Two-Sample Centered 95% CI) vs. Method B (10-Rep Mean) ---")
    for r in payload["circuits"]:
        cid = r["circuit_id"]
        ma = r["tvd_method_a_pooled"]
        mb = r["tvd_method_b_mean_repetition"]
        dia = ma["ideal_vs_aer_decomposition"]
        diq = ma["ideal_vs_qpu_decomposition"]
        aq = ma["aer_vs_qpu_full_bootstrap"]
        caq = ma["tvd_conditional_feasible"]["aer_vs_qpu_bootstrap"]
        rep_aq = mb["tvd_full_aer_vs_qpu_per_rep"]
        print(
            f"{cid:16s} | Id-Aer={dia['tvd_full']:.4f} (inv={dia['q_invalid_probability']:.4f}, exc={dia['feasible_excess_above_ideal']:.4f}) "
            f"| Id-QPU={diq['tvd_full']:.4f} (inv={diq['q_invalid_probability']:.4f}, exc={diq['feasible_excess_above_ideal']:.4f}) "
            f"| MethA Aer-QPU={aq['point_estimate']:.4f} [{aq['ci95_centered_percentile'][0]:.4f},{aq['ci95_centered_percentile'][1]:.4f}] (bias={aq['finite_sample_bootstrap_bias']:+.4f}, SE={aq['bootstrap_se']:.4f}) "
            f"| MethB RepMean={rep_aq['mean']:.4f}+/-{rep_aq['ci95_t_halfwidth']:.4f} "
            f"| TVD_cond(Aer,QPU)={caq['point_estimate']:.4f} [{caq['ci95_centered_percentile'][0]:.4f},{caq['ci95_centered_percentile'][1]:.4f}]"
        )

    print("")
    print("--- QPU - Aer Effect Sizes (Newcombe 95% CI / Two-Sample Bootstrap 95% CI) ---")
    for r in payload["circuits"]:
        cid = r["circuit_id"]
        d = r["qpu_minus_aer_differences"]
        df = d["feasible_probability"]
        do = d["optimal_probability"]
        dc = d["conditional_expected_cost"]
        print(
            f"{cid:16s} | dFeas={df['effect_size']:+.4f} Newc=[{df['newcombe_ci95'][0]:+.4f},{df['newcombe_ci95'][1]:+.4f}] z={df['qualified_test']['z_statistic']:+.2f} "
            f"| dP*={do['effect_size']:+.4f} Newc=[{do['newcombe_ci95'][0]:+.4f},{do['newcombe_ci95'][1]:+.4f}] z={do['qualified_test']['z_statistic']:+.2f} "
            f"| d<C|F>={dc['effect_size']:+.3f} Boot=[{dc['bootstrap']['ci95_centered_percentile'][0]:+.3f},{dc['bootstrap']['ci95_centered_percentile'][1]:+.3f}] z={dc['qualified_test']['z_statistic']:+.2f}"
        )

    print("")
    print("Saved machine-readable audit to results/cp11_1_statistical_audit.json")


if __name__ == "__main__":
    main()

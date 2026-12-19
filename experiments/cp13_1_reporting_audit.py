"""CP-13.1 recovery-statistic clarification and final-state verification audit."""

from __future__ import annotations

from qaoa_model_selection.dynamics.multi_instance_audit import (
    run_cp13_1_reporting_audit,
)


def main() -> None:
    audit = run_cp13_1_reporting_audit(update_audit_json=True)
    clar = audit["recovery_statistics_clarified"]
    spl = audit["held_out_split_difficulty_audit"]

    print("=== CP-13.1 Recovery-Statistic & Split-Composition Audit ===")
    print(f"Manifest SHA256: {audit['manifest_sha256']}")
    print(f"Arrays   SHA256: {audit['arrays_sha256']}")
    ov = clar["overall_exact_sequence_recovery"]
    tr = clar["train_exact_sequence_recovery"]
    te = clar["held_out_exact_sequence_recovery"]
    print(f"Exact sequence recovery : overall={ov['correct']}/{ov['total']} ({100*ov['rate']:.1f}%), train={tr['correct']}/{tr['total']}, held_out={te['correct']}/{te['total']}")
    print("Whole-seq grouped by W0 :", {k: f"{v['correct']}/{v['total']}" for k, v in clar["whole_sequence_recovery_grouped_by_true_first_window"].items()})
    print("Whole-seq grouped by W1 :", {k: f"{v['correct']}/{v['total']}" for k, v in clar["whole_sequence_recovery_grouped_by_true_second_window"].items()})
    w0m = clar["marginal_first_window_accuracy"]
    w1m = clar["marginal_second_window_accuracy"]
    print(f"Marginal W0 overall     : {w0m['overall']['correct']}/{w0m['overall']['total']} ({100*w0m['overall']['rate']:.1f}%)")
    print("  Marginal W0 per-model :", {k: f"{v['correct']}/{v['total']}" for k, v in w0m["per_true_model"].items()})
    print(f"Marginal W1 overall     : {w1m['overall']['correct']}/{w1m['overall']['total']} ({100*w1m['overall']['rate']:.1f}%)")
    print("  Marginal W1 per-model :", {k: f"{v['correct']}/{v['total']}" for k, v in w1m["per_true_model"].items()})
    print(f"Failure groups          : {spl['failure_groups']} | all_in_train={spl['all_failure_groups_in_train']} | none_in_held_out={spl['no_failure_group_in_held_out']}")


if __name__ == "__main__":
    main()

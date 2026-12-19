"""CP-13 multi-instance Duffing generalization dataset generator and audit."""

from __future__ import annotations

from qaoa_model_selection.dynamics.multi_instance import (
    generate_and_audit_cp13_dataset,
)


def main() -> None:
    res = generate_and_audit_cp13_dataset(save_artifacts=True)
    audit = res["audit"]
    ds = audit["dataset_summary"]
    rec = audit["recovery_statistics"]
    gap = audit["gap_and_cost_statistics"]["optimality_gap_stats"]

    print("=== CP-13 Multi-Instance Duffing Generalization Benchmark ===")
    print(
        f"Dataset: {ds['num_true_sequences']} sequences x {ds['realizations_per_sequence']} realizations = "
        f"{ds['total_instances']} instances (train={ds['train_instances']}, test={ds['test_instances']})"
    )
    print("All integrity checks passed:", all(audit["integrity_checks"].values()))
    print(f"Manifest SHA256: {audit['manifest_sha256']}")
    print(f"Arrays SHA256:   {audit['arrays_sha256']}")

    print("\n--- Descriptive True-Sequence Recovery (gamma_s = 0.05, sigma = 0.01) ---")
    print(
        f"  Overall   : {rec['overall']['recovered']}/{rec['overall']['total']} "
        f"({100.0 * rec['overall']['rate']:.1f}%)"
    )
    print(
        f"  Train (15): {rec['train']['recovered']}/{rec['train']['total']} "
        f"({100.0 * rec['train']['rate']:.1f}%)"
    )
    print(
        f"  Test  (10): {rec['test_held_out']['recovered']}/{rec['test_held_out']['total']} "
        f"({100.0 * rec['test_held_out']['rate']:.1f}%)"
    )
    print(
        "  By W0     :",
        {k: f"{v['recovered']}/{v['total']}" for k, v in rec["by_true_window_0"].items()},
    )
    print(
        "  By W1     :",
        {k: f"{v['recovered']}/{v['total']}" for k, v in rec["by_true_window_1"].items()},
    )

    print("\n--- Optimality Gap & Ambiguous Instances ---")
    print(
        f"  min={gap['min']:.6f}, p25={gap['p25']:.6f}, median={gap['median']:.6f}, "
        f"p75={gap['p75']:.6f}, max={gap['max']:.6f}, mean={gap['mean']:.6f}"
    )
    print(f"  gap < 0.05: {gap['count_gap_lt_0_05']} | gap < 0.01: {gap['count_gap_lt_0_01']}")
    print("  Non-recovered instances:", audit["gap_and_cost_statistics"]["non_recovered_instances"])


if __name__ == "__main__":
    main()

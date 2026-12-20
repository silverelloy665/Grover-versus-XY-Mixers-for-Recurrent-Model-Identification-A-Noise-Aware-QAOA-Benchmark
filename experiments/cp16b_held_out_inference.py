"""Experiment script for CP-16B: Plan A held-out zero-shot evaluation and inference."""

from __future__ import annotations

import argparse
from pathlib import Path

from qaoa_model_selection.simulation.cp16b_held_out_inference import (
    CP16B_RESULTS_DIR_REL,
    run_cp16b_held_out_inference,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run CP-16B offline held-out zero-shot evaluation and statistical inference."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repository root directory.",
    )
    args = parser.parse_args()

    out = run_cp16b_held_out_inference(args.repo_root, write_outputs=True)
    h2 = out["h2_primary_comparisons"]
    kw = out["kendalls_w"]
    holm = out["h2_holm_correction"]
    val = out["validation_report"]

    print(
        f"CP-16B validation all_passed: {val['all_passed']} "
        f"(max raw-count reconstruction diff: {val['max_raw_count_reconstruction_abs_diff']:.3e})"
    )
    print(f"Held-out groups ({len(h2['comparisons'][0]['group_observations'])}): "
          f"{out['held_out_mapping']['held_out_groups']}")
    print("Primary H2 6-comparison Holm summary:")
    for row in holm["sorted_comparisons"]:
        print(
            f"  [rank {row['holm_sort_rank']}] {row['comparison_id']}: "
            f"diff={row['mean_paired_group_diff']:+.4f}, "
            f"p_raw={row['unadjusted_p_value']:.4e}, "
            f"p_holm={row['holm_adjusted_p_6_family']:.4e}, "
            f"sig={row['holm_significant_at_0_05']}"
        )
    print(
        f"Kendall's W: p=1 W={kw['p1']['kendalls_w']:.4f} "
        f"(boot95={kw['p1']['ci95_group_cluster_bootstrap']}); "
        f"p=2 W={kw['p2']['kendalls_w']:.4f} "
        f"(boot95={kw['p2']['ci95_group_cluster_bootstrap']})"
    )
    print(f"Artifacts saved under: {args.repo_root / CP16B_RESULTS_DIR_REL}")


if __name__ == "__main__":
    main()

"""Experiment script for CP-16B.1: Independent Statistical Verification & Claims Audit."""

from __future__ import annotations

import argparse
from pathlib import Path

from qaoa_model_selection.simulation.cp16b_1_audit import (
    CP16B_1_RESULTS_DIR_REL,
    run_cp16b_1_statistical_audit,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run CP-16B.1 offline independent verification and scientific claims audit."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repository root directory.",
    )
    args = parser.parse_args()

    out = run_cp16b_1_statistical_audit(args.repo_root, write_outputs=True)
    val = out["validation_report"]
    claims = out["scientific_claim_audit"]
    diffs = val["max_discrepancies_vs_cp16b"]

    print(f"CP-16B.1 validation all_passed: {val['all_passed']}")
    print(f"Overall verdict: {claims['overall_audit_verdict']}")
    print(f"Max numerical discrepancies vs CP-16B: {diffs}")
    print(
        f"Secondary p-values audited: {out['secondary_authorization_table']['total_secondary_tests_audited']} "
        f"(confirmatory authorized: {out['secondary_authorization_table']['strictly_confirmatory_authorized_secondary_tests']})"
    )
    print(f"Audit outputs saved under: {args.repo_root / CP16B_1_RESULTS_DIR_REL}")


if __name__ == "__main__":
    main()
